"""ONNX export tests for CANDY (rank-3 attention).

Verifies that CANDY models export to ONNX correctly via
``prepare_model_for_export()`` + ``torch.onnx.export()`` and that
onnxruntime inference matches PyTorch output.

7 configurations covering all distinct code paths:
  1. ESP + minimal + gated_residual + triplet_bias  (primary production config)
  2. ESP + class_attention only (no rank3 particle blocks)
  3. Full CANDY (rank3 particle + class attention)
  4. Hadamard scoring
  5. Strassen scoring
  6. sum_of_dets scoring
  7. ESP + rich value + product_of_experts
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import onnxruntime
import pytest
import torch
from seesawml.inference.onnx.constants import ONNX_OPSET_VERSION
from seesawml.inference.onnx.export import prepare_model_for_export
from seesawml.models.transformers.part.config import (
    ParticleAttentionConfig,
    ParticleFeatureSpec,
)
from seesawml.models.transformers.rank3_attention.attention import Rank3Attend, Rank3ClassAttend
from seesawml.models.transformers.rank3_attention.candy import CANDY
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config
from torch import nn


class _ExportWrapper(nn.Module):
    """Thin wrapper to flatten the forward signature for ONNX tracing.

    TorchScript tracing doesn't handle ``*Xs`` + keyword arguments correctly.
    This wrapper provides explicit positional args (X_events, X_jets) that the
    tracer can follow, then delegates to the real model.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, X_events: torch.Tensor, X_jets: torch.Tensor) -> torch.Tensor:
        valid_jets = torch.ones(X_jets.shape[0], X_jets.shape[1], dtype=torch.bool, device=X_jets.device)
        return self.model(X_events, [X_jets], valid=[valid_jets])


# Tolerances for rank-3 attention (wider than base ParticleTransformer due to
# deeper numerical accumulation from 3-way einsums and N^2 softmax).
CANDY_ONNX_ATOL = 1e-4
CANDY_ONNX_RTOL = 1e-3

# Minimal model dimensions for fast tests
EMBED_DIM = 32
HEADS = 2
DIM_HEAD = 16
N_OBJECTS = 6  # per collection
N_COLLECTIONS = 1  # single collection (jets) for simplicity
N_FEATURES = 5  # pt, eta, phi, energy, +1 extra numeric
N_EVENTS_FEATURES = 2  # minimal X_events


def _build_minimal_candy(rank3_config: Rank3Config) -> CANDY:
    """Build a minimal CANDY model for ONNX export testing.

    Uses a single object collection ('jets') with 5 numeric features
    (pt, eta, phi, energy, extra) and no categorical features.
    """
    obj_name = "jets"

    # Feature indices: pt=0, eta=1, phi=2, energy=3, extra=4
    numer_idx = {
        "events": np.array([0, 1]),
        obj_name: np.arange(N_FEATURES),
    }
    categ_idx: dict[str, np.ndarray] = {
        "events": np.array([], dtype=int),
        obj_name: np.array([], dtype=int),
    }
    categories: dict[str, np.ndarray] = {
        "events": np.array([]),
        obj_name: np.empty((N_OBJECTS, 0)),  # 2D: (objects, 0 categ features)
    }
    numer_padding_tokens: dict[str, float | None] = {
        "events": None,
        obj_name: 0.0,
    }
    categ_padding_tokens: dict[str, int | None] = {
        "events": None,
        obj_name: None,
    }
    object_dimensions = {obj_name: N_OBJECTS}

    pa_config = ParticleAttentionConfig(
        specs=[
            ParticleFeatureSpec(
                object_name=obj_name,
                pt_index=0,
                eta_index=1,
                phi_index=2,
                energy_index=3,
            ),
        ],
        participating_objects=[obj_name],
        embed_dims=(32, HEADS),  # pairwise embed dims → heads
        quantities=["delta_r", "kt", "z", "m2"],
    )

    model = CANDY(
        embedding_dim=EMBED_DIM,
        numer_idx=numer_idx,
        categ_idx=categ_idx,
        categories=categories,
        numer_padding_tokens=numer_padding_tokens,
        categ_padding_tokens=categ_padding_tokens,
        object_dimensions=object_dimensions,
        heads=HEADS,
        dim_head=DIM_HEAD,
        particle_blocks=1,
        class_blocks=1,
        ff_hidden_mult=2,
        dim_out=1,
        attn_dropout=0.0,
        ff_dropout=0.0,
        particle_attention=pa_config,
        rank3_config=rank3_config,
    )
    return model


def _make_example_inputs(batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Create example inputs for CANDY: (X_events, X_jets)."""
    X_events = torch.randn(batch_size, N_EVENTS_FEATURES)
    X_jets = torch.randn(batch_size, N_OBJECTS, N_FEATURES)
    # Ensure pt > 0 and energy > 0 for valid kinematics
    X_jets[:, :, 0] = X_jets[:, :, 0].abs() + 0.1  # pt
    X_jets[:, :, 3] = X_jets[:, :, 3].abs() + 1.0  # energy
    return X_events, X_jets


def _export_and_validate(
    model: CANDY,
    atol: float = CANDY_ONNX_ATOL,
    rtol: float = CANDY_ONNX_RTOL,
) -> None:
    """Export CANDY to ONNX, run onnxruntime, compare outputs."""
    # Prepare model
    export_model = prepare_model_for_export(model)

    # Verify onnx_safe flags were set
    for module in export_model.modules():
        if isinstance(module, Rank3Attend):
            assert module.onnx_safe, "Rank3Attend.onnx_safe should be True after prepare_model_for_export"
        elif isinstance(module, Rank3ClassAttend):
            assert module.onnx_safe, "Rank3ClassAttend.onnx_safe should be True after prepare_model_for_export"

    # Wrap for ONNX tracing (TorchScript can't handle *Xs + keyword args)
    wrapped = _ExportWrapper(export_model)

    # Example inputs
    X_events, X_jets = _make_example_inputs(batch_size=1)

    # PyTorch reference output
    with torch.no_grad():
        torch_output = wrapped(X_events, X_jets)

    # Export to ONNX
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        onnx_path = f.name

    try:
        example_input = (X_events, X_jets)
        torch.onnx.export(
            wrapped,
            args=example_input,
            f=onnx_path,
            input_names=["X_events", "X_jets"],
            output_names=["output"],
            dynamic_axes={
                "X_events": {0: "batch_size"},
                "X_jets": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            opset_version=ONNX_OPSET_VERSION,
            dynamo=False,
        )

        # Validate with onnxruntime — only pass inputs the ONNX model expects
        # (unused inputs like X_events may be optimized away by the ONNX exporter)
        ort_session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_input_names = {inp.name for inp in ort_session.get_inputs()}
        all_inputs = {"X_events": X_events, "X_jets": X_jets}
        feed = {name: t.numpy() for name, t in all_inputs.items() if name in onnx_input_names}
        ort_out = ort_session.run(None, feed)
        onnx_output = torch.from_numpy(ort_out[0])

        assert torch.allclose(torch_output, onnx_output, atol=atol, rtol=rtol), (
            f"ONNX output mismatch: max_diff={torch.max(torch.abs(torch_output - onnx_output)):.2e}, "
            f"atol={atol}, rtol={rtol}"
        )
    finally:
        if os.path.exists(onnx_path):
            os.remove(onnx_path)


# ---------------------------------------------------------------------------
# Test cases — 7 configs covering all distinct code paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "test_id, rank3_kwargs",
    [
        pytest.param(
            "esp_minimal_gated",
            dict(
                scoring="esp",
                value_mode="minimal",
                mixing="gated_residual",
                num_blocks=1,
                class_attention=False,
                triplet_bias=True,
            ),
            id="1-primary-production",
        ),
        pytest.param(
            "class_attn_only",
            dict(
                scoring="esp",
                value_mode="minimal",
                mixing="gated_residual",
                num_blocks=0,
                class_attention=True,
                triplet_bias=False,
            ),
            id="2-class-attention-only",
        ),
        pytest.param(
            "full_candy",
            dict(
                scoring="esp",
                value_mode="minimal",
                mixing="gated_residual",
                num_blocks=1,
                class_attention=True,
                triplet_bias=True,
            ),
            id="3-full-candy",
        ),
        pytest.param(
            "hadamard",
            dict(
                scoring="hadamard",
                value_mode="minimal",
                mixing="gated_residual",
                num_blocks=1,
                class_attention=False,
                triplet_bias=True,
            ),
            id="4-hadamard-scoring",
        ),
        pytest.param(
            "strassen",
            dict(
                scoring="strassen",
                value_mode="minimal",
                mixing="gated_residual",
                num_blocks=1,
                class_attention=False,
                triplet_bias=True,
            ),
            id="5-strassen-scoring",
        ),
        pytest.param(
            "sum_of_dets",
            dict(
                scoring="sum_of_dets",
                value_mode="minimal",
                mixing="gated_residual",
                num_blocks=1,
                class_attention=False,
                triplet_bias=True,
                dim_head_override=16,
            ),  # must be even for sum_of_dets
            id="6-sum_of_dets-scoring",
        ),
        pytest.param(
            "rich_poe",
            dict(
                scoring="esp",
                value_mode="rich",
                mixing="product_of_experts",
                num_blocks=1,
                class_attention=False,
                triplet_bias=True,
            ),
            id="7-rich-value-poe-mixing",
        ),
    ],
)
def test_candy_onnx_export(test_id: str, rank3_kwargs: dict) -> None:
    """Test ONNX export + onnxruntime roundtrip for CANDY configurations."""
    # Pop non-Rank3Config keys
    dim_head_override = rank3_kwargs.pop("dim_head_override", None)

    rank3_config = Rank3Config(
        enabled=True,
        triplet_bias_quantities=("ln_m_ijk", "dalitz_1", "dalitz_2"),
        triplet_bias_dim=16,
        use_linear_embedder=True,
        lazy_init_scale=0.01,
        score_clamp=15.0,
        **rank3_kwargs,
    )

    model = _build_minimal_candy(rank3_config)

    # Override dim_head if needed (sum_of_dets requires even dim_head)
    # This is handled by the default DIM_HEAD=16 which is already even.

    _export_and_validate(model)


def test_prepare_model_sets_onnx_safe() -> None:
    """Verify prepare_model_for_export sets onnx_safe on all rank-3 modules."""
    rank3_config = Rank3Config(
        enabled=True,
        num_blocks=1,
        scoring="esp",
        class_attention=True,
        triplet_bias=True,
        triplet_bias_quantities=("ln_m_ijk", "dalitz_1", "dalitz_2"),
        triplet_bias_dim=16,
        use_linear_embedder=True,
    )
    model = _build_minimal_candy(rank3_config)

    # Before export: onnx_safe should be False
    for module in model.modules():
        if isinstance(module, (Rank3Attend, Rank3ClassAttend)):
            assert not module.onnx_safe

    export_model = prepare_model_for_export(model)

    # After export: onnx_safe should be True
    r3_count = 0
    r3c_count = 0
    for module in export_model.modules():
        if isinstance(module, Rank3Attend):
            assert module.onnx_safe
            r3_count += 1
        elif isinstance(module, Rank3ClassAttend):
            assert module.onnx_safe
            r3c_count += 1

    assert r3_count > 0, "Expected at least one Rank3Attend module"
    assert r3c_count > 0, "Expected at least one Rank3ClassAttend module"
