"""ONNX export round-trip for the rank-3 attention path.

Covers the ``onnx_safe`` toggle that bypasses size-keyed buffer caching
in ``Rank3Attend`` and is otherwise dead code: this test is the only
caller that flips it on. The deleted legacy ``test_onnx.py`` (364
lines, all four scoring modes against the CANDY backbone) had no
replacement - this file is the minimal regression dam.

Scope:
- ``HigherOrderAttention`` standalone (rank-2 + rank-3 mixer), wrapped
  in a tiny module to give ``torch.onnx.export`` a clean fixed-shape
  signature.
- All four scoring modes - they exercise different einsum patterns and
  fail in different ways under tracing.
- ``mixing="gated_residual"`` only - ``product_of_experts`` is covered
  in the matrix test but its 5D bias lift is known-fragile under ONNX
  and not on the production inference path (which uses gated_residual).

Out of scope:
- Full ``ParticleTransformer`` ONNX export - that goes through the
  ``InferenceWrapper`` pipeline in ``seesawml/inference/onnx_export.py``
  and the right place to test it is ``tests/inference/`` once that
  pipeline has been audited for rank-3 awareness. This test stays
  rank-3 unit-level.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from torch import nn

onnxruntime = pytest.importorskip("onnxruntime")

from seesawml.models.attention.rank3_attention.attention import (
    HigherOrderAttention,
    Rank3Attend,
)
from seesawml.models.attention.rank3_attention.rank3_config import Rank3Config

B, H, N, D_H = 2, 2, 5, 16
DIM = H * D_H


def _set_onnx_safe(module: nn.Module, value: bool = True) -> None:
    """Recursively flip the rank-3 `onnx_safe` toggle on every attention sub-module."""
    for m in module.modules():
        if isinstance(m, Rank3Attend):
            m.onnx_safe = value


class _RankThreeWrapper(nn.Module):
    """Thin wrapper exposing a tensor-only forward signature for `torch.onnx.export`.

    ``HigherOrderAttention.forward`` takes several optional args. ONNX export
    is happiest with a fixed positional signature and concrete shapes. The
    wrapper supplies ``x`` only and lets the rank-2 mask, pairwise_bias, and
    triplet inputs default to ``None``.
    """

    def __init__(self, scoring: str) -> None:
        super().__init__()
        rank3_cfg = Rank3Config(
            enabled=True,
            layers=(0,),
            scoring=scoring,
            mixing="gated_residual",
            value_mode="minimal",
            triplet_bias=False,
            gate_init_bias=0.0,
            score_clamp=15.0,
        )
        self.attn = HigherOrderAttention(
            dim=DIM,
            heads=H,
            dim_head=D_H,
            rank3_config=rank3_cfg,
            attn_dropout=0.0,
            norm_type="LayerNorm",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x)


@pytest.mark.parametrize("scoring", ["hadamard", "esp", "strassen", "sum_of_dets"])
def test_rank3_onnx_round_trip(scoring: str, tmp_path) -> None:
    """Export -> run via onnxruntime -> compare against PyTorch reference."""
    torch.manual_seed(0)
    model = _RankThreeWrapper(scoring=scoring).eval()
    _set_onnx_safe(model, True)

    x = torch.randn(B, N, DIM)

    with torch.no_grad():
        ref = model(x).numpy()

    # Legacy tracing path: the dynamo path's onnx_ir optimizer hits a PassError on
    # the rank-3 einsum graph in current torch (see InlinePass failure). The legacy
    # tracing exporter still works for this signature and matches what production
    # `seesawml/inference/onnx_export.py` uses today.
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        (x,),
        buf,  # type: ignore[arg-type]
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = onnxruntime.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x.numpy()})[0]

    # Strassen and sum_of_dets accumulate more roundoff than hadamard/esp.
    atol = 5e-4 if scoring in ("strassen", "sum_of_dets") else 1e-4
    np.testing.assert_allclose(got, ref, atol=atol, rtol=1e-4)


def test_rank3_onnx_safe_bypasses_mask_buffer() -> None:
    """When `onnx_safe=True`, `Rank3Attend` must not register the size-keyed buffer.

    The buffer (`_dt_mask_buf`) is keyed by sequence length and re-registered
    when N changes. Under ONNX export with dynamic axes, that re-registration
    would either fail or hard-code the traced N. The toggle is the contract.
    """
    inner = Rank3Attend(dim_head=D_H, heads=H, scoring="esp").eval()
    inner.onnx_safe = True

    # Reach the path that lazily registers `_dt_mask_buf` (build a triplet mask
    # for some N). When `onnx_safe=True` the buffer must NOT be set.
    inner._get_distinct_triplet_mask(N, device=torch.device("cpu"))
    assert not hasattr(inner, "_dt_mask_buf"), (
        "`onnx_safe=True` must skip buffer registration, but `_dt_mask_buf` was set"
    )
