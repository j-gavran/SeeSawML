"""Tests for seesawml.inference.onnx.export utility functions.

Validates ONNX export helpers including validation, type
conversion, mode-enable functions, MET spec introspection, batchnorm
detection, and schedule-free optimizer detection.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import cast

import pytest
import torch
from seesawml.inference.onnx.export import (
    ExportResult,
    _enable_rank3_onnx_mode,
    _update_met_spec_for_export,
    export_onnx_model,
    get_met_spec,
    has_met_injection,
    to_tensor_list,
    validate_onnx_model,
)
from torch import nn

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SimpleLinear(nn.Module):
    """Minimal ONNX-exportable module for testing."""

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _SimpleMultiOutput(nn.Module):
    """Module returning two outputs (tuple)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear1 = nn.Linear(4, 2)
        self.linear2 = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.linear1(x), self.linear2(x)


# ---------------------------------------------------------------------------
# validate_onnx_model — valid model
# ---------------------------------------------------------------------------


def test_validate_onnx_model_valid() -> None:
    """Export a simple model to ONNX, then validate it returns (True, None)."""
    torch.manual_seed(42)
    model = _SimpleLinear()
    model.eval()
    x = torch.randn(2, 4)

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        path = f.name
    try:
        torch.onnx.export(
            model,
            (x,),
            path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=17,
        )
        is_valid, error_msg = validate_onnx_model(path)
        assert is_valid is True
        assert error_msg is None
    finally:
        if os.path.exists(path):
            os.remove(path)


# ---------------------------------------------------------------------------
# validate_onnx_model — nonexistent path
# ---------------------------------------------------------------------------


def test_validate_onnx_model_nonexistent_path() -> None:
    """Nonexistent file path returns (False, error_msg)."""
    torch.manual_seed(42)
    is_valid, error_msg = validate_onnx_model("/tmp/nonexistent_model_abc123.onnx")
    assert is_valid is False
    assert error_msg is not None
    assert "ONNX validation failed" in error_msg


# ---------------------------------------------------------------------------
# validate_onnx_model — corrupted file
# ---------------------------------------------------------------------------


def test_validate_onnx_model_corrupted_file() -> None:
    """Random bytes in a file should fail validation."""
    torch.manual_seed(42)
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        f.write(b"\x00\xde\xad\xbe\xef" * 100)
        path = f.name
    try:
        is_valid, error_msg = validate_onnx_model(path)
        assert is_valid is False
        assert error_msg is not None
        assert "ONNX validation failed" in error_msg
    finally:
        if os.path.exists(path):
            os.remove(path)


# ---------------------------------------------------------------------------
# to_tensor_list
# ---------------------------------------------------------------------------


class TestToTensorList:
    """Test to_tensor_list conversion for Tensor, list, tuple, and invalid types."""

    def test_tensor_to_list(self) -> None:
        torch.manual_seed(42)
        t = torch.randn(3, 4)
        result = to_tensor_list(t)
        assert isinstance(result, list)
        assert len(result) == 1
        assert torch.equal(result[0], t)

    def test_list_to_list(self) -> None:
        torch.manual_seed(42)
        t1 = torch.randn(2, 3)
        t2 = torch.randn(2, 5)
        result = to_tensor_list([t1, t2])
        assert isinstance(result, list)
        assert len(result) == 2
        assert torch.equal(result[0], t1)
        assert torch.equal(result[1], t2)

    def test_tuple_to_list(self) -> None:
        torch.manual_seed(42)
        t1 = torch.randn(1, 4)
        t2 = torch.randn(1, 6)
        result = to_tensor_list((t1, t2))
        assert isinstance(result, list)
        assert len(result) == 2
        assert torch.equal(result[0], t1)

    def test_invalid_type_raises(self) -> None:
        torch.manual_seed(42)
        with pytest.raises(TypeError, match="Unsupported output type"):
            to_tensor_list("not a tensor")  # type: ignore[arg-type]

    def test_invalid_type_dict_raises(self) -> None:
        torch.manual_seed(42)
        with pytest.raises(TypeError, match="Unsupported output type"):
            to_tensor_list({"a": torch.randn(2)})  # type: ignore[arg-type]

    def test_empty_list(self) -> None:
        torch.manual_seed(42)
        result = to_tensor_list([])
        assert result == []

    def test_single_element_tuple(self) -> None:
        torch.manual_seed(42)
        t = torch.randn(5)
        result = to_tensor_list((t,))
        assert isinstance(result, list)
        assert len(result) == 1
        assert torch.equal(result[0], t)


# ---------------------------------------------------------------------------
# export_onnx_model — basic roundtrip
# ---------------------------------------------------------------------------


def test_export_onnx_model_basic_roundtrip() -> None:
    """Export a simple model and verify ExportResult.success is True."""
    torch.manual_seed(42)
    model = _SimpleLinear(in_features=4, out_features=2)
    model.eval()
    x = torch.randn(3, 4)

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        path = f.name
    try:
        result = export_onnx_model(
            model=model,
            example_input=x,
            save_path=path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )
        assert isinstance(result, ExportResult)
        assert result.success is True
        assert result.save_path == path
        assert result.error_message is None
        assert os.path.exists(path)
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_export_onnx_model_multi_output() -> None:
    """Export a multi-output model and verify success."""
    torch.manual_seed(42)
    model = _SimpleMultiOutput()
    model.eval()
    x = torch.randn(2, 4)

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        path = f.name
    try:
        result = export_onnx_model(
            model=model,
            example_input=x,
            save_path=path,
            input_names=["input"],
            output_names=["out1", "out2"],
            dynamic_axes={"input": {0: "batch"}, "out1": {0: "batch"}, "out2": {0: "batch"}},
        )
        assert result.success is True
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_export_onnx_model_tuple_input() -> None:
    """Export with tuple example_input (multi-input model)."""
    torch.manual_seed(42)

    class _TwoInput(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 2)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.fc(torch.cat([a, b], dim=-1))

    model = _TwoInput()
    model.eval()
    a = torch.randn(2, 4)
    b = torch.randn(2, 4)

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        path = f.name
    try:
        result = export_onnx_model(
            model=model,
            example_input=(a, b),
            save_path=path,
            input_names=["a", "b"],
            output_names=["output"],
            dynamic_axes={"a": {0: "batch"}, "b": {0: "batch"}, "output": {0: "batch"}},
        )
        assert result.success is True
    finally:
        if os.path.exists(path):
            os.remove(path)


# ---------------------------------------------------------------------------
# _update_met_spec_for_export
# ---------------------------------------------------------------------------


def test_update_met_spec_for_export() -> None:
    """Verify MET spec indices are updated to 0, 1 for ONNX export."""
    torch.manual_seed(42)
    from seesawml.models.transformers.part.config import METConfig, METFeatureSpec

    spec = METFeatureSpec(object_name="met", pt_index=5, phi_index=8)
    config = METConfig(spec=spec, embedding_dim=32)

    # Create a simple module with _met_config
    model = nn.Module()
    setattr(model, "_met_config", config)

    _update_met_spec_for_export(model)

    new_config = cast(METConfig, getattr(model, "_met_config"))
    assert new_config.spec.pt_index == 0
    assert new_config.spec.phi_index == 1
    assert new_config.spec.object_name == "met"
    # Verify other config fields are preserved
    assert new_config.embedding_dim == 32
    assert new_config.quantities == ("cos_dphi", "sin_dphi", "ln_m_t")
    assert new_config.injection_mode == "gate"


def test_update_met_spec_no_met_config() -> None:
    """Model without _met_config should be a no-op."""
    torch.manual_seed(42)
    model = nn.Linear(4, 2)
    _update_met_spec_for_export(model)  # should not raise


def test_update_met_spec_none_met_config() -> None:
    """Model with _met_config=None should be a no-op."""
    torch.manual_seed(42)
    model = nn.Module()
    setattr(model, "_met_config", None)
    _update_met_spec_for_export(model)
    assert getattr(model, "_met_config") is None


# ---------------------------------------------------------------------------
# _enable_rank3_onnx_mode
# ---------------------------------------------------------------------------


def test_enable_rank3_onnx_mode() -> None:
    """Verify onnx_safe=True on Rank3Attend and Rank3ClassAttend."""
    torch.manual_seed(42)
    from seesawml.models.transformers.rank3_attention.attention import Rank3Attend, Rank3ClassAttend

    r3 = Rank3Attend(dim_head=8, heads=2, scoring="hadamard")
    r3c = Rank3ClassAttend(dim_head=8, heads=2, scoring="hadamard")

    model = nn.Module()
    model.rank3 = r3  # type: ignore[attr-defined]
    model.rank3class = r3c  # type: ignore[attr-defined]

    assert r3.onnx_safe is False
    assert r3c.onnx_safe is False

    _enable_rank3_onnx_mode(model)

    assert r3.onnx_safe is True
    assert r3c.onnx_safe is True  # type: ignore[unreachable]


def test_enable_rank3_onnx_mode_no_rank3() -> None:
    """Model without rank-3 modules should be a no-op."""
    torch.manual_seed(42)
    model = nn.Linear(4, 2)
    _enable_rank3_onnx_mode(model)  # should not raise


def test_enable_rank3_onnx_mode_nested() -> None:
    """Rank3 modules nested inside Sequential should also be found."""
    torch.manual_seed(42)
    from seesawml.models.transformers.rank3_attention.attention import Rank3Attend

    r3 = Rank3Attend(dim_head=8, heads=2, scoring="hadamard")
    model = nn.Sequential(nn.Linear(4, 4), r3)  # type: ignore[arg-type]

    _enable_rank3_onnx_mode(model)
    assert r3.onnx_safe is True


# ---------------------------------------------------------------------------
# has_met_injection
# ---------------------------------------------------------------------------


def test_has_met_injection_true() -> None:
    """Model with _met_config set to non-None returns True."""
    torch.manual_seed(42)
    from seesawml.models.transformers.part.config import METConfig, METFeatureSpec

    spec = METFeatureSpec(object_name="met", pt_index=0, phi_index=1)
    config = METConfig(spec=spec)

    model = nn.Module()
    setattr(model, "_met_config", config)

    assert has_met_injection(model) is True


def test_has_met_injection_false_none() -> None:
    """Model with _met_config=None returns False."""
    torch.manual_seed(42)
    model = nn.Module()
    setattr(model, "_met_config", None)
    assert has_met_injection(model) is False


def test_has_met_injection_false_no_attr() -> None:
    """Model without _met_config returns False."""
    torch.manual_seed(42)
    model = nn.Linear(4, 2)
    assert has_met_injection(model) is False


def test_has_met_injection_recursive_unwrap() -> None:
    """Wrapped model: outer has base_model pointing to inner with _met_config."""
    torch.manual_seed(42)
    from seesawml.models.transformers.part.config import METConfig, METFeatureSpec

    spec = METFeatureSpec(object_name="met", pt_index=0, phi_index=1)
    inner = nn.Module()
    setattr(inner, "_met_config", METConfig(spec=spec))

    outer = nn.Module()
    setattr(outer, "base_model", inner)

    assert has_met_injection(outer) is True


def test_has_met_injection_recursive_false() -> None:
    """Wrapped model without MET config at any level returns False."""
    torch.manual_seed(42)
    inner = nn.Module()
    setattr(inner, "_met_config", None)

    outer = nn.Module()
    setattr(outer, "base_model", inner)

    assert has_met_injection(outer) is False


# ---------------------------------------------------------------------------
# get_met_spec
# ---------------------------------------------------------------------------


def test_get_met_spec_present() -> None:
    """Returns METFeatureSpec when model has _met_config."""
    torch.manual_seed(42)
    from seesawml.models.transformers.part.config import METConfig, METFeatureSpec

    spec = METFeatureSpec(object_name="met", pt_index=3, phi_index=7)
    config = METConfig(spec=spec, embedding_dim=64)

    model = nn.Module()
    setattr(model, "_met_config", config)

    result = get_met_spec(model)
    assert result is spec
    assert result.pt_index == 3
    assert result.phi_index == 7
    assert result.object_name == "met"


def test_get_met_spec_none() -> None:
    """Returns None when _met_config is None."""
    torch.manual_seed(42)
    model = nn.Module()
    setattr(model, "_met_config", None)
    assert get_met_spec(model) is None


def test_get_met_spec_no_attr() -> None:
    """Returns None when model has no _met_config."""
    torch.manual_seed(42)
    model = nn.Linear(4, 2)
    assert get_met_spec(model) is None


def test_get_met_spec_recursive() -> None:
    """Unwraps via base_model to find MET spec."""
    torch.manual_seed(42)
    from seesawml.models.transformers.part.config import METConfig, METFeatureSpec

    spec = METFeatureSpec(object_name="met", pt_index=1, phi_index=2)
    inner = nn.Module()
    setattr(inner, "_met_config", METConfig(spec=spec))

    outer = nn.Module()
    setattr(outer, "base_model", inner)

    result = get_met_spec(outer)
    assert result is spec


# ---------------------------------------------------------------------------
# RawJaggedWrapper valid mask computation
# ---------------------------------------------------------------------------


class _FakeJaggedModel(nn.Module):
    """Minimal model that accepts (X_events, Xs, valid) and returns the valid masks unchanged.

    This lets us inspect exactly what valid tensors the wrapper computes.
    """

    def __init__(self, n_features: int, n_collections: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_features * n_collections, 1)

    def forward(
        self,
        X_events: torch.Tensor | None,
        Xs: list[torch.Tensor],
        valid: list[torch.Tensor],
    ) -> torch.Tensor:
        # Store valid for inspection, return dummy logits
        self._last_valid = valid
        batch = Xs[0].shape[0]
        return torch.zeros(batch, 1)


def test_raw_jagged_wrapper_without_valid_type_fields() -> None:
    """Without valid_type_fields, the last column is treated as a boolean valid mask."""
    from seesawml.inference.wrappers import RawJaggedWrapper

    torch.manual_seed(42)
    n_features = 3
    base = _FakeJaggedModel(n_features=n_features, n_collections=1)
    wrapper = RawJaggedWrapper(
        base_model=base,
        collection_names=["jets"],
        num_classes=None,
        valid_type_fields=None,
    )
    wrapper.eval()

    # Input: (1, 4, 4) = 3 features + 1 valid column
    x = torch.randn(1, 4, n_features + 1)
    x[:, :2, -1] = 1.0  # first 2 valid
    x[:, 2:, -1] = 0.0  # last 2 invalid

    wrapper(x)
    valid = base._last_valid[0]
    assert valid.dtype == torch.bool
    assert valid[:, :2].all()
    assert not valid[:, 2:].any()


def test_raw_jagged_wrapper_with_valid_type_fields() -> None:
    """With valid_type_fields, valid is computed from type field values."""
    from seesawml.inference.wrappers import RawJaggedWrapper

    torch.manual_seed(42)
    n_features = 3
    base = _FakeJaggedModel(n_features=n_features, n_collections=1)
    wrapper = RawJaggedWrapper(
        base_model=base,
        collection_names=["jets"],
        num_classes=None,
        valid_type_fields={"jets": ("jet_type", [2])},
    )
    wrapper.eval()

    # Input: (1, 4, 4) = 3 features + 1 type field column
    x = torch.randn(1, 4, n_features + 1)
    x[:, 0, -1] = 2.0  # Tight -> valid
    x[:, 1, -1] = 1.0  # Loose -> invalid
    x[:, 2, -1] = 2.0  # Tight -> valid
    x[:, 3, -1] = 0.0  # No ID -> invalid

    wrapper(x)
    valid = base._last_valid[0]
    assert valid.dtype == torch.bool
    assert valid[0, 0].item() is True
    assert valid[0, 1].item() is False
    assert valid[0, 2].item() is True
    assert valid[0, 3].item() is False


def test_raw_jagged_wrapper_with_multiple_keep_values() -> None:
    """Multiple keep values: valid if type matches any of them."""
    from seesawml.inference.wrappers import RawJaggedWrapper

    torch.manual_seed(42)
    n_features = 3
    base = _FakeJaggedModel(n_features=n_features, n_collections=1)
    wrapper = RawJaggedWrapper(
        base_model=base,
        collection_names=["jets"],
        num_classes=None,
        valid_type_fields={"jets": ("jet_type", [1, 2])},  # Loose and Tight
    )
    wrapper.eval()

    x = torch.randn(1, 4, n_features + 1)
    x[:, 0, -1] = 2.0  # Tight -> valid
    x[:, 1, -1] = 1.0  # Loose -> valid
    x[:, 2, -1] = 0.0  # No ID -> invalid
    x[:, 3, -1] = 99.0  # unknown -> invalid

    wrapper(x)
    valid = base._last_valid[0]
    assert valid[0, 0].item() is True
    assert valid[0, 1].item() is True
    assert valid[0, 2].item() is False
    assert valid[0, 3].item() is False


def test_raw_jagged_wrapper_mixed_collections() -> None:
    """Some collections have valid_type_fields, others don't."""
    from seesawml.inference.wrappers import RawJaggedWrapper

    torch.manual_seed(42)
    n_features = 3
    base = _FakeJaggedModel(n_features=n_features, n_collections=2)
    wrapper = RawJaggedWrapper(
        base_model=base,
        collection_names=["jets", "tracks"],
        num_classes=None,
        valid_type_fields={"jets": ("jet_type", [2])},  # only jets configured
    )
    wrapper.eval()

    x_jets = torch.randn(1, 4, n_features + 1)
    x_jets[:, :, -1] = 2.0  # all Tight

    x_tracks = torch.randn(1, 3, n_features + 1)
    x_tracks[:, :2, -1] = 1.0  # pre-computed valid=True
    x_tracks[:, 2:, -1] = 0.0  # pre-computed valid=False

    wrapper(x_jets, x_tracks)
    valid_jets = base._last_valid[0]
    valid_tracks = base._last_valid[1]

    assert valid_jets.all()  # all Tight
    assert valid_tracks[0, :2].all()  # boolean fallback
    assert not valid_tracks[0, 2:].any()
