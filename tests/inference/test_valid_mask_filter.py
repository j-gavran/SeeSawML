"""Valid-mask filter inside `InferenceWrapper`.

Closes the gap left by `tests/inference/test_inference_config.py`, which only
covers parsing of `modality_overrides` into `InferenceJaggedModality`. These
tests pin the runtime semantics of `valid_type_field` / `valid_type_values`:

* the wrapper's `_compute_valid` returns the right boolean mask for each
  configuration (no-overrides, single-value keep, multi-value keep, padded
  trailing slots, pathological `0` in `valid_type_values`);
* the full `forward(X, *Xs)` path attaches that mask to `batch[modality]["valid"]`
  exactly as the downstream backbone expects.

A minimal `_CapturingBackbone` records the batch the wrapper hands it so each
test can assert on the resulting `valid` field.
"""

import pytest
import torch
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceJaggedModality,
    InferenceWrapper,
)
from torch import nn


class _CapturingBackbone(nn.Module):
    """Records the `batch` the wrapper hands forward, returns dummy logits.

    Sets `source_name_to_source_id` so the wrapper's id resolution succeeds for
    `source_name="src"`; leaves `composer=None` to skip the nn_scalers check.
    """

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.composer = None
        self.source_name_to_source_id = {"src": 0}
        self.captured: dict[str, dict[str, torch.Tensor]] | None = None
        self._n_classes = n_classes

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        # deep-copy by ref is fine for assertion - tensors aren't mutated downstream
        self.captured = batch
        B = source_ids.shape[0] if source_ids is not None else 1
        return {"cls": torch.zeros(B, self._n_classes)}


def _make_cfg(
    valid_type_field: str | None,
    valid_type_values: list[int] | None,
    modality: str = "jet",
    columns: tuple[str, ...] = ("jet_pt",),
) -> InferenceConfig:
    return InferenceConfig(
        source_name="src",
        task="cls",
        num_classes=None,
        flat=[],
        jagged=[
            InferenceJaggedModality(
                modality=modality,
                columns=list(columns),
                valid_type_field=valid_type_field,
                valid_type_values=valid_type_values,
            )
        ],
    )


def _make_wrapper(
    valid_type_field: str | None,
    valid_type_values: list[int] | None,
) -> tuple[InferenceWrapper, _CapturingBackbone]:
    cfg = _make_cfg(valid_type_field, valid_type_values)
    backbone = _CapturingBackbone()
    wrapper = InferenceWrapper(backbone, cfg).eval()
    return wrapper, backbone


# ---------------------------------------------------------------------------
# `_compute_valid` direct unit tests - no full forward pass.
# ---------------------------------------------------------------------------


def test_compute_valid_with_single_keep_value_filters_padded_slots() -> None:
    """Trailing column carries jet_type; pad slots are 0.0, keep=[2] -> only type==2 valid."""
    wrapper, _ = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    last_col = torch.tensor([[2.0, 2.0, 0.0, 0.0]])  # (B=1, N=4): 2 valid jets, 2 padded
    mask = wrapper._compute_valid(last_col, jagged_idx=0)
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[True, True, False, False]]


def test_compute_valid_with_multiple_keep_values() -> None:
    """`valid_type_values=[1, 3]` keeps both type values, drops type=2 and pad=0."""
    wrapper, _ = _make_wrapper(valid_type_field="jet_type", valid_type_values=[1, 3])
    last_col = torch.tensor([[1.0, 2.0, 3.0, 0.0]])
    mask = wrapper._compute_valid(last_col, jagged_idx=0)
    assert mask.tolist() == [[True, False, True, False]]


def test_compute_valid_no_match_returns_all_false() -> None:
    """A column whose values never match any keep value yields an all-False mask."""
    wrapper, _ = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    last_col = torch.tensor([[5.0, 5.0, 5.0]])
    mask = wrapper._compute_valid(last_col, jagged_idx=0)
    assert mask.tolist() == [[False, False, False]]


def test_compute_valid_no_type_field_treats_column_as_boolean() -> None:
    """With `valid_type_values=None` the trailing column is interpreted as a 0/1 mask."""
    wrapper, _ = _make_wrapper(valid_type_field=None, valid_type_values=None)
    last_col = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    mask = wrapper._compute_valid(last_col, jagged_idx=0)
    assert mask.tolist() == [[True, False, True, False]]


def test_compute_valid_pad_value_inside_keep_marks_padded_slots_valid() -> None:
    """
    BUG MAGNET: when `valid_type_values=[0, 2]` and MLScoreProcessor pads with `0.0`,
    the wrapper has no way to distinguish padded slots from genuine type-0 particles.
    Documenting current behaviour so a future fix doesn't silently change it.
    """
    wrapper, _ = _make_wrapper(valid_type_field="jet_type", valid_type_values=[0, 2])
    last_col = torch.tensor([[2.0, 0.0, 0.0]])  # 1 real type-2 + 2 padded slots (pad=0)
    mask = wrapper._compute_valid(last_col, jagged_idx=0)
    # Wrapper has no way to tell padded 0.0 from genuine type=0, so both are kept.
    # If MLScoreProcessor users hit this, they must set `pad_value` to something
    # outside `valid_type_values`.
    assert mask.tolist() == [[True, True, True]]


def test_compute_valid_per_jagged_keep_is_isolated() -> None:
    """Multiple jagged modalities each see only their own `_jagged_keep`."""
    cfg = InferenceConfig(
        source_name="src",
        task="cls",
        flat=[],
        jagged=[
            InferenceJaggedModality(
                modality="jet", columns=["jet_pt"], valid_type_field="jet_type", valid_type_values=[2]
            ),
            InferenceJaggedModality(
                modality="el", columns=["el_pt"], valid_type_field="el_type", valid_type_values=[7]
            ),
        ],
    )
    wrapper = InferenceWrapper(_CapturingBackbone(), cfg).eval()

    jet_col = torch.tensor([[2.0, 7.0, 0.0]])  # 7 must NOT count as valid for jet
    el_col = torch.tensor([[2.0, 7.0, 0.0]])  # 2 must NOT count as valid for el

    assert wrapper._compute_valid(jet_col, jagged_idx=0).tolist() == [[True, False, False]]
    assert wrapper._compute_valid(el_col, jagged_idx=1).tolist() == [[False, True, False]]


# ---------------------------------------------------------------------------
# Full forward pass - verifies the mask actually reaches the backbone.
# ---------------------------------------------------------------------------


def test_forward_attaches_valid_mask_to_batch() -> None:
    """The wrapper feeds `batch[modality]["valid"]` to the backbone exactly as `_compute_valid` produces."""
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])

    # (B=2, N=3, F+1=2). Last column = jet_type, first column = jet_pt.
    Xj = torch.tensor(
        [
            [[10.0, 2.0], [20.0, 2.0], [0.0, 0.0]],  # 2 valid jets + 1 padded slot
            [[50.0, 2.0], [60.0, 3.0], [70.0, 2.0]],  # type-3 jet must be masked out
        ]
    )

    with torch.no_grad():
        wrapper(Xj)

    captured = backbone.captured
    assert captured is not None
    assert "jet" in captured
    valid = captured["jet"]["valid"]
    assert valid.dtype == torch.bool
    assert valid.tolist() == [
        [True, True, False],
        [True, False, True],
    ]


def test_forward_keeps_feature_columns_aligned_with_valid_mask() -> None:
    """Feature columns are sliced from `Xs[i][:, :, :-1]` and must align with the mask."""
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    Xj = torch.tensor(
        [
            [[10.0, 2.0], [20.0, 2.0], [99.0, 0.0]],
            [[50.0, 2.0], [60.0, 3.0], [70.0, 2.0]],
        ]
    )

    with torch.no_grad():
        wrapper(Xj)

    captured = backbone.captured
    assert captured is not None
    jet_pt = captured["jet"]["jet_pt"]
    # The wrapper does NOT drop padded / type-mismatched slots; it passes all of
    # them on along with the mask. Downstream embedders must respect `valid`.
    assert jet_pt.tolist() == [[10.0, 20.0, 99.0], [50.0, 60.0, 70.0]]


def test_forward_boolean_mask_path() -> None:
    """`valid_type_field=None` path: trailing column is already a 0/1 mask."""
    wrapper, backbone = _make_wrapper(valid_type_field=None, valid_type_values=None)
    Xj = torch.tensor(
        [
            [[10.0, 1.0], [20.0, 1.0], [0.0, 0.0]],
            [[50.0, 1.0], [60.0, 0.0], [70.0, 1.0]],
        ]
    )

    with torch.no_grad():
        wrapper(Xj)

    valid = backbone.captured["jet"]["valid"]  # type: ignore[index]
    assert valid.tolist() == [
        [True, True, False],
        [True, False, True],
    ]


def test_forward_rejects_wrong_trailing_column_count() -> None:
    """Defensive: shape mismatch must raise rather than silently mislabel slots."""
    wrapper, _ = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    # cfg.jagged[0].columns has 1 entry, so trailing col must make the last axis size 2.
    # Pass a 3-feature tensor instead - should raise.
    Xj = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match=r"expects 2 columns"):
        wrapper(Xj)
