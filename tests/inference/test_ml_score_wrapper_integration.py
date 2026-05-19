"""End-to-end integration: `MLScoreProcessor` packs awkward batches into
`(X, *Xs)` tensors that `InferenceWrapper` unpacks; the *valid mask* observed
inside the backbone must match the user's `valid_type_field` / `valid_type_values`
spec applied to the original awkward arrays.

The tests below build a fake `InferenceServer` that synchronously runs an
`InferenceWrapper` (so we can inspect what the backbone receives) and feed it
hand-crafted awkward records with deliberately-mixed jet types. The two halves
of the system - `MLScoreProcessor._build_jagged_tensor` (filter/sort/pad +
trailing column) and `InferenceWrapper._compute_valid` (decode trailing column
into a boolean mask) - need to agree exactly for the closure pipeline to be
right; that's what these tests pin down.
"""

from typing import Any

import awkward as ak
import numpy as np
import pytest
import torch
from f9columnar.ml.ml_score import (
    JaggedModalityLayout,
    MLScoreProcessor,
    ModelInputSpec,
)
from seesawml.inference.wrapper import (
    InferenceConfig,
    InferenceJaggedModality,
    InferenceWrapper,
)
from torch import nn

# ---------------------------------------------------------------------------
# Test plumbing: fake backbone + fake InferenceServer
# ---------------------------------------------------------------------------


class _CapturingBackbone(nn.Module):
    """Records the `batch` it receives. Returns deterministic logits so
    MLScoreProcessor can finish its pipeline without crashing on shape checks."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.composer = None
        self.source_name_to_source_id = {"src": 0}
        self.captured_batches: list[dict[str, dict[str, torch.Tensor]]] = []
        self._n_classes = n_classes

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        # store a shallow copy of the per-modality dicts so subsequent calls
        # don't overwrite earlier captures
        copy = {mod: dict(cols) for mod, cols in batch.items()}
        self.captured_batches.append(copy)
        B = source_ids.shape[0] if source_ids is not None else 1
        return {"cls": torch.zeros(B, self._n_classes)}


class _SyncInferenceServer:
    """Mimics the public face of `f9columnar.ml.InferenceServer.infer` so
    MLScoreProcessor's `inference_server.infer(...)` round-trip works in-process.

    Wraps a single `nn.Module` and calls it synchronously - no multiprocessing,
    no queues, no GPU - which keeps the test deterministic and fast."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model

    def infer(self, *model_args: Any, model_key: str, **kwargs: Any) -> torch.Tensor:
        with torch.no_grad():
            return self._model(*model_args)


def _make_layout(
    *,
    max_length: int,
    valid_type_field: str | None,
    valid_type_values: list[int] | None,
    columns: tuple[str, ...] = ("jet_pt",),
    sort_by_variable: str | None = None,
    pad_value: float = 0.0,
) -> JaggedModalityLayout:
    return JaggedModalityLayout(
        modality="jet",
        columns=list(columns),
        max_length=max_length,
        valid_type_field=valid_type_field,
        valid_type_values=valid_type_values,
        sort_by_variable=sort_by_variable,
        pad_value=pad_value,
    )


def _make_wrapper(
    valid_type_field: str | None,
    valid_type_values: list[int] | None,
    columns: tuple[str, ...] = ("jet_pt",),
) -> tuple[InferenceWrapper, _CapturingBackbone]:
    cfg = InferenceConfig(
        source_name="src",
        task="cls",
        flat=[],
        jagged=[
            InferenceJaggedModality(
                modality="jet",
                columns=list(columns),
                valid_type_field=valid_type_field,
                valid_type_values=valid_type_values,
            )
        ],
    )
    backbone = _CapturingBackbone()
    wrapper = InferenceWrapper(backbone, cfg).eval()
    return wrapper, backbone


def _make_score_proc(
    layout: JaggedModalityLayout,
    wrapper: InferenceWrapper,
) -> MLScoreProcessor:
    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(flat=[], jagged=[layout]),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )
    proc.inference_server = _SyncInferenceServer(wrapper)  # type: ignore[assignment]
    return proc


# ---------------------------------------------------------------------------
# MLScoreProcessor packing: trailing column carries the type value (filtered)
# ---------------------------------------------------------------------------


def test_build_jagged_tensor_trailing_column_holds_filtered_type_values() -> None:
    """
    After filtering `keep_mask = (jet_type == 2)` and padding to max_length, the
    trailing column must be `[type for kept jets] + [pad_value for padded slots]`.
    """
    arrays = ak.Array(
        {
            "jet_type": [[2, 3, 2], [2, 2, 2]],
            "jet_pt": [[10.0, 99.0, 20.0], [50.0, 60.0, 70.0]],
        }
    )
    layout = _make_layout(max_length=3, valid_type_field="jet_type", valid_type_values=[2])
    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(flat=[], jagged=[layout]),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )

    Xj = proc._build_jagged_tensor(arrays, layout).numpy()

    # axis layout: (B=2, N=max_length=3, F+1=2). last channel = trailing column.
    trailing = Xj[..., -1]
    # event 0: 2 valid jets (type==2), 1 padded slot -> [2.0, 2.0, 0.0]
    # event 1: 3 valid jets -> [2.0, 2.0, 2.0]
    np.testing.assert_array_equal(trailing, np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 2.0]]))


def test_build_jagged_tensor_drops_invalid_features_before_padding() -> None:
    """
    Feature columns must be filtered by the same `keep_mask` as the trailing
    column. The invalid jet's pt value (99.0) must NOT appear in any non-padded
    slot.
    """
    arrays = ak.Array(
        {
            "jet_type": [[2, 3, 2], [3, 3, 3]],
            "jet_pt": [[10.0, 99.0, 20.0], [99.0, 99.0, 99.0]],
        }
    )
    layout = _make_layout(max_length=3, valid_type_field="jet_type", valid_type_values=[2])
    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(flat=[], jagged=[layout]),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )

    Xj = proc._build_jagged_tensor(arrays, layout).numpy()
    jet_pt = Xj[..., 0]
    trailing = Xj[..., -1]

    # event 0: kept pts are [10, 20]; one padded slot -> [10, 20, pad=0]
    # event 1: 0 valid jets -> all padded
    np.testing.assert_array_equal(jet_pt, np.array([[10.0, 20.0, 0.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(trailing, np.array([[2.0, 2.0, 0.0], [0.0, 0.0, 0.0]]))


def test_build_jagged_tensor_no_type_field_uses_count_mask() -> None:
    """
    With `valid_type_field=None`, the trailing column is a boolean mask derived
    from the per-event particle count (no filter, no type lookup).
    """
    arrays = ak.Array({"jet_pt": [[10.0, 20.0], [50.0, 60.0, 70.0]]})
    layout = _make_layout(max_length=4, valid_type_field=None, valid_type_values=None)
    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(flat=[], jagged=[layout]),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )

    Xj = proc._build_jagged_tensor(arrays, layout).numpy()
    trailing = Xj[..., -1]
    # event 0: 2 real jets, 2 padded -> [1, 1, 0, 0]
    # event 1: 3 real jets, 1 padded -> [1, 1, 1, 0]
    np.testing.assert_array_equal(trailing, np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]]))


def test_build_jagged_tensor_sorts_descending_by_variable() -> None:
    """
    `sort_by_variable=jet_pt` orders the *kept* jets by pt descending. We use
    distinct pts for kept jets so the order is unambiguous.
    """
    arrays = ak.Array(
        {
            "jet_type": [[2, 2, 3, 2]],  # 3 kept jets, 1 dropped
            "jet_pt": [[20.0, 60.0, 99.0, 40.0]],  # kept pts: [20, 60, 40]; sorted desc: [60, 40, 20]
        }
    )
    layout = _make_layout(
        max_length=3,
        valid_type_field="jet_type",
        valid_type_values=[2],
        sort_by_variable="jet_pt",
    )
    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(flat=[], jagged=[layout]),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )

    Xj = proc._build_jagged_tensor(arrays, layout).numpy()
    jet_pt = Xj[..., 0]
    trailing = Xj[..., -1]

    np.testing.assert_array_equal(jet_pt, np.array([[60.0, 40.0, 20.0]]))
    np.testing.assert_array_equal(trailing, np.array([[2.0, 2.0, 2.0]]))


def test_build_jagged_tensor_truncates_to_max_length() -> None:
    """When more valid particles exist than `max_length`, the surplus is dropped."""
    arrays = ak.Array(
        {
            "jet_type": [[2, 2, 2, 2, 2]],
            "jet_pt": [[10.0, 20.0, 30.0, 40.0, 50.0]],
        }
    )
    layout = _make_layout(max_length=3, valid_type_field="jet_type", valid_type_values=[2])
    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(flat=[], jagged=[layout]),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )

    Xj = proc._build_jagged_tensor(arrays, layout).numpy()
    # clip=True takes the first N=max_length kept jets in source order
    np.testing.assert_array_equal(Xj[..., 0], np.array([[10.0, 20.0, 30.0]]))


# ---------------------------------------------------------------------------
# End-to-end: MLScoreProcessor.run -> server -> wrapper -> backbone
# ---------------------------------------------------------------------------


def test_end_to_end_valid_mask_matches_awkward_filter() -> None:
    """
    Feed an awkward array with known jet_type to MLScoreProcessor, route through
    a wrapper-backed _SyncInferenceServer, and assert the backbone's
    `batch["jet"]["valid"]` matches the per-event keep mask exactly.
    """
    arrays = ak.Array(
        {
            "jet_type": [[2, 3, 2, 2], [2, 2, 3, 3], [3, 3, 3, 3]],
            "jet_pt": [
                [10.0, 99.0, 20.0, 30.0],
                [40.0, 50.0, 99.0, 99.0],
                [99.0, 99.0, 99.0, 99.0],
            ],
        }
    )

    max_length = 4
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    layout = _make_layout(max_length=max_length, valid_type_field="jet_type", valid_type_values=[2])
    proc = _make_score_proc(layout, wrapper)

    proc.run(arrays)

    assert len(backbone.captured_batches) == 1
    valid = backbone.captured_batches[0]["jet"]["valid"]
    assert valid.dtype == torch.bool
    # event 0: 3 kept jets out of 4 -> [T, T, T, F (padded)]
    # event 1: 2 kept jets out of 4 -> [T, T, F (padded), F (padded)]
    # event 2: 0 kept jets out of 4 -> [F, F, F, F] (all padded)
    assert valid.tolist() == [
        [True, True, True, False],
        [True, True, False, False],
        [False, False, False, False],
    ]


def test_end_to_end_features_match_filtered_awkward_values() -> None:
    """The features the backbone sees in valid slots are exactly the kept particles' values."""
    arrays = ak.Array(
        {
            "jet_type": [[2, 3, 2]],
            "jet_pt": [[10.0, 99.0, 20.0]],
        }
    )
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    layout = _make_layout(max_length=3, valid_type_field="jet_type", valid_type_values=[2])
    proc = _make_score_proc(layout, wrapper)

    proc.run(arrays)

    batch = backbone.captured_batches[0]
    valid = batch["jet"]["valid"][0].tolist()
    jet_pt = batch["jet"]["jet_pt"][0].tolist()

    assert valid == [True, True, False]
    assert jet_pt[:2] == [10.0, 20.0]  # filtered values, in original order
    # padded slot is 0.0 from `pad_value`
    assert jet_pt[2] == pytest.approx(0.0)


def test_end_to_end_sort_propagates_to_backbone() -> None:
    """Sort applied by MLScoreProcessor must show up unchanged in the backbone's batch."""
    arrays = ak.Array(
        {
            "jet_type": [[2, 2, 2]],
            "jet_pt": [[10.0, 30.0, 20.0]],
        }
    )
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    layout = _make_layout(
        max_length=3,
        valid_type_field="jet_type",
        valid_type_values=[2],
        sort_by_variable="jet_pt",
    )
    proc = _make_score_proc(layout, wrapper)

    proc.run(arrays)

    jet_pt = backbone.captured_batches[0]["jet"]["jet_pt"][0].tolist()
    assert jet_pt == [30.0, 20.0, 10.0]


def test_end_to_end_no_type_field_still_filters_padding_via_count() -> None:
    """
    `valid_type_field=None` path: trailing column is a count-derived bool mask,
    wrapper consumes it as-is. Padded slots must be marked invalid.
    """
    arrays = ak.Array({"jet_pt": [[10.0, 20.0], [50.0, 60.0, 70.0]]})

    wrapper, backbone = _make_wrapper(valid_type_field=None, valid_type_values=None)
    layout = _make_layout(max_length=4, valid_type_field=None, valid_type_values=None)
    proc = _make_score_proc(layout, wrapper)

    proc.run(arrays)

    valid = backbone.captured_batches[0]["jet"]["valid"].tolist()
    assert valid == [
        [True, True, False, False],
        [True, True, True, False],
    ]


def test_end_to_end_zero_valid_event_produces_all_false_mask() -> None:
    """An event with no valid particles must yield an all-False mask (not all-True)."""
    arrays = ak.Array(
        {
            "jet_type": [[3, 3, 3]],
            "jet_pt": [[99.0, 99.0, 99.0]],
        }
    )
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    layout = _make_layout(max_length=3, valid_type_field="jet_type", valid_type_values=[2])
    proc = _make_score_proc(layout, wrapper)

    proc.run(arrays)
    valid = backbone.captured_batches[0]["jet"]["valid"].tolist()
    assert valid == [[False, False, False]]


def test_end_to_end_pad_value_outside_keep_keeps_padding_invalid() -> None:
    """Recommended config: pad with a value outside `valid_type_values`. Pads must be invalid."""
    arrays = ak.Array(
        {
            "jet_type": [[2, 2]],  # max_length=4 -> 2 padded slots
            "jet_pt": [[10.0, 20.0]],
        }
    )
    wrapper, backbone = _make_wrapper(valid_type_field="jet_type", valid_type_values=[2])
    layout = _make_layout(
        max_length=4,
        valid_type_field="jet_type",
        valid_type_values=[2],
        pad_value=0.0,  # 0.0 not in keep -> padded slots remain invalid
    )
    proc = _make_score_proc(layout, wrapper)

    proc.run(arrays)
    valid = backbone.captured_batches[0]["jet"]["valid"].tolist()
    assert valid == [[True, True, False, False]]


def test_end_to_end_multimodality_each_modality_isolated() -> None:
    """Two jagged modalities with distinct valid_type_values must not cross-contaminate."""
    arrays = ak.Array(
        {
            "jet_type": [[2, 3]],
            "jet_pt": [[10.0, 99.0]],
            "el_type": [[7, 9]],
            "el_pt": [[50.0, 99.0]],
        }
    )

    backbone = _CapturingBackbone()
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
    wrapper = InferenceWrapper(backbone, cfg).eval()

    proc = MLScoreProcessor(
        input_spec=ModelInputSpec(
            flat=[],
            jagged=[
                JaggedModalityLayout(
                    modality="jet",
                    columns=["jet_pt"],
                    max_length=2,
                    valid_type_field="jet_type",
                    valid_type_values=[2],
                ),
                JaggedModalityLayout(
                    modality="el",
                    columns=["el_pt"],
                    max_length=2,
                    valid_type_field="el_type",
                    valid_type_values=[7],
                ),
            ],
        ),
        discriminants=None,
        labels=None,
        mc_class_weights=None,
        stage=None,
        model_key="model",
        is_multiclass=True,
    )
    proc.inference_server = _SyncInferenceServer(wrapper)  # type: ignore[assignment]

    proc.run(arrays)
    batch = backbone.captured_batches[0]
    # both modalities have one kept particle, one rejected
    assert batch["jet"]["valid"].tolist() == [[True, False]]
    assert batch["el"]["valid"].tolist() == [[True, False]]
    # features in the valid slot should be the kept particle's value
    assert batch["jet"]["jet_pt"][0, 0].item() == pytest.approx(10.0)
    assert batch["el"]["el_pt"][0, 0].item() == pytest.approx(50.0)
