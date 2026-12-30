"""Tests for :mod:`seesawml.models.embeddings.scaler`.

The disk-loaders (`build_per_source_*`) require fitted scaler pickles, so we
focus on the deterministic helpers + `PerFieldFeatureScaler` with a fake
`NNFeatureScaler` stand-in:

  * `numer_key`, `_modality_postfix`, `get_quantile_bins_path`
  * `collect_field_scaler_types`, `collect_modality_numer_columns`,
    `collect_categorical_columns`, `collect_quantile_columns`
  * `transpose_per_source_to_per_field`
  * `PerFieldFeatureScaler` forward semantics:
    - applies the right scaler to the right fields per modality
    - leaves non-scaled fields alone
    - handles missing-modality and missing-scaler gracefully
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.scalers import NumericalFeatureScaler
from f9columnar.ml.sources import FeatureScalingConfig, SourceConfig, SourceData, SourcesConfig
from omegaconf import OmegaConf
from seesawml.models.embeddings.scaler import (
    NUMER_NN_SCALERS,
    PerFieldFeatureScaler,
    _modality_postfix,
    build_per_source_field_feature_scalers,
    collect_asinh_scales,
    collect_categorical_columns,
    collect_field_kinds,
    collect_field_scaler_types,
    collect_modality_numer_columns,
    collect_quantile_columns,
    get_quantile_bins_path,
    numer_key,
    transpose_per_source_to_per_field,
)
from seesawml.training.batch import CombinedLayout, ModalityInputs, ModelInputs
from seesawml.utils.helpers import get_hash_key

# -----------------------------------------------------------------------------
# trivial helpers
# -----------------------------------------------------------------------------


def test_numer_key_format() -> None:
    assert numer_key("jets", "standard") == "jets__standard"


def test_modality_postfix_format() -> None:
    assert _modality_postfix("ttH", "jets") == "ttH_jets"


def test_numer_nn_scalers_registry() -> None:
    """Every NN-scaler transform has a class in the registry."""
    assert set(NUMER_NN_SCALERS) == {
        "standard",
        "log_standard",
        "asinh_standard",
        "minmax",
        "logit",
        "standard_logit",
    }


def test_get_quantile_bins_path_format() -> None:
    """Path is `save_path/quantile_bins_{md5}_{source}.p` where the hash is
    md5(extra_hash + str(quantile_bins))."""
    path = get_quantile_bins_path("/tmp/scalers", "ttH", "abc123", 32)
    expected_hash = hashlib.md5(("abc123" + "32").encode(), usedforsecurity=False).hexdigest()
    assert path == f"/tmp/scalers/quantile_bins_{expected_hash}_ttH.p"


def test_get_quantile_bins_path_changes_with_n_bins() -> None:
    """Different bin counts must produce different filenames so refits don't collide."""
    a = get_quantile_bins_path("/tmp", "src", "h", 16)
    b = get_quantile_bins_path("/tmp", "src", "h", 32)
    assert a != b


def test_get_quantile_bins_path_changes_with_extra_hash() -> None:
    """Dataset-config changes (encoded in `extra_hash`) invalidate the filename."""
    a = get_quantile_bins_path("/tmp", "src", "v1", 16)
    b = get_quantile_bins_path("/tmp", "src", "v2", 16)
    assert a != b


# -----------------------------------------------------------------------------
# collect_* helpers
# -----------------------------------------------------------------------------


def _embedders_cfg_simple() -> dict:
    return {
        "jets": {
            "kind": "particle",
            "fields": [
                {"name": "jet_pt", "kind": "continuous", "transform": "standard"},
                {"name": "jet_eta", "kind": "continuous", "transform": "standard"},
                {"name": "jet_btag", "kind": "continuous", "transform": "minmax"},
                {"name": "jet_flavor", "kind": "categorical"},
                {"name": "jet_pt_q", "kind": "continuous", "transform": "quantile_piecewise"},
                {"name": "jet_extra", "kind": "continuous", "transform": "none"},
            ],
        },
        "events": {
            "kind": "event",
            "fields": [
                {"name": "njets", "kind": "continuous", "transform": "log1p"},
                {"name": "channel", "kind": "categorical"},
            ],
        },
    }


def test_collect_field_scaler_types_returns_nn_scaler_fields_only() -> None:
    """Non-NN transforms (`none`, `log1p`, `quantile_piecewise`) are filtered out;
    only `standard / minmax / logit / standard_logit` fields show up."""
    cfg = _embedders_cfg_simple()
    out = collect_field_scaler_types(cfg)

    assert out == {
        "jets": {
            "jet_pt": "standard",
            "jet_eta": "standard",
            "jet_btag": "minmax",
        },
    }
    # event modality has only `log1p`; nothing made the NN-scaler cut
    assert "events" not in out


def test_collect_field_scaler_types_omits_categoricals() -> None:
    """Categorical fields are never NN-scaled (separate `categ_scalers` path)."""
    cfg = _embedders_cfg_simple()
    out = collect_field_scaler_types(cfg)
    for fields in out.values():
        assert "jet_flavor" not in fields
        assert "channel" not in fields


def test_collect_asinh_scales() -> None:
    """The fields without a value have 1, and a modality without such fields is left out."""
    cfg = _embedders_cfg_simple()
    cfg["jets"]["fields"] += [
        {"name": "jet_d0", "kind": "continuous", "transform": "asinh_standard", "asinh_scale": 0.01},
        {"name": "jet_z0", "kind": "continuous", "transform": "asinh_standard"},
    ]
    assert collect_asinh_scales(cfg) == {"jets": {"jet_d0": 0.01, "jet_z0": 1.0}}


def test_the_model_loads_only_the_fit_of_its_asinh_scale(tmp_path: Path) -> None:
    dataset_conf = OmegaConf.create({})
    d0 = np.array([-0.05, 0.0, 0.02, 3.0], dtype=np.float32)
    pt = np.array([1.0, 2.0, 4.0, 9.0], dtype=np.float32)

    # as `seesawml scale` does it: all continuous fields of the modality, in the order of their names
    fit = NumericalFeatureScaler("asinh_standard", save_path=str(tmp_path), partial_fit=True, asinh_scale=[0.01, 1.0])
    fit.fit(np.stack([d0, pt], axis=-1))
    fit.save(["d0", "pt"], postfix="ttH_tracks", extra_hash=get_hash_key(dataset_conf))

    source = SourceConfig(
        "ttH",
        source_id=0,
        data=SourceData("root", []),
        collate_config=CollateConfig({"tracks": ["pt", "d0"]}),
        feature_scaling=FeatureScalingConfig("standard", None, str(tmp_path)),
    )

    def build(asinh_scale: float) -> PerFieldFeatureScaler:
        fields = [
            {"name": "pt", "kind": "continuous", "transform": "none"},
            {"name": "d0", "kind": "continuous", "transform": "asinh_standard", "asinh_scale": asinh_scale},
        ]
        embedders = {"tracks": {"kind": "particle", "fields": fields}}
        return build_per_source_field_feature_scalers(SourcesConfig([source]), dataset_conf, embedders, {})["ttH"]

    columns = {"pt": torch.from_numpy(pt), "d0": torch.from_numpy(d0)}
    batch = ModelInputs({"tracks": ModalityInputs(columns, torch.tensor([0, 4]))}, source_name="ttH")
    scaled = build(0.01)(batch).modalities["tracks"].columns

    mapped = np.arcsinh(d0 / 0.01)
    np.testing.assert_allclose(scaled["d0"].numpy(), (mapped - mapped.mean()) / mapped.std(), atol=1e-5)
    assert torch.equal(scaled["pt"], columns["pt"])

    with pytest.raises(RuntimeError, match="Could not load numerical scaler 'asinh_standard'"):
        build(0.02)


def test_collect_modality_numer_columns_includes_all_continuous() -> None:
    """All continuous fields - regardless of transform - get listed (so the
    scaler save/load picks them up correctly), sorted by name."""
    cfg = _embedders_cfg_simple()
    out = collect_modality_numer_columns(cfg)
    assert out == {
        "jets": sorted(["jet_pt", "jet_eta", "jet_btag", "jet_pt_q", "jet_extra"]),
        "events": ["njets"],
    }


def test_collect_categorical_columns() -> None:
    cfg = _embedders_cfg_simple()
    out = collect_categorical_columns(cfg)
    assert out == {"jets": ["jet_flavor"], "events": ["channel"]}


def test_collect_categorical_columns_sorts_like_the_numerical_helper() -> None:
    """Both collectors return sorted lists, so callers do not have to re-sort."""
    cfg = {
        "jets": {
            "fields": [
                {"name": "z_flavor", "kind": "categorical"},
                {"name": "a_charge", "kind": "categorical"},
                {"name": "m_type", "kind": "categorical"},
            ]
        }
    }
    assert collect_categorical_columns(cfg) == {"jets": ["a_charge", "m_type", "z_flavor"]}


def test_collect_field_kinds_matches_the_loader_lists() -> None:
    """`seesawml scale` fits exactly the columns `_build_source_per_field_scaler` loads:
    every continuous field (any transform) and every categorical field, both sorted."""
    cfg = _embedders_cfg_simple()
    out = collect_field_kinds(cfg)
    assert out == {
        "jets": (sorted(["jet_pt", "jet_eta", "jet_btag", "jet_pt_q", "jet_extra"]), ["jet_flavor"]),
        "events": (["njets"], ["channel"]),
    }
    assert collect_field_kinds({}) == {}


def test_collect_field_kinds_sorts_both_sides() -> None:
    cfg = {
        "jets": {
            "fields": [
                {"name": "z_pt", "kind": "continuous"},
                {"name": "a_eta", "kind": "continuous"},
                {"name": "z_flavor", "kind": "categorical"},
                {"name": "a_charge", "kind": "categorical"},
            ]
        }
    }
    assert collect_field_kinds(cfg) == {"jets": (["a_eta", "z_pt"], ["a_charge", "z_flavor"])}


def test_collect_quantile_columns_only_quantile_transforms() -> None:
    cfg = _embedders_cfg_simple()
    out = collect_quantile_columns(cfg)
    assert out == {"jets": ["jet_pt_q"]}


def test_collect_helpers_skip_empty_modalities() -> None:
    """Modalities with no matching fields are excluded from the output dict
    (cleaner contract than empty-list values).
    """
    cfg = {"jets": {"fields": [{"name": "x", "kind": "continuous", "transform": "none"}]}}
    # no NN-scaler fields, no categoricals, no quantiles -> empty dicts
    assert collect_field_scaler_types(cfg) == {}
    assert collect_categorical_columns(cfg) == {}
    assert collect_quantile_columns(cfg) == {}


def test_collect_helpers_handle_empty_cfg() -> None:
    assert collect_field_scaler_types({}) == {}
    assert collect_modality_numer_columns({}) == {}
    assert collect_categorical_columns({}) == {}
    assert collect_quantile_columns({}) == {}


# -----------------------------------------------------------------------------
# transpose_per_source_to_per_field
# -----------------------------------------------------------------------------


def test_transpose_per_source_to_per_field_basic() -> None:
    """`{source: {modality: {field: bins}}}` -> `{modality: {field: {source: bins}}}`."""
    per_source = {
        "ttH": {"jets": {"jet_pt": "ttH_pt_bins", "jet_eta": "ttH_eta_bins"}},
        "tt": {"jets": {"jet_pt": "tt_pt_bins"}},
    }
    out = transpose_per_source_to_per_field(per_source)  # type: ignore[arg-type]
    assert out == {
        "jets": {
            "jet_pt": {"ttH": "ttH_pt_bins", "tt": "tt_pt_bins"},
            "jet_eta": {"ttH": "ttH_eta_bins"},
        }
    }


def test_transpose_handles_disjoint_modalities() -> None:
    """Sources can declare different modalities; transpose still works."""
    per_source = {
        "A": {"jets": {"pt": 1}},
        "B": {"electrons": {"pt": 2}},
    }
    out = transpose_per_source_to_per_field(per_source)  # type: ignore[arg-type]
    assert out == {"jets": {"pt": {"A": 1}}, "electrons": {"pt": {"B": 2}}}


def test_transpose_empty_input() -> None:
    assert transpose_per_source_to_per_field({}) == {}


# -----------------------------------------------------------------------------
# PerFieldFeatureScaler
# -----------------------------------------------------------------------------


class _FakeNumerScaler(nn.Module):
    """Stand-in for `NNFeatureScaler` that records which fields it touched and
    applies a known transform.
    """

    def __init__(self, transform_fn=lambda x: x + 100.0) -> None:
        super().__init__()
        self.transform_fn = transform_fn
        self.calls: list[list[str]] = []

    def forward_batch(self, batch: dict) -> dict:
        self.calls.append(sorted(batch.keys()))
        return {k: self.transform_fn(v) for k, v in batch.items()}


class _FakeCategScaler(nn.Module):
    """Stand-in that turns categorical columns into long-typed indices."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list[str]] = []

    def forward_batch(self, batch: dict) -> dict:
        # mimic the production scaler's interface: returns a new dict, transforms
        # only categorical columns (here we mark them by appending 1000 just to
        # be observable).
        self.calls.append(sorted(batch.keys()))
        return {k: v + 1000 for k, v in batch.items()}


def _scale(
    scaler: PerFieldFeatureScaler, batch: dict[str, dict[str, torch.Tensor]]
) -> dict[str, dict[str, torch.Tensor]]:
    """Scale the columns of each modality."""
    inputs = ModelInputs({name: ModalityInputs(columns) for name, columns in batch.items()})
    return {name: modality.columns for name, modality in scaler(inputs).modalities.items()}


def test_per_field_scaler_applies_numer_to_correct_fields() -> None:
    """`numer_key('jets', 'standard')` selects the standard scaler; the scaler
    is only invoked on fields registered under that type."""
    standard = _FakeNumerScaler(lambda x: x * 0 + 7.0)
    minmax = _FakeNumerScaler(lambda x: x * 0 - 3.0)

    scaler = PerFieldFeatureScaler(
        numer_scalers={
            numer_key("jets", "standard"): standard,  # type: ignore[dict-item]
            numer_key("jets", "minmax"): minmax,  # type: ignore[dict-item]
        },
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard", "jet_eta": "standard", "jet_btag": "minmax"}},
    )

    batch = {
        "jets": {
            "jet_pt": torch.tensor([1.0, 2.0]),
            "jet_eta": torch.tensor([3.0, 4.0]),
            "jet_btag": torch.tensor([5.0, 6.0]),
        }
    }
    out = _scale(scaler, batch)

    # standard scaler hit pt + eta only
    assert standard.calls[0] == ["jet_eta", "jet_pt"]
    # minmax scaler hit btag only
    assert minmax.calls[0] == ["jet_btag"]

    torch.testing.assert_close(out["jets"]["jet_pt"], torch.tensor([7.0, 7.0]))
    torch.testing.assert_close(out["jets"]["jet_eta"], torch.tensor([7.0, 7.0]))
    torch.testing.assert_close(out["jets"]["jet_btag"], torch.tensor([-3.0, -3.0]))


def test_per_field_scaler_keeps_missing_values() -> None:
    """The scalers fill them with 0, the average. The embedder has to see that they are missing."""
    standard = _FakeNumerScaler(lambda x: torch.nan_to_num(x - 1.0, nan=0.0, posinf=0.0))
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    out = _scale(scaler, {"jets": {"jet_pt": torch.tensor([1.0, float("nan"), float("inf"), 3.0])}})
    expected = torch.tensor([0.0, float("nan"), float("nan"), 2.0])
    torch.testing.assert_close(out["jets"]["jet_pt"], expected, equal_nan=True)


def test_per_field_scaler_leaves_unconfigured_fields_untouched() -> None:
    """Fields not declared in `field_transforms` pass through unchanged."""
    standard = _FakeNumerScaler(lambda x: x + 100.0)
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )

    batch = {"jets": {"jet_pt": torch.tensor([1.0]), "jet_extra": torch.tensor([2.0])}}
    out = _scale(scaler, batch)
    torch.testing.assert_close(out["jets"]["jet_pt"], torch.tensor([101.0]))
    torch.testing.assert_close(out["jets"]["jet_extra"], torch.tensor([2.0]))


def test_per_field_scaler_categorical_path_applied_after_numer() -> None:
    """Categorical scaler runs on all columns of the modality (no field selection)."""
    standard = _FakeNumerScaler(lambda x: x * 0 + 7.0)
    cat = _FakeCategScaler()
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={"jets": cat},  # type: ignore[dict-item]
        field_transforms={"jets": {"jet_pt": "standard"}},
    )

    out = _scale(scaler, {"jets": {"jet_pt": torch.tensor([1.0]), "jet_flavor": torch.tensor([2])}})
    # categ ran on flavor; numer already replaced jet_pt with 7.0,
    # the categ stage then offsets jet_pt and jet_flavor both by +1000
    torch.testing.assert_close(out["jets"]["jet_pt"], torch.tensor([1007.0]))
    torch.testing.assert_close(out["jets"]["jet_flavor"], torch.tensor([1002]))


def test_per_field_scaler_categorical_path_alone() -> None:
    """A modality without scaled numerical fields still gets its categorical scaler."""
    scaler = PerFieldFeatureScaler(
        numer_scalers={},
        categ_scalers={"jets": _FakeCategScaler()},  # type: ignore[dict-item]
        field_transforms={},
    )
    out = _scale(scaler, {"jets": {"jet_flavor": torch.tensor([2, 5])}})
    torch.testing.assert_close(out["jets"]["jet_flavor"], torch.tensor([1002, 1005]))


def test_per_field_scaler_missing_scaler_skipped_gracefully() -> None:
    """If `field_transforms` references a scaler type missing from `numer_scalers`,
    that bucket is skipped (rather than KeyError'ing). This makes the layer
    resilient to partial scaler kits during checkpoint loading.
    """
    scaler = PerFieldFeatureScaler(
        numer_scalers={},  # no scalers at all
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    batch = {"jets": {"jet_pt": torch.tensor([1.0, 2.0])}}
    out = _scale(scaler, batch)
    torch.testing.assert_close(out["jets"]["jet_pt"], torch.tensor([1.0, 2.0]))


def test_per_field_scaler_scales_event_scalars() -> None:
    standard = _FakeNumerScaler(lambda x: x * 0 + 9.0)
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("events", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"events": {"njets": "standard"}},
    )
    batch = {"events": {"njets": torch.tensor([1.0, 2.0, 3.0])}}
    out = _scale(scaler, batch)
    torch.testing.assert_close(out["events"]["njets"], torch.tensor([9.0, 9.0, 9.0]))


def test_per_field_scaler_leaves_the_given_batch_as_it_is() -> None:
    """The scaled batch is a new one with the same layout, so callers can keep the raw batch."""
    standard = _FakeNumerScaler(lambda x: x * 0 + 9.0)
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    cu_seqlens = torch.tensor([0, 1, 2], dtype=torch.int32)
    combined = CombinedLayout(torch.arange(2), cu_seqlens, max_seqlen=1, num_pairs=2)
    batch = ModelInputs({"jets": ModalityInputs({"jet_pt": torch.tensor([1.0, 2.0])}, cu_seqlens)}, combined)

    out = scaler(batch)
    torch.testing.assert_close(out.modalities["jets"].columns["jet_pt"], torch.tensor([9.0, 9.0]))
    assert out.modalities["jets"].cu_seqlens is cu_seqlens
    assert out.combined is combined

    # original batch unaffected
    torch.testing.assert_close(batch.modalities["jets"].columns["jet_pt"], torch.tensor([1.0, 2.0]))


def test_per_field_scaler_forward_is_no_grad() -> None:
    """Scaling is deterministic data prep, not a learnable op - decorator should
    prevent gradient tracking on the output."""
    standard = _FakeNumerScaler(lambda x: x + 0.5)
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    out = _scale(scaler, {"jets": {"jet_pt": x}})
    assert not out["jets"]["jet_pt"].requires_grad


def test_per_field_scaler_per_modality_isolation() -> None:
    """Modality A's scaler must not run on modality B's fields, even if they
    share names."""
    standard_a = _FakeNumerScaler(lambda x: x + 100.0)
    standard_b = _FakeNumerScaler(lambda x: x + 200.0)
    scaler = PerFieldFeatureScaler(
        numer_scalers={
            numer_key("jets", "standard"): standard_a,  # type: ignore[dict-item]
            numer_key("electrons", "standard"): standard_b,  # type: ignore[dict-item]
        },
        categ_scalers={},
        field_transforms={
            "jets": {"pt": "standard"},
            "electrons": {"pt": "standard"},
        },
    )
    batch = {
        "jets": {"pt": torch.tensor([1.0])},
        "electrons": {"pt": torch.tensor([1.0])},
    }
    out = _scale(scaler, batch)
    torch.testing.assert_close(out["jets"]["pt"], torch.tensor([101.0]))
    torch.testing.assert_close(out["electrons"]["pt"], torch.tensor([201.0]))


# -----------------------------------------------------------------------------
# Edge cases: empty batch, missing modality, malformed cfg, ordering
# -----------------------------------------------------------------------------


def test_per_field_scaler_empty_batch() -> None:
    """A batch without modalities passes through (no crashes)."""
    standard = _FakeNumerScaler()
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    out = _scale(scaler, {})
    assert out == {}


def test_per_field_scaler_modality_in_batch_but_not_in_field_transforms() -> None:
    """A modality present in the batch but not declared in `field_transforms`
    passes through with its fields untouched (no scaler runs)."""
    standard = _FakeNumerScaler(lambda x: x + 100.0)
    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): standard},  # type: ignore[dict-item]
        categ_scalers={},
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    batch = {
        "jets": {"jet_pt": torch.tensor([1.0])},
        "stranger_modality": {"x": torch.tensor([5.0])},
    }
    out = _scale(scaler, batch)
    torch.testing.assert_close(out["stranger_modality"]["x"], torch.tensor([5.0]))
    # the configured modality still got scaled
    torch.testing.assert_close(out["jets"]["jet_pt"], torch.tensor([101.0]))


def test_per_field_scaler_modality_in_field_transforms_but_not_in_batch() -> None:
    """A modality declared in `field_transforms` but absent from the batch
    is simply skipped (no KeyError)."""
    standard = _FakeNumerScaler(lambda x: x + 100.0)
    scaler = PerFieldFeatureScaler(
        numer_scalers={
            numer_key("jets", "standard"): standard,  # type: ignore[dict-item]
            numer_key("electrons", "standard"): standard,  # type: ignore[dict-item]
        },
        categ_scalers={},
        field_transforms={
            "jets": {"jet_pt": "standard"},
            "electrons": {"el_pt": "standard"},
        },
    )
    batch = {"jets": {"jet_pt": torch.tensor([1.0])}}  # no electrons
    out = _scale(scaler, batch)
    torch.testing.assert_close(out["jets"]["jet_pt"], torch.tensor([101.0]))
    assert "electrons" not in out


def test_collect_helpers_handle_missing_fields_key() -> None:
    """`.get("fields", [])` should default to an empty list, NOT crash."""
    cfg = {"jets": {"kind": "particle"}}  # no `fields` key
    assert collect_field_scaler_types(cfg) == {}
    assert collect_modality_numer_columns(cfg) == {}
    assert collect_categorical_columns(cfg) == {}
    assert collect_quantile_columns(cfg) == {}


def test_collect_field_scaler_types_handles_missing_kind() -> None:
    """A field missing `kind` defaults to a falsy check that skips it
    (since `kind != "continuous"` triggers the skip)."""
    cfg = {
        "jets": {
            "fields": [
                {"name": "x", "transform": "standard"},  # no `kind`
                {"name": "y", "kind": "continuous", "transform": "standard"},
            ]
        }
    }
    out = collect_field_scaler_types(cfg)
    assert out == {"jets": {"y": "standard"}}


def test_collect_field_scaler_types_default_transform_none_excluded() -> None:
    """A continuous field with no `transform` defaults to `"none"` and is
    therefore not included in the NN-scaler bucket."""
    cfg = {"jets": {"fields": [{"name": "x", "kind": "continuous"}]}}
    out = collect_field_scaler_types(cfg)
    assert out == {}


def test_per_field_scaler_call_order_numer_then_categ() -> None:
    """The scaler runs numerical scaling FIRST, then categorical scaling. This
    ordering matters because the categ scaler sees the already-scaled numeric
    fields in its input dict (and returns them unchanged, since categ scaler
    only touches columns it owns).
    """
    order: list[str] = []

    class _RecordingNumer(nn.Module):
        def forward_batch(self, batch):
            order.append("numer")
            return {k: v + 1.0 for k, v in batch.items()}

    class _RecordingCateg(nn.Module):
        def forward_batch(self, batch):
            order.append("categ")
            return batch

    scaler = PerFieldFeatureScaler(
        numer_scalers={numer_key("jets", "standard"): _RecordingNumer()},  # type: ignore[dict-item]
        categ_scalers={"jets": _RecordingCateg()},  # type: ignore[dict-item]
        field_transforms={"jets": {"jet_pt": "standard"}},
    )
    batch = {"jets": {"jet_pt": torch.tensor([1.0]), "flavor": torch.tensor([0])}}
    _scale(scaler, batch)
    assert order == ["numer", "categ"]


def test_collect_modality_numer_columns_sorts_field_names() -> None:
    """Continuous columns should be returned sorted alphabetically so the
    save_path lookup is deterministic across YAMLs.
    """
    cfg = {
        "jets": {
            "fields": [
                {"name": "zzz", "kind": "continuous"},
                {"name": "aaa", "kind": "continuous"},
                {"name": "mmm", "kind": "continuous"},
            ]
        }
    }
    out = collect_modality_numer_columns(cfg)
    assert out["jets"] == ["aaa", "mmm", "zzz"]
