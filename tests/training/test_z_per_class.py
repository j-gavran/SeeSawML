"""Tests for the per-class Z_k resolver + training wiring (factorized MC-weight correction).

Covers `seesawml.training.z_per_class.resolve_z_per_class` / `add_z_per_class` /
`_is_concrete_z_list`.

The statistics fact under test: pooling is `sum(sum_w) / sum(counts)` (a single
pooled conditional mean), NOT the average of per-source means -- the
`test_*_pooling_is_not_mean_of_means` cases use sources whose counts differ so
the two would disagree, and assert the pooled formula.
"""

import os

import pytest
from f9columnar.utils.helpers import dump_pickle
from omegaconf import DictConfig, OmegaConf
from seesawml.training.mc_weights import add_weight_bins
from seesawml.training.z_per_class import (
    _is_concrete_z_list,
    _per_source_sumw_counts,
    add_z_per_class,
    resolve_z_per_class,
    resolve_z_per_source_class,
)
from seesawml.utils.helpers import get_hash_key

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _make_dataset_conf(source_names: list[str]) -> DictConfig:
    """A minimal multi-source dataset_conf with a deterministic hash key.

    `name` / `classes` / `features` feed `get_hash_key`; `sources` is the
    (id, name) list the resolver deduplicates by name.
    """
    return OmegaConf.create(
        {
            "name": "ztest_dataset",
            "classes": ["c0", "c1", "c2"],
            "features": ["f0", "f1"],
            "sources": [{"id": i, "name": n} for i, n in enumerate(source_names)],
        }
    )


def _write_mc_pickle(
    results_dir: str,
    source_name: str,
    hash_key: str,
    sum_w: dict[int, float],
    counts: dict[int, int],
    extra: dict | None = None,
) -> str:
    """Write a per-source MC-weights pickle matching `calculate_mc_weights`' schema.

    The two keys the resolver reads are `sum_w` (signed) and `counts`; the rest
    (`sum_w2`, `total_w`, `inverse_labels`) mirror the real blob
    to prove the resolver ignores them.
    """
    mc_dir = os.path.join(results_dir, "mc_class_weights")
    os.makedirs(mc_dir, exist_ok=True)
    blob = {
        "sum_w": dict(sum_w),
        "sum_w2": {k: float(v) ** 2 for k, v in sum_w.items()},
        "total_w": float(sum(sum_w.values())),
        "counts": dict(counts),
        "inverse_labels": {k: str(k) for k in counts},
    }
    if extra is not None:
        blob.update(extra)
    path = os.path.join(mc_dir, f"{source_name}_{hash_key}.p")
    dump_pickle(path, blob)
    return path


@pytest.fixture()
def results_dir(tmp_path, monkeypatch) -> str:
    """Point ANALYSIS_ML_RESULTS_DIR at an isolated tmp dir for the duration of a test."""
    d = str(tmp_path / "ml_results")
    os.makedirs(d, exist_ok=True)
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", d)
    return d


# --------------------------------------------------------------------------------------
# resolve_z_per_class -- pooling correctness
# --------------------------------------------------------------------------------------


def test_resolve_single_source_simple(results_dir):
    """Single source: Z_k = sum_w[k] / counts[k] per class."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    # class 0: 10/100 = 0.1 ; class 1: 6/3 = 2.0 ; class 2: 9/9 = 1.0
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 10.0, 1: 6.0, 2: 9.0}, counts={0: 100, 1: 3, 2: 9})

    z = resolve_z_per_class(ds, n_classes=3, class_names=["c0", "c1", "c2"])

    assert z == pytest.approx([0.1, 2.0, 1.0])


def test_resolve_multi_source_pooling_is_not_mean_of_means(results_dir):
    """THE statistics test: pooled Sum(w)/Sum(N), not the average of per-source means.

    Class 0:
      srcA: sum_w=8,  N=2   -> per-source mean 4.0
      srcB: sum_w=4,  N=98  -> per-source mean ~0.0408
      mean-of-means          = (4.0 + 0.0408)/2 = 2.0204
      POOLED  = (8+4)/(2+98) = 12/100             = 0.12   <-- correct
    """
    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 8.0, 1: 1.0, 2: 1.0}, counts={0: 2, 1: 1, 2: 1})
    _write_mc_pickle(results_dir, "srcB", hk, sum_w={0: 4.0, 1: 1.0, 2: 1.0}, counts={0: 98, 1: 1, 2: 1})

    z = resolve_z_per_class(ds, n_classes=3)

    pooled_c0 = (8.0 + 4.0) / (2 + 98)
    mean_of_means_c0 = (8.0 / 2 + 4.0 / 98) / 2
    assert z[0] == pytest.approx(pooled_c0)
    assert z[0] == pytest.approx(0.12)
    # Guard against a regression to mean-of-means.
    assert z[0] != pytest.approx(mean_of_means_c0)


def test_resolve_class_absent_from_one_source(results_dir):
    """A class missing from one source's dicts contributes 0/0 to that source only.

    Class 1 is present only in srcB; pooling uses `.get(k, 0)` so srcA contributes
    nothing rather than erroring. Z_1 = (0 + 5) / (0 + 10) = 0.5.
    """
    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 4.0, 2: 2.0}, counts={0: 4, 2: 2})
    _write_mc_pickle(results_dir, "srcB", hk, sum_w={0: 2.0, 1: 5.0, 2: 1.0}, counts={0: 2, 1: 10, 2: 1})

    z = resolve_z_per_class(ds, n_classes=3)

    assert z[0] == pytest.approx((4.0 + 2.0) / (4 + 2))  # 1.0
    assert z[1] == pytest.approx(5.0 / 10)  # 0.5
    assert z[2] == pytest.approx((2.0 + 1.0) / (2 + 1))  # 1.0


def test_resolve_per_source_rows_and_missing_cell_mask(results_dir):
    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 4.0, 2: 8.0}, counts={0: 2, 2: 4})
    _write_mc_pickle(results_dir, "srcB", hk, sum_w={1: 9.0, 2: 3.0}, counts={1: 3, 2: 3})

    names, z, valid = resolve_z_per_source_class(ds, n_classes=3)

    assert names == ["srcA", "srcB"]
    assert z[0] == pytest.approx([2.0, 1.0, 2.0])
    assert z[1] == pytest.approx([1.0, 3.0, 1.0])
    assert valid == [[True, False, True], [False, True, True]]


def test_resolve_out_of_range_label_ignored(results_dir):
    """Labels outside [0, n_classes) (e.g. a `data` sentinel) are dropped, not pooled."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    # label 99 must not leak into any class slot
    _write_mc_pickle(
        results_dir,
        "srcA",
        hk,
        sum_w={0: 3.0, 1: 4.0, 2: 5.0, 99: 1000.0},
        counts={0: 3, 1: 4, 2: 5, 99: 1},
    )

    z = resolve_z_per_class(ds, n_classes=3)

    assert z == pytest.approx([1.0, 1.0, 1.0])


def test_resolve_negative_individual_weights_ok_if_mean_positive(results_dir):
    """Individual negative MC weights are fine as long as the pooled class mean is > 0."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    # class 0: signed sum 2.0 over 4 events (some events were negative) -> Z=0.5>0
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 2.0, 1: 4.0, 2: 4.0}, counts={0: 4, 1: 4, 2: 4})

    z = resolve_z_per_class(ds, n_classes=3)
    assert z[0] == pytest.approx(0.5)
    assert all(v > 0 for v in z)


# --------------------------------------------------------------------------------------
# resolve_z_per_class -- guards / errors
# --------------------------------------------------------------------------------------


def test_resolve_zk_nonpositive_raises(results_dir):
    """A non-positive pooled class mean (signed sum <= 0) raises with the standardize hint."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    # class 1 has a net-negative signed sum -> Z_1 < 0
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 4.0, 1: -2.0, 2: 4.0}, counts={0: 4, 1: 4, 2: 4})

    with pytest.raises(ValueError, match=r"non-positive or non-finite Z_k"):
        resolve_z_per_class(ds, n_classes=3, class_names=["c0", "c1", "c2"])


def test_resolve_zk_zero_raises(results_dir):
    """Exactly zero pooled signed sum (Z_k == 0) is non-positive -> raises."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 4.0, 1: 0.0, 2: 4.0}, counts={0: 4, 1: 4, 2: 4})

    with pytest.raises(ValueError, match=r"index 1"):
        resolve_z_per_class(ds, n_classes=3, class_names=["c0", "c1", "c2"])


def test_resolve_zk_nonfinite_raises(results_dir):
    """A corrupt pickle with inf signed sum -> non-finite Z_k -> raises."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(
        results_dir,
        "srcA",
        hk,
        sum_w={0: 4.0, 1: float("inf"), 2: 4.0},
        counts={0: 4, 1: 4, 2: 4},
    )

    with pytest.raises(ValueError, match=r"non-positive or non-finite"):
        resolve_z_per_class(ds, n_classes=3)


def test_resolve_zero_pooled_count_raises(results_dir):
    """A class with no events anywhere -> 0/0 -> dedicated zero-count error."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    # class 2 never appears
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 4.0, 1: 4.0}, counts={0: 4, 1: 4})

    with pytest.raises(ValueError, match=r"zero pooled count"):
        resolve_z_per_class(ds, n_classes=3, class_names=["c0", "c1", "c2"])


def test_resolve_missing_pickle_raises(results_dir):
    """A source with no MC-weights pickle -> FileNotFoundError naming it."""
    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 1.0, 1: 1.0, 2: 1.0}, counts={0: 1, 1: 1, 2: 1})
    # srcB intentionally not written

    with pytest.raises(FileNotFoundError, match=r"srcB"):
        resolve_z_per_class(ds, n_classes=3)


def test_resolve_malformed_pickle_treated_as_missing(results_dir):
    """A present-but-malformed pickle (no sum_w/counts) -> FileNotFoundError."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    mc_dir = os.path.join(results_dir, "mc_class_weights")
    os.makedirs(mc_dir, exist_ok=True)
    # missing both keys
    dump_pickle(os.path.join(mc_dir, f"srcA_{hk}.p"), {"inverse_labels": {0: "c0"}})

    with pytest.raises(FileNotFoundError, match=r"missing or malformed"):
        resolve_z_per_class(ds, n_classes=3)


def test_resolve_non_dict_pickle_treated_as_missing(results_dir):
    """A pickle that isn't a dict -> treated as missing."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    mc_dir = os.path.join(results_dir, "mc_class_weights")
    os.makedirs(mc_dir, exist_ok=True)
    dump_pickle(os.path.join(mc_dir, f"srcA_{hk}.p"), [1, 2, 3])

    with pytest.raises(FileNotFoundError):
        resolve_z_per_class(ds, n_classes=3)


def test_resolve_k_lt_2_raises(results_dir):
    ds = _make_dataset_conf(["srcA"])
    with pytest.raises(ValueError, match=r"n_classes must be >= 2"):
        resolve_z_per_class(ds, n_classes=1)


def test_resolve_no_sources_raises(results_dir):
    ds = OmegaConf.create({"name": "x", "classes": ["c0", "c1"], "features": [], "sources": []})
    with pytest.raises(RuntimeError, match=r"no sources declared"):
        resolve_z_per_class(ds, n_classes=2)


def test_resolve_class_names_wrong_length_falls_back(results_dir):
    """Wrong-length class_names is ignored for labels (no crash), falls back to indices."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 0.0, 1: 1.0, 2: 1.0}, counts={0: 4, 1: 4, 2: 4})

    # class 0 Z=0 -> raises; message should use the index fallback "'0'", not the
    # (wrong-length) names list.
    with pytest.raises(ValueError, match=r"'0'"):
        resolve_z_per_class(ds, n_classes=3, class_names=["only_one_name"])


def test_per_source_reader_missing_returns_none(results_dir):
    """`_per_source_sumw_counts` returns None when the file is absent."""
    assert _per_source_sumw_counts("nope", "deadbeef") is None


# --------------------------------------------------------------------------------------
# _is_concrete_z_list
# --------------------------------------------------------------------------------------


def test_is_concrete_z_list_variants():
    assert _is_concrete_z_list([1.0, 2.0, 3.0]) is True
    assert _is_concrete_z_list((1.0, 2.0)) is True
    assert _is_concrete_z_list(OmegaConf.create([1.0, 2.0])) is True

    assert _is_concrete_z_list(None) is False
    assert _is_concrete_z_list([]) is False  # empty -> not concrete (must resolve)
    assert _is_concrete_z_list("auto") is False
    assert _is_concrete_z_list([1.0, "x"]) is False  # non-numeric element
    assert _is_concrete_z_list({"a": 1.0}) is False  # dict, not list
    assert _is_concrete_z_list(OmegaConf.create({"a": 1.0})) is False  # DictConfig


# --------------------------------------------------------------------------------------
# add_z_per_class
# --------------------------------------------------------------------------------------


def _model_conf_with_tasks(tasks: list[dict], classes: list[str] | None = None) -> DictConfig:
    body: dict = {"tasks": tasks}
    if classes is not None:
        body["classes"] = classes
    return OmegaConf.create(body)


def test_add_writes_field_from_task_classes(results_dir):
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 2.0, 1: 4.0, 2: 6.0}, counts={0: 2, 1: 2, 2: 2})

    mc = _model_conf_with_tasks(
        [
            {"kind": "classification", "task_name": "cls", "classes": ["c0", "c1", "c2"]},
            {"kind": "mean_weight_regression", "task_name": "wreg", "classes": ["c0", "c1", "c2"]},
        ]
    )

    add_z_per_class(mc, ds)

    # classifier untouched
    assert "z_per_class" not in mc.tasks[0]
    # weight task got the pooled Z
    assert list(mc.tasks[1].z_per_class) == pytest.approx([1.0, 2.0, 3.0])
    assert list(mc.tasks[1].z_source_names) == ["srcA"]
    assert list(mc.tasks[1].z_per_source_class[0]) == pytest.approx([1.0, 2.0, 3.0])
    assert [list(row) for row in mc.tasks[1].z_per_source_class_valid] == [[True, True, True]]


def test_add_resolves_n_classes_from_n_classes_field(results_dir):
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 1.0, 1: 1.0}, counts={0: 1, 1: 1})

    mc = _model_conf_with_tasks([{"kind": "mean_weight_regression", "n_classes": 2}])
    add_z_per_class(mc, ds)
    assert list(mc.tasks[0].z_per_class) == pytest.approx([1.0, 1.0])


def test_add_resolves_n_classes_from_global_classes(results_dir):
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 3.0, 1: 3.0, 2: 3.0}, counts={0: 3, 1: 3, 2: 3})

    mc = _model_conf_with_tasks(
        [{"kind": "mean_weight_regression", "task_name": "wreg"}],
        classes=["c0", "c1", "c2"],
    )
    add_z_per_class(mc, ds)
    assert list(mc.tasks[0].z_per_class) == pytest.approx([1.0, 1.0, 1.0])


def test_add_matches_by_name_and_kind_and_task_name(results_dir):
    """The task is matched whether selected via `kind`, `name`, or `task_name`."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 1.0, 1: 1.0}, counts={0: 1, 1: 1})

    for selector in ("kind", "name", "task_name"):
        mc = _model_conf_with_tasks([{selector: "mean_weight_regression", "n_classes": 2}])
        add_z_per_class(mc, ds)
        assert list(mc.tasks[0].z_per_class) == pytest.approx([1.0, 1.0]), selector


def test_add_idempotent_skips_concrete_list(results_dir):
    """A pinned pooled Z is preserved while source rows are resolved exactly once."""
    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 5.0, 1: 5.0}, counts={0: 1, 1: 1})  # would give [5,5]

    mc = _model_conf_with_tasks([{"kind": "mean_weight_regression", "n_classes": 2, "z_per_class": [9.0, 9.0]}])
    add_z_per_class(mc, ds)
    # user-pinned value preserved, NOT overwritten by the [5,5] the pickle implies
    assert list(mc.tasks[0].z_per_class) == pytest.approx([9.0, 9.0])
    assert list(mc.tasks[0].z_source_names) == ["srcA"]
    assert list(mc.tasks[0].z_per_source_class[0]) == pytest.approx([5.0, 5.0])
    assert list(mc.tasks[0].z_per_source_class_valid[0]) == [True, True]

    # Once both pooled and per-source values exist, running again is a no-op.
    add_z_per_class(mc, ds)
    assert list(mc.tasks[0].z_per_class) == pytest.approx([9.0, 9.0])
    assert list(mc.tasks[0].z_per_source_class[0]) == pytest.approx([5.0, 5.0])


def test_add_skips_non_weight_regression_tasks(results_dir):
    """A config with no weight task does not touch the pickles at all (no error)."""
    ds = _make_dataset_conf(["srcMissing"])  # no pickle written
    mc = _model_conf_with_tasks(
        [
            {"kind": "classification", "classes": ["c0", "c1"]},
            {"kind": "resonance_regression", "task_name": "res"},
        ]
    )
    # Must NOT raise FileNotFoundError -- resolve_z_per_class is never called.
    add_z_per_class(mc, ds)
    assert "z_per_class" not in mc.tasks[0]
    assert "z_per_class" not in mc.tasks[1]


def test_add_skips_raw_weight_regression_without_classes_or_artifacts(results_dir):
    """Raw-W training neither needs a class count nor reads Z artifacts."""
    ds = _make_dataset_conf(["srcMissing"])
    mc = _model_conf_with_tasks([{"kind": "mean_weight_regression", "task_name": "wreg", "standardize_by_z": False}])

    add_z_per_class(mc, ds)

    assert "z_per_class" not in mc.tasks[0]
    assert "z_per_source_class" not in mc.tasks[0]


def test_add_no_tasks_is_noop(results_dir):
    mc = OmegaConf.create({"classes": ["c0", "c1"]})  # no tasks
    add_z_per_class(mc, _make_dataset_conf(["srcA"]))  # no error, nothing to do


def test_add_non_config_model_conf_is_noop(results_dir):
    # an object without `.get` is ignored
    add_z_per_class(object(), _make_dataset_conf(["srcA"]))


def test_add_missing_class_count_raises(results_dir):
    ds = _make_dataset_conf(["srcA"])
    mc = _model_conf_with_tasks([{"kind": "mean_weight_regression", "task_name": "wreg"}])  # no classes anywhere
    with pytest.raises(ValueError, match=r"requires `classes` or `n_classes`"):
        add_z_per_class(mc, ds)


def test_add_then_task_from_config_consumes_field(results_dir):
    """End-to-end: the field written here is exactly what MeanWeightRegressionTask reads."""
    from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask

    ds = _make_dataset_conf(["srcA"])
    hk = get_hash_key(ds, to_hash=True)
    _write_mc_pickle(results_dir, "srcA", hk, sum_w={0: 2.0, 1: 4.0, 2: 6.0}, counts={0: 2, 1: 2, 2: 2})

    mc = _model_conf_with_tasks(
        [{"kind": "mean_weight_regression", "task_name": "wreg", "classes": ["c0", "c1", "c2"]}]
    )
    add_z_per_class(mc, ds)

    task = MeanWeightRegressionTask.from_config(mc.tasks[0])
    assert task.standardize_by_z is True
    assert task.z_per_class is not None
    assert task.z_per_class.tolist() == pytest.approx([1.0, 2.0, 3.0])


# --------------------------------------------------------------------------------------
# add_weight_bins -- the quantile bins of the binned_mean head
# --------------------------------------------------------------------------------------


def test_weight_bins_are_the_quantiles_of_all_sources_in_target_units(results_dir):
    """The bins of a class are the quantiles of the quantiles of all sources. With `standardize_by_z` each source
    divides by its own `Z_sk`, without it the bins are in raw `W`. A label outside the classes is skipped."""
    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    # srcA: Z_0 = 1, Z_1 = 1e-6 ; srcB: Z_0 = 0.5 ; label 2 is outside the 2 classes
    _write_mc_pickle(
        results_dir,
        "srcA",
        hk,
        sum_w={0: 10.0, 1: 1e-5, 2: 1.0},
        counts={0: 10, 1: 10, 2: 1},
        extra={"w_quantiles": {0: [-2.0, 0.0, 5.0], 1: [-3e-6, 1e-6, 4e-6], 2: [1.0, 1.0, 1.0]}},
    )
    _write_mc_pickle(
        results_dir, "srcB", hk, sum_w={0: 5.0}, counts={0: 10}, extra={"w_quantiles": {0: [-1.0, 1.0, 20.0]}}
    )
    model_conf = OmegaConf.create(
        {
            "tasks": [
                {"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True},
                {"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True, "standardize_by_z": False},
                {"kind": "mean_weight_regression", "n_classes": 2},
            ]
        }
    )

    add_weight_bins(model_conf, ds)
    standardized, raw, mse = model_conf.tasks

    # W / Z: class 0 is [-2, 0, 5] in srcA and [-2, 2, 40] in srcB, class 1 is [-3, 1, 4] in srcA
    assert list(standardized.w_bins[0]) == pytest.approx([-2.0, 2.0, 40.0])
    assert list(standardized.w_bins[1]) == pytest.approx([-3.0, 1.0, 4.0])
    # W: class 0 is [-2, -1, 0, 1, 5, 20]
    assert list(raw.w_bins[0]) == pytest.approx([-2.0, 0.5, 20.0])
    assert list(raw.w_bins[1]) == pytest.approx([-3e-6, 1e-6, 4e-6])
    assert "w_bins" not in mse


def test_weight_bins_step_evenly_when_weights_tie(results_dir):
    """Tied weights leave fewer values than bins, then the bins step evenly over the range of the class."""
    ds = _make_dataset_conf(["srcA"])
    _write_mc_pickle(
        results_dir,
        "srcA",
        get_hash_key(ds, to_hash=True),
        sum_w={0: 1.0, 1: 1.0},
        counts={0: 1, 1: 1},
        extra={"w_quantiles": {0: [1.0, 1.0, 1.0, 4.0], 1: [2.0, 2.0, 2.0, 2.0]}},
    )
    model_conf = OmegaConf.create(
        {"tasks": [{"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True, "standardize_by_z": False}]}
    )

    add_weight_bins(model_conf, ds)

    assert list(model_conf.tasks[0].w_bins[0]) == pytest.approx([1.0, 2.0, 3.0, 4.0])
    # a single weight value gets the bins from it to one above it
    assert list(model_conf.tasks[0].w_bins[1]) == pytest.approx([2.0, 2.0 + 1 / 3, 2.0 + 2 / 3, 3.0])


def test_weight_bins_need_events_in_every_class(results_dir):
    """A class without MC events in any source has no quantiles, so its bins are undefined."""
    ds = _make_dataset_conf(["srcA"])
    _write_mc_pickle(
        results_dir,
        "srcA",
        get_hash_key(ds, to_hash=True),
        sum_w={0: 1.0},
        counts={0: 1},
        extra={"w_quantiles": {0: [1.0, 1.0]}},
    )
    model_conf = OmegaConf.create(
        {"tasks": [{"kind": "mean_weight_regression", "classes": ["c0", "c1"], "binned_mean": True}]}
    )

    with pytest.raises(ValueError, match="Class 'c1' has no MC events"):
        add_weight_bins(model_conf, ds)


def test_weight_bins_need_the_quantiles_in_the_pickle(results_dir):
    """A pickle written before `seesawml weights --mc` saved `w_quantiles` raises."""
    ds = _make_dataset_conf(["srcA"])
    _write_mc_pickle(results_dir, "srcA", get_hash_key(ds, to_hash=True), sum_w={0: 1.0}, counts={0: 1})
    model_conf = OmegaConf.create({"tasks": [{"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True}]})

    with pytest.raises(ValueError, match="missing w_quantiles"):
        add_weight_bins(model_conf, ds)


def test_equidistant_weight_bins_span_the_targets_of_all_sources(results_dir):
    """`w_bin_spacing: equidistant` spaces the bins evenly from the smallest to the largest target of all sources."""
    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    # srcA: Z_0 = 1, Z_1 = 1e-6 ; srcB: Z_0 = 0.5
    _write_mc_pickle(
        results_dir,
        "srcA",
        hk,
        sum_w={0: 10.0, 1: 1e-5},
        counts={0: 10, 1: 10},
        extra={"w_quantiles": {0: [-2.0, 0.0, 5.0], 1: [-3e-6, 1e-6, 4e-6]}},
    )
    _write_mc_pickle(
        results_dir, "srcB", hk, sum_w={0: 5.0}, counts={0: 10}, extra={"w_quantiles": {0: [-1.0, 1.0, 20.0]}}
    )
    task = {"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True, "w_bin_spacing": "equidistant"}
    model_conf = OmegaConf.create({"tasks": [task]})

    add_weight_bins(model_conf, ds)

    # W / Z: class 0 spans [-2, 40] over both sources, class 1 spans [-3, 4]
    assert list(model_conf.tasks[0].w_bins[0]) == pytest.approx([-2.0, 19.0, 40.0])
    assert list(model_conf.tasks[0].w_bins[1]) == pytest.approx([-3.0, 0.5, 4.0])


def test_weight_bins_of_a_saved_config_are_kept(results_dir):
    """The saved config of a checkpoint holds `w_bins`, the pre-pass keeps them and needs no pickles."""
    ds = _make_dataset_conf(["srcA"])  # no MC pickle
    task = {"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True, "w_bins": [[0.0, 1.0], [0.0, 2.0]]}
    model_conf = OmegaConf.create({"tasks": [task]})

    add_weight_bins(model_conf, ds)

    assert list(model_conf.tasks[0].w_bins[1]) == [0.0, 2.0]


@pytest.mark.parametrize("spacing", ["quantile", "equidistant"])
def test_weight_bins_of_a_constant_weight_in_two_sources_build_the_head(results_dir, spacing: str):
    """A class with one weight in each source has `W / Z_sk = 1` up to rounding. The pooled values are then closer
    than float32 can tell apart, and the class gets the bins of a single value."""
    from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask

    ds = _make_dataset_conf(["srcA", "srcB"])
    hk = get_hash_key(ds, to_hash=True)
    # class 0 is constant in each source, sum_w / counts is off from the weight by a rounding error
    _write_mc_pickle(
        results_dir,
        "srcA",
        hk,
        sum_w={0: 0.0123 * 10 * (1.0 + 1e-7), 1: 10.0},
        counts={0: 10, 1: 10},
        extra={"w_quantiles": {0: [0.0123] * 4, 1: [-2.0, 0.0, 1.0, 5.0]}},
    )
    _write_mc_pickle(
        results_dir,
        "srcB",
        hk,
        sum_w={0: 0.0371 * 10 * (1.0 - 5e-8), 1: 10.0},
        counts={0: 10, 1: 10},
        extra={"w_quantiles": {0: [0.0371] * 4, 1: [-1.0, 0.5, 2.0, 9.0]}},
    )
    task = {"kind": "mean_weight_regression", "n_classes": 2, "binned_mean": True, "w_bin_spacing": spacing}
    model_conf = OmegaConf.create({"tasks": [task]})

    add_weight_bins(model_conf, ds)
    add_z_per_class(model_conf, ds)
    head = MeanWeightRegressionTask.from_config(model_conf.tasks[0])

    assert head.twohot_loss is not None
    assert head.twohot_loss.bins[0].tolist() == pytest.approx([1.0, 1.0 + 1 / 3, 1.0 + 2 / 3, 2.0], abs=1e-6)
    # the other class keeps its range
    assert head.twohot_loss.bins[1, [0, -1]].tolist() == pytest.approx([-2.0, 9.0])
