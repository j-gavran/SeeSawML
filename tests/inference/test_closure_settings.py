"""Tests for the closure config consolidation (`ClosureSettings`) and per-job derivation
(`ClosureJob`).

`ClosureSettings.from_cfg` is the single parse + validate point for everything under
`inference_config` that needs no trained model - it is shared by the full run and the
`--plot-only` path. `ClosureJob` derives the per-(stage, source) state (stage-overridden
processors, plot kwargs, output subdir) from those settings. Neither touches the backbone,
so both are unit-testable from a hand-built OmegaConf config.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
from omegaconf import OmegaConf

from seesawml.configuration import Configuration
from seesawml.inference.closure import ClosureJob, ClosureModel, ClosureSettings


def _config(run_name: str = "testrun") -> Configuration:
    """Stand-in for `Configuration`; `from_cfg` only reads `experiment_config.run_name`."""
    return cast(Configuration, SimpleNamespace(experiment_config=SimpleNamespace(run_name=run_name)))


def _make_cfg(
    *,
    source_name: str | list[str] = "2L_Run2",
    stage: str | list[str] | None = "test",
    plot_signals: list[str] | None = ["ttH_cc"],
    per_signal_plots: bool = False,
    combine_sources: bool | None = None,
    source_labels: dict | None = None,
):
    names = [source_name] if isinstance(source_name, str) else list(source_name)

    inference_config: dict = {
        "source_name": source_name,
        "task": "classification",
        "num_classes": None,
        "weight_field": "eventWeight",
        "extra_branches": ["eventModulo"],
        "sample_datasets": {"ttH_cc": ["ttH_cc"], "EWK": ["Wjets", "Zjets"]},
        "plot_sb": True,
        "plot_z": True,
        "z_mode": "per_bin",
        "apply_z_scale": True,
        "neff_threshold": 10.0,
        "sb_threshold": 2.0,
        "com": 13.0,
        "per_signal_plots": per_signal_plots,
        # StageSplitProcessor.stage is overridden per (stage) job, so a fixed valid scalar is fine
        "processors": {
            "start_graph": {
                "chain": ["StageSplitProcessor"],
                "StageSplitProcessor": {
                    "stage": "test",
                    "branch": "eventModulo",
                    "divisor": 10,
                    "splits": {"train": [2, 3, 4, 5, 6, 7, 8, 9], "val": [0], "test": [1]},
                },
            }
        },
        "plotting_config": {
            "entropy": {
                "var_name": "entropy",
                "hist_bins": 50,
                "hist_range": [0, 3],
                "xlabel": "E",
                "ylabel": "Events",
            },
            "plain_var": {"var_name": "plain_var", "hist_bins": 10, "hist_range": [0, 1]},
        },
    }
    if stage is not None:
        inference_config["stage"] = stage
    if plot_signals is not None:
        inference_config["plot_signals"] = list(plot_signals)
    if combine_sources is not None:
        inference_config["combine_sources"] = combine_sources
    if source_labels is not None:
        inference_config["source_labels"] = source_labels

    sources = [{"name": n, "collate": {"layout": "padding", "sort_by_variable": {}}} for n in names]

    return OmegaConf.create(
        {
            "inference_config": inference_config,
            "dataset_config": {"sources": sources},
            "backbone_config": {"inference": {"source_name": names[0]}},
        }
    )


# --- ClosureSettings.from_cfg: the single parse + validate point ---


def test_from_cfg_parses_single_source() -> None:
    settings = ClosureSettings.from_cfg(_make_cfg(), _config("run42"))

    assert settings.source_names == ["2L_Run2"]
    assert settings.stage_entries == ["test"]
    assert settings.plot_signals == ["ttH_cc"]
    assert settings.sample_datasets == {"ttH_cc": ["ttH_cc"], "EWK": ["Wjets", "Zjets"]}
    assert settings.weight_field == "eventWeight"
    assert settings.extra_branches == ["eventModulo"]
    assert settings.run_name == "run42"

    assert not settings.multi_source
    assert not settings.multi_stage
    assert not settings.combine
    assert not settings.per_signal_plots

    # both plotting entries round-trip; `entropy` is a discriminant kind, `plain_var` is not
    assert set(settings.parsed_plot_configs) == {"entropy", "plain_var"}


@pytest.mark.parametrize(
    "key,value",
    [
        ("weight_correction", {"enabled": True, "weight_task": "weight_reg"}),
        ("focal_gamma", 2.0),
        ("focal_calibration", True),
    ],
)
def test_model_wrapper_overrides_reject_removed_composition_schema(key, value) -> None:
    """Closure-only keys may coexist, but stale wrapper keys must never be filtered away."""
    cfg = _make_cfg()
    cfg.inference_config[key] = value
    model = ClosureModel(
        backbone=cast(object, None),
        labels_dict=None,
        embedders_cfg={"evt": {"kind": "event", "fields": [{"name": "a"}]}},
        composer_max_tokens={},
    )

    with pytest.raises(ValueError, match=key):
        model.resolve_inference_cfg(cfg, "2L_Run2")


def test_from_cfg_single_string_source_becomes_list() -> None:
    settings = ClosureSettings.from_cfg(_make_cfg(source_name="0L_Run3"), _config())
    assert settings.source_names == ["0L_Run3"]


def test_from_cfg_multi_source_sets_combine() -> None:
    cfg = _make_cfg(
        source_name=["2L_Run2", "2L_Run3"],
        source_labels={"2L_Run2": {"com": 13.0}, "2L_Run3": {"com": 13.6}, "combined": {"com": 13.6}},
    )
    settings = ClosureSettings.from_cfg(cfg, _config())

    assert settings.source_names == ["2L_Run2", "2L_Run3"]
    assert settings.multi_source
    assert settings.combine  # multi_source and combine_sources default True


def test_from_cfg_multi_source_combine_disabled() -> None:
    cfg = _make_cfg(
        source_name=["2L_Run2", "2L_Run3"],
        combine_sources=False,
        source_labels={"2L_Run2": {"com": 13.0}, "2L_Run3": {"com": 13.6}},
    )
    settings = ClosureSettings.from_cfg(cfg, _config())
    assert settings.multi_source
    assert not settings.combine


def test_from_cfg_multi_stage_flag() -> None:
    settings = ClosureSettings.from_cfg(_make_cfg(stage=["val", "test"]), _config())
    assert settings.stage_entries == ["val", "test"]
    assert settings.multi_stage


def test_from_cfg_no_stage_keeps_none() -> None:
    settings = ClosureSettings.from_cfg(_make_cfg(stage=None), _config())
    assert settings.stage_entries is None
    assert not settings.multi_stage


def test_from_cfg_missing_plotting_config_raises() -> None:
    cfg = _make_cfg()
    del cfg.inference_config.plotting_config
    with pytest.raises(ValueError, match="plotting_config is required"):
        ClosureSettings.from_cfg(cfg, _config())


# --- ClosureJob: per-(stage, source) derivation ---


def test_job_overrides_stage_in_processors() -> None:
    cfg = _make_cfg(stage=["val", "test"])
    settings = ClosureSettings.from_cfg(cfg, _config())
    job = ClosureJob(cfg, settings, stage_entry="val", source_name="2L_Run2")

    assert job.stage_processors.start_graph.StageSplitProcessor.stage == "val"
    # the override is on a deep copy: the shared settings block is untouched
    assert settings.processors_block.start_graph.StageSplitProcessor.stage == "test"


def test_job_plot_kwargs_derive_stage_and_z_scale() -> None:
    cfg = _make_cfg(stage="test")
    settings = ClosureSettings.from_cfg(cfg, _config())
    job = ClosureJob(cfg, settings, stage_entry="test", source_name="2L_Run2")

    assert job.plot_kwargs["stage"] == "test"
    # z_scale = divisor / len(residues) = 10 / len([1]) = 10.0
    assert job.plot_kwargs["z_scale"] == 10.0
    assert job.plot_kwargs["plot_signals"] == ["ttH_cc"]


def test_job_save_subdir_single_stage() -> None:
    cfg = _make_cfg(stage="test")
    settings = ClosureSettings.from_cfg(cfg, _config("myrun"))
    job = ClosureJob(cfg, settings, stage_entry="test", source_name="2L_Run2")

    # single stage -> no stage suffix on the per-source dir
    assert job.save_subdir == "closure/myrun/2L_Run2"
    assert job.save_path is None  # set only once the analysis is built


def test_job_save_subdir_multi_stage_appends_stage() -> None:
    cfg = _make_cfg(stage=["val", "test"])
    settings = ClosureSettings.from_cfg(cfg, _config("myrun"))
    job = ClosureJob(cfg, settings, stage_entry="test", source_name="2L_Run2")

    assert job.save_subdir == "closure/myrun/2L_Run2_test"
