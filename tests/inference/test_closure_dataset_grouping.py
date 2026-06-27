"""Tests for closure `sample_datasets` group support.

`sample_datasets` maps a stack label to its constituent ROOT basenames. The
keep-filter (`keep_dataset_names`, passed to `analysis.initialize(keep_datasets=)`)
must keep the union of the VALUES, so grouped entries like
`VV: [diboson, multiboson]` survive the event loop and get summed under the label
by f9columnar's DatasetHandler. After the loop is initialized with that keep-set,
`ClosureJob.warn_missing_group_members` must warn loudly when a group member was never
discovered - DatasetHandler silently drops incomplete groups.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from seesawml.inference.closure import ClosureJob, keep_dataset_names


class _DS(SimpleNamespace):
    pass


def _analysis(mc_names: list[str], data_names: list[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        event_loop=SimpleNamespace(
            mc_datasets=[_DS(name=n) for n in mc_names],
            data_datasets=[_DS(name=n) for n in data_names] if data_names is not None else None,
        )
    )


# --- _keep_dataset_names: the keep-set handed to analysis.initialize(keep_datasets=) ---


def test_grouped_entry_keeps_all_constituents() -> None:
    keep = keep_dataset_names({"VV": ["diboson", "multiboson"], "ttH_cc": ["ttH_cc"]})
    assert keep == {"diboson", "multiboson", "ttH_cc"}


def test_one_to_one_behavior_unchanged() -> None:
    keep = keep_dataset_names({"ttH_cc": ["ttH_cc"], "ttH_bb": ["ttH_bb"]})
    assert keep == {"ttH_cc", "ttH_bb"}


def test_group_label_alone_does_not_match_files() -> None:
    """The label is NOT a basename: only the listed members are kept."""
    keep = keep_dataset_names({"VV": ["diboson", "multiboson"]})
    assert keep == {"diboson", "multiboson"}
    assert keep is not None and "VV" not in keep


def test_none_sample_datasets_keeps_everything() -> None:
    """No sample_datasets -> no keep-filter (None), so initialize keeps all datasets."""
    assert keep_dataset_names(None) is None


# --- ClosureJob.warn_missing_group_members: loud warning for groups DatasetHandler will drop ---
# Called AFTER initialize(keep_datasets=...), so event_loop holds discovered ∩ members:
# a requested member absent from the kept datasets was never discovered.


def test_missing_group_member_warns(caplog: pytest.LogCaptureFixture) -> None:
    """DatasetHandler silently drops a group missing ANY member - the check
    must surface that before hours of inference produce empty plots."""
    analysis = _analysis(["diboson", "ttH_cc"])  # multiboson never discovered

    with caplog.at_level(logging.WARNING):
        ClosureJob.warn_missing_group_members(analysis, {"VV": ["diboson", "multiboson"], "ttH_cc": ["ttH_cc"]})

    assert any("multiboson" in r.message and "not discovered" in r.message for r in caplog.records)


def test_complete_groups_do_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    analysis = _analysis(["diboson", "multiboson"])

    with caplog.at_level(logging.WARNING):
        ClosureJob.warn_missing_group_members(analysis, {"VV": ["diboson", "multiboson"]})

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_none_sample_datasets_is_noop(caplog: pytest.LogCaptureFixture) -> None:
    analysis = _analysis(["a", "b"])

    with caplog.at_level(logging.WARNING):
        ClosureJob.warn_missing_group_members(analysis, None)

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
