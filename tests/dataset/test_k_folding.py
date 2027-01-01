import argparse
import importlib

import pytest
from omegaconf import OmegaConf
from seesawml.utils.k_folding import _PRELOAD, KFolding, KFoldingManager, parse_folds, per_fold


def _dataset_config(**k_folding):
    """A config with one ROOT source that folds on the event number."""
    return OmegaConf.create(
        {
            "k_folding": k_folding,
            "sources": [
                {
                    "name": "root_src",
                    "data": {"reader": "root", "paths": ["a.root"]},
                    "processors": {
                        "start_graph": {
                            "chain": ["CheckpointProcessor", "StageSplitProcessor"],
                            "StageSplitProcessor": {
                                "branch": "eventNumber",
                                "divisor": 10,
                                "splits": {"train": [2, 3], "val": [0], "test": [1]},
                            },
                        }
                    },
                }
            ],
        }
    )


def _pile_config(**k_folding):
    """A config with one piles source that reads the fold directories of a converted dataset."""
    return OmegaConf.create(
        {
            "k_folding": k_folding,
            "sources": [{"name": "pile_src", "data": {"reader": "piles", "folds_path": "/data/piles/2L"}}],
        }
    )


def _experiment_config():
    return OmegaConf.create({"limit_val_batches": None})


def test_the_held_out_fold_is_the_current_one():
    folding = KFolding(current_fold=0, n_folds=10)

    assert folding.splits() == {"train": [2, 3, 4, 5, 6, 7, 8, 9], "val": [1], "test": [0]}


def test_the_validation_fold_wraps_around_the_last_fold():
    folding = KFolding(current_fold=9, n_folds=10)

    assert folding.splits() == {"train": [1, 2, 3, 4, 5, 6, 7, 8], "val": [0], "test": [9]}


def test_skip_val_trains_on_the_validation_fold():
    folding = KFolding(current_fold=0, n_folds=10, skip_val=True)

    assert folding.splits() == {"train": [1, 2, 3, 4, 5, 6, 7, 8, 9], "test": [0]}


def test_two_folds_work_without_validation():
    folding = KFolding(current_fold=0, n_folds=2, skip_val=True)

    assert folding.splits() == {"train": [1], "test": [0]}


@pytest.mark.parametrize("current_fold", list(range(10)))
def test_every_fold_belongs_to_exactly_one_stage(current_fold):
    """`StageSplitProcessor` rejects a residue that no stage claims, or one that two claim."""
    folding = KFolding(current_fold=current_fold, n_folds=10)

    claimed = []
    for folds in folding.splits().values():
        claimed.extend(folds)

    assert sorted(claimed) == list(range(10))


def test_a_fold_out_of_range_raises():
    with pytest.raises(ValueError, match="the folds are 0 to 9"):
        KFolding(current_fold=10, n_folds=10)


def test_one_fold_raises():
    with pytest.raises(ValueError, match="2 or more"):
        KFolding(current_fold=0, n_folds=1)


def test_two_folds_with_validation_leave_nothing_to_train_on():
    with pytest.raises(ValueError, match="skip_val"):
        KFolding(current_fold=0, n_folds=2)


def test_from_config_reads_the_block():
    folding = KFolding.from_config(_dataset_config(current_fold=3, n_folds=10))

    assert folding == KFolding(current_fold=3, n_folds=10, skip_val=False)


def test_from_config_without_a_block_gives_none():
    assert KFolding.from_config(OmegaConf.create({"sources": []})) is None


def test_from_config_rejects_an_unknown_key():
    with pytest.raises(ValueError, match="unknown key"):
        KFolding.from_config(_dataset_config(current_fold=0, n_folds=10, folds=10))


def test_from_config_needs_n_folds():
    with pytest.raises(ValueError, match="needs n_folds"):
        KFolding.from_config(_dataset_config(current_fold=0))


def test_the_stage_split_processor_takes_the_folds():
    cfg = _dataset_config(current_fold=3, n_folds=10)

    KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())

    block = cfg.sources[0].processors.start_graph.StageSplitProcessor
    assert block.divisor == 10
    assert OmegaConf.to_container(block.splits) == {"train": [0, 1, 2, 5, 6, 7, 8, 9], "val": [4], "test": [3]}
    # the branch the config chose is the events' own identifier, the fold does not touch it
    assert block.branch == "eventNumber"


def test_a_prefixed_stage_split_processor_is_found_too():
    cfg = _dataset_config(current_fold=0, n_folds=5)
    subgraph = cfg.sources[0].processors.start_graph
    subgraph.chain = ["CheckpointProcessor", "sig_StageSplitProcessor"]
    subgraph.sig_StageSplitProcessor = {"branch": "eventNumber"}
    del subgraph.StageSplitProcessor

    KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())

    assert subgraph.sig_StageSplitProcessor.divisor == 5


def test_skip_val_switches_validation_off():
    cfg = _dataset_config(current_fold=0, n_folds=10, skip_val=True)
    experiment_config = _experiment_config()

    KFoldingManager.from_config(cfg).apply(cfg, experiment_config)

    assert experiment_config.limit_val_batches == 0
    assert "val" not in cfg.sources[0].processors.start_graph.StageSplitProcessor.splits


def test_folds_path_becomes_the_stage_paths():
    cfg = _pile_config(current_fold=1, n_folds=4)

    KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())

    stage_paths = OmegaConf.to_container(cfg.sources[0].data.stage_paths)
    assert stage_paths == {
        "train": ["/data/piles/2L/fold_0/p*.hdf5", "/data/piles/2L/fold_3/p*.hdf5"],
        "val": ["/data/piles/2L/fold_2/p*.hdf5"],
        "test": ["/data/piles/2L/fold_1/p*.hdf5"],
    }


def test_folds_path_with_the_fold_in_the_file_names():
    """The files of a rucio dataset lie in one directory, with the fold in their names."""
    cfg = _pile_config(current_fold=1, n_folds=4)
    cfg.sources[0].data.folds_path = "ttHcc.v4.r1.2L.fold_{fold}.p*.hdf5"

    KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())

    assert "folds_path" not in cfg.sources[0].data
    assert OmegaConf.to_container(cfg.sources[0].data.stage_paths) == {
        "train": ["ttHcc.v4.r1.2L.fold_0.p*.hdf5", "ttHcc.v4.r1.2L.fold_3.p*.hdf5"],
        "val": ["ttHcc.v4.r1.2L.fold_2.p*.hdf5"],
        "test": ["ttHcc.v4.r1.2L.fold_1.p*.hdf5"],
    }


def test_folds_path_is_removed_once_it_is_expanded():
    """A leftover key of a `data` block reaches the torch DataLoader, which has no `folds_path`."""
    cfg = _pile_config(current_fold=0, n_folds=3)

    KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())

    assert "folds_path" not in cfg.sources[0].data


def test_folds_path_and_paths_together_raise():
    cfg = _pile_config(current_fold=0, n_folds=3)
    cfg.sources[0].data.paths = ["p0.hdf5"]

    with pytest.raises(ValueError, match=r"replaces data.paths"):
        KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())


def test_stage_split_piles_cannot_hold_folds():
    """Every fold numbers its piles from p0, and the pile selection reads only that number."""
    cfg = _pile_config(current_fold=0, n_folds=3)
    del cfg.sources[0].data.folds_path
    cfg.sources[0].data.paths = ["p*.hdf5"]
    cfg.sources[0].data.stage_split_piles = {"train": 8, "val": 2}

    with pytest.raises(ValueError, match="folds_path"):
        KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())


def test_a_source_that_splits_nothing_raises():
    cfg = _dataset_config(current_fold=0, n_folds=3)
    del cfg.sources[0].processors

    with pytest.raises(ValueError, match=r"StageSplitProcessor or data.folds_path"):
        KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())


def test_a_source_that_already_splits_by_path_needs_no_processor():
    cfg = _dataset_config(current_fold=0, n_folds=3)
    del cfg.sources[0].processors
    del cfg.sources[0].data.paths
    cfg.sources[0].data.stage_paths = {"train": ["t.root"], "val": ["v.root"], "test": ["e.root"]}

    KFoldingManager.from_config(cfg).apply(cfg, _experiment_config())

    assert OmegaConf.to_container(cfg.sources[0].data.stage_paths.train) == ["t.root"]


def test_from_config_without_a_block_gives_no_manager():
    assert KFoldingManager.from_config(OmegaConf.create({"sources": []})) is None


class TestPerFold:
    """`per_fold` runs a preprocessing command once for each fold, so every fold gets its own files."""

    @staticmethod
    def _counting_run():
        seen = []

        @per_fold
        def run(cfg, args):
            block = cfg.dataset_config.get("k_folding", None)
            seen.append(None if block is None else block.current_fold)

        return run, seen

    @staticmethod
    def _cfg(**k_folding):
        dataset_config = {"name": "ds", "sources": [{"name": "s0", "data": {"key": "t"}}]}
        if k_folding:
            dataset_config["k_folding"] = k_folding

        return OmegaConf.create({"dataset_config": dataset_config})

    def test_without_a_block_the_command_runs_once(self):
        run, seen = self._counting_run()

        run(self._cfg(), argparse.Namespace())

        assert seen == [None]

    def test_every_fold_is_run(self):
        run, seen = self._counting_run()

        run(self._cfg(current_fold=0, n_folds=5), argparse.Namespace(folds=None))

        assert seen == [0, 1, 2, 3, 4]

    def test_folds_narrows_the_rotation(self):
        run, seen = self._counting_run()

        run(self._cfg(current_fold=0, n_folds=5), argparse.Namespace(folds="3,1"))

        assert seen == [3, 1]

    def test_the_caller_config_is_left_alone(self):
        """Each fold gets a copy, so the config the command was given still names its own fold."""
        run, _ = self._counting_run()
        cfg = self._cfg(current_fold=2, n_folds=5)

        run(cfg, argparse.Namespace(folds=None))

        assert cfg.dataset_config.k_folding.current_fold == 2

    def test_a_fold_out_of_range_raises(self):
        run, _ = self._counting_run()

        with pytest.raises(ValueError, match="the folds are 0 to 4"):
            run(self._cfg(current_fold=0, n_folds=5), argparse.Namespace(folds="7"))

    def test_an_empty_folds_value_raises(self):
        run, _ = self._counting_run()

        with pytest.raises(ValueError, match="no fold"):
            run(self._cfg(current_fold=0, n_folds=5), argparse.Namespace(folds=","))


def test_the_preloaded_modules_exist():
    """The fork server skips a module that it cannot import without a word, and every process then imports it."""
    for name in _PRELOAD:
        importlib.import_module(name)


def test_parse_folds_without_a_value_gives_every_fold():
    assert parse_folds(None, 4) == [0, 1, 2, 3]


def test_parse_folds_drops_repeats_and_keeps_the_order_given():
    assert parse_folds("3, 1,3", 5) == [3, 1]
