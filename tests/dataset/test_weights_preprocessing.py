from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dill
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from pytdigest import TDigest

from seesawml.preprocessing import weights as weights_module
from seesawml.utils.constants import METADATA_MODALITY


class _Progress:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def add_task(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def update(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _Builder:
    def __init__(self, batches: dict[str, list[tuple[dict[str, Any], None]]]) -> None:
        self.batches = batches

    def build_source_dataloader(self, source: Any) -> list[tuple[dict[str, Any], None]]:
        return self.batches[source.name]


def _source(name: str, source_id: int = 0) -> SimpleNamespace:
    return SimpleNamespace(name=name, source_id=source_id)


def _batch(labels: list[int], event_weights: list[float]) -> tuple[dict[str, Any], None]:
    metadata = {
        "y": torch.tensor(labels, dtype=torch.long),
        "w": torch.tensor(event_weights, dtype=torch.float32),
    }
    return {METADATA_MODALITY: (None, metadata)}, None


def _disable_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weights_module, "get_batch_progress", _Progress)


def _run_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    source: Any,
    batches: list[tuple[dict[str, Any], None]],
    do_class: bool,
    do_mc: bool,
) -> None:
    dataset_config = OmegaConf.create(
        {
            "sources": [{"name": source.name}],
            "weights_calc": {
                "labels": ["signal", "background"],
                "class": do_class,
                "mc": do_mc,
            },
        }
    )
    config = SimpleNamespace(dataset_config=dataset_config, setup_dirs=lambda verbose=False: None)
    sources_config = SimpleNamespace(sources=[source])
    builder = _Builder({source.name: batches})

    monkeypatch.setattr(
        weights_module,
        "Configuration",
        SimpleNamespace(from_omegaconf=lambda _cfg: config),
    )
    monkeypatch.setattr(
        weights_module,
        "SourcesConfigBuilder",
        SimpleNamespace(from_config=lambda _cfg: SimpleNamespace(build=lambda: sources_config)),
    )
    monkeypatch.setattr(weights_module, "apply_preprocessing_overrides", lambda *_args: None)
    monkeypatch.setattr(weights_module, "get_hash_key", lambda *_args, **_kwargs: "fixture")
    monkeypatch.setattr(weights_module, "ensure_processors_registered", lambda: None)
    monkeypatch.setattr(weights_module, "StaticCombinedSourcesBuilder", lambda **_kwargs: builder)
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))
    _disable_progress(monkeypatch)

    args = Namespace(class_weights=False, mc_weights=False, merge_source_ids=False)
    weights_module._weights_run(OmegaConf.create({}), args)


def test_singleton_median_is_absolute_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_progress(monkeypatch)
    source = _source("singleton")
    builder = _Builder({"singleton": [_batch([1], [-7.5])]})

    *_, digests = weights_module._accumulate_per_source(source, builder)

    assert weights_module.calculate_median_abs_w(digests, {1: "background"}) == {1: 7.5}


def test_digest_combines_batches_and_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_progress(monkeypatch)
    first = _source("first")
    second = _source("second")
    builder = _Builder(
        {
            "first": [
                _batch([0, 0], [1.0, -5.0]),
                _batch([0], [3.0]),
            ],
            "second": [_batch([0, 1], [-7.0, 2.0])],
        }
    )

    pooled = weights_module._accumulate_per_group([first, second], builder)

    assert pooled is not None
    expected = TDigest()
    expected.update(np.array([1.0, 5.0, 3.0, 7.0]))
    medians = weights_module.calculate_median_abs_w(pooled["digests"], {0: "signal", 1: "background"})
    assert pooled["counts"] == {0: 4, 1: 1}
    assert pooled["digests"][0].weight == 4
    assert medians == {
        0: pytest.approx(float(expected.inverse_cdf(0.5))),
        1: pytest.approx(2.0),
    }


def test_mc_pickle_persists_median_schema_and_label_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = _source("sample")
    _run_weights(
        monkeypatch,
        tmp_path,
        source=source,
        batches=[
            _batch([0, 1], [-1.0, 10.0]),
            _batch([0, 1], [3.0, 20.0]),
        ],
        do_class=False,
        do_mc=True,
    )

    output_path = tmp_path / "mc_class_weights" / "sample_fixture.p"
    with output_path.open("rb") as stream:
        payload = dill.load(stream)

    assert set(payload) == {
        "sum_w",
        "sum_w2",
        "total_w",
        "counts",
        "inverse_labels",
        "normalization",
        "median_abs_w",
    }
    assert payload["counts"] == {0: 2, 1: 2}
    assert payload["inverse_labels"] == {0: "signal", 1: "background"}
    assert payload["median_abs_w"] == {0: pytest.approx(2.0), 1: pytest.approx(15.0)}
    assert payload["median_abs_w"].keys() == payload["inverse_labels"].keys()


def test_class_only_run_does_not_construct_tdigest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _ForbiddenTDigest:
        def __init__(self) -> None:
            raise AssertionError("class-only preprocessing must not construct TDigest")

    monkeypatch.setattr(weights_module, "TDigest", _ForbiddenTDigest)
    source = _source("sample")
    _run_weights(
        monkeypatch,
        tmp_path,
        source=source,
        batches=[_batch([0, 1], [1.0, 2.0])],
        do_class=True,
        do_mc=False,
    )

    output_path = tmp_path / "class_weights" / "sample_fixture.p"
    with output_path.open("rb") as stream:
        payload = dill.load(stream)

    assert payload == {
        "counts": {0: 1, 1: 1},
        "inverse_labels": {0: "signal", 1: "background"},
    }
    assert not (tmp_path / "mc_class_weights").exists()
