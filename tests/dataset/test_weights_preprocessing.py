from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dill
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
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


def _source(name: str, source_id: int = 0) -> Any:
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
    n_w_quantile_bins: int | None = None,
) -> None:
    weights_calc: dict[str, Any] = {"labels": ["signal", "background"], "class": do_class, "mc": do_mc}
    if n_w_quantile_bins is not None:
        weights_calc["n_w_quantile_bins"] = n_w_quantile_bins

    dataset_config = OmegaConf.create({"sources": [{"name": source.name}], "weights_calc": weights_calc})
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


def test_singleton_quantiles_are_the_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_progress(monkeypatch)
    source = _source("singleton")
    builder: Any = _Builder({"singleton": [_batch([1], [-7.5])]})

    digests = weights_module._accumulate_per_source(source, builder).w_digests

    assert weights_module.calculate_w_quantiles(digests, 2) == {1: [-7.5, -7.5]}


def test_the_quantiles_split_the_weights_evenly(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_progress(monkeypatch)
    event_weights = np.random.default_rng(0).exponential(size=20_000)
    builder: Any = _Builder({"sample": [_batch([0] * len(event_weights), event_weights.tolist())]})

    digests = weights_module._accumulate_per_source(_source("sample"), builder).w_digests
    quantiles = weights_module.calculate_w_quantiles(digests, 65)[0]

    share = np.histogram(event_weights, quantiles)[0] / len(event_weights)
    np.testing.assert_allclose(share, 1 / 64, rtol=0.1)


def test_digest_combines_batches_and_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_progress(monkeypatch)
    first = _source("first")
    second = _source("second")
    builder: Any = _Builder(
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
    assert pooled["counts"] == {0: 4, 1: 1}
    assert pooled["w_digests"][0].weight == 4
    # the signed w of both sources: class 0 is [1, -5, 3, -7], class 1 is [2]
    assert weights_module.calculate_w_quantiles(pooled["w_digests"], 2) == {0: [-7.0, 3.0], 1: [2.0, 2.0]}


def test_mc_pickle_persists_schema_and_label_mapping(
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
        "w_quantiles",
    }
    assert payload["counts"] == {0: 2, 1: 2}
    # 64 quantiles of w by default, from the minimum to the maximum
    assert len(payload["w_quantiles"][0]) == 64
    assert (payload["w_quantiles"][0][0], payload["w_quantiles"][0][-1]) == (-1.0, 3.0)
    assert (payload["w_quantiles"][1][0], payload["w_quantiles"][1][-1]) == (10.0, 20.0)
    assert payload["inverse_labels"] == {0: "signal", 1: "background"}
    assert payload["w_quantiles"].keys() == payload["inverse_labels"].keys()


def test_mc_pickle_has_n_w_quantile_bins_quantiles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _run_weights(
        monkeypatch,
        tmp_path,
        source=_source("sample"),
        batches=[_batch([0, 0, 0, 1], [-1.0, 1.0, 3.0, 10.0])],
        do_class=False,
        do_mc=True,
        n_w_quantile_bins=3,
    )

    with (tmp_path / "mc_class_weights" / "sample_fixture.p").open("rb") as stream:
        payload = dill.load(stream)

    assert payload["w_quantiles"] == {0: [-1.0, 1.0, 3.0], 1: [10.0, 10.0, 10.0]}


def test_n_w_quantile_bins_must_be_at_least_two(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n_w_quantile_bins is 1, it must be at least 2"):
        _run_weights(
            monkeypatch,
            tmp_path,
            source=_source("sample"),
            batches=[_batch([0], [1.0])],
            do_class=False,
            do_mc=True,
            n_w_quantile_bins=1,
        )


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
