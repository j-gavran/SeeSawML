"""Tests for :class:`seesawml.models.embeddings.composer.Composer`.

`test_deep_sets.py` already exercises a full Composer through a model forward,
so the focus here is on Composer-specific behavior:

  * packing of the objects event by event, and errors for a batch it cannot pack
  * cls / register / side token wiring (shapes, modality IDs, slices)
  * `nn_scalers` per-source dispatch + error paths
  * flat-only path (no main embedders)
  * `is_flat_only` property
"""

from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch
import torch.nn as nn
from f9columnar.ml.collate import ModalitiesDict
from seesawml.models.embeddings.composer import Composer, ComposerAux, _build_composer
from seesawml.models.embeddings.config import FieldSpec
from seesawml.models.embeddings.embedders import AutoGate, EventEmbedder, GatedSum, ParticleEmbedder
from seesawml.training.batch import ModalityInputs, ModelInputs, model_inputs

from tests.models.test_particle_transformer_varlen import _lengths_to_culens, combined_layout

# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------


def _particle_fields(short: str) -> list[FieldSpec]:
    return [
        FieldSpec(name=f"{short}_pt", kind="continuous"),
        FieldSpec(name=f"{short}_eta", kind="continuous"),
        FieldSpec(name=f"{short}_phi", kind="continuous"),
        FieldSpec(name=f"{short}_mass", kind="continuous"),
    ]


def _make_composer(
    *,
    dim: int = 8,
    add_cls: bool = True,
    n_registers: int = 0,
    with_event: bool = False,
    nn_scalers: dict[str, nn.Module] | None = None,
) -> Composer:
    embedders: dict[str, nn.Module] = {
        "jets": ParticleEmbedder(fields=_particle_fields("jet"), dim=dim),
        "electrons": ParticleEmbedder(fields=_particle_fields("el"), dim=dim),
    }
    if with_event:
        embedders["events"] = EventEmbedder(fields=[FieldSpec(name="njets", kind="continuous")], dim=dim)

    return Composer(
        embedders=embedders,
        dim=dim,
        add_cls=add_cls,
        n_registers=n_registers,
        nn_scalers=nn_scalers,
    )


def _modality(lens: list[int], short: str) -> ModalityInputs:
    """Return random objects of one modality, `lens[b]` of them in event `b`."""
    t = sum(lens)
    columns = {
        f"{short}_pt": torch.rand(t),
        f"{short}_eta": torch.randn(t),
        f"{short}_phi": torch.rand(t) * 6 - 3,
        f"{short}_mass": torch.rand(t),
    }
    return ModalityInputs(columns, _lengths_to_culens(lens))


def _batch(jets: list[int], electrons: list[int] | None = None, **events: list[float]) -> ModelInputs:
    """Return a batch as the varlen collate packs it, from the number of objects per event and the event columns."""
    modalities = {"jets": _modality(jets, "jet")}
    if electrons is not None:
        modalities["electrons"] = _modality(electrons, "el")

    if events:
        modalities["events"] = ModalityInputs({name: torch.tensor(values) for name, values in events.items()})

    return ModelInputs(modalities, combined_layout(modalities))


# -----------------------------------------------------------------------------
# construction
# -----------------------------------------------------------------------------


def test_composer_requires_embedders() -> None:
    with pytest.raises(ValueError, match="at least one embedder"):
        Composer(embedders={}, dim=8)


def test_composer_modality_registry_in_yaml_order() -> None:
    """Modality IDs are assigned in dict insertion order (== yaml order)."""
    c = _make_composer(with_event=True)
    assert c.modality_registry == {"jets": 0, "electrons": 1, "events": 2}


def test_composer_separates_main_from_side_embedders() -> None:
    """`EventEmbedder.is_side_tokens=True` -> goes into `side_names`."""
    c = _make_composer(with_event=True)
    assert c.main_names == ["jets", "electrons"]
    assert c.side_names == ["events"]


def test_composer_cls_register_attributes() -> None:
    c = _make_composer(add_cls=True, n_registers=4)
    assert c.cls is not None
    assert c.cls.shape == (1, 1, 8)
    assert c.registers is not None
    assert c.registers.shape == (1, 4, 8)


def test_composer_no_cls_no_registers() -> None:
    c = _make_composer(add_cls=False, n_registers=0)
    assert c.cls is None
    assert c.registers is None


def test_composer_is_flat_only_property() -> None:
    side_only = Composer(
        embedders={"events": EventEmbedder(fields=[FieldSpec(name="njets", kind="continuous")], dim=4)},
        dim=4,
    )
    assert side_only.is_flat_only is True

    with_main = _make_composer()
    assert with_main.is_flat_only is False


def test_composer_too_many_modalities_raises() -> None:
    """The reserved CLS / REG slots start at 254 -> max 250 user modalities."""
    embedders = {
        f"mod_{i}": EventEmbedder(fields=[FieldSpec(name=f"x_{i}", kind="continuous")], dim=4) for i in range(251)
    }
    with pytest.raises(ValueError, match="Too many modalities"):
        Composer(embedders=embedders, dim=4)  # type: ignore[arg-type]


# -----------------------------------------------------------------------------
# forward - main stream
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("order", [["jets", "electrons"], ["electrons", "jets"]])
def test_main_stream_packs_the_objects_event_by_event(order: list[str]) -> None:
    """Each event holds the objects of the first modality of the batch, then those of the second."""
    c = _make_composer(add_cls=False).eval()
    lens = {"jets": [2, 0, 1, 3], "electrons": [1, 0, 0, 2]}
    shorts = {"jets": "jet", "electrons": "el"}
    modalities = {name: _modality(lens[name], shorts[name]) for name in order}

    out = c(ModelInputs(modalities, combined_layout(modalities)))

    tokens: list[torch.Tensor] = []
    ids: list[int] = []
    for b in range(4):
        for name in order:
            culens = modalities[name].cu_seqlens
            assert culens is not None
            embedded = c.embedders[name](modalities[name].columns)
            start, stop = culens[b : b + 2].tolist()
            tokens.append(embedded[start:stop])
            ids.extend([c.modality_registry[name]] * (stop - start))

    torch.testing.assert_close(out.tokens, torch.cat(tokens))
    assert out.modality_ids.tolist() == ids
    assert out.cu_seqlens.tolist() == [0, 3, 3, 4, 9]
    assert out.max_seqlen == 5
    assert out.batch_size == 4


def test_batch_without_objects_gives_an_empty_stream() -> None:
    c = _make_composer(add_cls=True).eval()
    out = c(_batch(jets=[0, 0], electrons=[0, 0]))
    assert out.tokens.shape == (0, 8)
    assert out.cu_seqlens.tolist() == [0, 0, 0]
    assert out.side.tokens.shape == (2, 1, 8)


def test_empty_batch() -> None:
    out = _make_composer(add_cls=False).eval()(_batch(jets=[], electrons=[]))
    assert out.tokens.shape == (0, 8)
    assert out.batch_size == 0


@pytest.mark.parametrize("unpacked", [["jets", "electrons"], ["electrons"]])
def test_objects_that_are_not_packed_raise(unpacked: list[str]) -> None:
    batch = _batch(jets=[2, 1], electrons=[1, 0])
    for name in unpacked:
        batch.modalities[name].cu_seqlens = None

    with pytest.raises(RuntimeError, match=f"modality '{unpacked[0]}' is not packed, set `layout: varlen`"):
        _make_composer(add_cls=False)(batch)


def test_batch_without_an_object_modality_raises() -> None:
    with pytest.raises(RuntimeError, match="no main-stream modalities"):
        _make_composer()(ModelInputs({"unknown": _modality([1, 1], "x")}))


def test_main_stream_requires_the_combined_layout() -> None:
    batch = replace(_batch(jets=[2, 1], electrons=[1, 0]), combined=None)
    with pytest.raises(RuntimeError, match="no combined layout, set `combine_varlen_objects: true`"):
        _make_composer(add_cls=False)(batch)


def test_combined_layout_of_other_modalities_raises() -> None:
    """The permutation must cover the objects of exactly the modalities in the batch."""
    batch = _batch(jets=[2, 1], electrons=[1, 0])
    assert batch.combined is not None
    layout = {f"combined_{f.name}": getattr(batch.combined, f.name) for f in fields(batch.combined)}
    jets = batch.modalities["jets"]
    assert jets.cu_seqlens is not None

    modalities: ModalitiesDict = {
        "jets": (jets.columns, {"cu_seqlens": jets.cu_seqlens}, {}),
        "metadata": ({}, layout, {}),
    }
    with pytest.raises(ValueError, match="source 'A' orders 4 objects, but its modalities have 3"):
        model_inputs(modalities, "A")


# -----------------------------------------------------------------------------
# forward - side tokens (cls, registers, event)
# -----------------------------------------------------------------------------


def test_side_cls_present_when_add_cls() -> None:
    c = _make_composer(add_cls=True, n_registers=0)
    c.eval()
    out = c(_batch(jets=[3, 2], electrons=[1, 0]))
    assert out.side is not None
    assert "cls" in out.side.slices
    # CLS row is 1 wide, modality_id == 255 (CLS_ID)
    s, e = out.side.slices["cls"]
    assert e - s == 1
    assert (out.side.modality_ids[:, s:e] == Composer.CLS_ID).all()


def test_side_registers_and_cls_order() -> None:
    """Registers come BEFORE cls in the side stream slicing."""
    c = _make_composer(add_cls=True, n_registers=2)
    c.eval()
    out = c(_batch(jets=[3, 2], electrons=[1, 0]))
    assert out.side is not None
    reg_s, reg_e = out.side.slices["registers"]
    cls_s, _cls_e = out.side.slices["cls"]
    assert reg_e <= cls_s  # registers end before cls starts
    assert reg_e - reg_s == 2
    assert (out.side.modality_ids[:, reg_s:reg_e] == Composer.REG_ID).all()


def test_side_event_embedder_appended_after_cls() -> None:
    c = _make_composer(add_cls=True, n_registers=1, with_event=True)
    c.eval()
    out = c(_batch(jets=[3, 2], electrons=[1, 0], njets=[3.0, 5.0]))
    assert out.side is not None
    # slices: registers (0:1), cls (1:2), events (2:3)
    assert out.side.slices["registers"] == (0, 1)
    assert out.side.slices["cls"] == (1, 2)
    assert "events" in out.side.slices
    es, ee = out.side.slices["events"]
    assert ee - es == 1
    # event tokens have modality_id == 2 (third in yaml order)
    assert (out.side.modality_ids[:, es:ee] == 2).all()


def test_side_is_none_when_no_side_anything() -> None:
    c = _make_composer(add_cls=False, n_registers=0)
    c.eval()
    out = c(_batch(jets=[3, 2], electrons=[1, 0]))
    assert out.side is None


# -----------------------------------------------------------------------------
# nn_scalers dispatch
# -----------------------------------------------------------------------------


class _IdentityScaler(nn.Module):
    """Mock scaler that just records its activations and returns the batch."""

    def __init__(self, name: str, log: list[str]) -> None:
        super().__init__()
        self.name = name
        self.log = log

    def forward(self, batch: ModelInputs) -> ModelInputs:
        self.log.append(self.name)
        return batch


def test_nn_scalers_require_source_name() -> None:
    log: list[str] = []
    c = _make_composer(nn_scalers={"ttH": _IdentityScaler("ttH", log)})
    with pytest.raises(ValueError, match="per-source nn_scalers"):
        c(_batch(jets=[2], electrons=[1]))


def test_nn_scalers_unknown_source_raises_with_known_list() -> None:
    log: list[str] = []
    c = _make_composer(nn_scalers={"ttH": _IdentityScaler("ttH", log), "tt": _IdentityScaler("tt", log)})
    with pytest.raises(KeyError, match="ttH"):
        c(replace(_batch(jets=[2], electrons=[1]), source_name="not_a_source"))


def test_nn_scalers_only_active_source_runs() -> None:
    """Per-source scaler dispatch: only the requested source's scaler is invoked."""
    log: list[str] = []
    c = _make_composer(nn_scalers={"ttH": _IdentityScaler("ttH", log), "tt": _IdentityScaler("tt", log)})
    c.eval()
    batch = _batch(jets=[2], electrons=[1])
    _ = c(replace(batch, source_name="ttH"))
    assert log == ["ttH"]
    _ = c(replace(batch, source_name="tt"))
    assert log == ["ttH", "tt"]


def test_no_nn_scalers_means_source_name_optional() -> None:
    c = _make_composer(nn_scalers=None)
    c.eval()
    _ = c(_batch(jets=[2], electrons=[1]))


# -----------------------------------------------------------------------------
# flat-only path
# -----------------------------------------------------------------------------


def test_flat_only_path_empty_main_stream() -> None:
    """A composer with only side embedders emits a main stream of `B` events without
    tokens and routes the side tokens normally."""
    side_only = Composer(
        embedders={"events": EventEmbedder(fields=[FieldSpec(name="njets", kind="continuous")], dim=4)},
        dim=4,
        add_cls=True,
    )
    side_only.eval()
    out = side_only(ModelInputs({"events": ModalityInputs({"njets": torch.tensor([1.0, 2.0, 3.0])})}))
    assert out.tokens.shape == (0, 4)
    assert out.cu_seqlens.tolist() == [0, 0, 0, 0]
    assert out.max_seqlen == 0
    assert out.side is not None
    # side has 1 cls + 1 event token
    assert out.side.tokens.shape == (3, 2, 4)


def test_flat_only_empty_batch_raises() -> None:
    """A flat-only composer needs at least one side modality in the batch to
    derive `B` from."""
    side_only = Composer(
        embedders={"events": EventEmbedder(fields=[FieldSpec(name="njets", kind="continuous")], dim=4)},
        dim=4,
    )
    with pytest.raises(RuntimeError, match="no side modalities"):
        side_only(ModelInputs({}))


# -----------------------------------------------------------------------------
# projection logic
# -----------------------------------------------------------------------------


def test_projection_identity_when_dims_match() -> None:
    """Embedders whose `out_dim == dim` get `nn.Identity` for projection."""
    c = _make_composer()
    assert isinstance(c.projections["jets"], nn.Identity)
    assert isinstance(c.projections["electrons"], nn.Identity)


def test_projection_linear_when_dims_mismatch() -> None:
    """When an embedder's out_dim != composer dim, a Linear is inserted."""

    class _OddDimEmb(nn.Module):
        is_side_tokens = False
        out_dim = 5

        def __init__(self) -> None:
            super().__init__()

    embedders = {
        "weird": _OddDimEmb(),
        "jets": ParticleEmbedder(fields=_particle_fields("jet"), dim=8),
    }
    c = Composer(embedders=embedders, dim=8, add_cls=False)
    assert isinstance(c.projections["weird"], nn.Linear)
    assert c.projections["weird"].in_features == 5
    assert c.projections["weird"].out_features == 8


# -----------------------------------------------------------------------------
# ComposerAux dataclass
# -----------------------------------------------------------------------------


def test_composer_aux_defaults() -> None:
    aux = ComposerAux()
    assert aux.per_source_cards == {}
    assert aux.nn_scalers == {}
    assert aux.per_source_bins == {}


def test_composer_aux_round_trip_carries_state() -> None:
    aux = ComposerAux(
        per_source_cards={"ttH": {"jets": {"flavor": 5}}},
        nn_scalers={},
        per_source_bins={},
    )
    assert aux.per_source_cards["ttH"]["jets"]["flavor"] == 5


# -----------------------------------------------------------------------------
# side token values and order
# -----------------------------------------------------------------------------


def test_cls_broadcasts_to_batch() -> None:
    """The cls parameter is `(1, 1, D)` and should broadcast to `(B, 1, D)` in side."""
    c = _make_composer(add_cls=True, n_registers=0)
    c.eval()
    B = 5
    out = c(_batch(jets=[3] * B, electrons=[1] * B))
    assert out.side is not None
    cls_s, cls_e = out.side.slices["cls"]
    # each event sees the same cls vector
    cls_per_event = out.side.tokens[:, cls_s:cls_e]
    for b in range(1, B):
        torch.testing.assert_close(cls_per_event[b], cls_per_event[0])


def test_composer_no_nn_scalers_source_name_is_inert() -> None:
    """When `nn_scalers=None`, a batch with a `source_name` should NOT
    crash - it's simply ignored at the top, but it MAY still be propagated to
    per-source embedders (categorical, quantile_piecewise). Verify the
    no-scalers, no-per-source-field case is a true no-op.
    """
    c = _make_composer(nn_scalers=None, add_cls=False)
    c.eval()
    batch = _batch(jets=[3, 2], electrons=[1, 0])
    out_no_name = c(batch)
    out_with_name = c(replace(batch, source_name="anything"))
    torch.testing.assert_close(out_no_name.tokens, out_with_name.tokens)


def test_composer_modality_id_matches_yaml_order_for_side_too() -> None:
    """When an `EventEmbedder` is the third entry in yaml order, its side tokens
    must carry `modality_id == 2`, not 0.
    """
    c = _make_composer(add_cls=False, with_event=True)
    c.eval()
    out = c(_batch(jets=[1, 1], electrons=[1, 1], njets=[1.0, 2.0]))
    assert out.side is not None
    es, ee = out.side.slices["events"]
    assert (out.side.modality_ids[:, es:ee] == 2).all()


def test_composer_with_cls_and_events_in_correct_side_order() -> None:
    """The side concat order is: registers (if any) -> cls (if any) -> side embedders.
    Each gets the right slot in `slices` and the right modality_id."""
    c = _make_composer(add_cls=True, n_registers=2, with_event=True)
    c.eval()
    out = c(_batch(jets=[1], electrons=[1], njets=[3.0]))
    # 2 registers + 1 cls + 1 event token = 4 side tokens
    assert out.side is not None
    assert out.side.tokens.shape == (1, 4, 8)
    # registers at 0:2 with REG_ID, cls at 2:3 with CLS_ID, events at 3:4
    reg_s, reg_e = out.side.slices["registers"]
    cls_s, cls_e = out.side.slices["cls"]
    ev_s, ev_e = out.side.slices["events"]
    assert (reg_s, reg_e) == (0, 2)
    assert (cls_s, cls_e) == (2, 3)
    assert (ev_s, ev_e) == (3, 4)


def test_composer_aux_persisted_state_reused() -> None:
    """`ComposerAux` carries disk-loaded state across builds so the second
    composer can skip the disk-read step. Verify the dataclass round-trips."""
    aux1 = ComposerAux(
        per_source_cards={"ttH": {"jets": {"flavor": 5}}},
        nn_scalers={},
        per_source_bins={"ttH": {"jets": {"jet_pt": "fake_bins"}}},  # type: ignore[dict-item]
    )
    # the dataclass is mutable so we can copy fields between instances
    aux2 = ComposerAux(
        per_source_cards=aux1.per_source_cards,
        nn_scalers=aux1.nn_scalers,
        per_source_bins=aux1.per_source_bins,
    )
    assert aux1.per_source_cards == aux2.per_source_cards
    assert aux1.per_source_bins == aux2.per_source_bins


def test_composer_does_not_mutate_input_batch_top_level() -> None:
    """The composer should NOT mutate the modalities of the caller's batch
    (modalities can be transformed in-place under the hood, but the top-level
    dict should remain stable so callers can introspect later)."""
    c = _make_composer(add_cls=False)
    c.eval()
    batch = _batch(jets=[3, 2], electrons=[1, 0])
    keys_before = set(batch.modalities)
    _ = c(batch)
    keys_after = set(batch.modalities)
    assert keys_before == keys_after


# -----------------------------------------------------------------------------
# The builder that reads the YAML blocks
# -----------------------------------------------------------------------------


def test_build_composer_gives_each_modality_its_own_fuse() -> None:
    """A modality can lack the key, its fields are then summed with gates."""
    jets = {
        "kind": "particle",
        "fields": [{"name": f"jet_{name}", "kind": "continuous"} for name in ("pt", "eta", "phi", "btag")],
        "fuse": "auto_gate",
    }
    electrons = {"kind": "particle", "fields": [{"name": "el_pt", "kind": "continuous"}]}
    composer = _build_composer({"dim": 8, "add_cls": False}, {"jets": jets, "electrons": electrons})

    fuses = {}
    for name, embedder in composer.embedders.items():
        assert isinstance(embedder, ParticleEmbedder)
        fuses[name] = type(embedder.field_embed.fuse)

    assert fuses == {"jets": AutoGate, "electrons": GatedSum}
