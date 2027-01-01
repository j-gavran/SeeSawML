"""Unit tests for :class:`seesawml.models.embeddings.embedders.TokenConditioning`."""

from __future__ import annotations

import pytest
import torch
from seesawml.models.embeddings.config import SideTokens, VarlenTokenStream
from seesawml.models.embeddings.embedders import TokenConditioning

# two names that share an id, and one with its own
_SOURCE_IDS = {"2L_Run2": 1, "2L_Run2_syst": 1, "2L_Run3": 2}


def _stream(lens: list[int]) -> VarlenTokenStream:
    """Return a packed stream with `lens[b]` tokens and two side tokens in event `b`."""
    torch.manual_seed(0)
    n_tokens, n_events = sum(lens), len(lens)
    cu = torch.zeros(n_events + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    return VarlenTokenStream(
        tokens=torch.randn(n_tokens, 8),
        cu_seqlens=cu,
        max_seqlen=max(lens),
        modality_ids=torch.arange(n_tokens) % 2,
        side=SideTokens(tokens=torch.randn(n_events, 2, 8), modality_ids=torch.tensor([[2, 3]] * n_events)),
    )


@pytest.mark.parametrize("source_name", sorted(_SOURCE_IDS))
def test_every_token_gets_its_modality_and_the_source_of_the_batch(source_name: str) -> None:
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=3, source_ids=_SOURCE_IDS)
    assert cond.source_table is not None
    source = cond.source_table.weight[_SOURCE_IDS[source_name]]

    before = _stream([3, 0, 2])
    after = cond(_stream([3, 0, 2]), source_name)
    torch.testing.assert_close(after.tokens, before.tokens + cond.modality_table(before.modality_ids) + source)

    assert before.side is not None and after.side is not None
    expected = before.side.tokens + cond.modality_table(before.side.modality_ids) + source
    torch.testing.assert_close(after.side.tokens, expected)


def test_every_event_can_have_its_own_source() -> None:
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=3, source_ids=_SOURCE_IDS)
    together = cond(_stream([3, 0, 2]), torch.tensor([1, 2, 2]))
    first, second = cond(_stream([3, 0, 2]), "2L_Run2"), cond(_stream([3, 0, 2]), "2L_Run3")
    torch.testing.assert_close(together.tokens, torch.cat([first.tokens[:3], second.tokens[3:]]))

    assert together.side is not None and first.side is not None and second.side is not None
    torch.testing.assert_close(together.side.tokens, torch.cat([first.side.tokens[:1], second.side.tokens[1:]]))


@pytest.mark.parametrize("source_name", ["3L_Run2", None])
def test_an_unknown_source_raises(source_name: str | None) -> None:
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=3, source_ids=_SOURCE_IDS)
    with pytest.raises(KeyError, match=r"2L_Run2.*2L_Run3"):
        cond(_stream([3, 2]), source_name)


def test_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="mode must be"):
        TokenConditioning(dim=8, n_sources=2, mode="bad")


@pytest.mark.parametrize(("n_sources", "mode"), [(0, "additive"), (3, None)])
def test_no_source_means_modality_only(n_sources: int, mode: str | None) -> None:
    """Without sources, or with the mode off, only the modality is added, for any name of a source."""
    cond = TokenConditioning(dim=8, n_modalities=4, n_sources=n_sources, mode=mode)
    assert cond.source_table is None

    before = _stream([3, 2])
    after = cond(_stream([3, 2]), "3L_Run2")
    torch.testing.assert_close(after.tokens, before.tokens + cond.modality_table(before.modality_ids))
