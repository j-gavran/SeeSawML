"""Tests for LayoutConverter: round-trips between DenseTokenStream and VarlenTokenStream."""

import pytest
import torch
from seesawml.models.embeddings.config import DenseTokenStream, SideTokens, VarlenTokenStream
from seesawml.models.embeddings.layout import LayoutConverter


def _make_varlen(
    lengths: list[int],
    dim: int = 8,
    with_kin: bool = False,
    side: SideTokens | None = None,
    seed: int = 0,
) -> VarlenTokenStream:
    torch.manual_seed(seed)
    T = sum(lengths)
    B = len(lengths)

    tokens = torch.randn(T, dim)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32)
    cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    max_seqlen = max(lengths) if lengths else 0
    mids = torch.randint(0, 5, (T,), dtype=torch.long)

    kin = torch.randn(T, 4) if with_kin else None
    has_kin = torch.ones(T, dtype=torch.bool) if with_kin else None

    return VarlenTokenStream(
        tokens=tokens,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        modality_ids=mids,
        kinematics=kin,
        has_kin=has_kin,
        side=side,
    )


def _make_dense(
    lengths: list[int],
    N: int | None = None,
    dim: int = 8,
    with_kin: bool = False,
    side: SideTokens | None = None,
    seed: int = 0,
) -> DenseTokenStream:
    torch.manual_seed(seed)
    B = len(lengths)
    if N is None:
        N = max(lengths) if lengths else 0

    tokens = torch.zeros(B, N, dim)
    valid = torch.zeros(B, N, dtype=torch.bool)
    mids = torch.zeros(B, N, dtype=torch.long)

    kin = torch.zeros(B, N, 4) if with_kin else None
    has_kin = torch.zeros(B, N, dtype=torch.bool) if with_kin else None

    for b, L in enumerate(lengths):
        tokens[b, :L] = torch.randn(L, dim)
        valid[b, :L] = True
        mids[b, :L] = torch.randint(0, 5, (L,), dtype=torch.long)
        if with_kin:
            assert kin is not None and has_kin is not None
            kin[b, :L] = torch.randn(L, 4)
            has_kin[b, :L] = True

    return DenseTokenStream(
        tokens=tokens,
        valid=valid,
        modality_ids=mids,
        kinematics=kin,
        has_kin=has_kin,
        side=side,
        known_max_seqlen=max(lengths) if lengths else 0,
    )


def _make_side(B: int, dim: int = 8) -> SideTokens:
    torch.manual_seed(42)
    return SideTokens(
        tokens=torch.randn(B, 2, dim),
        modality_ids=torch.full((B, 2), 255, dtype=torch.long),
        slices={"cls": (0, 1), "registers": (1, 2)},
    )


class TestVarlenToDense:
    def test_shapes(self) -> None:
        stream = _make_varlen([3, 5, 2], dim=8)
        out = LayoutConverter._varlen_to_dense(stream)

        assert out.tokens.shape == (3, 5, 8)
        assert out.valid.shape == (3, 5)
        assert out.modality_ids.shape == (3, 5)
        assert out.kinematics is None
        assert out.has_kin is None

    def test_valid_mask(self) -> None:
        lengths = [3, 5, 2]
        stream = _make_varlen(lengths, dim=4)
        out = LayoutConverter._varlen_to_dense(stream)

        expected = torch.zeros(3, 5, dtype=torch.bool)
        for b, L in enumerate(lengths):
            expected[b, :L] = True

        assert torch.equal(out.valid, expected)

    def test_token_values_at_valid_positions(self) -> None:
        lengths = [3, 5, 2]
        stream = _make_varlen(lengths, dim=4)
        out = LayoutConverter._varlen_to_dense(stream)

        cu = stream.cu_seqlens.to(torch.long)
        for b, L in enumerate(lengths):
            s, e = int(cu[b]), int(cu[b + 1])
            assert torch.allclose(out.tokens[b, :L], stream.tokens[s:e])
            assert torch.equal(out.modality_ids[b, :L], stream.modality_ids[s:e])

    def test_padded_positions_are_zero(self) -> None:
        lengths = [3, 5, 2]
        stream = _make_varlen(lengths, dim=4)
        out = LayoutConverter._varlen_to_dense(stream)

        pad_mask = ~out.valid
        assert torch.all(out.tokens[pad_mask] == 0)
        assert torch.all(out.modality_ids[pad_mask] == 0)

    def test_kinematics_propagated(self) -> None:
        lengths = [3, 5, 2]
        stream = _make_varlen(lengths, dim=4, with_kin=True)
        out = LayoutConverter._varlen_to_dense(stream)

        assert out.kinematics is not None and out.has_kin is not None
        assert out.kinematics.shape == (3, 5, 4)
        assert out.has_kin.shape == (3, 5)

        cu = stream.cu_seqlens.to(torch.long)
        assert stream.kinematics is not None
        for b, L in enumerate(lengths):
            s, e = int(cu[b]), int(cu[b + 1])
            assert torch.allclose(out.kinematics[b, :L], stream.kinematics[s:e])
            assert torch.all(out.has_kin[b, :L])
            assert not torch.any(out.has_kin[b, L:])

    def test_side_passthrough(self) -> None:
        side = _make_side(B=3)
        stream = _make_varlen([3, 5, 2], dim=8, side=side)
        out = LayoutConverter._varlen_to_dense(stream)

        assert out.side is side


class TestDenseToVarlen:
    def test_shapes(self) -> None:
        stream = _make_dense([3, 5, 2], N=6, dim=8)
        out = LayoutConverter._dense_to_varlen(stream)

        assert out.tokens.shape == (10, 8)
        assert out.cu_seqlens.shape == (4,)
        assert out.cu_seqlens.dtype == torch.int32
        assert out.modality_ids.shape == (10,)

    def test_cu_seqlens(self) -> None:
        stream = _make_dense([3, 5, 2], N=6, dim=8)
        out = LayoutConverter._dense_to_varlen(stream)

        expected = torch.tensor([0, 3, 8, 10], dtype=torch.int32)
        assert torch.equal(out.cu_seqlens, expected)
        assert int(out.max_seqlen) == 5

    def test_tokens_packed_in_order(self) -> None:
        stream = _make_dense([3, 5, 2], N=6, dim=4)
        out = LayoutConverter._dense_to_varlen(stream)

        cu = out.cu_seqlens.to(torch.long)
        for b, L in enumerate([3, 5, 2]):
            s, e = int(cu[b]), int(cu[b + 1])
            assert torch.allclose(out.tokens[s:e], stream.tokens[b, :L])
            assert torch.equal(out.modality_ids[s:e], stream.modality_ids[b, :L])

    def test_kinematics_propagated(self) -> None:
        stream = _make_dense([3, 5, 2], N=6, dim=4, with_kin=True)
        out = LayoutConverter._dense_to_varlen(stream)

        assert out.kinematics is not None and out.has_kin is not None
        assert out.kinematics.shape == (10, 4)
        assert out.has_kin.shape == (10,)
        assert torch.all(out.has_kin)

    def test_side_passthrough(self) -> None:
        side = _make_side(B=3)
        stream = _make_dense([3, 5, 2], N=6, dim=8, side=side)
        out = LayoutConverter._dense_to_varlen(stream)

        assert out.side is side


class TestRoundTrip:
    @pytest.mark.parametrize("with_kin", [False, True])
    def test_varlen_dense_varlen(self, with_kin: bool) -> None:
        lengths = [4, 1, 7, 3]
        orig = _make_varlen(lengths, dim=8, with_kin=with_kin)

        conv = LayoutConverter()
        dense = conv(orig)
        back = conv(dense)

        assert torch.allclose(back.tokens, orig.tokens)
        assert torch.equal(back.cu_seqlens, orig.cu_seqlens)
        assert int(back.max_seqlen) == int(orig.max_seqlen)
        assert torch.equal(back.modality_ids, orig.modality_ids)

        if with_kin:
            assert back.kinematics is not None and orig.kinematics is not None
            assert back.has_kin is not None and orig.has_kin is not None
            assert torch.allclose(back.kinematics, orig.kinematics)
            assert torch.equal(back.has_kin, orig.has_kin)

    @pytest.mark.parametrize("with_kin", [False, True])
    def test_dense_varlen_dense(self, with_kin: bool) -> None:
        lengths = [4, 1, 7, 3]
        orig = _make_dense(lengths, N=9, dim=8, with_kin=with_kin)

        conv = LayoutConverter()
        varlen = conv(orig)
        back = conv(varlen)

        # round-trip collapses dense-padding size: N_back = max(lengths), not orig.N
        N_back = max(lengths)
        assert back.tokens.shape == (len(lengths), N_back, 8)
        assert torch.equal(back.valid, orig.valid[:, :N_back])
        assert torch.allclose(back.tokens[back.valid], orig.tokens[orig.valid])
        assert torch.equal(back.modality_ids[back.valid], orig.modality_ids[orig.valid])

        if with_kin:
            assert back.kinematics is not None and orig.kinematics is not None
            assert torch.allclose(back.kinematics[back.valid], orig.kinematics[orig.valid])


class TestForwardDispatch:
    def test_forward_dispatches_varlen_to_dense(self) -> None:
        conv = LayoutConverter()
        stream = _make_varlen([2, 3], dim=4)
        out = conv(stream)

        assert isinstance(out, DenseTokenStream)

    def test_forward_dispatches_dense_to_varlen(self) -> None:
        conv = LayoutConverter()
        stream = _make_dense([2, 3], N=3, dim=4)
        out = conv(stream)

        assert isinstance(out, VarlenTokenStream)
