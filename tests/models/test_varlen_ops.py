"""Tests for the packed-stream helpers in `seesawml.utils.varlen_ops` and the `StreamFuser` built on them.

Everything here is layout bookkeeping, and the class-attention test uses the `math` kernel, so the tests run on CPU.
"""

from __future__ import annotations

import torch
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.embeddings.config import SideTokens, VarlenTokenStream
from seesawml.utils.varlen_ops import (
    pad_sequences,
    pad_stream_to_dense,
    prepend_stream_per_sample,
    prepend_values_per_sample,
    real_rows,
    split_prepended_stream,
    split_prepended_values,
    varlen_seq_index,
)


def _make_stream(lens: list[int], D: int = 8, with_side: bool = False, seed: int = 0) -> VarlenTokenStream:
    torch.manual_seed(seed)
    T = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)

    side = None
    if with_side:
        B = len(lens)
        side = SideTokens(
            tokens=torch.randn(B, 2, D),
            modality_ids=torch.tensor([[7, 8]] * B),
            slices={"event": (0, 1), "cls": (1, 2)},
        )

    return VarlenTokenStream(
        tokens=torch.randn(T, D),
        cu_seqlens=cu,
        max_seqlen=max(lens),
        modality_ids=torch.randint(0, 3, (T,)),
        side=side,
    )


class TestSeqIndex:
    def test_seq_id_and_local_pos(self) -> None:
        cu = torch.tensor([0, 3, 3, 7], dtype=torch.int32)
        seq_id, local_pos = varlen_seq_index(cu, 7)
        assert seq_id.tolist() == [0, 0, 0, 2, 2, 2, 2]
        assert local_pos.tolist() == [0, 1, 2, 0, 1, 2, 3]

    def test_the_last_sequence_takes_the_padding(self) -> None:
        cu = torch.tensor([0, 2, 5], dtype=torch.int32)
        seq_id, local_pos = varlen_seq_index(cu, 8)
        assert seq_id.tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
        assert local_pos.tolist() == [0, 1, 0, 1, 2, 3, 4, 5]
        assert real_rows(cu, 8).tolist() == [True] * 5 + [False] * 3


class TestPrependSplitValues:
    def test_round_trip(self) -> None:
        lens = [3, 0, 5, 1]
        stream = _make_stream(lens)
        pre = torch.randn(len(lens), 2, 8)

        packed, new_cu = prepend_values_per_sample(stream.tokens, stream.cu_seqlens, pre)
        assert packed.shape[0] == stream.tokens.shape[0] + len(lens) * 2
        assert new_cu.dtype == torch.int32
        assert (new_cu - stream.cu_seqlens).tolist() == [0, 2, 4, 6, 8]

        pre_back, main_back, cu_back = split_prepended_values(packed, new_cu, 2)
        torch.testing.assert_close(pre_back, pre)
        torch.testing.assert_close(main_back, stream.tokens)
        assert torch.equal(cu_back, stream.cu_seqlens)

    def test_prepended_positions_are_sequence_starts(self) -> None:
        lens = [2, 3]
        stream = _make_stream(lens)
        pre = torch.stack([torch.full((1, 8), 100.0), torch.full((1, 8), 200.0)])

        packed, new_cu = prepend_values_per_sample(stream.tokens, stream.cu_seqlens, pre)
        assert packed[int(new_cu[0]), 0].item() == 100.0
        assert packed[int(new_cu[1]), 0].item() == 200.0
        # original tokens follow in order
        torch.testing.assert_close(packed[1:3], stream.tokens[0:2])
        torch.testing.assert_close(packed[4:7], stream.tokens[2:5])

    def test_one_dimensional_values(self) -> None:
        cu = torch.tensor([0, 2, 5], dtype=torch.int32)
        vals = torch.arange(5)
        pre = torch.tensor([[10], [20]])
        packed, _new_cu = prepend_values_per_sample(vals, cu, pre)
        assert packed.tolist() == [10, 0, 1, 20, 2, 3, 4]

    def test_the_padding_stays_behind_the_last_sequence(self) -> None:
        cu = torch.tensor([0, 2, 5], dtype=torch.int32)
        vals = torch.arange(8)  # the last three are padding
        pre = torch.tensor([[10], [20]])
        packed, new_cu = prepend_values_per_sample(vals, cu, pre)
        assert packed.tolist() == [10, 0, 1, 20, 2, 3, 4, 5, 6, 7]
        assert new_cu.tolist() == [0, 3, 7]

        pre_back, main_back, cu_back = split_prepended_values(packed, new_cu, 1)
        assert torch.equal(pre_back, pre) and torch.equal(main_back, vals) and torch.equal(cu_back, cu)


class TestPrependSplitStream:
    def test_round_trip_full_stream(self) -> None:
        stream = _make_stream([4, 1, 6])
        pre_tokens = torch.randn(3, 2, 8)
        pre_mids = torch.full((3, 2), 9, dtype=stream.modality_ids.dtype)

        fused = prepend_stream_per_sample(stream, pre_tokens, pre_mids)
        assert fused.max_seqlen == stream.max_seqlen + 2
        assert fused.tokens.shape[0] == stream.tokens.shape[0] + 6

        pre_back, main = split_prepended_stream(fused, 2)
        torch.testing.assert_close(pre_back, pre_tokens)
        torch.testing.assert_close(main.tokens, stream.tokens)
        assert torch.equal(main.cu_seqlens, stream.cu_seqlens)
        assert torch.equal(main.modality_ids, stream.modality_ids)
        assert main.max_seqlen == stream.max_seqlen


class TestPadStreamToDense:
    def test_pads_each_event(self) -> None:
        stream = _make_stream([3, 0, 2])
        tokens, valid = pad_stream_to_dense(stream)

        assert tokens.shape == (3, 3, 8)
        assert valid.tolist() == [[True, True, True], [False, False, False], [True, True, False]]
        assert torch.equal(tokens[valid], stream.tokens)
        assert not tokens[~valid].any()

    def test_a_batch_without_tokens_has_an_empty_token_axis(self) -> None:
        tokens, valid = pad_stream_to_dense(_make_stream([0, 0]))
        assert tokens.shape == (2, 0, 8)
        assert valid.shape == (2, 0)

    def test_leaves_out_the_padding_after_the_last_event(self) -> None:
        stream = _make_stream([3, 0, 2])
        filled = torch.cat([stream.tokens, torch.full((4, 8), 100.0)])
        for length in (3, 5):
            tokens, valid = pad_sequences(filled, stream.cu_seqlens, length)
            assert tokens.shape == (3, length, 8) and valid.sum(dim=1).tolist() == [3, 0, 2]
            assert torch.equal(tokens[valid], stream.tokens)
            assert not tokens[~valid].any()

    def test_keeps_the_first_rows_of_a_longer_sequence(self) -> None:
        cu = torch.tensor([0, 3, 4], dtype=torch.int32)
        values, valid = pad_sequences(torch.arange(1, 7), cu, 2)
        assert values.tolist() == [[1, 2], [4, 0]]
        assert valid.tolist() == [[True, True], [True, False]]


class TestStreamFuser:
    def _fuser(self) -> StreamFuser:
        return StreamFuser(dim=8, pre_backbone_groups=("event",), class_attn_groups=None)

    def test_pre_backbone_inserts_event_tokens(self) -> None:
        stream = _make_stream([3, 1, 4], with_side=True)
        fuser = self._fuser()

        fused, ctx = fuser.pre_backbone(stream)
        assert ctx.n_pre == 1
        assert isinstance(fused, VarlenTokenStream)
        assert fused.tokens.shape[0] == stream.tokens.shape[0] + 3
        assert fused.max_seqlen == stream.max_seqlen + 1
        # event modality id (7) sits at every sequence start
        starts = fused.cu_seqlens[:-1].long()
        assert (fused.modality_ids[starts] == 7).all()
        # 'event' left side, 'cls' remains
        assert fused.side is not None
        assert list(fused.side.slices.keys()) == ["cls"]

    def test_post_backbone_restores_side_layout(self) -> None:
        stream = _make_stream([3, 1, 4], with_side=True)
        fuser = self._fuser()

        fused, ctx = fuser.pre_backbone(stream)
        restored = fuser.post_backbone(fused, ctx)

        assert isinstance(restored, VarlenTokenStream)
        torch.testing.assert_close(restored.tokens, stream.tokens)
        assert torch.equal(restored.cu_seqlens, stream.cu_seqlens)
        assert restored.side is not None and stream.side is not None
        assert restored.side.slices == stream.side.slices
        # event tokens returned to their original side slot
        start, stop = restored.side.slices["event"]
        torch.testing.assert_close(restored.side.tokens[:, start:stop], stream.side.tokens[:, 0:1])

    def test_class_attention_tail_updates_only_its_group(self) -> None:
        """The CLS tokens go through the blocks in turn, everything else comes back as it went in."""
        torch.manual_seed(0)
        stream = _make_stream([3, 1, 0, 4], with_side=True)  # the third event has no particles
        class_attention = ClassAttentionConfig(
            heads=2, dim_head=4, attn_dropout=0.0, ff_dropout=0.0, qk_norm_type="RMSNorm", varlen_backend="math"
        )
        fuser = StreamFuser(
            dim=8,
            pre_backbone_groups=("event",),
            class_attn_groups=("cls",),
            class_attn_depths=2,
            class_attention=class_attention,
        ).eval()

        out = fuser.post_backbone(*fuser.pre_backbone(stream))

        assert stream.side is not None and out.side is not None and fuser.class_attn_blocks is not None
        start, stop = stream.side.slices["cls"]
        expected = stream.side.tokens.clone()
        for block in fuser.class_attn_blocks["cls"].children():
            expected[:, start:stop] = block(expected[:, start:stop], stream)

        torch.testing.assert_close(out.side.tokens, expected)
        assert not torch.allclose(out.side.tokens[:, start:stop], stream.side.tokens[:, start:stop])
        assert out.side.slices == stream.side.slices
        assert torch.equal(out.tokens, stream.tokens)
