"""Tests for the packed-stream helpers in `seesawml.utils.varlen_ops`
and the varlen StreamFuser path built on them. Everything here is layout
bookkeeping, and the one attention test uses the `math` kernel, so the
tests run on CPU.
"""

from __future__ import annotations

import torch
from seesawml.models.components.stream_fuser import ClassAttentionConfig, StreamFuser
from seesawml.models.embeddings.config import SideTokens, VarlenTokenStream
from seesawml.utils.varlen_ops import (
    pad_stream_to_dense,
    prepend_stream_per_sample,
    prepend_values_per_sample,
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
        kinematics=torch.randn(T, 4),
        has_kin=torch.ones(T, dtype=torch.bool),
        side=side,
    )


class TestSeqIndex:
    def test_seq_id_and_local_pos(self) -> None:
        cu = torch.tensor([0, 3, 3, 7], dtype=torch.int32)
        seq_id, local_pos = varlen_seq_index(cu, 7)
        assert seq_id.tolist() == [0, 0, 0, 2, 2, 2, 2]
        assert local_pos.tolist() == [0, 1, 2, 0, 1, 2, 3]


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


class TestPrependSplitStream:
    def test_round_trip_full_stream(self) -> None:
        stream = _make_stream([4, 1, 6])
        pre_tokens = torch.randn(3, 2, 8)
        pre_mids = torch.full((3, 2), 9, dtype=stream.modality_ids.dtype)

        fused = prepend_stream_per_sample(stream, pre_tokens, pre_mids)
        assert fused.max_seqlen == stream.max_seqlen + 2
        assert fused.tokens.shape[0] == stream.tokens.shape[0] + 6
        # prepended slots have no kinematics
        _seq_id, local_pos = varlen_seq_index(fused.cu_seqlens, fused.tokens.shape[0])
        pre_slots = local_pos < 2
        assert fused.has_kin is not None and fused.kinematics is not None
        assert not fused.has_kin[pre_slots].any()
        assert fused.has_kin[~pre_slots].all()
        torch.testing.assert_close(fused.kinematics[pre_slots], torch.zeros_like(fused.kinematics[pre_slots]))

        pre_back, main = split_prepended_stream(fused, 2)
        torch.testing.assert_close(pre_back, pre_tokens)
        torch.testing.assert_close(main.tokens, stream.tokens)
        torch.testing.assert_close(main.kinematics, stream.kinematics)
        assert torch.equal(main.cu_seqlens, stream.cu_seqlens)
        assert torch.equal(main.modality_ids, stream.modality_ids)
        assert main.max_seqlen == stream.max_seqlen


class TestPadStreamToDense:
    def test_pad_and_layout(self) -> None:
        stream = _make_stream([3, 0, 2], with_side=True)
        dense = pad_stream_to_dense(stream)

        assert dense.tokens.shape == (3, 3, 8)
        assert dense.valid.tolist() == [[True, True, True], [False, False, False], [True, True, False]]
        torch.testing.assert_close(dense.tokens[dense.valid], stream.tokens)
        assert dense.kinematics is not None
        torch.testing.assert_close(dense.kinematics[dense.valid], stream.kinematics)
        assert torch.equal(dense.modality_ids[dense.valid], stream.modality_ids)
        assert dense.side is stream.side
        assert dense.known_max_seqlen == stream.max_seqlen


class TestStreamFuserVarlen:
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

    def test_class_attention_tail_matches_the_dense_tail(self) -> None:
        """The CLS tail reads the packed stream with the weights of the dense tail, through the CPU `math` kernel."""
        torch.manual_seed(0)
        stream = _make_stream([3, 1, 0, 4], with_side=True)  # the third event has no particles
        class_attention = ClassAttentionConfig(
            heads=2,
            dim_head=4,
            attn_dropout=0.0,
            ff_dropout=0.0,
            qk_norm_type="RMSNorm",
            varlen_backend="math",
        )
        fuser = StreamFuser(
            dim=8,
            pre_backbone_groups=("event",),
            class_attn_groups=("cls",),
            class_attn_depths=2,
            class_attention=class_attention,
        ).eval()

        outputs = []
        for layout in (stream, pad_stream_to_dense(stream)):
            fused, ctx = fuser.pre_backbone(layout)
            outputs.append(fuser.post_backbone(fused, ctx))
        varlen_out, dense_out = outputs

        assert isinstance(varlen_out, VarlenTokenStream)
        assert varlen_out.side is not None and dense_out.side is not None and stream.side is not None
        torch.testing.assert_close(varlen_out.side.tokens, dense_out.side.tokens, atol=1e-5, rtol=1e-5)

        # only the CLS token moved: the main tokens and the event token come back as they went in
        torch.testing.assert_close(varlen_out.tokens, stream.tokens)
        start, stop = varlen_out.side.slices["cls"]
        assert not torch.allclose(varlen_out.side.tokens[:, start:stop], stream.side.tokens[:, start:stop])
        start, stop = varlen_out.side.slices["event"]
        torch.testing.assert_close(varlen_out.side.tokens[:, start:stop], stream.side.tokens[:, start:stop])
