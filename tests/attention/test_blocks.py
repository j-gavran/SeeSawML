from __future__ import annotations

from typing import cast

import pytest
import torch
from seesawml.models.attention.blocks import (
    AttentionBlock,
    AttentionEncoder,
    VarlenAttentionBlock,
    VarlenAttentionEncoder,
)
from seesawml.models.attention.residual_mods import DropPath, LayerScale
from seesawml.models.embeddings.config import DenseTokenStream, SideTokens, VarlenTokenStream

HAS_CUDA = torch.cuda.is_available()


def _make_dense(
    B: int,
    N: int,
    D: int,
    n_valid: list[int],
    with_cls: bool = False,
    device: str = "cpu",
) -> DenseTokenStream:
    tokens = torch.randn(B, N, D, device=device)
    valid = torch.zeros(B, N, dtype=torch.bool, device=device)
    for b, n in enumerate(n_valid):
        valid[b, :n] = True

    side: SideTokens | None = None
    if with_cls:
        side = SideTokens(
            tokens=torch.randn(B, 1, D, device=device),
            modality_ids=torch.full((B, 1), 255, dtype=torch.long, device=device),
            slices={"cls": (0, 1)},
        )
    return DenseTokenStream(
        tokens=tokens,
        valid=valid,
        modality_ids=torch.zeros(B, N, dtype=torch.long, device=device),
        side=side,
    )


class TestAttentionBlockSelf:
    def test_gated_reaches_attention_layer(self) -> None:
        block = AttentionBlock(
            embedding_dim=16, heads=2, dim_head=8, mlp_dim=32, attn_dropout=0.0, ff_dropout=0.0, gated=True
        )
        assert block.attn.gated
        assert hasattr(block.attn, "to_gate")

    def test_gated_encoder_gates_every_layer(self) -> None:
        encoder = AttentionEncoder(
            embedding_dim=16,
            depth=3,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
            gated=True,
        )
        assert all(cast(AttentionBlock, layer).attn.gated for layer in encoder.layers)

    def test_preserves_stream_shape(self) -> None:
        block = AttentionBlock(
            embedding_dim=16, heads=2, dim_head=8, mlp_dim=32, attn_dropout=0.0, ff_dropout=0.0
        ).eval()
        stream = _make_dense(2, 5, 16, [5, 3])
        out = block(stream)
        assert out.tokens.shape == stream.tokens.shape
        assert torch.equal(out.valid, stream.valid)

    def test_packed_stream_is_rejected(self) -> None:
        """Only class attention runs on a packed stream, self-attention belongs to `VarlenAttentionBlock`."""
        block = AttentionBlock(embedding_dim=16, heads=2, dim_head=8, mlp_dim=32)
        stream = VarlenTokenStream(
            tokens=torch.randn(5, 16),
            cu_seqlens=torch.tensor([0, 2, 5], dtype=torch.int32),
            max_seqlen=3,
            modality_ids=torch.zeros(5, dtype=torch.long),
        )
        with pytest.raises(TypeError, match="VarlenAttentionBlock"):
            block(stream)

    def test_residual_false_replaces_rather_than_adds(self) -> None:
        torch.manual_seed(0)
        stream = _make_dense(1, 4, 16, [4])

        block_res = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            residual=True,
        ).eval()
        block_no_res = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            residual=False,
        ).eval()
        block_no_res.load_state_dict(block_res.state_dict())

        out_res = block_res(stream).tokens
        out_no = block_no_res(stream).tokens
        assert not torch.allclose(out_res, out_no)

    def test_drop_path_module_created_when_rate_positive(self) -> None:
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            drop_path_rate=0.1,
        )
        assert isinstance(block.drop_path_attn, DropPath)
        assert isinstance(block.drop_path_ff, DropPath)

    def test_layer_scale_created_when_init_given(self) -> None:
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            layer_scale_init=1e-4,
        )
        assert isinstance(block.layer_scale_attn, LayerScale)
        assert isinstance(block.layer_scale_ff, LayerScale)

    def test_accepts_precomputed_mask(self) -> None:
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
        ).eval()
        stream = _make_dense(1, 4, 16, [4])
        mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
        out = block(stream, mask=mask)
        assert out.tokens.shape == (1, 4, 16)


class TestAttentionBlockClassAttention:
    def test_class_attention_updates_cls_not_main(self) -> None:
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
        ).eval()
        stream = _make_dense(1, 4, 16, [4], with_cls=True)
        out = block(stream)
        # Main tokens unchanged
        assert torch.equal(out.tokens, stream.tokens)
        # CLS tokens changed
        assert out.side is not None
        assert stream.side is not None
        assert not torch.allclose(out.side.tokens, stream.side.tokens)

    def test_class_attention_without_side_raises(self) -> None:
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
        ).eval()
        stream = _make_dense(1, 4, 16, [4], with_cls=False)
        with pytest.raises(RuntimeError, match=r"class-attention block requires stream.side"):
            block(stream)

    def test_class_attention_missing_group_raises(self) -> None:
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
            side_group_name="missing",
        ).eval()
        stream = _make_dense(1, 4, 16, [4], with_cls=True)  # only 'cls', not 'missing'
        with pytest.raises(RuntimeError, match="'missing'"):
            block(stream)

    @pytest.mark.parametrize("packed", [False, True], ids=["dense", "varlen"])
    def test_class_attention_keeps_the_source_ids(self, packed: bool) -> None:
        """The per-event source ids pass through the block on both layouts, the packed one on the CPU `math` kernel."""
        block = AttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
            varlen_backend="math",
        ).eval()
        dense = _make_dense(2, 4, 16, [4, 1], with_cls=True)
        stream: DenseTokenStream | VarlenTokenStream = dense
        if packed:
            stream = VarlenTokenStream(
                tokens=dense.tokens[dense.valid],
                cu_seqlens=torch.tensor([0, 4, 5], dtype=torch.int32),
                max_seqlen=4,
                modality_ids=dense.modality_ids[dense.valid],
                side=dense.side,
            )
        stream.source_ids = torch.tensor([0, 1])
        stream.source_name_indices = torch.tensor([1, 0])

        out = block(stream)
        assert out.source_ids is stream.source_ids
        assert out.source_name_indices is stream.source_name_indices


@pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
class TestVarlenAttentionBlock:
    def test_preserves_stream_shape(self) -> None:
        block = (
            VarlenAttentionBlock(
                embedding_dim=32,
                heads=2,
                dim_head=16,
                mlp_dim=32,
                attn_dropout=0.0,
                ff_dropout=0.0,
            )
            .to("cuda")
            .eval()
        )
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        stream = VarlenTokenStream(
            tokens=torch.randn(8, 32, device="cuda"),
            cu_seqlens=cu,
            max_seqlen=5,
            modality_ids=torch.zeros(8, dtype=torch.long, device="cuda"),
        )
        out = block(stream)
        assert out.tokens.shape == stream.tokens.shape
        assert torch.equal(out.cu_seqlens, stream.cu_seqlens)

    def test_preserves_stream_shape_with_bias(self) -> None:
        block = (
            VarlenAttentionBlock(
                embedding_dim=32,
                heads=2,
                dim_head=16,
                mlp_dim=32,
                attn_dropout=0.0,
                ff_dropout=0.0,
            )
            .to("cuda")
            .eval()
        )
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        stream = VarlenTokenStream(
            tokens=torch.randn(8, 32, device="cuda"),
            cu_seqlens=cu,
            max_seqlen=5,
            modality_ids=torch.zeros(8, dtype=torch.long, device="cuda"),
        )
        bias = torch.randn(2, 2, 5, 5, device="cuda")
        out = block(stream, bias=bias)
        assert out.tokens.shape == stream.tokens.shape

    def test_class_attention_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="does not support class_attention"):
            VarlenAttentionBlock(
                embedding_dim=32,
                heads=2,
                dim_head=16,
                mlp_dim=32,
                class_attention=True,
            )


class _OnesAttention(torch.nn.Module):
    """Stand-in for the CUDA-only varlen attention, so the block runs on the CPU."""

    def forward(
        self, x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        return torch.ones_like(x)


class TestVarlenAttentionBlockDropPath:
    def test_drop_path_is_per_event(self) -> None:
        """Both branches are dropped for a whole event, never for single tokens of it."""
        torch.manual_seed(0)
        block = VarlenAttentionBlock(
            embedding_dim=16,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            drop_path_rate=0.5,
        ).train()
        block.attn = _OnesAttention()  # type: ignore[assignment]

        lens = torch.tensor([4, 1, 6, 3] * 16)
        cu = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(dim=0)]).to(torch.int32)
        n_tokens = int(cu[-1])
        stream = VarlenTokenStream(
            tokens=torch.randn(n_tokens, 16),
            cu_seqlens=cu,
            max_seqlen=6,
            modality_ids=torch.zeros(n_tokens, dtype=torch.long),
        )
        out = block(stream)

        # a token is unchanged only when both of its branches were dropped
        changed = (out.tokens != stream.tokens).any(dim=-1)  # (T_total,)
        n_unchanged_events = 0
        for b in range(lens.shape[0]):
            event = changed[cu[b] : cu[b + 1]]
            assert event.all() or not event.any()
            n_unchanged_events += int(not event.any())

        assert 0 < n_unchanged_events < lens.shape[0]


class TestAttentionEncoder:
    def test_stacks_expected_number_of_blocks(self) -> None:
        enc = AttentionEncoder(
            embedding_dim=16,
            depth=3,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
        )
        assert len(enc.layers) == 3
        for layer in enc.layers:
            assert isinstance(layer, AttentionBlock)

    def test_class_attention_makes_last_block_class(self) -> None:
        enc = AttentionEncoder(
            embedding_dim=16,
            depth=3,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
        )
        assert not enc.layers[0].is_class_attention
        assert not enc.layers[1].is_class_attention
        assert enc.layers[2].is_class_attention

    def test_forward_preserves_tokens_and_updates_cls(self) -> None:
        torch.manual_seed(0)
        enc = AttentionEncoder(
            embedding_dim=16,
            depth=2,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            class_attention=True,
        ).eval()
        stream = _make_dense(1, 4, 16, [4], with_cls=True)
        out = enc(stream)
        assert out.tokens.shape == stream.tokens.shape
        # main tokens were updated by self-attn blocks (but not by the final cls block)
        # cls tokens are updated by the last block
        assert out.side is not None
        assert stream.side is not None
        assert not torch.allclose(out.side.tokens, stream.side.tokens)

    def test_first_attn_no_residual_sets_flag(self) -> None:
        enc = AttentionEncoder(
            embedding_dim=16,
            depth=2,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            first_attn_no_residual=True,
        )
        layer0 = cast(AttentionBlock, enc.layers[0])
        layer1 = cast(AttentionBlock, enc.layers[1])
        assert layer0.residual is False
        assert layer1.residual is True

    def test_drop_path_rates_list_applied_per_layer(self) -> None:
        enc = AttentionEncoder(
            embedding_dim=16,
            depth=3,
            heads=2,
            dim_head=8,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
            drop_path_rates=[0.0, 0.1, 0.2],
        )
        layer0 = cast(AttentionBlock, enc.layers[0])
        layer1 = cast(AttentionBlock, enc.layers[1])
        layer2 = cast(AttentionBlock, enc.layers[2])
        assert layer0.drop_path_attn is None  # rate 0 -> no module
        assert isinstance(layer1.drop_path_attn, DropPath)
        assert isinstance(layer2.drop_path_attn, DropPath)
        assert layer1.drop_path_attn.drop_prob == pytest.approx(0.1)
        assert layer2.drop_path_attn.drop_prob == pytest.approx(0.2)


@pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
class TestVarlenAttentionEncoder:
    def test_stacks_varlen_blocks(self) -> None:
        enc = VarlenAttentionEncoder(
            embedding_dim=32,
            depth=2,
            heads=2,
            dim_head=16,
            mlp_dim=32,
            attn_dropout=0.0,
            ff_dropout=0.0,
        )
        for layer in enc.layers:
            assert isinstance(layer, VarlenAttentionBlock)

    def test_class_attention_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="does not support class_attention"):
            VarlenAttentionEncoder(
                embedding_dim=32,
                depth=1,
                heads=2,
                dim_head=16,
                mlp_dim=32,
                class_attention=True,
            )

    def test_forward_preserves_stream_shape(self) -> None:
        enc = (
            VarlenAttentionEncoder(
                embedding_dim=32,
                depth=2,
                heads=2,
                dim_head=16,
                mlp_dim=32,
                attn_dropout=0.0,
                ff_dropout=0.0,
            )
            .to("cuda")
            .eval()
        )
        cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
        stream = VarlenTokenStream(
            tokens=torch.randn(8, 32, device="cuda"),
            cu_seqlens=cu,
            max_seqlen=5,
            modality_ids=torch.zeros(8, dtype=torch.long, device="cuda"),
        )
        out = enc(stream)
        assert out.tokens.shape == stream.tokens.shape
