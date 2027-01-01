"""Tests for `seesawml.models.attention.blocks`, on the triton kernel with CUDA and on the math kernel without."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from seesawml.models.attention.blocks import (
    VarlenAttentionBlock,
    VarlenAttentionEncoder,
    VarlenClassAttentionBlock,
)
from seesawml.models.attention.residual_mods import DropPath, LayerScale
from seesawml.models.embeddings.config import VarlenTokenStream

from tests.pair_bias import random_pair_bias

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_stream(lens: list[int], D: int = 32) -> VarlenTokenStream:
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens).cumsum(0)
    return VarlenTokenStream(
        tokens=torch.randn(sum(lens), D, device=DEVICE),
        cu_seqlens=cu.to(DEVICE),
        max_seqlen=max(lens),
        modality_ids=torch.zeros(sum(lens), dtype=torch.long, device=DEVICE),
    )


def _block_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(embedding_dim=32, heads=2, dim_head=16, mlp_dim=32, attn_dropout=0.0, ff_dropout=0.0)
    kwargs.update(overrides)
    return kwargs


class TestVarlenAttentionBlock:
    def test_gated_reaches_attention_layer(self) -> None:
        block = VarlenAttentionBlock(**_block_kwargs(gated=True))
        assert block.attn.gated
        assert hasattr(block.attn, "to_gate")

    @pytest.mark.parametrize("with_bias", [False, True])
    def test_preserves_stream_shape(self, with_bias: bool) -> None:
        block = VarlenAttentionBlock(**_block_kwargs()).to(DEVICE).eval()
        stream = _make_stream([3, 5])
        bias = random_pair_bias([3, 5], 2, device=DEVICE) if with_bias else None
        out = block(stream, bias=bias)
        assert out.tokens.shape == stream.tokens.shape
        assert torch.equal(out.cu_seqlens, stream.cu_seqlens)

    @pytest.mark.parametrize("residual", [True, False])
    def test_adds_its_two_branches(self, residual: bool) -> None:
        """The attention branch adds to the tokens, or replaces them with `residual=False`, then the feed-forward adds."""
        torch.manual_seed(0)
        block = VarlenAttentionBlock(**_block_kwargs(residual=residual)).to(DEVICE).eval()
        stream = _make_stream([4, 2])

        tokens = block.attn(stream.tokens, stream.cu_seqlens, stream.max_seqlen)
        if residual:
            tokens = stream.tokens + tokens

        torch.testing.assert_close(block(stream).tokens, tokens + block.ff(tokens))

    def test_drop_path_module_created_when_rate_positive(self) -> None:
        block = VarlenAttentionBlock(**_block_kwargs(drop_path_rate=0.1))
        assert isinstance(block.drop_path_attn, DropPath)
        assert isinstance(block.drop_path_ff, DropPath)

    def test_layer_scale_created_when_init_given(self) -> None:
        block = VarlenAttentionBlock(**_block_kwargs(layer_scale_init=1e-4))
        assert isinstance(block.layer_scale_attn, LayerScale)
        assert isinstance(block.layer_scale_ff, LayerScale)

    def test_drop_path_is_per_event(self) -> None:
        """Both branches are dropped for a whole event, never for single tokens of it."""
        torch.manual_seed(0)
        block = VarlenAttentionBlock(**_block_kwargs(drop_path_rate=0.5)).to(DEVICE).train()

        lens = [4, 1, 6, 3] * 16
        stream = _make_stream(lens)
        out = block(stream)

        # a token is unchanged only when both of its branches were dropped
        changed = (out.tokens != stream.tokens).any(dim=-1)  # (T_total,)
        n_unchanged_events = 0
        for event in changed.split(lens):
            assert event.all() or not event.any()
            n_unchanged_events += int(not event.any())

        assert 0 < n_unchanged_events < len(lens)


class TestVarlenClassAttentionBlock:
    def test_class_tokens_change_and_the_stream_does_not(self) -> None:
        torch.manual_seed(0)
        block = VarlenClassAttentionBlock(**_block_kwargs()).to(DEVICE).eval()
        stream = _make_stream([4, 0, 2])  # the second event has no main tokens
        main = stream.tokens.clone()
        tokens = torch.randn(3, 2, 32, device=DEVICE)

        out = block(tokens, stream)

        assert out.shape == tokens.shape
        assert not torch.isclose(out, tokens).all(dim=-1).any()
        assert torch.equal(stream.tokens, main)

    def test_drop_path_is_per_event(self) -> None:
        """Both branches are dropped for all the class tokens of an event together."""
        torch.manual_seed(0)
        block = VarlenClassAttentionBlock(**_block_kwargs(drop_path_rate=0.5)).to(DEVICE).train()
        tokens = torch.randn(64, 3, 32, device=DEVICE)

        changed = (block(tokens, _make_stream([2] * 64)) != tokens).any(dim=-1)  # (B, n_cls)

        assert torch.equal(changed.any(dim=1), changed.all(dim=1))
        assert 0 < int(changed.any(dim=1).sum()) < 64


class TestVarlenAttentionEncoder:
    def test_stacks_expected_number_of_blocks(self) -> None:
        enc = VarlenAttentionEncoder(depth=3, **_block_kwargs())
        assert len(enc.layers) == 3
        for layer in enc.layers:
            assert isinstance(layer, VarlenAttentionBlock)

    def test_gated_encoder_gates_every_layer(self) -> None:
        encoder = VarlenAttentionEncoder(depth=3, **_block_kwargs(gated=True))
        assert all(cast(VarlenAttentionBlock, layer).attn.gated for layer in encoder.layers)

    def test_forward_preserves_stream_shape(self) -> None:
        enc = VarlenAttentionEncoder(depth=2, **_block_kwargs()).to(DEVICE).eval()
        stream = _make_stream([3, 5])
        out = enc(stream)
        assert out.tokens.shape == stream.tokens.shape

    def test_first_attn_no_residual_sets_flag(self) -> None:
        enc = VarlenAttentionEncoder(depth=2, first_attn_no_residual=True, **_block_kwargs())
        layer0 = cast(VarlenAttentionBlock, enc.layers[0])
        layer1 = cast(VarlenAttentionBlock, enc.layers[1])
        assert layer0.residual is False
        assert layer1.residual is True

    def test_the_tokens_are_normed_once_in_front_of_the_first_layer(self) -> None:
        """The size of a token does not matter, and the first layer adds to the normed tokens."""
        torch.manual_seed(0)
        enc = VarlenAttentionEncoder(depth=2, **_block_kwargs()).to(DEVICE).eval()
        assert not cast(VarlenAttentionBlock, enc.layers[0]).attn.pre_norm
        assert cast(VarlenAttentionBlock, enc.layers[1]).attn.pre_norm

        stream = _make_stream([3, 5])
        sizes = torch.linspace(1.0, 50.0, 8, device=DEVICE)[:, None]
        out = enc(stream).tokens
        torch.testing.assert_close(enc(replace(stream, tokens=stream.tokens * sizes)).tokens, out, atol=1e-4, rtol=1e-4)

        # with silent layers, only the normed tokens are left
        with torch.no_grad():
            for parameter in enc.layers.parameters():
                parameter.zero_()

        normed = stream.tokens / stream.tokens.square().mean(dim=-1, keepdim=True).sqrt()
        torch.testing.assert_close(enc(stream).tokens, normed, atol=1e-4, rtol=1e-4)

    def test_drop_path_rates_list_applied_per_layer(self) -> None:
        enc = VarlenAttentionEncoder(depth=3, drop_path_rates=[0.0, 0.1, 0.2], **_block_kwargs())
        layer0 = cast(VarlenAttentionBlock, enc.layers[0])
        layer1 = cast(VarlenAttentionBlock, enc.layers[1])
        layer2 = cast(VarlenAttentionBlock, enc.layers[2])
        assert layer0.drop_path_attn is None  # rate 0 -> no module
        assert isinstance(layer1.drop_path_attn, DropPath)
        assert isinstance(layer2.drop_path_attn, DropPath)
        assert layer1.drop_path_attn.drop_prob == pytest.approx(0.1)
        assert layer2.drop_path_attn.drop_prob == pytest.approx(0.2)

    @pytest.mark.parametrize("per_layer", [False, True], ids=["one-bias", "one-per-layer"])
    def test_every_layer_gets_its_bias(self, per_layer: bool) -> None:
        torch.manual_seed(0)
        enc = VarlenAttentionEncoder(depth=3, **_block_kwargs()).to(DEVICE).eval()
        stream = _make_stream([3, 5])
        biases = [random_pair_bias([3, 5], 2, device=DEVICE)] * 3
        if per_layer:
            biases = [replace(bias, rows=torch.randn_like(bias.rows)) for bias in biases]

        out = enc(stream, bias=biases if per_layer else biases[0])

        stream = replace(stream, tokens=enc.input_norm(stream.tokens))
        for layer, bias in zip(enc.layers, biases, strict=True):
            stream = layer(stream, bias=bias)
        torch.testing.assert_close(out.tokens, stream.tokens)

    def test_wrong_number_of_biases_raises(self) -> None:
        enc = VarlenAttentionEncoder(depth=3, **_block_kwargs())
        with pytest.raises(RuntimeError, match="2 entries but encoder has 3 layers"):
            enc(_make_stream([2]), bias=[random_pair_bias([2], 2)] * 2)

    def test_causal_tokens_do_not_see_later_ones(self) -> None:
        torch.manual_seed(0)
        enc = VarlenAttentionEncoder(depth=2, **_block_kwargs()).to(DEVICE).eval()
        stream = _make_stream([5, 3])
        later = torch.tensor([False, False, False, True, True, False, True, True], device=DEVICE)
        changed = replace(stream, tokens=torch.where(later[:, None], -stream.tokens, stream.tokens))

        causal = enc(stream, causal=True).tokens
        torch.testing.assert_close(enc(changed, causal=True).tokens[~later], causal[~later])
        assert not torch.allclose(enc(changed).tokens[~later], enc(stream).tokens[~later])

    def test_steps_give_the_causal_output(self) -> None:
        """Also for an event that lacks some of the tokens, the first one included."""
        torch.manual_seed(0)
        kwargs = _block_kwargs(gated=True, qk_norm_type="RMSNorm", layer_scale_init=0.1)
        enc = VarlenAttentionEncoder(depth=2, **kwargs).to(DEVICE).eval()
        valid = torch.tensor([[True, True, True, True, True], [False, True, True, False, True]], device=DEVICE)
        stream = _make_stream([5, 3])
        tokens = torch.randn(2, 5, 32, device=DEVICE)
        tokens[valid] = stream.tokens

        caches = None
        steps = []
        for t in range(5):
            out, caches = enc.step(tokens[:, t : t + 1], caches, valid[:, : t + 1])
            steps.append(out)

        want = enc(stream, causal=True).tokens
        torch.testing.assert_close(torch.cat(steps, dim=1)[valid], want, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("causal", [False, True])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_gradient_checkpointing_keeps_output_and_gradients(self, compiled: bool, causal: bool) -> None:
        """Recomputing the activations, with their dropout, gives what a stored forward gives."""
        torch.manual_seed(0)
        enc = VarlenAttentionEncoder(depth=2, **_block_kwargs(attn_dropout=0.2, ff_dropout=0.2)).to(DEVICE).train()
        stream = _make_stream([3, 0, 5])
        bias = random_pair_bias([3, 0, 5], 2, device=DEVICE)
        leaves = [bias.rows, *enc.parameters()]

        results = []
        for gradient_checkpointing in (False, True):
            enc.gradient_checkpointing = gradient_checkpointing
            if compiled:
                enc.compile(fullgraph=True)

            torch.manual_seed(1)
            out = enc(stream, bias=bias, causal=causal).tokens
            results.append((out, *torch.autograd.grad(out.square().sum(), leaves)))

        for stored, recomputed in zip(*results, strict=True):
            torch.testing.assert_close(recomputed, stored)
