"""Tests for `seesawml.models.attention.layers`, on the triton kernel with CUDA and on the math kernel without."""

from __future__ import annotations

from itertools import accumulate

import pytest
import torch
from seesawml.models.attention.layers import (
    ClassAttention,
    CrossAttention,
    VarlenAttention,
    VarlenCrossAttention,
)

from tests.pair_bias import full_table, random_pair_bias

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cu_seqlens(*bounds: int) -> torch.Tensor:
    return torch.tensor(bounds, dtype=torch.int32, device=DEVICE)


def _attention_of_one_sample(
    layer: VarlenAttention | ClassAttention | VarlenCrossAttention,
    x: torch.Tensor,
    context: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """`softmax(q k^T scale + bias) v` with the weights of `layer`, for `x` `(Nq, D)` and `context` `(Nk, D)`."""
    context_norm = layer.context_norm if isinstance(layer, VarlenCrossAttention) else layer.norm
    x, context = layer.norm(x), context_norm(context)

    split = (layer.heads, layer.dim_head)
    q = layer.to_q(x).unflatten(-1, split).transpose(0, 1)  # (H, Nq, D_head)
    k, v = (t.unflatten(-1, split).transpose(0, 1) for t in layer.to_kv(context).chunk(2, dim=-1))
    if layer.attend.qk_norm:
        q, k = layer.attend.q_norm(q), layer.attend.k_norm(k)

    logits = q @ k.transpose(-1, -2) * layer.scale
    if bias is not None:
        logits = logits + bias

    out = (logits.softmax(dim=-1) @ v).transpose(0, 1).flatten(1)
    if layer.gated:
        out = out * torch.sigmoid(layer.to_gate(x))

    return layer.to_out(out)


class TestPackedLayersMatchTheDefinition:
    """The output and the gradients of a pack equal those of its samples one by one, empty ones included."""

    @staticmethod
    def _check(
        layer: VarlenAttention | ClassAttention | VarlenCrossAttention,
        out: torch.Tensor,
        samples: list[torch.Tensor],
        inputs: list[torch.Tensor],
    ) -> None:
        reference = torch.cat(samples)
        torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)

        leaves = [*inputs, *layer.parameters()]
        weight = torch.randn_like(out)
        grads = torch.autograd.grad((out * weight).sum(), leaves)
        expected = torch.autograd.grad((reference * weight).sum(), leaves)
        for grad, expected_grad in zip(grads, expected, strict=True):
            torch.testing.assert_close(grad, expected_grad, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("gated", [False, True], ids=["plain", "gated"])
    @pytest.mark.parametrize("qk_norm_type", [None, "RMSNorm"])
    @pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
    def test_self_attention(self, with_bias: bool, qk_norm_type: str | None, gated: bool) -> None:
        torch.manual_seed(0)
        lens = [6, 3, 0, 1]
        layer = VarlenAttention(32, heads=2, dim_head=16, dropout=0.0, qk_norm_type=qk_norm_type, gated=gated)
        layer.to(DEVICE)
        x = torch.randn(10, 32, device=DEVICE, requires_grad=True)
        bias = random_pair_bias(lens, 2, n_free=1, device=DEVICE) if with_bias else None
        table = None if bias is None else full_table(bias, lens)

        out = layer(x, _cu_seqlens(0, 6, 9, 9, 10), 6, bias=bias)

        samples = []
        for b, x_b in enumerate(x.split(lens)):
            bias_b = None if table is None else table[b, :, : lens[b], : lens[b]]
            samples.append(_attention_of_one_sample(layer, x_b, x_b, bias_b))

        self._check(layer, out, samples, [x] if bias is None else [x, bias.rows])

    @pytest.mark.parametrize("gated", [False, True], ids=["plain", "gated"])
    @pytest.mark.parametrize("qk_norm_type", [None, "RMSNorm"])
    @pytest.mark.parametrize("n_cls", [1, 3])
    @pytest.mark.parametrize("lens", [[6, 3, 0, 1], [5], [0, 0]], ids=["pack", "one-event", "no-particles"])
    def test_class_attention(self, lens: list[int], n_cls: int, qk_norm_type: str | None, gated: bool) -> None:
        """The class tokens are keys as well, so they have something to read in an event without particles."""
        torch.manual_seed(0)
        layer = ClassAttention(32, heads=2, dim_head=16, dropout=0.0, qk_norm_type=qk_norm_type, gated=gated)
        layer.to(DEVICE)
        cls = torch.randn(len(lens), n_cls, 32, device=DEVICE, requires_grad=True)
        main = torch.randn(sum(lens), 32, device=DEVICE, requires_grad=True)
        cu_seqlens = _cu_seqlens(*accumulate(lens, initial=0))

        out = layer(cls, main, cu_seqlens, max(lens))

        samples = []
        for cls_b, main_b in zip(cls, main.split(lens), strict=True):
            samples.append(_attention_of_one_sample(layer, cls_b, torch.cat([cls_b, main_b]), None))

        self._check(layer, out.flatten(0, 1), samples, [cls, main])

    @pytest.mark.parametrize("qk_norm_type", [None, "RMSNorm"])
    def test_cross_attention(self, qk_norm_type: str | None) -> None:
        torch.manual_seed(0)
        lens_q, lens_k = [2, 2, 2], [3, 0, 5]
        layer = VarlenCrossAttention(32, heads=2, dim_head=16, dropout=0.0, qk_norm_type=qk_norm_type).to(DEVICE)
        x = torch.randn(6, 32, device=DEVICE, requires_grad=True)
        context = torch.randn(8, 32, device=DEVICE, requires_grad=True)

        out = layer(x, context, _cu_seqlens(0, 2, 4, 6), _cu_seqlens(0, 3, 3, 8), 2, 5)

        samples = []
        for x_b, context_b in zip(x.split(lens_q), context.split(lens_k), strict=True):
            samples.append(_attention_of_one_sample(layer, x_b, context_b, None))

        self._check(layer, out, samples, [x, context])


class TestAttentionBase:
    def test_has_expected_submodules(self) -> None:
        layer = VarlenAttention(dim=16, heads=2, dim_head=8, dropout=0.0)
        assert hasattr(layer, "to_q")
        assert hasattr(layer, "to_kv")
        assert hasattr(layer, "to_out")
        assert hasattr(layer, "attend")
        assert hasattr(layer, "norm")  # pre_norm=True default

    def test_no_prenorm_has_no_norm_attr(self) -> None:
        layer = VarlenAttention(dim=16, heads=2, dim_head=8, dropout=0.0, pre_norm=False)
        assert not hasattr(layer, "norm")


class TestGatedAttention:
    def test_gated_creates_gate_projection(self) -> None:
        gated = VarlenAttention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True)
        plain = VarlenAttention(dim=16, heads=2, dim_head=8, dropout=0.0)
        assert hasattr(gated, "to_gate")
        assert not hasattr(plain, "to_gate")

    def test_zero_gate_weights_halve_the_output(self) -> None:
        """With `to_gate` zeroed the gate score is sigmoid(0) = 0.5 everywhere,
        and since `to_out` has no bias the output is exactly half the ungated one."""
        torch.manual_seed(0)
        layer = VarlenAttention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).to(DEVICE).eval()
        torch.nn.init.zeros_(layer.to_gate.weight)
        x, cu = torch.randn(10, 16, device=DEVICE), _cu_seqlens(0, 5, 10)
        out_gated = layer(x, cu, 5)
        layer.gated = False
        out_plain = layer(x, cu, 5)
        torch.testing.assert_close(out_gated, 0.5 * out_plain)

    def test_gate_changes_output(self) -> None:
        torch.manual_seed(0)
        layer = VarlenAttention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).to(DEVICE).eval()
        x, cu = torch.randn(10, 16, device=DEVICE), _cu_seqlens(0, 5, 10)
        out_gated = layer(x, cu, 5)
        layer.gated = False
        out_plain = layer(x, cu, 5)
        assert not torch.allclose(out_gated, out_plain)

    def test_gated_cross_attention_shape(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0, gated=True).eval()
        x = torch.randn(2, 3, 16)
        ctx = torch.randn(2, 7, 16)
        assert layer(x, ctx).shape == x.shape


class TestCrossAttention:
    def test_has_separate_context_norm(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0, pre_norm=True)
        assert hasattr(layer, "norm")
        assert hasattr(layer, "context_norm")
        assert layer.norm is not layer.context_norm

    def test_no_prenorm_has_no_context_norm(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0, pre_norm=False)
        assert not hasattr(layer, "context_norm")

    def test_output_shape_follows_queries(self) -> None:
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(2, 3, 16)
        ctx = torch.randn(2, 7, 16)
        out = layer(x, ctx)
        assert out.shape == x.shape

    def test_a_masked_key_does_not_count(self) -> None:
        torch.manual_seed(0)
        layer = CrossAttention(dim=16, heads=2, dim_head=8, dropout=0.0).eval()
        x = torch.randn(1, 2, 16)
        ctx = torch.randn(1, 4, 16)
        mask = torch.tensor([False, False, True, True]).view(1, 1, 1, 4)
        torch.testing.assert_close(layer(x, ctx, mask=mask), layer(x, ctx[:, :2]))
        assert not torch.allclose(layer(x, ctx, mask=mask), layer(x, ctx))


class TestVarlenCrossAttention:
    def test_has_separate_context_norm(self) -> None:
        layer = VarlenCrossAttention(dim=32, heads=2, dim_head=16, dropout=0.0, pre_norm=True)
        assert hasattr(layer, "context_norm")
        assert layer.norm is not layer.context_norm
