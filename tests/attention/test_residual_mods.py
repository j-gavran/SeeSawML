"""Tests for `seesawml.models.attention.attention.residual_mods`."""

from __future__ import annotations

import torch
from seesawml.models.attention.residual_mods import DropPath, LayerScale
from torch import nn


class TestDropPath:
    def test_drop_prob_zero_is_identity(self) -> None:
        dp = DropPath(drop_prob=0.0).train()
        x = torch.randn(4, 8)
        torch.testing.assert_close(dp(x), x)

    def test_eval_mode_is_identity_even_when_drop_prob_positive(self) -> None:
        dp = DropPath(drop_prob=0.5).eval()
        x = torch.randn(4, 8)
        torch.testing.assert_close(dp(x), x)

    def test_train_mode_preserves_shape_and_dtype(self) -> None:
        dp = DropPath(drop_prob=0.5).train()
        x = torch.randn(16, 3, 5)
        out = dp(x)
        assert out.shape == x.shape
        assert out.dtype == x.dtype

    def test_train_mode_drops_some_samples(self) -> None:
        torch.manual_seed(0)
        dp = DropPath(drop_prob=0.5).train()
        x = torch.ones(1024, 4)
        out = dp(x)
        # Each row is either 0 or 2.0 (scaled by 1/(1-0.5)); about half zero.
        zero_rows = (out.abs().sum(dim=-1) == 0).float().mean().item()
        assert 0.3 < zero_rows < 0.7

    def test_keep_prob_is_buffer_not_parameter(self) -> None:
        dp = DropPath(drop_prob=0.3)
        assert "keep_prob" in dict(dp.named_buffers())
        assert "keep_prob" not in dict(dp.named_parameters())

    def test_extra_repr(self) -> None:
        assert "drop_prob=0.2500" in DropPath(drop_prob=0.25).extra_repr()

    def test_expected_magnitude_preserved(self) -> None:
        """Average of `x*mask/keep_prob` across many samples approaches `x`."""
        torch.manual_seed(0)
        dp = DropPath(drop_prob=0.4).train()
        x = torch.randn(4096, 8)
        out = dp(x)
        torch.testing.assert_close(out.mean(dim=0), x.mean(dim=0), atol=0.05, rtol=0.05)

    def test_packed_tokens_share_one_draw_per_sample(self) -> None:
        """With `cu_seqlens` the tokens of a sample are kept or dropped together, an empty sample included."""
        torch.manual_seed(0)
        dp = DropPath(drop_prob=0.5).train()
        lens = torch.tensor([3, 1, 0, 5] * 32)
        cu = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(dim=0)]).to(torch.int32)
        out = dp(torch.ones(int(cu[-1]), 4), cu)

        n_dropped = 0
        for b in range(lens.shape[0]):
            rows = out[cu[b] : cu[b + 1]]
            if rows.shape[0] == 0:
                continue

            # the whole sample is 0 (dropped) or 2 (kept, scaled by 1/keep_prob)
            assert (rows == rows[0, 0]).all()
            n_dropped += int(rows[0, 0] == 0)

        assert 20 < n_dropped < 76  # about half of the 96 samples with tokens

    def test_packed_batch_of_one(self) -> None:
        torch.manual_seed(0)
        dp = DropPath(drop_prob=0.5).train()
        out = dp(torch.ones(5, 4), torch.tensor([0, 5], dtype=torch.int32))
        assert (out == out[0, 0]).all()


class TestLayerScale:
    def test_forward_multiplies_per_channel(self) -> None:
        ls = LayerScale(dim=4, init_value=0.5)
        x = torch.ones(2, 3, 4)
        out = ls(x)
        torch.testing.assert_close(out, torch.full_like(x, 0.5))

    def test_gamma_is_learnable_parameter(self) -> None:
        ls = LayerScale(dim=4, init_value=1e-4)
        params = dict(ls.named_parameters())
        assert "gamma" in params
        assert params["gamma"].requires_grad
        assert params["gamma"].shape == (4,)

    def test_default_init_is_small(self) -> None:
        ls = LayerScale(dim=8)
        assert ls.gamma.abs().max().item() < 1e-3

    def test_gradient_flows(self) -> None:
        ls = LayerScale(dim=4, init_value=0.1)
        x = torch.randn(2, 4, requires_grad=True)
        loss = ls(x).sum()
        loss.backward()
        assert ls.gamma.grad is not None
        assert x.grad is not None

    def test_stacks_inside_nn_module(self) -> None:
        block = nn.Sequential(LayerScale(dim=4, init_value=0.5), nn.Linear(4, 4))
        y = block(torch.randn(2, 4))
        assert y.shape == (2, 4)
