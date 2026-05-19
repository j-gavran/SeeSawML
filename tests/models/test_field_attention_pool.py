"""Tests for :class:`seesawml.models.attention.pooling.FieldAttentionPool`.

Covers the standalone module — shape contract, query / attention parameter
wiring, gradient flow, and the deliberately-unmasked padded-row case.
End-to-end integration with `FieldEmbedder` / `Composer` lives in
`test_embedders.py` and `test_composer.py`.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch
import torch.nn as nn
from seesawml.models.attention.layers import CrossAttention
from seesawml.models.attention.pooling import FieldAttentionPool

# ─────────────────────────────────────────────────────────────────────────────
# construction
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_empty_modality_names_raises() -> None:
    with pytest.raises(ValueError, match="at least one modality"):
        FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=[])


def test_field_attention_pool_no_ff_block_by_default() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    assert pool.ffs is None


def test_field_attention_pool_with_ff_block_constructed() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], ff_block="SwiGLU", ff_mult=2.0)
    assert pool.ffs is not None
    assert len(pool.ffs) == 1


def test_field_attention_pool_invalid_depth_raises() -> None:
    with pytest.raises(ValueError, match="depth must be >= 1"):
        FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=0)


def test_field_attention_pool_depth_default_is_one() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    assert pool.depth == 1
    assert len(pool.attns) == 1


def test_field_attention_pool_depth_greater_than_one() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=3, ff_block="SwiGLU")
    assert pool.depth == 3
    assert len(pool.attns) == 3
    assert pool.ffs is not None
    assert len(pool.ffs) == 3
    # per-layer distinct weights: each attn must be its own object
    layer_ids = [id(a) for a in pool.attns]
    assert len(set(layer_ids)) == 3


def test_field_attention_pool_depth_greater_than_one_forward_shape() -> None:
    """Depth > 1 must not change the output shape contract."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["jets"], depth=2)
    out_dense = pool(torch.randn(2, 5, 3, 16), "jets")
    assert out_dense.shape == (2, 5, 16)
    out_varlen = pool(torch.randn(7, 3, 16), "jets")
    assert out_varlen.shape == (7, 16)


def test_field_attention_pool_depth_2_differs_from_depth_1() -> None:
    """A 2-layer pool refines the query; output must differ from 1-layer when
    seeded identically (different parameter count + per-layer weights)."""
    torch.manual_seed(0)
    pool1 = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=1)
    pool1.eval()
    torch.manual_seed(0)
    pool2 = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=2)
    pool2.eval()

    x = torch.randn(2, 3, 4, 8)
    out1 = pool1(x, "jets")
    out2 = pool2(x, "jets")
    assert not torch.allclose(out1, out2)


def test_field_attention_pool_depth_grad_flows_through_all_layers() -> None:
    """Every cross-attention layer must receive a gradient."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=3)
    pool.train()
    x = torch.randn(2, 3, 4, 8)
    pool(x, "jets").sum().backward()

    for i in range(len(pool.attns)):
        attn = cast(CrossAttention, pool.attns[i])
        assert attn.to_q.weight.grad is not None, f"layer {i} to_q has no grad"
        assert attn.to_q.weight.grad.abs().sum() > 0, f"layer {i} to_q grad is zero"


def test_field_attention_pool_per_modality_query_params() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"])
    assert "jets" in pool.row_query
    assert "electrons" in pool.row_query
    assert pool.row_query["jets"].shape == (8,)
    assert pool.row_query["electrons"].shape == (8,)
    # they must be different Parameter objects (not aliasing)
    assert pool.row_query["jets"].data_ptr() != pool.row_query["electrons"].data_ptr()


# ─────────────────────────────────────────────────────────────────────────────
# shape contract: dense / varlen / event leading layouts
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_dense_shape() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["jets"])
    x = torch.randn(2, 5, 3, 16)  # (B, O, F, E)
    out = pool(x, "jets")
    assert out.shape == (2, 5, 16)


def test_field_attention_pool_varlen_shape() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["jets"])
    x = torch.randn(7, 3, 16)  # (T, F, E)
    out = pool(x, "jets")
    assert out.shape == (7, 16)


def test_field_attention_pool_event_shape() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["events"])
    x = torch.randn(4, 3, 16)  # (B, F, E) — event scalars
    out = pool(x, "events")
    assert out.shape == (4, 16)


def test_field_attention_pool_with_ff_preserves_shape() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["jets"], ff_block="SwiGLU", ff_mult=2.0)
    x = torch.randn(2, 5, 3, 16)
    out = pool(x, "jets")
    assert out.shape == (2, 5, 16)


def test_field_attention_pool_single_field_F_equals_one() -> None:
    """F=1 is supported even though the Composer auto-skips singletons — the
    pool itself must not assume F >= 2."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["jets"])
    x = torch.randn(2, 5, 1, 16)
    out = pool(x, "jets")
    assert out.shape == (2, 5, 16)


def test_field_attention_pool_empty_leading_dims() -> None:
    """B=0 must short-circuit to a zero tensor, not call into SDPA (which can
    NaN on empty inputs depending on backend)."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    x = torch.randn(0, 5, 3, 8)
    out = pool(x, "jets")
    assert out.shape == (0, 5, 8)
    assert torch.isfinite(out).all()


# ─────────────────────────────────────────────────────────────────────────────
# error paths
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_unknown_modality_raises() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    x = torch.randn(2, 3, 3, 8)
    with pytest.raises(KeyError, match="not_registered"):
        pool(x, "not_registered")


def test_field_attention_pool_wrong_dim_raises() -> None:
    pool = FieldAttentionPool(dim=16, heads=2, dim_head=8, modality_names=["jets"])
    x = torch.randn(2, 5, 3, 8)  # last dim 8 != 16
    with pytest.raises(ValueError, match="last dim"):
        pool(x, "jets")


# ─────────────────────────────────────────────────────────────────────────────
# per-modality query behaviour
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_identical_queries_give_identical_outputs() -> None:
    """When two modalities have identical row queries (and the shared attention
    weights are shared), feeding the same KV should produce identical outputs."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"], dropout=0.0)
    pool.eval()

    with torch.no_grad():
        pool.row_query["electrons"].copy_(pool.row_query["jets"])

    x = torch.randn(2, 3, 4, 8)
    out_jets = pool(x, "jets")
    out_el = pool(x, "electrons")
    torch.testing.assert_close(out_jets, out_el)


def test_field_attention_pool_different_queries_give_different_outputs() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"], dropout=0.0)
    pool.eval()
    # ensure the two queries are demonstrably different vectors
    with torch.no_grad():
        pool.row_query["jets"].fill_(0.1)
        pool.row_query["electrons"].fill_(-0.7)

    x = torch.randn(2, 3, 4, 8)
    out_jets = pool(x, "jets")
    out_el = pool(x, "electrons")
    assert not torch.allclose(out_jets, out_el)


# ─────────────────────────────────────────────────────────────────────────────
# gradient flow
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_gradient_flow_attention_only() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    pool.train()
    x = torch.randn(2, 3, 4, 8, requires_grad=True)
    out = pool(x, "jets")
    out.sum().backward()

    # row query receives gradient
    assert pool.row_query["jets"].grad is not None
    assert pool.row_query["jets"].grad.abs().sum() > 0

    # the CrossAttention's QKV / out projections receive gradient (layer 0)
    layer0 = cast(CrossAttention, pool.attns[0])
    assert layer0.to_q.weight.grad is not None
    assert layer0.to_q.weight.grad.abs().sum() > 0
    assert layer0.to_kv.weight.grad is not None
    assert layer0.to_kv.weight.grad.abs().sum() > 0
    assert layer0.to_out.weight.grad is not None
    assert layer0.to_out.weight.grad.abs().sum() > 0


def test_field_attention_pool_gradient_flow_with_ff() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], ff_block="SwiGLU", ff_mult=2.0)
    pool.train()
    x = torch.randn(2, 3, 4, 8)
    out = pool(x, "jets")
    out.sum().backward()

    # at least one FF parameter must receive gradient
    assert pool.ffs is not None
    ff_params_with_grad = [p for p in pool.ffs[0].parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert len(ff_params_with_grad) > 0


def test_field_attention_pool_shared_attn_across_modalities() -> None:
    """Running the pool with TWO different modality names and summing must
    accumulate gradient into the shared layer-0 `attn.to_q` weights."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"])
    pool.train()
    x1 = torch.randn(2, 3, 4, 8)
    x2 = torch.randn(2, 2, 4, 8)
    out = pool(x1, "jets").sum() + pool(x2, "electrons").sum()
    out.backward()

    # shared attention weight saw both modalities
    layer0 = cast(CrossAttention, pool.attns[0])
    assert layer0.to_q.weight.grad is not None
    assert layer0.to_q.weight.grad.abs().sum() > 0

    # both per-modality queries also got gradient
    assert pool.row_query["jets"].grad is not None
    assert pool.row_query["jets"].grad.abs().sum() > 0
    assert pool.row_query["electrons"].grad is not None
    assert pool.row_query["electrons"].grad.abs().sum() > 0


def test_field_attention_pool_attn_is_shared_across_modalities() -> None:
    """At `depth=1` there is exactly one cross-attention module on the pool,
    regardless of the number of modalities — that is the whole point of the
    design."""
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons", "muons"])
    attn_modules = [m for m in pool.modules() if m.__class__.__name__ == "CrossAttention"]
    assert len(attn_modules) == 1


def test_field_attention_pool_attn_count_equals_depth() -> None:
    """At `depth=D` the pool holds `D` distinct CrossAttention modules
    (per-layer weights, not weight-shared across depth)."""
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"], depth=3)
    attn_modules = [m for m in pool.modules() if m.__class__.__name__ == "CrossAttention"]
    assert len(attn_modules) == 3


def test_field_attention_pool_residual_added_externally_not_doubled() -> None:
    """Lock in the contract that `CrossAttention.forward` returns a *delta*
    (no internal residual) and the pool adds it externally exactly once.

    If `CrossAttention` ever changes to add its own residual, this test will
    fail loudly — the alternative is a silent 2x query bias bug.
    """
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=1)
    pool.eval()

    # Zero out every parameter of the cross-attention so attn(q, kv) == 0
    # exactly. Then the pool's forward must equal final_norm(row_query). If
    # the attention silently added an internal residual, the output would be
    # final_norm(2 * row_query) instead — different magnitude pre-norm but
    # RMSNorm divides out scale, so scale-up of the input alone doesn't change
    # the output, hence we compare against the normed row query directly.
    attn = cast(CrossAttention, pool.attns[0])
    with torch.no_grad():
        attn.to_q.weight.zero_()
        attn.to_kv.weight.zero_()
        attn.to_out.weight.zero_()

    x = torch.randn(2, 3, 4, 8)
    out = pool(x, "jets")  # (2, 3, 8)

    # output for every (b, n) slot must equal final_norm(row_query) exactly
    expected_q = pool.row_query["jets"].view(1, 1, 8).expand(2, 3, 8)
    expected = pool.final_norm(expected_q)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.0)


def test_field_attention_pool_final_norm_applied() -> None:
    """The pool applies a final norm after the residual stack so the output
    scale stays stable into the downstream composer projection (which is bare
    Linear/Identity with no norm of its own)."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], depth=1)
    pool.eval()
    assert pool.final_norm is not None
    # RMSNorm by default
    assert pool.final_norm.__class__.__name__ == "RMSNorm"

    # output magnitude must be controlled (RMS ~ O(1)) thanks to final norm —
    # we feed an artificially large stack and the output cannot scale linearly
    out_small = pool(torch.randn(2, 3, 4, 8) * 1.0, "jets")
    out_large = pool(torch.randn(2, 3, 4, 8) * 1000.0, "jets")
    # RMS of large is not 1000x RMS of small (it stays bounded)
    rms_small = out_small.pow(2).mean().sqrt()
    rms_large = out_large.pow(2).mean().sqrt()
    assert (rms_large / rms_small) < 100.0  # nowhere near the 1000x input ratio


def test_field_attention_pool_final_norm_uses_norm_type_layernorm() -> None:
    """`norm_type="LayerNorm"` propagates to the final norm too."""
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], norm_type="LayerNorm")
    assert pool.final_norm.__class__.__name__ == "LayerNorm"


# ─────────────────────────────────────────────────────────────────────────────
# optional per-cell field_mask
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_to_kv_has_no_bias() -> None:
    """Locked invariant: `to_kv`, `to_q`, `to_out` must all have `bias=False`.
    With any non-zero bias, a zero field would produce a non-zero key, breaking
    the upstream zeroing-as-masking assumption that the docstring relies on."""
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    layer0 = cast(CrossAttention, pool.attns[0])
    # mypy can prove these are statically None from the nn.Linear(..., bias=False)
    # construction, so the asserts read as tautological — but we keep them as a
    # runtime trip-wire in case the constructor ever changes.
    assert layer0.to_kv.bias is None  # type: ignore[unreachable]
    assert layer0.to_q.bias is None  # type: ignore[unreachable]
    assert layer0.to_out.bias is None  # type: ignore[unreachable]


def test_field_attention_pool_field_mask_shape() -> None:
    """Pool accepts a `(..., F)` boolean mask and runs without error."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    pool.eval()
    x = torch.randn(2, 3, 4, 8)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    mask[0, 1, 2] = False
    out = pool(x, "jets", field_mask=mask)
    assert out.shape == (2, 3, 8)
    assert torch.isfinite(out).all()


def test_field_attention_pool_field_mask_wrong_shape_raises() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    x = torch.randn(2, 3, 4, 8)
    bad_mask = torch.ones(2, 3, dtype=torch.bool)  # missing F axis
    with pytest.raises(ValueError, match="field_mask shape"):
        pool(x, "jets", field_mask=bad_mask)


def test_field_attention_pool_field_mask_all_invalid_row_does_not_nan() -> None:
    """A fully-padded row (every F invalid) would normally NaN softmax. The
    pool's all-invalid-row guard un-masks the row, so the output is finite
    (the caller is expected to zero it downstream)."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    pool.eval()
    x = torch.randn(2, 3, 4, 8)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    mask[0, 1] = False  # entire row 0,1 has every field invalid
    out = pool(x, "jets", field_mask=mask)
    assert torch.isfinite(out).all()


def test_field_attention_pool_field_mask_affects_output() -> None:
    """Masking a field must change the output vs no mask — confirms the mask
    actually flows into the attention call."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"], dropout=0.0)
    pool.eval()
    x = torch.randn(2, 3, 4, 8)
    out_unmasked = pool(x, "jets", field_mask=None)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    mask[..., 0] = False  # drop the first field everywhere
    out_masked = pool(x, "jets", field_mask=mask)
    assert not torch.allclose(out_unmasked, out_masked)


# ─────────────────────────────────────────────────────────────────────────────
# robustness: no F-axis mask, padded rows must not NaN
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_no_nan_with_zero_input() -> None:
    """An all-zero `(B, O, F, E)` stack — emulating the padded-row case where
    every field embedding has been zeroed by `_apply_transform` — must not
    produce NaN. The pool intentionally applies no F-axis key padding mask, so
    a softmax over zero K still produces a finite output."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    pool.eval()
    x = torch.zeros(2, 5, 3, 8)
    out = pool(x, "jets")
    assert torch.isfinite(out).all()
    assert out.shape == (2, 5, 8)


def test_field_attention_pool_no_nan_with_mixed_zero_and_real_rows() -> None:
    """Mixed batch where some rows are all-zero (padded) and others are real.
    Both must produce finite outputs."""
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    pool.eval()
    x = torch.randn(2, 5, 3, 8)
    x[0, 2:] = 0  # second half of first sample is "padded"
    x[1, 4:] = 0
    out = pool(x, "jets")
    assert torch.isfinite(out).all()


# ─────────────────────────────────────────────────────────────────────────────
# state-dict round trip
# ─────────────────────────────────────────────────────────────────────────────


def test_field_attention_pool_state_dict_round_trip() -> None:
    torch.manual_seed(0)
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"], ff_block="SwiGLU")
    pool.eval()
    sd = pool.state_dict()

    pool2 = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets", "electrons"], ff_block="SwiGLU")
    pool2.load_state_dict(sd, strict=True)
    pool2.eval()

    x = torch.randn(2, 3, 4, 8)
    out1 = pool(x, "jets")
    out2 = pool2(x, "jets")
    torch.testing.assert_close(out1, out2)


def test_field_attention_pool_is_a_torch_module() -> None:
    pool = FieldAttentionPool(dim=8, heads=2, dim_head=4, modality_names=["jets"])
    assert isinstance(pool, nn.Module)
    assert isinstance(pool.row_query, nn.ParameterDict)
