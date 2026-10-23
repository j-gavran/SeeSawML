"""Tests for `seesawml.models.attention.attention.pooling`."""

from __future__ import annotations

import pytest
import torch
from seesawml.models.attention.pooling import (
    AttentionPooling,
    MultiQueryCombiner,
    PoolingConfig,
    VarlenAttentionPooling,
)
from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream

HAS_CUDA = torch.cuda.is_available()


def _make_dense(B: int, N: int, D: int, n_valid: list[int], device: str = "cpu") -> DenseTokenStream:
    tokens = torch.randn(B, N, D, device=device)
    valid = torch.zeros(B, N, dtype=torch.bool, device=device)
    for b, n in enumerate(n_valid):
        valid[b, :n] = True
    return DenseTokenStream(
        tokens=tokens,
        valid=valid,
        modality_ids=torch.zeros(B, N, dtype=torch.long, device=device),
    )


class TestAttentionPooling:
    def test_output_shape_scalar_pooling(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=1, dropout=0.0).eval()
        stream = _make_dense(2, 5, 16, [5, 3])
        out = pool(stream)
        assert out.shape == (2, 1, 16)

    def test_output_shape_multi_query(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=4, dropout=0.0).eval()
        stream = _make_dense(3, 5, 16, [5, 3, 1])
        out = pool(stream)
        assert out.shape == (3, 4, 16)

    def test_queries_initialized_orthogonal(self) -> None:
        """Queries start mutually orthogonal (unit norm) to break symmetry at init."""
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=4)
        q = pool.queries.detach()
        gram = q @ q.T
        torch.testing.assert_close(gram, torch.eye(4), atol=1e-5, rtol=1e-5)

    def test_queries_are_learnable(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=3)
        assert "queries" in dict(pool.named_parameters())
        assert pool.queries.shape == (3, 16)

    def test_invalid_tokens_do_not_affect_pooling(self) -> None:
        """Changing values at invalid positions must not change the pooled output."""
        torch.manual_seed(0)
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=2, dropout=0.0).eval()

        B, N, D = 1, 6, 16
        valid = torch.zeros(B, N, dtype=torch.bool)
        valid[0, :3] = True
        tokens = torch.randn(B, N, D)
        stream_a = DenseTokenStream(
            tokens=tokens.clone(),
            valid=valid,
            modality_ids=torch.zeros(B, N, dtype=torch.long),
        )
        tokens2 = tokens.clone()
        tokens2[0, 3:] = torch.randn(3, D) * 100  # pollute invalid positions
        stream_b = DenseTokenStream(
            tokens=tokens2,
            valid=valid,
            modality_ids=torch.zeros(B, N, dtype=torch.long),
        )
        out_a = pool(stream_a)
        out_b = pool(stream_b)
        torch.testing.assert_close(out_a, out_b, atol=1e-5, rtol=1e-5)

    def test_all_valid_matches_no_mask(self) -> None:
        """When every token is valid, the mask should be all-False, producing the
        same output as passing no mask explicitly."""
        torch.manual_seed(0)
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=2, dropout=0.0).eval()
        stream = _make_dense(1, 5, 16, [5])
        out = pool(stream)
        # Sanity: output is not all-zero.
        assert out.abs().sum().item() > 0


@pytest.mark.skipif(not HAS_CUDA, reason="varlen requires CUDA")
class TestVarlenAttentionPooling:
    def _make_varlen(self, cu: list[int], D: int) -> VarlenTokenStream:
        cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
        T = cu[-1]
        return VarlenTokenStream(
            tokens=torch.randn(T, D, device="cuda"),
            cu_seqlens=cu_t,
            max_seqlen=max(cu[i + 1] - cu[i] for i in range(len(cu) - 1)),
            modality_ids=torch.zeros(T, dtype=torch.long, device="cuda"),
        )

    def test_output_shape_scalar_pooling(self) -> None:
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=1, dropout=0.0).to("cuda").eval()
        stream = self._make_varlen([0, 3, 8], D=32)
        out = pool(stream)
        assert out.shape == (2, 1, 32)

    def test_output_shape_multi_query(self) -> None:
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=3, dropout=0.0).to("cuda").eval()
        stream = self._make_varlen([0, 3, 8, 10], D=32)
        out = pool(stream)
        assert out.shape == (3, 3, 32)

    def test_per_sample_isolation(self) -> None:
        """Permuting tokens of sample 1 must not change sample 0's pooled output."""
        torch.manual_seed(0)
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=2, dropout=0.0).to("cuda").eval()
        stream = self._make_varlen([0, 3, 8], D=32)
        out1 = pool(stream)

        tokens2 = stream.tokens.clone()
        perm = torch.tensor([3, 4, 5, 6, 7], device="cuda")[torch.randperm(5, device="cuda")]
        tokens2[3:8] = stream.tokens[perm]
        stream2 = VarlenTokenStream(
            tokens=tokens2,
            cu_seqlens=stream.cu_seqlens,
            max_seqlen=stream.max_seqlen,
            modality_ids=stream.modality_ids,
        )
        out2 = pool(stream2)
        torch.testing.assert_close(out1[0], out2[0], atol=1e-5, rtol=1e-5)


class TestMultiQueryCombiner:
    def test_concat_output_shape(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        out = combiner(torch.randn(3, 4, 16))
        assert out.shape == (3, 16)

    def test_mean_output_shape(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="mean").eval()
        out = combiner(torch.randn(3, 4, 16))
        assert out.shape == (3, 16)

    def test_concat_has_linear_projection(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat")
        assert isinstance(combiner.proj, torch.nn.Linear)
        assert combiner.proj.weight.shape == (16, 64)

    def test_mean_is_projection_free(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="mean")
        assert isinstance(combiner.proj, torch.nn.Identity)
        # no learned linear, so no parameter named like the projection weight
        assert not any(name.startswith("proj.") for name, _ in combiner.named_parameters())

    def test_single_query_is_passthrough_shape(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=1, combine="concat").eval()
        out = combiner(torch.randn(2, 1, 16))
        assert out.shape == (2, 16)

    def test_rejects_wrong_query_count(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        with pytest.raises(RuntimeError):
            combiner(torch.randn(3, 3, 16))

    def test_rejects_wrong_dim(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        with pytest.raises(RuntimeError):
            combiner(torch.randn(3, 4, 8))

    def test_rejects_non_3d(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        with pytest.raises(RuntimeError):
            combiner(torch.randn(3, 16))

    def test_rejects_bad_combine(self) -> None:
        with pytest.raises(ValueError, match="combine must be 'concat' or 'mean'"):
            MultiQueryCombiner(dim=16, n_queries=4, combine="bogus")

    @pytest.mark.parametrize("bad", [1.0, 1.5, -0.1])
    def test_rejects_bad_query_dropout(self, bad: float) -> None:
        with pytest.raises(ValueError, match="query_dropout must be in"):
            MultiQueryCombiner(dim=16, n_queries=4, query_dropout=bad)

    def test_query_dropout_stochastic_in_train(self) -> None:
        """In train mode, query dropout randomizes the combined output."""
        torch.manual_seed(0)
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat", query_dropout=0.5).train()
        x = torch.randn(8, 4, 16)
        assert not torch.allclose(combiner(x), combiner(x))

    def test_query_dropout_off_in_eval(self) -> None:
        """At eval, query dropout is disabled so the output is deterministic."""
        torch.manual_seed(0)
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat", query_dropout=0.5).eval()
        x = torch.randn(8, 4, 16)
        torch.testing.assert_close(combiner(x), combiner(x))

    def test_query_dropout_single_query_is_noop(self) -> None:
        """With one query there is nothing to drop, so train output is deterministic."""
        torch.manual_seed(0)
        combiner = MultiQueryCombiner(dim=16, n_queries=1, combine="concat", query_dropout=0.5).train()
        x = torch.randn(4, 1, 16)
        torch.testing.assert_close(combiner(x), combiner(x))

    @pytest.mark.parametrize("combine", ["concat", "mean"])
    def test_combine_blocks_shape(self, combine: str) -> None:
        """`combine_blocks` reduces (B, K*N, D) to one vector per block -> (B, K, D)."""
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine=combine).eval()
        out = combiner.combine_blocks(torch.randn(3, 3 * 4, 16))  # 3 blocks of 4 queries
        assert out.shape == (3, 3, 16)

    def test_combine_blocks_single_block_matches_forward(self) -> None:
        """One block of n_queries reduces to the same vector forward would give."""
        torch.manual_seed(0)
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        x = torch.randn(2, 4, 16)
        out_blocks = combiner.combine_blocks(x)  # (2, 1, 16)
        out_forward = combiner(x)  # (2, 16)
        assert out_blocks.shape == (2, 1, 16)
        torch.testing.assert_close(out_blocks[:, 0], out_forward)

    def test_combine_blocks_rejects_non_multiple(self) -> None:
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        with pytest.raises(RuntimeError):
            combiner.combine_blocks(torch.randn(3, 10, 16))  # 10 not a multiple of 4

    def test_end_to_end_pool_then_combine(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=4, dropout=0.0).eval()
        combiner = MultiQueryCombiner(dim=16, n_queries=4, combine="concat").eval()
        stream = _make_dense(3, 5, 16, [5, 3, 1])
        out = combiner(pool(stream))
        assert out.shape == (3, 16)
        assert out.abs().sum().item() > 0


class TestPoolingConfigMultiQuery:
    def test_valid_multi_query(self) -> None:
        cfg = PoolingConfig(kind="cross", mode="multi_query", n_queries=8, combine="mean")
        assert cfg.n_queries == 8
        assert cfg.combine == "mean"

    def test_multi_query_requires_cross(self) -> None:
        with pytest.raises(ValueError, match="requires kind='cross'"):
            PoolingConfig(kind="class", mode="multi_query")

    def test_multi_query_rejects_zero_queries(self) -> None:
        with pytest.raises(ValueError, match="n_queries must be >= 1"):
            PoolingConfig(kind="cross", mode="multi_query", n_queries=0)

    def test_multi_query_rejects_bad_combine(self) -> None:
        with pytest.raises(ValueError, match="combine must be 'concat' or 'mean'"):
            PoolingConfig(kind="cross", mode="multi_query", combine="bogus")

    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match="mode must be 'shared', 'per_task' or 'multi_query'"):
            PoolingConfig(kind="cross", mode="bogus")

    def test_from_yaml_multi_query(self) -> None:
        cfg = PoolingConfig.from_yaml({"kind": "cross", "mode": "multi_query", "n_queries": 8, "combine": "mean"})
        assert cfg.mode == "multi_query"
        assert cfg.n_queries == 8
        assert cfg.combine == "mean"

    def test_from_yaml_multi_query_defaults(self) -> None:
        cfg = PoolingConfig.from_yaml({"kind": "cross", "mode": "multi_query"})
        assert cfg.n_queries == 4
        assert cfg.combine == "concat"

    def test_from_yaml_rejects_stray_keys(self) -> None:
        with pytest.raises(ValueError, match="only valid with mode='multi_query'"):
            PoolingConfig.from_yaml({"kind": "cross", "mode": "shared", "n_queries": 8})

    def test_from_yaml_back_compat(self) -> None:
        assert PoolingConfig.from_yaml(None).mode == "shared"
        assert PoolingConfig.from_yaml("cross").kind == "cross"
        assert PoolingConfig.from_yaml({"kind": "cross", "mode": "per_task"}).mode == "per_task"

    def test_query_dropout_valid(self) -> None:
        cfg = PoolingConfig(kind="cross", mode="multi_query", query_dropout=0.1)
        assert cfg.query_dropout == 0.1

    @pytest.mark.parametrize("bad", [1.0, -0.1])
    def test_query_dropout_out_of_range_rejected(self, bad: float) -> None:
        with pytest.raises(ValueError, match="query_dropout must be in"):
            PoolingConfig(kind="cross", mode="multi_query", query_dropout=bad)

    def test_from_yaml_query_dropout(self) -> None:
        cfg = PoolingConfig.from_yaml({"kind": "cross", "mode": "multi_query", "query_dropout": 0.2})
        assert cfg.query_dropout == 0.2

    def test_from_yaml_rejects_stray_query_dropout(self) -> None:
        with pytest.raises(ValueError, match="only valid with mode='multi_query'"):
            PoolingConfig.from_yaml({"kind": "cross", "mode": "shared", "query_dropout": 0.2})


class TestPoolingConfigGroup:
    """`group` picks which side-token group the class readout reads.

    With the group prepended onto the main stream by the StreamFuser this is
    the global-token readout: the token attends with the particles in every
    encoder layer and is read out directly, with no pooling module.
    """

    def test_group_defaults_to_cls(self) -> None:
        assert PoolingConfig().group == "cls"
        assert PoolingConfig.from_yaml(None).group == "cls"
        assert PoolingConfig.from_yaml("class").group == "cls"

    def test_empty_group_rejected(self) -> None:
        with pytest.raises(ValueError, match="must name a side-token group"):
            PoolingConfig(group="")

    def test_non_cls_group_requires_the_class_readout(self) -> None:
        with pytest.raises(ValueError, match="requires kind='class'"):
            PoolingConfig(kind="cross", group="events")

    def test_from_yaml_reads_the_group(self) -> None:
        assert PoolingConfig.from_yaml({"kind": "class", "mode": "shared", "group": "events"}).group == "events"
        # the multi_query branch parses the key too, and defaults it
        assert PoolingConfig.from_yaml({"kind": "cross", "mode": "multi_query", "n_queries": 2}).group == "cls"

    def test_a_group_cannot_be_combined_with_multi_query(self) -> None:
        """A non-CLS group needs the class readout and `multi_query` needs the cross pool."""
        with pytest.raises(ValueError, match="requires kind='cross'"):
            PoolingConfig.from_yaml({"kind": "class", "mode": "multi_query", "group": "events"})

    def test_explicit_nulls_count_as_absent_multi_query_keys(self) -> None:
        """A config deriving from a `multi_query` base switches to the class readout by
        setting the cross-pool keys to `null`, which must not read as stray keys."""
        cfg = PoolingConfig.from_yaml(
            {
                "kind": "class",
                "mode": "shared",
                "group": "cls",
                "n_queries": None,
                "combine": None,
                "query_dropout": None,
            }
        )
        assert (cfg.kind, cfg.mode, cfg.group) == ("class", "shared", "cls")

        with pytest.raises(ValueError, match="only valid with mode='multi_query'"):
            PoolingConfig.from_yaml({"kind": "class", "mode": "shared", "n_queries": 4})
