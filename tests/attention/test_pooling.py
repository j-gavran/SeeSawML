"""Tests for `seesawml.models.attention.pooling`."""

from __future__ import annotations

from itertools import accumulate

import pytest
import torch
from seesawml.models.attention.pooling import (
    AttentionPooling,
    MultiQueryCombiner,
    PoolingConfig,
    VarlenAttentionPooling,
)
from seesawml.models.embeddings.config import VarlenTokenStream

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_dense(N: int, D: int, lens: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return padded tokens `(B, N, D)` and the mask of the real ones."""
    valid = torch.arange(N) < torch.tensor(lens).unsqueeze(-1)
    return torch.randn(len(lens), N, D), valid


class TestAttentionPooling:
    def test_output_shape_scalar_pooling(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=1, dropout=0.0).eval()
        out = pool(*_make_dense(5, 16, [5, 3]))
        assert out.shape == (2, 1, 16)

    def test_output_shape_multi_query(self) -> None:
        pool = AttentionPooling(dim=16, heads=2, dim_head=8, num_queries=4, dropout=0.0).eval()
        out = pool(*_make_dense(5, 16, [5, 3, 1]))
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
        tokens, valid = _make_dense(6, 16, [3])
        polluted = tokens.clone()
        polluted[0, 3:] = torch.randn(3, 16) * 100

        torch.testing.assert_close(pool(tokens, valid), pool(polluted, valid), atol=1e-5, rtol=1e-5)


class TestVarlenAttentionPooling:
    """On the triton kernel with CUDA and on the math kernel without."""

    @staticmethod
    def _pool(num_queries: int) -> VarlenAttentionPooling:
        torch.manual_seed(0)
        pool = VarlenAttentionPooling(dim=32, heads=2, dim_head=16, num_queries=num_queries, dropout=0.0)
        return pool.to(DEVICE).eval()

    @staticmethod
    def _pack(tokens: torch.Tensor, lens: list[int]) -> VarlenTokenStream:
        return VarlenTokenStream(
            tokens=tokens,
            cu_seqlens=torch.tensor(list(accumulate(lens, initial=0)), dtype=torch.int32, device=DEVICE),
            max_seqlen=max(lens),
            modality_ids=torch.zeros(tokens.shape[0], dtype=torch.long, device=DEVICE),
        )

    @pytest.mark.parametrize("num_queries", [1, 3])
    def test_matches_the_dense_pool(self, num_queries: int) -> None:
        """Both pools read the same tokens with the same weights, the third event has none."""
        lens = [6, 3, 0, 1]
        varlen_pool = self._pool(num_queries)
        dense_pool = AttentionPooling(dim=32, heads=2, dim_head=16, num_queries=num_queries, dropout=0.0)
        dense_pool.load_state_dict(varlen_pool.state_dict())
        dense_pool.to(DEVICE).eval()
        tokens, valid = (t.to(DEVICE) for t in _make_dense(6, 32, lens))

        out = varlen_pool(self._pack(tokens[valid], lens))

        assert out.shape == (4, num_queries, 32)
        torch.testing.assert_close(out, dense_pool(tokens, valid), atol=1e-5, rtol=1e-5)

    def test_reads_a_set(self) -> None:
        """The order of the tokens of one event changes neither its own output nor that of the others."""
        pool = self._pool(num_queries=2)
        tokens = torch.randn(8, 32, device=DEVICE)
        permuted = tokens[[0, 1, 2, 7, 5, 3, 6, 4]]
        torch.testing.assert_close(
            pool(self._pack(tokens, [3, 5])), pool(self._pack(permuted, [3, 5])), atol=1e-5, rtol=1e-5
        )

    def test_reads_only_its_own_event(self) -> None:
        pool = self._pool(num_queries=2)
        tokens = torch.randn(8, 32, device=DEVICE)
        other = torch.cat([tokens[:3], torch.randn(5, 32, device=DEVICE)])

        out, out_other = pool(self._pack(tokens, [3, 5])), pool(self._pack(other, [3, 5]))
        torch.testing.assert_close(out[0], out_other[0], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(out[1], out_other[1])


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
        out = combiner(pool(*_make_dense(5, 16, [5, 3, 1])))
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
