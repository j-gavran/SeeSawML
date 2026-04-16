"""Tests for varlen valid-particle filtering in JaggedPreprocessor._varlen_forward.

When some particles are marked invalid in the varlen path, the preprocessor
must filter them out after the culens_perm reorder and return updated culens
that reflect the reduced per-batch-element counts.
"""

import numpy as np
import torch
from f9columnar.utils.hdf5_dataloader_helpers import torch_compute_varlen_reorder_perm
from seesawml.models.embeddings.preprocessors import JaggedPreprocessor
from test_preprocessing import _make_preprocessor_args

D = 16


def _make_varlen_inputs(
    batch: int,
    num_objects: int,
    num_numer: int,
    num_categ: int,
    num_cat_values: int = 5,
    particles_per_event: list[list[int]] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Build packed varlen tensors, per-type culens, and the combined perm/culens.

    Returns (Xs, valid, per_type_culens, culens_perm, combined_culens).
    """
    total_feats = num_numer + num_categ

    if particles_per_event is None:
        # default: 3 particles per event for every type
        particles_per_event = [[3] * batch for _ in range(num_objects)]

    Xs: list[torch.Tensor] = []
    valids: list[torch.Tensor] = []
    per_type_culens: list[torch.Tensor] = []

    for t in range(num_objects):
        lengths = particles_per_event[t]
        total = sum(lengths)
        x = torch.randn(total, total_feats)
        if num_categ > 0:
            x[:, num_numer:] = torch.randint(0, num_cat_values, (total, num_categ)).float()

        Xs.append(x)
        valids.append(torch.ones(total, dtype=torch.bool))

        culens = torch.tensor([0] + list(np.cumsum(lengths)), dtype=torch.int32)
        per_type_culens.append(culens)

    perm, combined_culens = torch_compute_varlen_reorder_perm(per_type_culens)
    return Xs, valids, per_type_culens, perm, combined_culens


class TestVarlenAllValid:
    """Baseline: all-valid varlen should produce correct shapes and culens."""

    def test_output_shape(self) -> None:
        torch.manual_seed(0)
        B, T = 3, 2
        num_numer, num_categ = 3, 1

        args = _make_preprocessor_args(
            num_objects=T,
            num_numer=num_numer,
            num_categ=num_categ,
            embedding_dim=D,
            reduction="mean",
        )
        model = JaggedPreprocessor(**args)
        model.eval()

        particles = [[2, 3, 4], [1, 2, 3]]  # per type, per event
        Xs, valid, _, perm, culens = _make_varlen_inputs(
            B,
            T,
            num_numer,
            num_categ,
            particles_per_event=particles,
        )
        total_particles = sum(sum(p) for p in particles)

        x_jagged, out_culens = model(Xs, valid, culens_perm=perm, culens=culens)

        assert x_jagged.shape == (total_particles, D)
        assert torch.equal(out_culens, culens), "culens should be unchanged when all valid"

    def test_culens_sum_matches_output_rows(self) -> None:
        torch.manual_seed(1)
        B, T = 4, 2
        num_numer, num_categ = 3, 1

        args = _make_preprocessor_args(
            num_objects=T,
            num_numer=num_numer,
            num_categ=num_categ,
            embedding_dim=D,
            reduction="mean",
        )
        model = JaggedPreprocessor(**args)
        model.eval()

        Xs, valid, _, perm, culens = _make_varlen_inputs(B, T, num_numer, num_categ)
        x_jagged, out_culens = model(Xs, valid, culens_perm=perm, culens=culens)

        assert x_jagged.shape[0] == int(out_culens[-1].item())


class TestVarlenValidFiltering:
    """Core tests: invalid particles should be removed and culens updated."""

    def _run(
        self,
        particles: list[list[int]],
        invalid_indices: dict[int, list[int]],
        num_numer: int = 3,
        num_categ: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Run the preprocessor with some particles marked invalid.

        Returns (x_filtered, culens_filtered, x_allvalid, culens_allvalid, B).
        """
        B = len(particles[0])
        T = len(particles)

        args = _make_preprocessor_args(
            num_objects=T,
            num_numer=num_numer,
            num_categ=num_categ,
            embedding_dim=D,
            reduction="mean",
        )
        model = JaggedPreprocessor(**args)
        model.eval()

        # --- all-valid reference ---
        Xs_ref, valid_ref, _, perm_ref, culens_ref = _make_varlen_inputs(
            B,
            T,
            num_numer,
            num_categ,
            particles_per_event=particles,
        )

        # --- copy and mark some particles invalid ---
        Xs = [x.clone() for x in Xs_ref]
        valid = [v.clone() for v in valid_ref]
        for t, indices in invalid_indices.items():
            for idx in indices:
                valid[t][idx] = False

        # need original per-type culens to recompute perm
        _, _, per_type_culens, perm, culens = _make_varlen_inputs(
            B,
            T,
            num_numer,
            num_categ,
            particles_per_event=particles,
        )

        with torch.no_grad():
            x_filtered, culens_filtered = model(Xs, valid, culens_perm=perm, culens=culens)
            x_allvalid, culens_allvalid = model(Xs_ref, valid_ref, culens_perm=perm_ref, culens=culens_ref)

        return x_filtered, culens_filtered, x_allvalid, culens_allvalid, B

    def test_output_rows_decrease(self) -> None:
        """Filtering should reduce the number of output rows."""
        torch.manual_seed(10)
        particles = [[3, 3], [2, 2]]  # T=2, B=2 -> 10 total
        invalid = {0: [1, 4]}  # remove 2 particles from type 0

        x_filt, culens_filt, x_all, culens_all, B = self._run(particles, invalid)

        assert x_filt.shape[0] == x_all.shape[0] - 2
        assert int(culens_filt[-1].item()) == x_filt.shape[0]

    def test_culens_per_batch_element(self) -> None:
        """Each batch element's culens segment should reflect its valid count."""
        torch.manual_seed(20)
        # B=3, T=2: type0 has [4,2,3] particles, type1 has [1,3,2]
        particles = [[4, 2, 3], [1, 3, 2]]
        # invalidate particle indices 0,1 in type0 (belong to batch 0, which has 4 particles)
        invalid = {0: [0, 1]}

        _, culens_filt, _, culens_all, B = self._run(particles, invalid)

        lengths_all = (culens_all[1:] - culens_all[:-1]).long()
        lengths_filt = (culens_filt[1:] - culens_filt[:-1]).long()

        # batch 0: had (4+1)=5 tokens, lost 2 -> 3
        assert lengths_filt[0] == lengths_all[0] - 2
        # batch 1 and 2: unchanged
        assert lengths_filt[1] == lengths_all[1]
        assert lengths_filt[2] == lengths_all[2]

    def test_culens_starts_at_zero(self) -> None:
        torch.manual_seed(30)
        particles = [[3, 3], [2, 2]]
        invalid = {1: [0]}

        _, culens_filt, _, _, _ = self._run(particles, invalid)
        assert culens_filt[0] == 0

    def test_all_invalid_in_one_batch_element(self) -> None:
        """If all particles in one batch element are invalid, its segment should be empty."""
        torch.manual_seed(40)
        # B=2, T=1: type0 has [2, 3]
        particles = [[2, 3]]
        # invalidate both particles in batch element 0 (indices 0, 1)
        invalid = {0: [0, 1]}

        x_filt, culens_filt, _, _, B = self._run(particles, invalid)

        lengths = (culens_filt[1:] - culens_filt[:-1]).long()
        assert lengths[0] == 0, "Batch element with all-invalid should have 0 tokens"
        assert lengths[1] == 3
        assert x_filt.shape[0] == 3

    def test_gradient_flows(self) -> None:
        """Gradients should flow through the filtered varlen path."""
        torch.manual_seed(50)
        B, T = 2, 1
        num_numer, num_categ = 3, 1

        args = _make_preprocessor_args(
            num_objects=T,
            num_numer=num_numer,
            num_categ=num_categ,
            embedding_dim=D,
            reduction="mean",
        )
        model = JaggedPreprocessor(**args)
        model.train()

        particles = [[4, 3]]
        Xs, valid, _, perm, culens = _make_varlen_inputs(
            B,
            T,
            num_numer,
            num_categ,
            particles_per_event=particles,
        )
        # make Xs require grad
        Xs = [x.detach().requires_grad_(True) for x in Xs]
        valid[0][0] = False  # invalidate one particle

        x_jagged, out_culens = model(Xs, valid, culens_perm=perm, culens=culens)
        loss = x_jagged.sum()
        loss.backward()

        assert Xs[0].grad is not None
        assert Xs[0].grad.shape == Xs[0].shape

    def test_matches_manual_filtering(self) -> None:
        """Varlen filtering should match manually pre-filtering the packed tensors."""
        torch.manual_seed(60)
        B, T = 2, 2
        num_numer, num_categ = 3, 1

        args = _make_preprocessor_args(
            num_objects=T,
            num_numer=num_numer,
            num_categ=num_categ,
            embedding_dim=D,
            reduction="mean",
        )
        model = JaggedPreprocessor(**args)
        model.eval()

        particles = [[3, 4], [2, 3]]
        Xs_orig, _, per_type_culens_list, perm, culens = _make_varlen_inputs(
            B,
            T,
            num_numer,
            num_categ,
            particles_per_event=particles,
        )

        # mark specific particles invalid
        valid = [torch.ones(x.shape[0], dtype=torch.bool) for x in Xs_orig]
        valid[0][1] = False  # type 0, particle 1
        valid[1][3] = False  # type 1, particle 3

        # --- approach 1: let the preprocessor handle filtering ---
        with torch.no_grad():
            x_auto, culens_auto = model(
                [x.clone() for x in Xs_orig],
                [v.clone() for v in valid],
                culens_perm=perm,
                culens=culens,
            )

        # --- approach 2: manually pre-filter, recompute perm, run all-valid ---
        Xs_manual = []
        culens_manual = []
        for t in range(T):
            mask = valid[t].bool()
            Xs_manual.append(Xs_orig[t][mask])
            c = per_type_culens_list[t]
            new_lens = []
            for b in range(B):
                new_lens.append(mask[c[b] : c[b + 1]].sum().item())
            culens_manual.append(torch.tensor([0] + list(np.cumsum(new_lens)), dtype=torch.int32))

        perm_manual, culens_combined_manual = torch_compute_varlen_reorder_perm(culens_manual)
        valid_manual = [torch.ones(x.shape[0], dtype=torch.bool) for x in Xs_manual]

        with torch.no_grad():
            x_manual, culens_manual_out = model(
                Xs_manual,
                valid_manual,
                culens_perm=perm_manual,
                culens=culens_combined_manual,
            )

        assert torch.allclose(x_auto, x_manual, atol=1e-5), "Auto-filtered output should match manual filtering"
        assert torch.equal(culens_auto.long(), culens_manual_out.long()), "Auto-filtered culens should match manual"
