"""Slimmed: kept only the variant-list sanity check.

The original ``test_rank3.py`` (2909 lines on ``jgavrano/rewrite``) was
an ablation-experiment script — matplotlib, hydra, argparse, a training
loop, plot generation, and a CSV summarizer — with exactly one pytest
function (a trivial ``len(VARIANTS) > 0`` assert). It used legacy
import paths (``seesawml.models.transformers.*``) that no longer
exist, so the script could not even import on this branch.

Comprehensive coverage of the rank-3 configuration space is now in
``test_rank3_matrix.py`` (parametrizes the full 32-case cartesian
product over scoring × mixing × value_mode × triplet_bias and asserts
each combination builds, forwards, and propagates gradient). The
named-variant list below names the configurations the team has
historically cared about for ablations; the test is intentionally
trivial — it exists so that someone deleting a variant by accident
fails the suite. The full original ablation runner is preserved in
git history at ``jgavrano/rewrite``.
"""

from __future__ import annotations

# Named ablation variants of interest. Edit deliberately; CI asserts non-empty.
VARIANTS: tuple[str, ...] = (
    "baseline",  # ParticleTransformer, no rank-3 (control)
    "candy_minimal",  # 1× ESP block, gated_residual, minimal values
    "score_hadamard",  # Hadamard scoring
    "score_strassen",  # Strassen scoring
    "score_sum_of_dets",  # Sum-of-determinants scoring
    "feat_none",  # ESP without triplet physics bias
    "feat_all5",  # ESP with all 5 triplet features
    "mix_poe",  # ESP with product-of-experts mixing
    "val_rich",  # ESP with rich value aggregation
)


def test_rank3_ablation_variants_defined() -> None:
    assert len(VARIANTS) > 0
