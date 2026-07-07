r"""Unit tests for the OPT-IN nll beta-NLL mode of
:class:`seesawml.models.tasks.weight_regression.MeanWeightRegressionTask` and the
``mu``-slicing it requires downstream.

The nll head emits ``2K = [mu_0..mu_{K-1}, log_var_0..log_var_{K-1}]`` and
trains with beta-NLL. The composition + trackers consume only the mean block ``mu_k`` via
:func:`seesawml.calibration.weight_composition.weight_head_mean`. These tests pin the
contract the adversarial review flagged as untested:

  (i)   weight_head_mean: identity for width K, first-K for 2K, raises on other widths;
  (ii)  output_dim = 2K when nll, K otherwise; from_config detection;
  (iii) the beta-NLL minimizer is the conditional MEAN (not the median) on skewed data,
        for beta in {0, 0.5, 1}, with exp(s) -> the conditional variance;
  (iv)  WeightHeadClosureTrackerTask emits ``sigma2_<class>`` = E[exp(s)] for a 2K head
        and omits it for a plain-K head, with closure scalars unaffected;
  (v)   FactorizedPosteriorWrapper composition with a 2K weight head equals composition
        with its K mu-block (the 2K head never leaks into pi).
"""

from typing import Any

import pytest
import torch
from torch import nn

from seesawml.calibration.weight_composition import (
    FactorizedPosteriorWrapper,
    weight_head_mean,
)
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.monitoring.weight_correction_trackers import WeightHeadClosureTrackerTask


class _View:
    def __init__(self, y: torch.Tensor, w: torch.Tensor) -> None:
        self.y = y.long()
        self.w = w.double()
        self.inputs: dict = {}


# (i) -----------------------------------------------------------------------------------
def test_weight_head_mean_identity_slice_and_raise() -> None:
    K = 4
    gK = torch.randn(7, K)
    g2K = torch.randn(7, 2 * K)
    assert weight_head_mean(gK, K) is gK  # plain head: returned unchanged (same object)
    sliced = weight_head_mean(g2K, K)
    assert sliced.shape == (7, K) and torch.equal(sliced, g2K[:, :K])
    with pytest.raises(ValueError):
        weight_head_mean(torch.randn(7, 3 * K), K)  # malformed width -> loud failure


# (ii) ----------------------------------------------------------------------------------
def test_output_dim_and_from_config_detection() -> None:
    Z = [1e-3, 1e-2, 0.5]
    assert MeanWeightRegressionTask(n_classes=3, z_per_class=Z, nll=True).output_dim == 6
    assert MeanWeightRegressionTask(n_classes=3, z_per_class=Z).output_dim == 3  # plain
    base = {"classes": ["a", "b", "c"], "z_per_class": Z}
    assert MeanWeightRegressionTask.from_config({**base, "nll": True}).nll
    assert MeanWeightRegressionTask.from_config({**base, "loss": "nll"}).nll
    assert MeanWeightRegressionTask.from_config({**base, "loss": "beta_nll"}).nll
    t_def = MeanWeightRegressionTask.from_config(base)
    assert not t_def.nll and t_def.beta == 0.5
    # a non-hetero loss name must NOT switch the mode on
    assert not MeanWeightRegressionTask.from_config({**base, "loss": "focal"}).nll
    # beta validated only on the hetero path
    with pytest.raises(ValueError):
        MeanWeightRegressionTask(n_classes=3, z_per_class=Z, nll=True, beta=1.5)
    MeanWeightRegressionTask(n_classes=3, z_per_class=Z, nll=False, beta=9.0)  # ignored, no raise


def test_beta_nll_loss_finite_and_grad() -> None:
    K = 3
    t = MeanWeightRegressionTask(n_classes=K, z_per_class=[1e-3, 1e-2, 0.5], nll=True, beta=0.5)
    B = 128
    v = _View(torch.randint(0, K, (B,)), torch.randn(B) * 0.1)
    logits = torch.randn(B, 2 * K, requires_grad=True)
    loss = t.loss(logits, v)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # both the mu block (cols 0..K-1) and the log-var block (cols K..2K-1) receive gradient
    assert logits.grad[:, :K].abs().sum() > 0 and logits.grad[:, K:].abs().sum() > 0


# (iii) ---------------------------------------------------------------------------------
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_beta_nll_minimizer_is_conditional_mean(beta: float) -> None:
    """Two skewed lognormal buckets with different mean AND variance: a saturated
    (mu_b, s_b) model fit by beta-NLL must converge mu_b -> E[t|b] (the MEAN, not the
    median) and exp(s_b) -> Var(t|b), for every beta in [0, 1]."""
    torch.manual_seed(0)
    n = 100_000
    t0 = torch.distributions.LogNormal(0.0, 0.5).sample((n,)).double()  # mean 1.133, median 1.0
    t1 = 2.0 + torch.distributions.LogNormal(0.5, 1.0).sample((n,)).double()  # mean 4.718, median 3.649
    m0, med0, var0 = t0.mean(), t0.median(), t0.var(unbiased=False)
    m1, med1, var1 = t1.mean(), t1.median(), t1.var(unbiased=False)
    p = torch.zeros(4, dtype=torch.double, requires_grad=True)  # [mu0, mu1, s0, s1]
    opt = torch.optim.Adam([p], lr=0.03)
    for _ in range(2500):
        opt.zero_grad()
        loss = p.new_zeros(())
        for t, mu, s in ((t0, p[0], p[2]), (t1, p[1], p[3])):
            sc = s.clamp(-15, 15)
            nll = 0.5 * ((t - mu) ** 2 * torch.exp(-sc) + sc)
            loss = loss + (torch.exp(beta * sc).detach() * nll).mean()
        loss.backward()
        opt.step()
    mu0, mu1, es0, es1 = p[0], p[1], torch.exp(p[2]), torch.exp(p[3])
    # mu tracks the MEAN, and is strictly closer to the mean than to the median
    assert abs(mu0 - m0) < 0.12 * m0 and abs(mu0 - m0) < abs(mu0 - med0)
    assert abs(mu1 - m1) < 0.12 * m1 and abs(mu1 - m1) < abs(mu1 - med1)
    # exp(s) recovers the conditional variance (looser tol; beta tilts the s-fit slightly)
    assert abs(es0 - var0) < 0.3 * var0
    assert abs(es1 - var1) < 0.3 * var1


# (iv) ----------------------------------------------------------------------------------
def test_closure_tracker_reports_sigma2_for_hetero_head_only() -> None:
    K = 3
    Z = [1e-3, 1e-2, 0.5]
    B = 512
    v = _View(torch.randint(0, K, (B,)), torch.randn(B) * 0.05)
    # nll: 2K head with log-var fixed to -1 -> sigma^2 = exp(-1) = 0.3679
    trk = WeightHeadClosureTrackerTask(
        n_classes=K, classes=["a", "b", "c"], standardize_by_z=True, z_per_class=Z, n_bins=10
    )
    g2k = torch.randn(B, 2 * K)
    g2k[:, K:] = -1.0
    trk.update(g2k, v)
    res = trk.compute()
    sig = [k for k in res if k.startswith("sigma2_")]
    assert len(sig) == K
    assert all(abs(float(res[k]) - torch.tensor(-1.0).exp().item()) < 0.05 for k in sig)
    assert "std_closure_gap_a" in res  # closure scalars unaffected by the extra block
    # plain-K head: no sigma2 key emitted
    trk0 = WeightHeadClosureTrackerTask(
        n_classes=K, classes=["a", "b", "c"], standardize_by_z=True, z_per_class=Z, n_bins=10
    )
    trk0.update(torch.randn(B, K), v)
    res0 = trk0.compute()
    assert not any(k.startswith("sigma2_") for k in res0)
    assert "std_closure_gap_a" in res0


# (v) -----------------------------------------------------------------------------------
class _FakeInner(nn.Module):
    def __init__(self, cls_logits: torch.Tensor, weight_out: torch.Tensor) -> None:
        super().__init__()
        self.cls = cls_logits
        self.w = weight_out

    def forward(self, *args, **kwargs) -> dict:
        return {"classification": self.cls, "weight_reg": self.w}


def test_wrapper_2k_head_equals_mu_block() -> None:
    torch.manual_seed(0)
    B, K = 64, 3
    Z = [1e-3, 1e-2, 0.5]
    cls = torch.randn(B, K)
    w2k = torch.randn(B, 2 * K)
    common: dict[str, Any] = dict(
        classifier_task="classification",
        weight_task="weight_reg",
        z_per_class=Z,
        eps=1e-4,
        standardize_by_z=True,
        mode="full",
        output_log=False,
    )
    wrap_2k = FactorizedPosteriorWrapper(_FakeInner(cls, w2k), **common)
    wrap_mu = FactorizedPosteriorWrapper(_FakeInner(cls, w2k[:, :K]), **common)
    dummy = torch.zeros(B, 1)
    pi_2k = wrap_2k(dummy)
    pi_mu = wrap_mu(dummy)
    assert pi_2k.shape == (B, K)
    assert torch.allclose(pi_2k, pi_mu, atol=1e-6)  # the log-var block never enters pi
