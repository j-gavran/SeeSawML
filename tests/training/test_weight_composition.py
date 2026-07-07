r"""Unit tests for the factorized MC-weight posterior composition math core.

Exercises ``seesawml.calibration.weight_composition`` -- the orchestrator-owned
primitive that recovers the *physical* class posterior

.. math::  \pi(k\mid x) = q(k\mid x)\,\bar w_k(x) / \sum_j q(j\mid x)\,\bar w_j(x)   (\star)

from an **unweighted** classifier :math:`q(k\mid x)` and a class-conditional
signed-weight head :math:`\bar w_k(x)=\mathbb E[W\mid x,K{=}k]`. (Module is
orchestrator-owned but its tests live here -- this file owns them.)

The closure path emits ``log pi`` (``output_log=True``) and relies on
``softmax(log pi) = pi`` (the simplex identity) so F9Columnar's downstream
softmax is the identity -- the exact trick ``FocalLogProbsWrapper`` uses. The
"no overclaim" rule: equality with weighted CE is of *population estimands* on
:math:`\{\bar w\ge 0\}`; these tests check finite-sample well-posedness
(positivity / normalization / numerics), not statistical dominance.
"""

import io

import onnx
import pytest
import torch
from seesawml.calibration.weight_composition import (
    MODE_CONST_Z,
    MODE_FULL,
    FactorizedPosteriorWrapper,
    _validate_z,
    compose_log_physical_posterior,
    compose_physical_posterior,
    constant_z_log_posterior,
    constant_z_posterior,
    detect_weighted_classifier,
    resolve_z_per_class_from_blob,
)
from torch import nn

ATOL = 1e-6
RTOL = 1e-5


# ---------------------------------------------------------------------------
# compose_physical_posterior: hand-computed identities
# ---------------------------------------------------------------------------


def test_hand_computed_no_floor() -> None:
    """pi = q*g / sum(q*g) when every g_k >= eps*Z_k (floor inactive)."""
    q = torch.tensor([[0.2, 0.3, 0.5]])
    g = torch.tensor([[2.0, 1.0, 0.5]])  # all > eps*Z = 1e-4
    Z = torch.tensor([1.0, 1.0, 1.0])

    pi = compose_physical_posterior(q, g, Z, eps=1e-4)

    # numerator = [0.4, 0.3, 0.25], denom = 0.95
    expected = torch.tensor([[0.4, 0.3, 0.25]]) / 0.95
    torch.testing.assert_close(pi, expected, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(pi.sum(dim=-1), torch.ones(1), atol=ATOL, rtol=RTOL)


def test_hand_computed_nontrivial_Z_no_standardization() -> None:
    """g is the de-standardized conditional mean; Z only enters via the eps*Z_k floor here."""
    q = torch.tensor([[0.25, 0.25, 0.5]])
    g = torch.tensor([[4.0, 2.0, 1.0]])  # >> eps*Z, floor inactive
    Z = torch.tensor([3.0, 2.0, 5.0])

    pi = compose_physical_posterior(q, g, Z, eps=1e-3)

    num = torch.tensor([[0.25 * 4.0, 0.25 * 2.0, 0.5 * 1.0]])  # [1.0, 0.5, 0.5]
    expected = num / num.sum()
    torch.testing.assert_close(pi, expected, atol=ATOL, rtol=RTOL)


def test_rows_sum_to_one_batched() -> None:
    gen = torch.Generator().manual_seed(0)
    q = torch.softmax(torch.randn(128, 5, generator=gen), dim=-1)
    g = torch.rand(128, 5, generator=gen) * 3.0  # positive conditional means
    Z = torch.rand(5, generator=gen) + 0.5  # strictly positive

    pi = compose_physical_posterior(q, g, Z, eps=1e-4)
    torch.testing.assert_close(pi.sum(dim=-1), torch.ones(128), atol=ATOL, rtol=RTOL)
    assert (pi >= 0.0).all()


# ---------------------------------------------------------------------------
# the eps*Z floor: activates exactly when g_k < eps*Z_k; positive numerator
# even with negative g (the negative-weight cancellation pocket, derivation L4)
# ---------------------------------------------------------------------------


def test_floor_activates_with_negative_g_keeps_posterior_positive() -> None:
    """A class with bar_w_k < 0 must still yield a strictly positive numerator via the floor."""
    q = torch.tensor([[0.5, 0.5]])
    g = torch.tensor([[-3.0, 1.0]])  # class 0 negative conditional mean
    Z = torch.tensor([2.0, 1.0])
    eps = 0.1  # floor = [0.2, 0.1]

    pi = compose_physical_posterior(q, g, Z, eps=eps)

    # g_floored = [0.2, 1.0]; numerator = [0.1, 0.5]; denom = 0.6
    expected = torch.tensor([[0.1, 0.5]]) / 0.6
    torch.testing.assert_close(pi, expected, atol=ATOL, rtol=RTOL)
    assert (pi > 0.0).all()


def test_floor_boundary_exactly() -> None:
    """Floor is `maximum(g, eps*Z)`: inactive when g == eps*Z, active strictly below it."""
    eps = 0.1
    Z = torch.tensor([1.0, 2.0, 4.0])
    floor = eps * Z  # [0.1, 0.2, 0.4]
    # class 0 exactly at floor, class 1 just below (active), class 2 above (inactive)
    g = torch.tensor([[0.1, 0.19, 5.0]])
    q = torch.tensor([[1 / 3, 1 / 3, 1 / 3]])

    pi = compose_physical_posterior(q, g, Z, eps=eps)

    g_floored_expected = torch.maximum(g, floor)  # [0.1, 0.2, 5.0]
    num_expected = q * g_floored_expected
    torch.testing.assert_close(pi, num_expected / num_expected.sum(), atol=ATOL, rtol=RTOL)
    # the floored (class 1) numerator equals q_1 * eps*Z_1 exactly
    torch.testing.assert_close((q * torch.maximum(g, floor))[0, 1], q[0, 1] * floor[1], atol=ATOL, rtol=RTOL)


def test_all_floored_uniform_within_floor_ratio() -> None:
    """When every g_k is floored, pi reduces to softmax-free q_k*eps*Z_k / sum normalisation."""
    q = torch.tensor([[0.2, 0.3, 0.5]])
    g = torch.tensor([[-1.0, -2.0, -0.5]])  # all negative -> all floored
    Z = torch.tensor([1.0, 1.0, 1.0])
    eps = 1e-2

    pi = compose_physical_posterior(q, g, Z, eps=eps)

    # all floored to eps*Z (=eps, equal across classes) -> pi proportional to q
    torch.testing.assert_close(pi, q, atol=ATOL, rtol=RTOL)


def test_eps_must_be_positive() -> None:
    q = torch.tensor([[0.5, 0.5]])
    g = torch.tensor([[1.0, 1.0]])
    Z = torch.tensor([1.0, 1.0])
    with pytest.raises(ValueError, match="eps must be > 0"):
        compose_physical_posterior(q, g, Z, eps=0.0)


def test_class_dim_mismatch_raises() -> None:
    q = torch.tensor([[0.5, 0.5]])
    g = torch.tensor([[1.0, 1.0, 1.0]])
    Z = torch.tensor([1.0, 1.0])
    with pytest.raises(ValueError, match="class dimension mismatch"):
        compose_physical_posterior(q, g, Z, eps=1e-4)


# ---------------------------------------------------------------------------
# dtype / device preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_preserved(dtype: torch.dtype) -> None:
    q = torch.tensor([[0.2, 0.8]], dtype=dtype)
    g = torch.tensor([[1.0, 2.0]], dtype=dtype)
    Z = torch.tensor([1.0, 1.0], dtype=torch.float32)  # caller may pass a different dtype Z
    pi = compose_physical_posterior(q, g, Z, eps=1e-4)
    assert pi.dtype == dtype  # output follows q's dtype


def test_Z_and_g_cast_to_q() -> None:
    """Z and g are cast to q's dtype/device internally (input-dtype primitive)."""
    q = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    g = torch.tensor([[1.0, 3.0]], dtype=torch.float32)
    Z = torch.tensor([1.0, 1.0], dtype=torch.float16)
    pi = compose_physical_posterior(q, g, Z, eps=1e-4)
    assert pi.dtype == torch.float64
    expected = torch.tensor([[0.5 * 1.0, 0.5 * 3.0]], dtype=torch.float64)
    torch.testing.assert_close(pi, expected / expected.sum(), atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# const_z baseline: softmax(logits + log Z)
# ---------------------------------------------------------------------------


def test_const_z_equals_softmax_logits_plus_logZ() -> None:
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(64, 4, generator=gen) * 2.0
    Z = torch.rand(4, generator=gen) + 0.2

    got = constant_z_posterior(logits, Z)
    expected = torch.softmax(logits + torch.log(Z), dim=-1)
    torch.testing.assert_close(got, expected, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(got.sum(dim=-1), torch.ones(64), atol=ATOL, rtol=RTOL)


def test_const_z_hand_value() -> None:
    logits = torch.tensor([[0.0, 0.0]])
    Z = torch.tensor([1.0, float(torch.e)])  # logits + logZ = [0, 1]
    got = constant_z_posterior(logits, Z)
    e = float(torch.e)
    expected = torch.tensor([[1.0 / (1.0 + e), e / (1.0 + e)]])
    torch.testing.assert_close(got, expected, atol=ATOL, rtol=RTOL)


def test_const_z_log_matches_log_of_const_z() -> None:
    gen = torch.Generator().manual_seed(2)
    logits = torch.randn(32, 5, generator=gen) * 3.0
    Z = torch.rand(5, generator=gen) + 0.1

    log_pi = constant_z_log_posterior(logits, Z)
    assert log_pi.dtype == torch.float64
    torch.testing.assert_close(log_pi.exp().to(torch.float32), constant_z_posterior(logits, Z), atol=ATOL, rtol=RTOL)


# ---------------------------------------------------------------------------
# log path equals log(prob path) and runs in float64
# ---------------------------------------------------------------------------


def test_log_path_equals_log_of_prob_path() -> None:
    gen = torch.Generator().manual_seed(3)
    q = torch.softmax(torch.randn(256, 6, generator=gen), dim=-1)
    g = torch.rand(256, 6, generator=gen) * 2.0
    Z = torch.rand(6, generator=gen) + 0.3

    log_pi = compose_log_physical_posterior(q, g, Z, eps=1e-4)
    assert log_pi.dtype == torch.float64

    # exp(log pi) == pi (probability path computed in float64 for a fair comparison)
    pi64 = compose_physical_posterior(q.double(), g.double(), Z.double(), eps=1e-4)
    torch.testing.assert_close(log_pi.exp(), pi64, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(log_pi, torch.log(pi64), atol=1e-10, rtol=1e-10)


def test_log_path_tail_accuracy_float64() -> None:
    """Regression: the log path must be float64 internally so deep-tail log-posteriors
    (p ~ 1e-9) are not corrupted by float32's ~1e-7 absolute round-trip noise."""
    # an extreme classifier prior + a near-floored weight head pushes one class deep into the tail
    logits = torch.tensor([[20.0, 0.0, -20.0]], dtype=torch.float32)
    q = torch.softmax(logits, dim=-1)
    g = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
    Z = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)

    log_pi = compose_log_physical_posterior(q, g, Z, eps=1e-4)
    # the suppressed class has log pi ~ -40; float64 keeps it finite and accurate
    assert torch.isfinite(log_pi).all()
    assert log_pi[0, 2] < -30.0


# ---------------------------------------------------------------------------
# _validate_z
# ---------------------------------------------------------------------------


def test_validate_z_rejects_non_1d() -> None:
    with pytest.raises(ValueError, match="must be 1-D"):
        _validate_z(torch.ones(2, 2))


def test_validate_z_rejects_single_element() -> None:
    with pytest.raises(ValueError, match="K >= 2"):
        _validate_z(torch.tensor([1.0]))


def test_validate_z_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        _validate_z(torch.tensor([1.0, float("inf")]))
    with pytest.raises(ValueError, match="finite"):
        _validate_z(torch.tensor([1.0, float("nan")]))


def test_validate_z_rejects_non_positive() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        _validate_z(torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        _validate_z(torch.tensor([1.0, -0.5]))


def test_validate_z_accepts_valid() -> None:
    _validate_z(torch.tensor([1.0, 2.0, 0.001]))  # all > 0, finite, K>=2


# ---------------------------------------------------------------------------
# FactorizedPosteriorWrapper over a FAKE inner
# ---------------------------------------------------------------------------


class _FakeInner(nn.Module):
    """Returns a fixed per-task dict, ignoring inputs (a stand-in for the multi-task wrapper)."""

    def __init__(self, out: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self._out = out

    def forward(self, *tensors: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._out


def _fake_full_inner() -> dict[str, torch.Tensor]:
    return {
        "cls": torch.tensor([[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]]),  # classifier logits (B, K=3)
        "wreg": torch.tensor([[1.0, 2.0, 0.5], [1.0, 1.0, 1.0]]),  # weight head output (B, K)
        "other": torch.zeros(2, 7),  # an unrelated head, must be ignored
    }


def test_wrapper_full_probs_matches_primitive() -> None:
    out = _fake_full_inner()
    Z = [1.0, 2.0, 4.0]
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        eps=1e-4,
        standardize_by_z=False,
        mode=MODE_FULL,
        output_log=False,
    )
    pi = wrapper(torch.zeros(2, 1))

    q = torch.softmax(out["cls"], dim=-1)
    expected = compose_physical_posterior(q, out["wreg"], torch.tensor(Z), eps=1e-4)
    torch.testing.assert_close(pi, expected, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(pi.sum(dim=-1), torch.ones(2), atol=ATOL, rtol=RTOL)


def test_wrapper_full_output_log_simplex_identity() -> None:
    """output_log=True -> log pi, and softmax(log pi) == pi exactly (the closure contract)."""
    out = _fake_full_inner()
    Z = [1.0, 2.0, 4.0]
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        standardize_by_z=False,
        mode=MODE_FULL,
        output_log=True,
    )
    log_pi = wrapper(torch.zeros(2, 1))

    q = torch.softmax(out["cls"], dim=-1)
    pi = compose_physical_posterior(q, out["wreg"], torch.tensor(Z), eps=1e-4)

    # the downstream MLScoreProcessor softmax is the identity on a simplex vector
    torch.testing.assert_close(torch.softmax(log_pi, dim=-1), pi, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(log_pi.exp(), pi, atol=ATOL, rtol=RTOL)


def test_wrapper_standardize_by_z_destandardizes() -> None:
    """standardize_by_z=True: head learned W/Z_k, so bar_w_k = head * Z_k before composition."""
    out = _fake_full_inner()
    Z = [1.0, 2.0, 4.0]
    Zt = torch.tensor(Z)

    w_std = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        standardize_by_z=True,
        mode=MODE_FULL,
        output_log=False,
    )
    pi_std = w_std(torch.zeros(2, 1))

    q = torch.softmax(out["cls"], dim=-1)
    expected = compose_physical_posterior(q, out["wreg"] * Zt, Zt, eps=1e-4)
    torch.testing.assert_close(pi_std, expected, atol=ATOL, rtol=RTOL)

    # and it must differ from the non-standardized composition (Z != 1 everywhere)
    w_raw = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        standardize_by_z=False,
        mode=MODE_FULL,
        output_log=False,
    )
    assert not torch.allclose(pi_std, w_raw(torch.zeros(2, 1)), atol=1e-3)


@pytest.mark.parametrize("output_log", [False, True])
def test_wrapper_const_z_mode(output_log: bool) -> None:
    out = _fake_full_inner()
    Z = [1.0, 2.0, 4.0]
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        mode=MODE_CONST_Z,
        output_log=output_log,
    )
    got = wrapper(torch.zeros(2, 1))
    expected = constant_z_posterior(out["cls"], torch.tensor(Z))
    if output_log:
        torch.testing.assert_close(got.exp(), expected, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(torch.softmax(got, dim=-1), expected, atol=ATOL, rtol=RTOL)
    else:
        torch.testing.assert_close(got, expected, atol=ATOL, rtol=RTOL)


def test_wrapper_const_z_ignores_weight_head() -> None:
    """const_z is the delta_k==0 baseline: changing the weight head must not move the output."""
    out = _fake_full_inner()
    Z = [1.0, 2.0, 4.0]
    base = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        mode=MODE_CONST_Z,
    )(torch.zeros(2, 1))

    out2 = dict(out)
    out2["wreg"] = out["wreg"] * 5.0 - 3.0  # perturb the weight head arbitrarily
    perturbed = FactorizedPosteriorWrapper(
        inner=_FakeInner(out2),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=Z,
        mode=MODE_CONST_Z,
    )(torch.zeros(2, 1))
    torch.testing.assert_close(base, perturbed, atol=ATOL, rtol=RTOL)


def test_wrapper_rejects_single_logit_binary() -> None:
    out = {"cls": torch.randn(4, 1), "wreg": torch.randn(4, 1)}
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=[1.0, 1.0],  # K=2 Z, but logits are single-column
    )
    with pytest.raises(ValueError, match="single-logit binary"):
        wrapper(torch.zeros(4, 1))


def test_wrapper_rejects_K_mismatch_classifier_vs_Z() -> None:
    out = {"cls": torch.randn(4, 3), "wreg": torch.randn(4, 3)}
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=[1.0, 1.0],  # K=2 != 3 classifier classes
    )
    with pytest.raises(ValueError, match="must match"):
        wrapper(torch.zeros(4, 1))


def test_wrapper_rejects_K_mismatch_weight_head() -> None:
    out = {"cls": torch.randn(4, 3), "wreg": torch.randn(4, 2)}
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=[1.0, 1.0, 1.0],
        mode=MODE_FULL,
    )
    with pytest.raises(ValueError, match="trailing shape"):
        wrapper(torch.zeros(4, 1))


def test_wrapper_missing_task_raises() -> None:
    out = {"cls": torch.randn(4, 3)}  # no weight head
    wrapper = FactorizedPosteriorWrapper(
        inner=_FakeInner(out),
        classifier_task="cls",
        weight_task="wreg",
        z_per_class=[1.0, 1.0, 1.0],
        mode=MODE_FULL,
    )
    with pytest.raises(KeyError, match="wreg"):
        wrapper(torch.zeros(4, 1))


def test_wrapper_non_dict_inner_raises() -> None:
    class _TensorInner(nn.Module):
        def forward(self, *t: torch.Tensor) -> torch.Tensor:
            return torch.randn(4, 3)

    wrapper = FactorizedPosteriorWrapper(
        inner=_TensorInner(), classifier_task="cls", weight_task="wreg", z_per_class=[1.0, 1.0, 1.0]
    )
    with pytest.raises(TypeError, match="dict"):
        wrapper(torch.zeros(4, 1))


def test_wrapper_construction_rejects_bad_mode_and_eps() -> None:
    out = {"cls": torch.randn(2, 3), "wreg": torch.randn(2, 3)}
    with pytest.raises(ValueError, match="mode must be"):
        FactorizedPosteriorWrapper(_FakeInner(out), "cls", "wreg", [1.0, 1.0, 1.0], mode="bogus")
    with pytest.raises(ValueError, match="eps must be"):
        FactorizedPosteriorWrapper(_FakeInner(out), "cls", "wreg", [1.0, 1.0, 1.0], eps=-1.0)
    with pytest.raises(ValueError, match="strictly positive"):
        FactorizedPosteriorWrapper(_FakeInner(out), "cls", "wreg", [1.0, 0.0, 1.0])


def test_wrapper_multi_input_passthrough() -> None:
    """The wrapper forwards the full (X, *Xs) signature to inner."""

    class _SumInner(nn.Module):
        def forward(self, X: torch.Tensor, X_jets: torch.Tensor) -> dict[str, torch.Tensor]:
            base = X + X_jets.sum(dim=1)
            return {"cls": base, "wreg": torch.ones_like(base)}

    X = torch.randn(8, 3, generator=torch.Generator().manual_seed(7))
    X_jets = torch.randn(8, 5, 3, generator=torch.Generator().manual_seed(8))
    Z = [1.0, 1.0, 1.0]

    pi = FactorizedPosteriorWrapper(
        inner=_SumInner(), classifier_task="cls", weight_task="wreg", z_per_class=Z, standardize_by_z=False
    )(X, X_jets)

    q = torch.softmax(X + X_jets.sum(dim=1), dim=-1)
    expected = compose_physical_posterior(q, torch.ones(8, 3), torch.tensor(Z), eps=1e-4)
    torch.testing.assert_close(pi, expected, atol=ATOL, rtol=RTOL)


# ---------------------------------------------------------------------------
# ONNX-trace smoke test (ONNX-safety of the probability-space primitive)
# ---------------------------------------------------------------------------


class _ComposeModule(nn.Module):
    """Deploy-shaped module: Z is a buffer, forward(q, g) -> pi (the ONNX float32 graph)."""

    Z: torch.Tensor

    def __init__(self, z_per_class: list[float], eps: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("Z", torch.tensor(z_per_class, dtype=torch.float32))
        self.eps = eps

    def forward(self, q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return compose_physical_posterior(q, g, self.Z, eps=self.eps)


def test_compose_onnx_export_smoke() -> None:
    """compose_physical_posterior must be ONNX-exportable (only maximum/mul/sum/clamp/div)."""
    module = _ComposeModule([1.0, 2.0, 4.0]).eval()
    q = torch.softmax(torch.randn(4, 3), dim=-1)
    g = torch.rand(4, 3) * 2.0

    buf = io.BytesIO()
    exported = False
    # newer torch defaults to the dynamo exporter; fall back to the legacy path if needed
    for kwargs in ({"dynamo": False}, {}):
        try:
            torch.onnx.export(
                module,
                (q, g),
                buf,
                input_names=["q", "g"],
                output_names=["pi"],
                dynamic_axes={"q": {0: "B"}, "g": {0: "B"}, "pi": {0: "B"}},
                opset_version=17,
                **kwargs,
            )
            exported = True
            break
        except TypeError:
            buf = io.BytesIO()
            continue

    assert exported, "torch.onnx.export accepted neither dynamo=False nor default kwargs"
    assert buf.getbuffer().nbytes > 0
    model = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(model)


# ---------------------------------------------------------------------------
# detect_weighted_classifier
# ---------------------------------------------------------------------------


def _blob_with_classifier(cls_cfg: dict) -> dict:
    cls_cfg = {"task_name": "cls", **cls_cfg}
    return {"hyper_parameters": {"model_conf": {"tasks": [cls_cfg]}}}


def test_detect_use_mc_weights() -> None:
    reasons = detect_weighted_classifier(_blob_with_classifier({"use_mc_weights": True}), "cls")
    assert any("use_mc_weights" in r for r in reasons)


def test_detect_class_weights() -> None:
    reasons = detect_weighted_classifier(_blob_with_classifier({"class_weights": "resolved"}), "cls")
    assert any("class_weights" in r for r in reasons)
    # explicit `none`/`false` must NOT flag
    assert detect_weighted_classifier(_blob_with_classifier({"class_weights": "none"}), "cls") == []
    assert detect_weighted_classifier(_blob_with_classifier({"class_weights": False}), "cls") == []


def test_detect_per_source_class_weight() -> None:
    reasons = detect_weighted_classifier(_blob_with_classifier({"per_source_class_weight": {"src": [1.0, 2.0]}}), "cls")
    assert any("per_source_class_weight" in r for r in reasons)


def test_detect_loss_weight() -> None:
    blob = _blob_with_classifier({"loss": {"loss_name": "ce", "loss_params": {"weight": [1.0, 2.0]}}})
    reasons = detect_weighted_classifier(blob, "cls")
    assert any("loss.loss_params.weight" in r for r in reasons)


def test_detect_focal_loss_name() -> None:
    blob = _blob_with_classifier({"loss": {"loss_name": "multiclass_focal", "loss_params": {"gamma": 2.0}}})
    reasons = detect_weighted_classifier(blob, "cls")
    assert any("focal" in r.lower() for r in reasons)


def test_detect_clean_classifier_no_reasons() -> None:
    blob = _blob_with_classifier({"use_mc_weights": False, "loss": {"loss_name": "ce"}})
    assert detect_weighted_classifier(blob, "cls") == []


def test_detect_missing_task_returns_empty() -> None:
    assert detect_weighted_classifier(_blob_with_classifier({}), "nonexistent") == []


def test_detect_all_reasons_at_once() -> None:
    blob = _blob_with_classifier(
        {
            "use_mc_weights": True,
            "class_weights": "resolved",
            "per_source_class_weight": {"s": [1.0]},
            "loss": {"loss_name": "focal", "loss_params": {"weight": [1.0], "gamma": 2.0}},
        }
    )
    reasons = detect_weighted_classifier(blob, "cls")
    assert len(reasons) >= 4


# ---------------------------------------------------------------------------
# resolve_z_per_class_from_blob
# ---------------------------------------------------------------------------


def test_resolve_z_recovers_baked_list() -> None:
    blob = {"hyper_parameters": {"model_conf": {"tasks": [{"task_name": "wreg", "z_per_class": [1.0, 2.5, 0.3]}]}}}
    assert resolve_z_per_class_from_blob(blob, "wreg") == [1.0, 2.5, 0.3]


def test_resolve_z_selects_source_row() -> None:
    blob = {
        "hyper_parameters": {
            "model_conf": {
                "tasks": [
                    {
                        "task_name": "wreg",
                        "z_per_class": [9.0, 9.0],
                        "z_source_names": ["Run2", "Run3"],
                        "z_per_source_class": [[1.0, 2.0], [3.0, 4.0]],
                        "z_per_source_class_valid": [[True, True], [True, True]],
                    }
                ]
            }
        }
    }
    assert resolve_z_per_class_from_blob(blob, "wreg", source_name="Run3") == [3.0, 4.0]


def test_resolve_z_rejects_incomplete_source_for_inference() -> None:
    blob = {
        "hyper_parameters": {
            "model_conf": {
                "tasks": [
                    {
                        "task_name": "wreg",
                        "z_source_names": ["partial"],
                        "z_per_source_class": [[1.0, 1.0]],
                        "z_per_source_class_valid": [[True, False]],
                    }
                ]
            }
        }
    }
    with pytest.raises(ValueError, match="physical posterior is undefined"):
        resolve_z_per_class_from_blob(blob, "wreg", source_name="partial")


def test_resolve_z_absent_returns_none() -> None:
    blob = {"hyper_parameters": {"model_conf": {"tasks": [{"task_name": "wreg"}]}}}
    assert resolve_z_per_class_from_blob(blob, "wreg") is None


def test_resolve_z_missing_task_returns_none() -> None:
    blob = {"hyper_parameters": {"model_conf": {"tasks": [{"task_name": "other"}]}}}
    assert resolve_z_per_class_from_blob(blob, "wreg") is None


def test_resolve_z_matches_by_name_or_kind() -> None:
    """_find_task_cfg matches task_name, then name, then kind."""
    blob = {
        "hyper_parameters": {"model_conf": {"tasks": [{"kind": "mean_weight_regression", "z_per_class": [1.0, 2.0]}]}}
    }
    assert resolve_z_per_class_from_blob(blob, "mean_weight_regression") == [1.0, 2.0]
