r"""Unit tests for :class:`seesawml.models.tasks.weight_regression_mdn.MDNWeightRegressionTask`.

The task fits a Gaussian mixture of the signed MC weight per class in
``t = asinh(W / lambda_ks)`` space, where ``lambda_ks = median|W|`` per (source, class)
is a frozen constant from the weights pass. Its product is the closed-form conditional
mean ``w_bar_k(x) = lambda_ks sum_m pi_m sinh(mu_m) exp(sigma_m^2/2)`` consumed by the
inference-time composition. The weight is always a regression *target*, never a loss
multiplier, so the NLL stays bounded for negative weights.
"""

import math

import pytest
import torch
from seesawml.models.tasks.base import TASK_REGISTRY, EmbeddingResidualHead, HeadConfig, build_task
from seesawml.models.tasks.weight_regression_mdn import MDNWeightRegressionTask


class _View:
    """Minimal stand-in for ``SourceBatchView``."""

    def __init__(self, y: torch.Tensor, w: torch.Tensor, source_name_index: int = 0) -> None:
        self.y = y.long()
        self.w = w.float()
        self.inputs: dict = {}
        self.source_name_indices = torch.full_like(self.y, source_name_index, dtype=torch.long)


def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


# --------------------------------------------------------------------------------------
# Registration / basic contract
# --------------------------------------------------------------------------------------


def test_registered() -> None:
    assert "mdn_weight_regression" in TASK_REGISTRY
    assert TASK_REGISTRY["mdn_weight_regression"] is MDNWeightRegressionTask


def test_output_dim_is_k_m_3() -> None:
    task = MDNWeightRegressionTask(n_classes=3, n_components=4)
    assert task.output_dim == 3 * 4 * 3


def test_build_head_shapes() -> None:
    task = MDNWeightRegressionTask(n_classes=3, n_components=2)
    head = task.build_head(embedding_dim=8)
    out = head(torch.randn(4, 8))
    assert out.shape == (4, 3 * 2 * 3)


def test_build_head_act_out_raises() -> None:
    task = MDNWeightRegressionTask(n_classes=2, head_config=HeadConfig(act_out="sigmoid"))
    with pytest.raises(ValueError, match="act_out must be None"):
        task.build_head(embedding_dim=8)


def test_build_head_bias_layout() -> None:
    """Mixing logits 0, mu seeded around head_mu_init with spread, broad last component."""
    mu_init = [0.4, 1.8]
    task = MDNWeightRegressionTask(n_classes=2, n_components=3, head_mu_init=mu_init)
    head = task.build_head(embedding_dim=8)
    assert isinstance(head.fc_out, torch.nn.Linear)
    bias = head.fc_out.bias.view(2, 3, 3)

    assert torch.allclose(bias[:, :, 0], torch.zeros(2, 3))
    expected_mu = torch.tensor(mu_init).view(-1, 1) + torch.tensor([[-0.75, 0.75, 0.0]])
    assert torch.allclose(bias[:, :, 1], expected_mu, atol=1e-6)
    # intent, not tuning literals: regular components seed near sigma ~ 1 in t units,
    # the catch-all last component seeds broad (~2)
    assert torch.allclose(torch.nn.functional.softplus(bias[:, :-1, 2]), torch.ones(2, 2), atol=0.05)
    assert torch.allclose(torch.nn.functional.softplus(bias[:, -1, 2]), torch.full((2,), 2.0), atol=0.1)


def test_build_head_default_mu_seed_is_asinh_one() -> None:
    task = MDNWeightRegressionTask(n_classes=2, n_components=1)
    head = task.build_head(embedding_dim=8)
    assert isinstance(head.fc_out, torch.nn.Linear)
    bias = head.fc_out.bias.view(2, 1, 3)
    assert torch.allclose(bias[:, 0, 1], torch.full((2,), math.asinh(1.0)), atol=1e-6)


def test_detach_features_wraps_head_and_stops_gradient() -> None:
    task = MDNWeightRegressionTask(n_classes=2, head_config=HeadConfig(detach_features=True))
    head = task.build_head(embedding_dim=8)
    # passthrough properties survive the wrapper
    assert head.fc_out is not None
    x = torch.randn(4, 8, requires_grad=True)
    head(x).sum().backward()
    assert x.grad is None


# --------------------------------------------------------------------------------------
# lambda buffer
# --------------------------------------------------------------------------------------


def test_lambda_event_indexes_source_and_class() -> None:
    lam = [[0.1, 2.0], [0.3, 4.0]]
    task = MDNWeightRegressionTask(n_classes=2, lambda_per_source_class=lam)
    view = _View(y=torch.tensor([0, 1]), w=torch.zeros(2), source_name_index=1)
    assert torch.allclose(task.lambda_event(view), torch.tensor([0.3, 4.0]))


def test_lambda_event_unit_fallback() -> None:
    task = MDNWeightRegressionTask(n_classes=2)
    view = _View(y=torch.tensor([0, 1]), w=torch.zeros(2))
    assert torch.allclose(task.lambda_event(view), torch.ones(2))


def test_lambda_validation() -> None:
    with pytest.raises(ValueError, match="n_classes=3"):
        MDNWeightRegressionTask(n_classes=3, lambda_per_source_class=[[1.0, 2.0]])
    with pytest.raises(ValueError, match="strictly positive"):
        MDNWeightRegressionTask(n_classes=2, lambda_per_source_class=[[1.0, 0.0]])
    with pytest.raises(ValueError, match="strictly positive"):
        MDNWeightRegressionTask(n_classes=2, lambda_per_source_class=[[1.0, -2.0]])


def test_lambda_buffer_is_non_persistent() -> None:
    """lambda is rebuilt from model_conf on load, not carried in the state_dict."""
    task = MDNWeightRegressionTask(n_classes=2, lambda_per_source_class=[[1.0, 2.0]])
    assert "lambda_per_source_class" not in task.state_dict()
    assert "lambda_per_source_class" in dict(task.named_buffers())


def test_lambda_event_bad_source_index_raises() -> None:
    task = MDNWeightRegressionTask(n_classes=2, lambda_per_source_class=[[1.0, 2.0]])
    view = _View(y=torch.tensor([0]), w=torch.zeros(1), source_name_index=3)
    with pytest.raises(ValueError, match="lambda rows"):
        task.lambda_event(view)


# --------------------------------------------------------------------------------------
# NLL loss in per-element asinh units
# --------------------------------------------------------------------------------------


def test_loss_is_manual_nll_with_lambda() -> None:
    lam_val = 0.5
    task = MDNWeightRegressionTask(
        n_classes=2, n_components=2, sigma_eps=1e-6, lambda_per_source_class=[[lam_val, lam_val]]
    )
    s_raw = _softplus_inv(1.0 - 1e-6)
    row = [0.0, 0.5, s_raw, 0.0, -0.5, s_raw] + [0.0] * 6
    logits = torch.tensor([row])
    w = torch.tensor([1.5])
    view = _View(y=torch.tensor([0]), w=w)

    t = math.asinh(1.5 / lam_val)
    log_n = [-0.5 * (t - m) ** 2 - math.log(1.0) - 0.5 * math.log(2 * math.pi) for m in (0.5, -0.5)]
    expected = -math.log(0.5 * math.exp(log_n[0]) + 0.5 * math.exp(log_n[1]))
    assert task.loss(logits, view).item() == pytest.approx(expected, rel=1e-5)


def test_loss_finite_for_negative_and_huge_weights() -> None:
    task = MDNWeightRegressionTask(n_classes=2, n_components=3)
    logits = torch.randn(6, 2 * 3 * 3, requires_grad=True)
    view = _View(y=torch.tensor([0, 1, 0, 1, 0, 1]), w=torch.tensor([-1000.0, 0.0, 1e6, -3.0, 0.5, 12.0]))
    loss = task.loss(logits, view)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_loss_only_true_class_gets_gradient() -> None:
    task = MDNWeightRegressionTask(n_classes=3, n_components=2)
    logits = torch.randn(2, 3 * 2 * 3, requires_grad=True)
    view = _View(y=torch.tensor([0, 2]), w=torch.tensor([1.0, 2.0]))
    task.loss(logits, view).backward()

    assert logits.grad is not None
    grad = logits.grad.view(2, 3, 2, 3)
    # event 0 has true class 0 -> classes 1, 2 have zero grad; event 1 has true class 2 -> 0, 1 zero
    assert (grad[0, 1] == 0).all() and (grad[0, 2] == 0).all()
    assert (grad[1, 0] == 0).all() and (grad[1, 1] == 0).all()
    assert grad[0, 0].abs().sum() > 0
    assert grad[1, 2].abs().sum() > 0


def test_loss_returns_float32() -> None:
    task = MDNWeightRegressionTask(n_classes=2, n_components=4)
    logits = torch.randn(2, 2 * 4 * 3, dtype=torch.float64)
    view = _View(y=torch.tensor([0, 1]), w=torch.tensor([2.0, 2.0]))
    assert task.loss(logits, view).dtype == torch.float32


def test_loss_scale_gradient_survives_above_moment_cap() -> None:
    """The NLL must be able to pull a runaway scale back below `sigma_max`."""
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, sigma_max=6.0)
    logits = torch.tensor([[0.0, 0.0, 50.0, 0.0, 0.0, 50.0]], requires_grad=True)
    view = _View(y=torch.tensor([0]), w=torch.tensor([1.0]))
    task.loss(logits, view, stage="train").backward()
    assert logits.grad is not None
    assert logits.grad[0, 2].abs().item() > 0.0


def test_entropy_bonus_is_training_only() -> None:
    """Uniform mixing has entropy log(M); val/test remain the plain comparable NLL."""
    tau = 0.2
    task = MDNWeightRegressionTask(n_classes=2, n_components=3, entropy_tau=tau)
    logits = torch.zeros(4, task.output_dim)
    view = _View(y=torch.tensor([0, 1, 0, 1]), w=torch.ones(4))

    val_loss = task.loss(logits, view, stage="val")
    train_loss = task.loss(logits, view, stage="train")
    assert train_loss.item() == pytest.approx(val_loss.item() - tau * math.log(3.0), rel=1e-6)


def test_entropy_bonus_anneals_to_zero() -> None:
    task = MDNWeightRegressionTask(
        n_classes=2,
        n_components=3,
        entropy_tau=0.2,
        entropy_anneal_epochs=10,
    )
    logits = torch.zeros(4, task.output_dim)
    view = _View(y=torch.tensor([0, 1, 0, 1]), w=torch.ones(4))
    task.set_training_epoch(10)
    assert task.loss(logits, view, stage="train").item() == pytest.approx(
        task.loss(logits, view, stage="val").item(),
        rel=1e-6,
    )


def test_entropy_tau_must_be_nonnegative() -> None:
    with pytest.raises(ValueError, match="entropy_tau"):
        MDNWeightRegressionTask(n_classes=2, entropy_tau=-1.0e-3)


# --------------------------------------------------------------------------------------
# Closed-form means
# --------------------------------------------------------------------------------------


def test_predicted_weight_all_matches_closed_form_with_lambda() -> None:
    """Single component, known (mu, sigma): w_bar = lambda * sinh(mu) * exp(sigma^2/2)."""
    lam = [[0.25, 4.0]]
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, sigma_eps=1e-6, lambda_per_source_class=lam)
    mu0, sigma0 = 1.2, 0.5
    mu1, sigma1 = -0.3, 0.8
    logits = torch.tensor([[0.0, mu0, _softplus_inv(sigma0 - 1e-6), 0.0, mu1, _softplus_inv(sigma1 - 1e-6)]])

    means = task.predicted_weight_all(logits, 0)
    expected0 = 0.25 * math.sinh(mu0) * math.exp(0.5 * sigma0**2)
    expected1 = 4.0 * math.sinh(mu1) * math.exp(0.5 * sigma1**2)
    assert means.shape == (1, 2)
    assert means[0, 0].item() == pytest.approx(expected0, rel=1e-4)
    assert means[0, 1].item() == pytest.approx(expected1, rel=1e-4)


def test_predicted_weight_variance_matches_single_gaussian_formula() -> None:
    r"""For `W=lambda sinh(T)`, use the exact transformed-normal variance."""
    lam = 2.5
    mu = 0.7
    sigma = 0.4
    task = MDNWeightRegressionTask(
        n_classes=2,
        n_components=1,
        sigma_eps=1.0e-6,
        lambda_per_source_class=[[lam, lam]],
    )
    raw_sigma = _softplus_inv(sigma - task.sigma_eps)
    logits = torch.tensor([[0.0, mu, raw_sigma, 0.0, mu, raw_sigma]])

    got = task.predicted_weight_variance_all(logits, 0)[0, 0].item()
    expected_t = 0.5 * math.expm1(sigma**2) * (math.exp(sigma**2) * math.cosh(2.0 * mu) + 1.0)
    assert got == pytest.approx(lam**2 * expected_t, rel=1e-4)


def test_predicted_weight_variance_extreme_sigma_is_finite_nonzero() -> None:
    """The variance guard must saturate broad components, never turn them into zero."""
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, sigma_eps=1.0e-9, sigma_max=1.0e3)
    logits = torch.tensor([[0.0, 0.5, math.log(math.expm1(12.0))] * 2])
    got = task.predicted_weight_variance_all(logits, 0)
    assert torch.isfinite(got).all()
    assert (got > 0.0).all()


def test_mdn_mean_matches_monte_carlo() -> None:
    torch.manual_seed(0)
    task = MDNWeightRegressionTask(n_classes=2, n_components=2, sigma_eps=1e-6)
    a = torch.tensor([0.3, -0.4])
    mu = torch.tensor([0.8, -0.2])
    sigma = torch.tensor([0.4, 0.7])
    logits = torch.zeros(1, 2 * 2 * 3)
    params = logits.view(1, 2, 2, 3)
    params[0, 0, :, 0] = a
    params[0, 0, :, 1] = mu
    params[0, 0, :, 2] = torch.tensor([_softplus_inv(s - 1e-6) for s in sigma.tolist()])

    analytic = task.predicted_weight_all(logits, 0)[0, 0].item()

    n = 2_000_000
    pi = torch.softmax(a, dim=-1)
    comp = torch.multinomial(pi, n, replacement=True)
    t = torch.normal(mu[comp], sigma[comp])
    mc = torch.sinh(t).mean().item()
    assert analytic == pytest.approx(mc, rel=0.01)
    analytic_variance = task.predicted_weight_variance_all(logits, 0)[0, 0].item()
    assert analytic_variance == pytest.approx(torch.sinh(t).var(unbiased=False).item(), rel=0.02)


def test_predicted_weight_all_per_event_source_rows() -> None:
    lam = [[1.0, 1.0], [10.0, 10.0]]
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, sigma_eps=1e-6, lambda_per_source_class=lam)
    logits = torch.zeros(2, 2 * 1 * 3)
    logits[:, 1] = 1.0  # class-0 mu = 1
    logits[:, 4] = 1.0  # class-1 mu = 1
    src = torch.tensor([0, 1])
    means = task.predicted_weight_all(logits, src)
    # same mixture, but event 1's source row scales by 10
    assert means[1, 0].item() == pytest.approx(10.0 * means[0, 0].item(), rel=1e-5)
    variances = task.predicted_weight_variance_all(logits, src)
    assert variances[1, 0].item() == pytest.approx(100.0 * variances[0, 0].item(), rel=1e-5)


# --------------------------------------------------------------------------------------
# Construction / from_config
# --------------------------------------------------------------------------------------


def test_learnable_weight_true_raises() -> None:
    with pytest.raises(ValueError, match="learnable_weight"):
        MDNWeightRegressionTask(n_classes=2, learnable_weight=True)


def test_n_classes_below_two_raises() -> None:
    with pytest.raises(ValueError, match="n_classes >= 2"):
        MDNWeightRegressionTask(n_classes=1)


def test_sigma_eps_validation() -> None:
    with pytest.raises(ValueError, match="sigma_eps"):
        MDNWeightRegressionTask(n_classes=2, sigma_eps=0.0)


def test_from_config_round_trip() -> None:
    cfg = {
        "kind": "mdn_weight_regression",
        "task_name": "weight_reg",
        "classes": ["a", "b", "c"],
        "lambda": 0.5,
        "n_components": 5,
        "sigma_eps": 0.1,
        "entropy_floor": {"tau": 0.002, "anneal_epochs": 12},
        "head": {"detach_features": True},
        "lambda_from_weights": "resolved",
        "lambda_per_source_class": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        "head_mu_init": [0.1, 0.2, 0.3],
    }
    task = MDNWeightRegressionTask.from_config(cfg)
    assert task.name == "weight_reg"
    assert task.n_classes == 3
    assert task.n_components == 5
    assert task.sigma_eps == pytest.approx(0.1)
    assert task.entropy_tau == pytest.approx(0.002)
    assert task.entropy_anneal_epochs == 12
    assert task.detach_features is True
    assert task.lambda_per_source_class is not None
    assert task.lambda_per_source_class.shape == (2, 3)


def test_from_config_unresolved_lambda_from_weights_raises() -> None:
    cfg = {"kind": "mdn_weight_regression", "n_classes": 2, "lambda_from_weights": True}
    with pytest.raises(ValueError, match="unresolved"):
        MDNWeightRegressionTask.from_config(cfg)


def test_from_config_resolved_lambda_requires_table() -> None:
    cfg = {"kind": "mdn_weight_regression", "n_classes": 2, "lambda_from_weights": "resolved"}
    with pytest.raises(ValueError, match="requires `lambda_per_source_class`"):
        MDNWeightRegressionTask.from_config(cfg)


@pytest.mark.parametrize(
    "stale_key,value",
    [
        ("loss", "mse"),
        ("loss", "mdn"),
        ("mean_momentum", 0.001),
        ("init_from_yields", True),
        ("head_bias_init", [1.0, 2.0]),
        ("w_mean_init", 0.01),
        ("standardize_by_z", True),
        ("nll", True),
        ("beta", 0.5),
        ("exp_mean", True),
    ],
)
def test_from_config_stale_keys_raise(stale_key: str, value) -> None:
    cfg = {"kind": "mdn_weight_regression", "n_classes": 2, stale_key: value}
    with pytest.raises(ValueError, match="Unknown config keys"):
        MDNWeightRegressionTask.from_config(cfg)


@pytest.mark.parametrize("stale_key", ["entropy_tau", "entropy_anneal_epochs"])
def test_from_config_rejects_removed_flat_entropy_keys(stale_key: str) -> None:
    cfg = {"kind": "mdn_weight_regression", "n_classes": 2, stale_key: 1}
    with pytest.raises(ValueError, match=stale_key):
        MDNWeightRegressionTask.from_config(cfg)


def test_from_config_falls_back_to_shared_classes() -> None:
    task = MDNWeightRegressionTask.from_config({"kind": "mdn_weight_regression"}, classes=["a", "b"])
    assert task.n_classes == 2


def test_from_config_via_registry() -> None:
    task = build_task({"name": "mdn_weight_regression", "n_classes": 2})
    assert isinstance(task, MDNWeightRegressionTask)


# --------------------------------------------------------------------------------------
# The lambda pre-pass
# --------------------------------------------------------------------------------------


def test_add_weight_lambdas_pre_pass(tmp_path, monkeypatch) -> None:
    import pickle

    from omegaconf import OmegaConf
    from seesawml.training.z_per_class import add_weight_lambdas
    from seesawml.utils.helpers import get_hash_key

    dataset_conf = OmegaConf.create({"sources": [{"id": 0, "name": "srcA"}, {"id": 1, "name": "srcB"}]})
    hash_key = get_hash_key(dataset_conf, to_hash=True)
    cw_dir = tmp_path / "mc_class_weights"
    cw_dir.mkdir()
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))

    for name, med in (("srcA", {0: 0.1, 1: 2.0}), ("srcB", {0: 0.2, 1: 3.0})):
        with open(cw_dir / f"{name}_{hash_key}.p", "wb") as f:
            pickle.dump({"median_abs_w": med, "sum_w": {0: 30.0, 1: 300.0}, "counts": {0: 100, 1: 100}}, f)

    model_conf = OmegaConf.create(
        {
            "classes": ["sig", "bkg"],
            "tasks": [
                {"name": "classification", "classes": ["sig", "bkg"]},
                {
                    "kind": "mdn_weight_regression",
                    "task_name": "weight_reg",
                    "classes": ["sig", "bkg"],
                    "lambda_from_weights": True,
                },
            ],
        }
    )

    add_weight_lambdas(model_conf, dataset_conf)

    task_cfg = model_conf.tasks[1]
    assert task_cfg.lambda_from_weights == "resolved"
    lam = [v for row in task_cfg.lambda_per_source_class for v in row]
    assert lam == pytest.approx([0.1, 2.0, 0.2, 3.0])

    # mu_init = asinh(pooled mean / counts-weighted mean of per-source medians)
    # class 0: mean = 60/200 = 0.3, lambda_bar = (0.1*100 + 0.2*100)/200 = 0.15 -> asinh(2.0)
    mu = list(task_cfg.head_mu_init)
    assert mu[0] == pytest.approx(math.asinh(0.3 / 0.15), rel=1e-6)
    # classification task untouched
    assert "lambda_per_source_class" not in model_conf.tasks[0]


def test_unified_weight_statistics_bakes_only_lambda_for_mdn(tmp_path, monkeypatch) -> None:
    import pickle

    from omegaconf import OmegaConf
    from seesawml.training.z_per_class import add_weight_head_statistics
    from seesawml.utils.helpers import get_hash_key

    dataset_conf = OmegaConf.create({"sources": [{"id": 0, "name": "srcA"}, {"id": 1, "name": "srcB"}]})
    hash_key = get_hash_key(dataset_conf, to_hash=True)
    cw_dir = tmp_path / "mc_class_weights"
    cw_dir.mkdir()
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))

    blobs = {
        "srcA": {
            "median_abs_w": {0: 0.1, 1: 2.0},
            "sum_w": {0: 2.0, 1: 12.0},
            "counts": {0: 2, 1: 4},
        },
        "srcB": {
            "median_abs_w": {0: 0.4, 1: 5.0},
            "sum_w": {0: 18.0, 1: 20.0},
            "counts": {0: 6, 1: 2},
        },
    }
    for name, blob in blobs.items():
        with open(cw_dir / f"{name}_{hash_key}.p", "wb") as stream:
            pickle.dump(blob, stream)

    model_conf = OmegaConf.create(
        {
            "classes": ["sig", "bkg"],
            "tasks": [
                {
                    "kind": "mdn_weight_regression",
                    "task_name": "weight_reg",
                    "lambda_from_weights": True,
                }
            ],
        }
    )
    add_weight_head_statistics(model_conf, dataset_conf)
    cfg = model_conf.tasks[0]

    assert cfg.lambda_from_weights == "resolved"
    assert "z_per_class" not in cfg
    assert "z_per_source_class" not in cfg
    # Unequal counts make this a real counts-weighted pooling check.
    assert cfg.head_mu_init[0] == pytest.approx(math.asinh((20.0 / 8.0) / ((0.1 * 2 + 0.4 * 6) / 8)))

    task = MDNWeightRegressionTask.from_config(cfg, classes=["sig", "bkg"])
    floor_scale_rows = task.floor_scale_rows()
    assert floor_scale_rows is not None
    assert torch.allclose(floor_scale_rows, torch.tensor([[0.1, 2.0], [0.4, 5.0]]))


def test_add_weight_lambdas_missing_median_raises(tmp_path, monkeypatch) -> None:
    import pickle

    from omegaconf import OmegaConf
    from seesawml.training.z_per_class import add_weight_lambdas
    from seesawml.utils.helpers import get_hash_key

    dataset_conf = OmegaConf.create({"sources": [{"id": 0, "name": "srcA"}]})
    hash_key = get_hash_key(dataset_conf, to_hash=True)
    cw_dir = tmp_path / "mc_class_weights"
    cw_dir.mkdir()
    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(tmp_path))

    # a pickle from before the lambda scheme: no median_abs_w
    with open(cw_dir / f"srcA_{hash_key}.p", "wb") as f:
        pickle.dump({"sum_w": {0: 1.0, 1: 4.0}, "counts": {0: 10, 1: 10}}, f)

    model_conf = OmegaConf.create(
        {
            "classes": ["sig", "bkg"],
            "tasks": [{"kind": "mdn_weight_regression", "classes": ["sig", "bkg"], "lambda_from_weights": True}],
        }
    )

    with pytest.raises(ValueError, match="median_abs_w"):
        add_weight_lambdas(model_conf, dataset_conf)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def test_metrics_keys_and_finiteness() -> None:
    task = MDNWeightRegressionTask(n_classes=2, n_components=2, lambda_per_source_class=[[0.5, 2.0]])
    logits = torch.randn(64, 2 * 2 * 3)
    view = _View(y=torch.randint(0, 2, (64,)), w=torch.rand(64) + 0.5)
    m = task.metrics(logits, view)
    for key in (
        "mae",
        "pred_mean",
        "target_mean",
        "pit_mean",
        "pit_std",
        "mixture_entropy",
        "effective_components",
        "sigma_at_cap_frac",
    ):
        assert key in m
        assert m[key].dim() == 0
        assert torch.isfinite(m[key])
    # random small logits keep every component scale far below sigma_max=6
    assert m["sigma_at_cap_frac"].item() == 0.0


def test_sigma_at_cap_fraction_reports_uncapped_true_class_scales() -> None:
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, sigma_eps=0.05, sigma_max=1.0)
    raw_scale_at_cap = _softplus_inv(1.5 - task.sigma_eps)
    raw_scale_below_cap = _softplus_inv(0.5 - task.sigma_eps)
    # Layout is [a, mu, raw_sigma] per class. True class 0 is saturated
    # for the first event and below the cap for the second.
    logits = torch.tensor(
        [
            [0.0, 0.2, raw_scale_at_cap, 0.0, 0.2, raw_scale_below_cap],
            [0.0, 0.2, raw_scale_below_cap, 0.0, 0.2, raw_scale_at_cap],
        ]
    )
    view = _View(y=torch.zeros(2), w=torch.ones(2))

    assert task.metrics(logits, view)["sigma_at_cap_frac"] == pytest.approx(0.5)


def test_pit_uniform_when_mixture_is_true_distribution() -> None:
    """Sample t from the head's own mixture -> the PIT must be ~uniform (mean 0.5)."""
    torch.manual_seed(1)
    lam_val = 0.7
    task = MDNWeightRegressionTask(
        n_classes=2, n_components=1, sigma_eps=1e-6, lambda_per_source_class=[[lam_val, lam_val]]
    )
    mu, sigma = 0.3, 0.6
    n = 8192
    logits = torch.tensor([[0.0, mu, _softplus_inv(sigma - 1e-6), 0.0, 0.0, 0.0]]).expand(n, -1)
    t = torch.normal(torch.full((n,), mu), torch.full((n,), sigma))
    view = _View(y=torch.zeros(n), w=lam_val * torch.sinh(t))
    m = task.metrics(logits, view)
    assert m["pit_mean"].item() == pytest.approx(0.5, abs=0.02)
    assert m["pit_std"].item() == pytest.approx((1.0 / 12.0) ** 0.5, abs=0.02)


# --------------------------------------------------------------------------------------
# embedding_residual: normed embedding-pool residual into the head
# --------------------------------------------------------------------------------------


def test_embedding_residual_head_math_and_detach() -> None:
    cfg = HeadConfig(embedding_residual=True, detach_features=True, detach_embedding_residual=False)
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, head_config=cfg)
    head = task.build_head(embedding_dim=8)
    assert isinstance(head, EmbeddingResidualHead)

    x = torch.randn(4, 8, requires_grad=True)
    emb = torch.randn(4, 8, requires_grad=True)
    out = head(x, emb)
    assert out.shape == (4, 2 * 1 * 3)

    # matches head(x + norm(emb)) computed by hand
    inner = head.head
    expected = inner(x.detach() + head.norm(emb))
    assert torch.allclose(out, expected)

    # `detach_features` isolates the pooled path; the residual is isolated upstream by
    # the backbone (`Backbone.detach_embedding_pool`), not here
    out.sum().backward()
    assert x.grad is None
    assert emb.grad is not None
    # the LayerNorm itself trains (its params belong to the probe head group)
    assert head.norm.weight.grad is not None


def test_embedding_residual_without_detach_keeps_pooled_gradient() -> None:
    cfg = HeadConfig(embedding_residual=True, detach_features=False, detach_embedding_residual=False)
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, head_config=cfg)
    head = task.build_head(embedding_dim=8)
    x = torch.randn(4, 8, requires_grad=True)
    emb = torch.randn(4, 8, requires_grad=True)
    head(x, emb).sum().backward()
    assert x.grad is not None  # pooled path trains the backbone in non-probe mode
    assert emb.grad is not None  # the head passes the residual through as given


def test_embedding_residual_bias_seeding_survives_wrapping() -> None:
    task = MDNWeightRegressionTask(
        n_classes=2, n_components=2, head_config=HeadConfig(embedding_residual=True), head_mu_init=[0.3, 1.1]
    )
    head = task.build_head(embedding_dim=8)
    assert isinstance(head.fc_out, torch.nn.Linear)
    bias = head.fc_out.bias.view(2, 2, 3)
    assert torch.allclose(bias[:, 0, 1], torch.tensor([0.3 - 0.75, 1.1 - 0.75]), atol=1e-6)


@pytest.mark.parametrize("detach_residual", [True, False])
def test_embedding_residual_detach_flag(detach_residual: bool) -> None:
    """`detach_embedding_residual` (default true) decides whether the pool trains the embedders."""
    cfg = HeadConfig(embedding_residual=True, detach_embedding_residual=detach_residual)
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, head_config=cfg)
    head = task.build_head(embedding_dim=8)

    emb = torch.randn(4, 8, requires_grad=True)
    head(torch.randn(4, 8), emb).sum().backward()
    assert (emb.grad is None) is detach_residual


def test_from_config_embedding_residual() -> None:
    cfg = {"kind": "mdn_weight_regression", "n_classes": 2, "head": {"embedding_residual": True}}
    assert MDNWeightRegressionTask.from_config(cfg).embedding_residual is True


def test_predicted_weight_multi_row_lambda_requires_source_indices() -> None:
    """Row 0 is only the pooled shortcut for a single-row table; silently de-normalizing
    a multi-row table with source 0's lambda is a wrong physical scale elsewhere."""
    task = MDNWeightRegressionTask(n_classes=2, n_components=1, lambda_per_source_class=[[0.5, 1.0], [5.0, 10.0]])
    logits = torch.randn(3, 2 * 1 * 3)

    class _NoSourceView:
        y = torch.tensor([0, 1, 0])
        w = torch.zeros(3)

    with pytest.raises(ValueError, match="source_name_indices"):
        task.predicted_weight(logits, _NoSourceView())

    # the single-row pooled table keeps the shortcut
    pooled = MDNWeightRegressionTask(n_classes=2, n_components=1, lambda_per_source_class=[[0.5, 1.0]])
    assert pooled.predicted_weight(torch.randn(3, 2 * 1 * 3), _NoSourceView()).shape == (3,)


# --------------------------------------------------------------------------------------
# max_weight_ratio: cap |W| at r * lambda in the target
# --------------------------------------------------------------------------------------


def test_max_weight_ratio_caps_the_weight_at_both_signs() -> None:
    """lambda = 0.5, r = 4: |W| is capped at 2, so W = [100, -30, 1] reads as [2, -2, 1]."""
    lam = [[0.5, 0.5]]
    task = MDNWeightRegressionTask(n_classes=2, n_components=2, lambda_per_source_class=lam, max_weight_ratio=4.0)
    plain = MDNWeightRegressionTask(n_classes=2, n_components=2, lambda_per_source_class=lam)
    logits = torch.randn(3, 2 * 2 * 3)
    y = torch.tensor([0, 1, 0])

    capped = task.loss(logits, _View(y=y, w=torch.tensor([100.0, -30.0, 1.0])))
    expected = plain.loss(logits, _View(y=y, w=torch.tensor([2.0, -2.0, 1.0])))

    assert capped.item() == pytest.approx(expected.item(), rel=1e-5)


def test_max_weight_ratio_defaults_off() -> None:
    assert MDNWeightRegressionTask(n_classes=2).max_weight_ratio is None


def test_max_weight_ratio_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        MDNWeightRegressionTask(n_classes=2, max_weight_ratio=0.5)


def test_from_config_parses_max_weight_ratio() -> None:
    cfg = {"kind": "mdn_weight_regression", "n_classes": 2, "max_weight_ratio": 200}

    assert MDNWeightRegressionTask.from_config(cfg).max_weight_ratio == 200.0


def test_target_weight_is_the_capped_weight_in_physical_units() -> None:
    """lambda = 0.5, r = 4: |W| is capped at 2."""
    task = MDNWeightRegressionTask(n_classes=2, lambda_per_source_class=[[0.5, 0.5]], max_weight_ratio=4.0)
    view = _View(y=torch.tensor([0, 1, 0]), w=torch.tensor([100.0, -30.0, 1.0]))

    assert torch.allclose(task.target_weight(view), torch.tensor([2.0, -2.0, 1.0]))
