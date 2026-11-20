r"""Unit tests for :class:`seesawml.models.tasks.weight_regression.MeanWeightRegressionTask`.

The task regresses the class-conditional mean of the signed MC weight,
:math:`g_k(x)\approx\mathbb E[W\mid x, K{=}k]`, by **plain MSE** on the
true-class column. The signed weight ``view.w`` is the *target*, never a loss
multiplier -- the loss is therefore bounded below by zero even for negative ``W``
(contrast signed-weighted cross-entropy, which is unbounded below). These tests
hand-compute the MSE on tiny tensors for both ``standardize_by_z`` modes and pin
the contract: ``output_dim=K``, raw-output head, K>=2, positive length-K ``Z``,
and the ``from_config`` round-trip.
"""

import math

import pytest
import torch
from omegaconf import OmegaConf
from seesawml.models.tasks.base import TASK_REGISTRY, HeadConfig, build_task
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask


class _View:
    """Minimal stand-in for ``SourceBatchView`` exposing ``y`` (long) and ``w`` (float)."""

    def __init__(self, y: torch.Tensor, w: torch.Tensor, source_name_index: int = 0) -> None:
        self.y = y.long()
        self.w = w.float()
        self.inputs: dict = {}
        self.source_name_indices = torch.full_like(self.y, source_name_index, dtype=torch.long)


# --------------------------------------------------------------------------------------
# Registration / basic contract
# --------------------------------------------------------------------------------------


def test_registered() -> None:
    assert "mean_weight_regression" in TASK_REGISTRY
    assert TASK_REGISTRY["mean_weight_regression"] is MeanWeightRegressionTask


def test_output_dim_equals_n_classes() -> None:
    for k in (2, 3, 5):
        task = MeanWeightRegressionTask(n_classes=k, standardize_by_z=False)
        assert task.output_dim == k


def test_build_head_shapes() -> None:
    task = MeanWeightRegressionTask(n_classes=3, standardize_by_z=False)
    head = task.build_head(embedding_dim=8)
    x = torch.randn(4, 8)
    out = head(x)
    assert out.shape == (4, 3)


def test_build_head_outputs_are_raw_real() -> None:
    """No output activation: conditional means can be negative, so the head must
    be able to emit negative values (act_out is None)."""
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    head = task.build_head(embedding_dim=16)
    # The final activation is the identity (nn.Identity), leaving raw logits.
    assert isinstance(head.act_out, torch.nn.Identity)
    # Empirically: a head fed large-magnitude features can produce negative outputs.
    out = head(torch.randn(64, 16) * 50.0)
    assert (out < 0).any()


def test_build_head_applies_detach_features() -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        standardize_by_z=False,
        head_config=HeadConfig(detach_features=True),
    )
    head = task.build_head(embedding_dim=8)
    x = torch.randn(4, 8, requires_grad=True)
    head(x).sum().backward()
    assert x.grad is None
    assert isinstance(head.fc_out, torch.nn.Linear)
    assert head.fc_out.weight.grad is not None


def test_build_head_applies_embedding_residual() -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        standardize_by_z=False,
        head_config=HeadConfig(embedding_residual=True, detach_embedding_residual=False),
    )
    head = task.build_head(embedding_dim=8)
    x = torch.randn(4, 8, requires_grad=True)
    embedding_pool = torch.randn(4, 8, requires_grad=True)
    out = head(x, embedding_pool)
    assert out.shape == (4, 2)
    out.sum().backward()
    assert x.grad is not None
    assert embedding_pool.grad is not None


def test_build_head_rejects_output_activation() -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        standardize_by_z=False,
        head_config=HeadConfig(act_out="relu"),
    )
    with pytest.raises(ValueError, match="act_out"):
        task.build_head(embedding_dim=8)


# --------------------------------------------------------------------------------------
# Loss is *exactly* MSE on the gathered true-class column
# --------------------------------------------------------------------------------------


def test_loss_is_mse_on_true_class_column_no_standardize() -> None:
    """standardize_by_z=False: target is the raw signed W on the true-class column.

    Hand computation (K=2, B=3):
      logits = [[10, 20], [30, 40], [50, 60]]
      y      = [0, 1, 0]   -> true-class preds = [10, 40, 50]
      w      = [1, 2, 3]   -> target          = [1, 2, 3]
      MSE = mean((10-1)^2, (40-2)^2, (50-3)^2) = mean(81, 1444, 2209) = 3734/3
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    logits = torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    view = _View(y=torch.tensor([0, 1, 0]), w=torch.tensor([1.0, 2.0, 3.0]))

    expected = (81.0 + 1444.0 + 2209.0) / 3.0
    loss = task.loss(logits, view)
    assert loss.item() == pytest.approx(expected, rel=1e-6)


def test_loss_is_mse_on_true_class_column_with_standardize() -> None:
    """standardize_by_z=True: target is W / Z_k on the true-class column.

    Hand computation (K=2, B=3), Z = [2, 5]:
      logits = [[10, 20], [30, 40], [50, 60]]
      y      = [0, 1, 0]  -> true-class preds = [10, 40, 50]
      w      = [4, 10, 6]
      target = [4/2, 10/5, 6/2] = [2, 2, 3]
      MSE = mean((10-2)^2, (40-2)^2, (50-3)^2) = mean(64, 1444, 2209) = 3717/3
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=True, z_per_class=[2.0, 5.0])
    logits = torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    view = _View(y=torch.tensor([0, 1, 0]), w=torch.tensor([4.0, 10.0, 6.0]))

    expected = (64.0 + 1444.0 + 2209.0) / 3.0
    loss = task.loss(logits, view)
    assert loss.item() == pytest.approx(expected, rel=1e-6)


def test_loss_selects_per_source_z_row() -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        standardize_by_z=True,
        z_per_class=[99.0, 99.0],
        z_per_source_class=[[2.0, 5.0], [4.0, 10.0]],
        z_per_source_class_valid=[[True, True], [True, True]],
        z_source_names=["srcA", "srcB"],
    )
    logits = torch.zeros(2, 2)
    view = _View(y=torch.tensor([0, 1]), w=torch.tensor([8.0, 20.0]), source_name_index=1)
    # Source row 1 gives targets [8/4, 20/10] = [2,2], hence MSE from zero = 4.
    assert task.loss(logits, view).item() == pytest.approx(4.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="only a CUDA device has syncs to wait for")
@pytest.mark.parametrize("binned_mean", [False, True])
def test_per_source_z_loss_and_metrics_do_not_wait_for_the_device(binned_mean: bool) -> None:
    task = MeanWeightRegressionTask(
        n_classes=2,
        standardize_by_z=True,
        z_per_class=[99.0, 99.0],
        z_per_source_class=[[2.0, 5.0], [4.0, 10.0]],
        z_source_names=["srcA", "srcB"],
        binned_mean=binned_mean,
        w_bins=[[0.0, 1.0, 2.0, 4.0], [0.0, 1.0, 2.0, 4.0]] if binned_mean else None,
    ).cuda()
    logits = torch.zeros(3, task.output_dim, device="cuda")
    view = _View(y=torch.tensor([0, 1, 1]).cuda(), w=torch.tensor([8.0, 20.0, 5.0]).cuda(), source_name_index=1)

    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")  # an implicit sync raises
    try:
        loss = task.loss(logits, view)
        metrics = task.metrics(logits, view)
    finally:
        torch.cuda.set_sync_debug_mode(mode)

    assert bool(torch.isfinite(loss))
    assert bool(torch.isfinite(metrics["mae"]))


def test_loss_matches_torch_mse_loss_directly() -> None:
    """The loss is literally F.mse_loss on the gathered column (no reweighting)."""
    task = MeanWeightRegressionTask(n_classes=3, standardize_by_z=False)
    torch.manual_seed(0)
    logits = torch.randn(7, 3)
    y = torch.tensor([0, 1, 2, 1, 0, 2, 1])
    w = torch.randn(7)
    view = _View(y=y, w=w)

    pred = logits.gather(1, y.view(-1, 1)).squeeze(1)
    expected = torch.nn.functional.mse_loss(pred, w)
    assert task.loss(logits, view).item() == pytest.approx(expected.item(), rel=1e-6)


def test_loss_is_zero_on_perfect_prediction() -> None:
    """When the true-class output equals the target exactly, MSE == 0."""
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    w = torch.tensor([1.5, -2.5, 7.0])
    y = torch.tensor([0, 1, 0])
    # Put the target on the true-class column; other columns arbitrary.
    logits = torch.tensor([[1.5, 99.0], [99.0, -2.5], [7.0, 99.0]])
    view = _View(y=y, w=w)
    assert task.loss(logits, view).item() == pytest.approx(0.0, abs=1e-12)


def test_other_columns_get_no_gradient() -> None:
    """Only the true-class column receives gradient (the conditional mean is
    identified from events with that label only)."""
    task = MeanWeightRegressionTask(n_classes=3, standardize_by_z=False)
    logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    # y = [0, 2] -> only columns (0,0) and (1,2) are true-class columns.
    view = _View(y=torch.tensor([0, 2]), w=torch.tensor([10.0, 20.0]))
    task.loss(logits, view).backward()

    grad = logits.grad
    assert grad is not None
    # True-class columns have nonzero grad; all others are exactly zero.
    nonzero_mask = torch.zeros_like(grad, dtype=torch.bool)
    nonzero_mask[0, 0] = True
    nonzero_mask[1, 2] = True
    assert (grad[~nonzero_mask] == 0.0).all()
    assert grad[0, 0].abs().item() > 0.0
    assert grad[1, 2].abs().item() > 0.0


# --------------------------------------------------------------------------------------
# Negative weights -> finite, NONNEGATIVE loss (the whole point vs weighted CE)
# --------------------------------------------------------------------------------------


def test_negative_weights_give_finite_nonnegative_loss() -> None:
    """Signed (incl. negative) W is a regression *target*: MSE stays >= 0 and finite.

    Contrast the signed-weighted cross-entropy pathology, where a negative weight
    multiplied into -log q drives the empirical risk to -infinity. Here there is no
    such term: the loss is a sum of squares.
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    # Large-magnitude negative weights.
    view = _View(y=torch.tensor([0, 1, 0]), w=torch.tensor([-1000.0, -5.0, -250.0]))
    loss = task.loss(logits, view)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    # Exactly mean of squares of the true-class targets (preds are zero).
    assert loss.item() == pytest.approx((1000.0**2 + 5.0**2 + 250.0**2) / 3.0, rel=1e-6)


def test_negative_weights_gradient_is_finite() -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    logits = torch.randn(8, 2, requires_grad=True)
    view = _View(y=torch.randint(0, 2, (8,)), w=torch.tensor([-3.0, 2.0, -7.0, 1.0, -9.0, 0.5, -4.0, 8.0]))
    loss = task.loss(logits, view)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_gradient_flows_through_head() -> None:
    task = MeanWeightRegressionTask(n_classes=3, standardize_by_z=False)
    head = task.build_head(embedding_dim=8)
    repr_ = torch.randn(5, 8, requires_grad=True)
    pred = head(repr_)
    view = _View(y=torch.tensor([0, 1, 2, 1, 0]), w=torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0]))
    task.loss(pred, view).backward()
    assert repr_.grad is not None
    assert repr_.grad.abs().sum().item() > 0.0


# --------------------------------------------------------------------------------------
# Construction-time validation
# --------------------------------------------------------------------------------------


def test_learnable_weight_true_raises() -> None:
    with pytest.raises(ValueError, match="learnable_weight"):
        MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, learnable_weight=True)


def test_n_classes_below_two_raises() -> None:
    with pytest.raises(ValueError, match="n_classes >= 2"):
        MeanWeightRegressionTask(n_classes=1, standardize_by_z=False)


@pytest.mark.parametrize(
    ("n_classes", "z_per_class", "match"),
    [
        pytest.param(3, None, "standardize_by_z requires `z_per_class`", id="missing-z"),
        pytest.param(3, [1.0, 2.0], "length n_classes=3", id="wrong-length"),
        pytest.param(2, [1.0, 0.0], "strictly positive", id="zero"),
        pytest.param(2, [1.0, -3.0], "strictly positive", id="negative"),
        pytest.param(2, [1.0, float("inf")], "finite", id="nonfinite"),
    ],
)
def test_standardizing_z_validation_raises(n_classes: int, z_per_class, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MeanWeightRegressionTask(n_classes=n_classes, standardize_by_z=True, z_per_class=z_per_class)


def test_z_per_class_tensor_accepted() -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=True, z_per_class=torch.tensor([2.0, 4.0]))
    assert task.z_per_class is not None
    assert task.z_per_class.dtype == torch.float32
    assert torch.allclose(task.z_per_class, torch.tensor([2.0, 4.0]))


def test_z_buffer_is_non_persistent() -> None:
    """Z_k is re-derivable / carried in the config blob, not the state_dict."""
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=True, z_per_class=[1.0, 2.0])
    assert "z_per_class" not in task.state_dict()
    # But it is registered as a buffer (accessible as an attribute / in named_buffers).
    assert "z_per_class" in dict(task.named_buffers())


def test_z_per_class_wrong_length_allowed_when_not_standardizing_but_still_checked() -> None:
    """Even with standardize_by_z=False, a provided z_per_class must be length-K
    (it is exposed for inference de-standardization)."""
    with pytest.raises(ValueError, match="length n_classes=3"):
        MeanWeightRegressionTask(n_classes=3, standardize_by_z=False, z_per_class=[1.0, 2.0])


def test_nonpositive_z_allowed_when_not_standardizing() -> None:
    """standardize_by_z=False never divides by Z, so positivity is not enforced here.

    (The inference floor / composition wrapper enforces Z>0 separately; this task
    only needs Z>0 when it forms the W/Z_k target.)
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, z_per_class=[1.0, -2.0])
    assert task.z_per_class is not None


# --------------------------------------------------------------------------------------
# from_config round-trips
# --------------------------------------------------------------------------------------


def test_from_config_with_classes_and_z() -> None:
    cfg = {
        "kind": "mean_weight_regression",
        "task_name": "wreg",
        "classes": ["proc0", "proc1", "proc2"],
        "standardize_by_z": True,
        "z_per_class": [1.0, 2.0, 3.0],
        "lambda": 0.5,
    }
    task = MeanWeightRegressionTask.from_config(cfg)
    assert task.n_classes == 3
    assert task.name == "wreg"
    assert task.standardize_by_z is True
    assert task.loss_lambda == 0.5
    assert task.z_per_class is not None
    assert torch.allclose(task.z_per_class, torch.tensor([1.0, 2.0, 3.0]))


def test_from_config_with_n_classes_no_standardize() -> None:
    cfg = {"kind": "mean_weight_regression", "n_classes": 4, "standardize_by_z": False}
    task = MeanWeightRegressionTask.from_config(cfg)
    assert task.n_classes == 4
    assert task.standardize_by_z is False
    assert task.z_per_class is None


def test_from_config_falls_back_to_shared_classes() -> None:
    cfg = {"kind": "mean_weight_regression", "standardize_by_z": False}
    task = MeanWeightRegressionTask.from_config(cfg, classes=["a", "b"])
    assert task.n_classes == 2


def test_from_config_missing_class_count_raises() -> None:
    with pytest.raises(ValueError, match="`classes` or `n_classes`"):
        MeanWeightRegressionTask.from_config({"kind": "mean_weight_regression", "standardize_by_z": False})


def test_from_config_z_length_mismatch_raises() -> None:
    cfg = {
        "kind": "mean_weight_regression",
        "classes": ["a", "b", "c"],
        "z_per_class": [1.0, 2.0],
    }
    with pytest.raises(ValueError, match="must have length n_classes=3"):
        MeanWeightRegressionTask.from_config(cfg)


def test_from_config_default_standardize_is_true() -> None:
    """Default standardize_by_z=True; with classes but no Z it must raise (target undefined)."""
    cfg = {"kind": "mean_weight_regression", "classes": ["a", "b"]}
    with pytest.raises(ValueError, match="standardize_by_z requires"):
        MeanWeightRegressionTask.from_config(cfg)


def test_from_config_via_registry() -> None:
    task = build_task({"name": "mean_weight_regression", "n_classes": 2, "standardize_by_z": False})
    assert isinstance(task, MeanWeightRegressionTask)


def test_from_config_omegaconf_z_list() -> None:
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "kind": "mean_weight_regression",
            "n_classes": 2,
            "standardize_by_z": True,
            "z_per_class": [3.0, 7.0],
        }
    )
    task = MeanWeightRegressionTask.from_config(cfg)
    assert task.z_per_class is not None
    assert torch.allclose(task.z_per_class, torch.tensor([3.0, 7.0]))


# --------------------------------------------------------------------------------------
# Metrics: finite scalars and de-standardized means
# --------------------------------------------------------------------------------------


def test_metrics_return_finite_scalars() -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    logits = torch.randn(16, 2)
    view = _View(y=torch.randint(0, 2, (16,)), w=torch.randn(16))
    metrics = task.metrics(logits, view)
    for key in ("mae", "pred_mean", "target_mean"):
        assert key in metrics
        assert metrics[key].dim() == 0  # scalar -> DDP-safe
        assert torch.isfinite(metrics[key])


def test_metrics_mae_zero_on_perfect_prediction() -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False)
    y = torch.tensor([0, 1, 0])
    w = torch.tensor([1.0, 2.0, 3.0])
    logits = torch.tensor([[1.0, 99.0], [99.0, 2.0], [3.0, 99.0]])
    view = _View(y=y, w=w)
    metrics = task.metrics(logits, view)
    assert metrics["mae"].item() == pytest.approx(0.0, abs=1e-12)


def test_metrics_pred_mean_destandardized_matches_w_units() -> None:
    """With standardize_by_z=True the predicted mean is de-standardized to W units.

    Z=[2,5], true-class preds (W/Z units) = [3, 1, 4] on y=[0,1,0]:
      pred_phys = [3*2, 1*5, 4*2] = [6, 5, 8] -> mean 19/3
    target_phys = raw W = [6, 5, 8] -> mean 19/3 (perfect closure here).
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=True, z_per_class=[2.0, 5.0])
    y = torch.tensor([0, 1, 0])
    # true-class W/Z column values 3, 1, 4
    logits = torch.tensor([[3.0, -9.0], [-9.0, 1.0], [4.0, -9.0]])
    w = torch.tensor([6.0, 5.0, 8.0])  # == pred_phys
    view = _View(y=y, w=w)
    metrics = task.metrics(logits, view)
    assert metrics["pred_mean"].item() == pytest.approx(19.0 / 3.0, rel=1e-6)
    assert metrics["target_mean"].item() == pytest.approx(19.0 / 3.0, rel=1e-6)


# --------------------------------------------------------------------------------------
# dtype / device robustness
# --------------------------------------------------------------------------------------


def test_loss_float64_inputs() -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=True, z_per_class=[2.0, 4.0])
    logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    view = _View(y=torch.tensor([0, 1]), w=torch.tensor([2.0, 8.0]))
    loss = task.loss(logits, view)
    # loss() now ALWAYS computes the MSE in float32, independent of logits.dtype, to protect
    # the bf16-mixed path (F.mse_loss is on autocast's lower-precision list and the heavy-tailed
    # standardized targets/residuals round catastrophically in bf16). The value is unchanged.
    assert loss.dtype == torch.float32
    # preds [1,4] vs targets [2/2, 8/4]=[1,2] -> MSE = mean(0, 4) = 2
    assert loss.item() == pytest.approx(2.0, rel=1e-6)


def test_from_config_validates_loss_values() -> None:
    """An unrecognized `loss:` value must raise, never silently train plain MSE."""
    base = {"n_classes": 3, "standardize_by_z": False}

    with pytest.raises(ValueError, match="unknown `loss` value"):
        MeanWeightRegressionTask.from_config({**base, "loss": "gaussian_nll"})
    with pytest.raises(ValueError, match="unknown `loss` value"):
        MeanWeightRegressionTask.from_config({**base, "loss": {"loss_name": "nll"}})
    with pytest.raises(ValueError, match="contradicts"):
        MeanWeightRegressionTask.from_config({**base, "loss": "mse", "nll": True})

    assert MeanWeightRegressionTask.from_config({**base, "loss": " NLL "}).nll is True
    assert MeanWeightRegressionTask.from_config({**base, "loss": "beta_nll"}).nll is True
    assert MeanWeightRegressionTask.from_config({**base, "loss": "mse"}).nll is False


# --------------------------------------------------------------------------------------
# exp_mean: the head output is the log of the mean
# --------------------------------------------------------------------------------------

# K=2, B=3, Z=[2, 5]. Column 1 carries 9.0 wherever it is *not* the true class, so a readout that
# gathers the wrong column lands on exp(9) ~ 8103 and the assertion fails loudly.
_EXP_LOGITS = torch.tensor(
    [
        [0.0, 9.0],
        [9.0, math.log(2.0)],
        [math.log(0.5), 9.0],
    ]
)
_EXP_Y = torch.tensor([0, 1, 0])
_EXP_W = torch.tensor([4.0, 10.0, 6.0])
_EXP_Z = [2.0, 5.0]


def _exp_task(**kwargs: object) -> MeanWeightRegressionTask:
    return MeanWeightRegressionTask(n_classes=2, standardize_by_z=True, z_per_class=_EXP_Z, **kwargs)  # type: ignore[arg-type]


def test_exp_mean_loss_is_mse_against_the_exponentiated_column() -> None:
    """Hand computation: exp(g[y]) = [1, 2, 0.5], target = W/Z_y = [2, 2, 3].

    MSE = mean((1-2)^2, (2-2)^2, (0.5-3)^2) = (1 + 0 + 6.25)/3.
    """
    task = _exp_task(exp_mean=True)
    view = _View(y=_EXP_Y, w=_EXP_W)

    loss = task.loss(_EXP_LOGITS, view)
    assert loss.item() == pytest.approx((1.0 + 0.0 + 6.25) / 3.0, rel=1e-6)


def test_exp_mean_every_readout_uses_the_same_parameterization() -> None:
    """loss, metrics, `predicted_weight` and `predicted_weight_all` must not drift apart.

    A parameterization applied in the loss only would train a log-mean and then compose it
    as a linear mean, which is silent at every stage except the physics.
    """
    task = _exp_task(exp_mean=True)
    view = _View(y=_EXP_Y, w=_EXP_W)
    z_event = torch.tensor([_EXP_Z[k] for k in _EXP_Y.tolist()])

    pred = task.predicted_weight(_EXP_LOGITS, view)
    assert torch.allclose(pred, z_event * torch.tensor([1.0, 2.0, 0.5]))

    pred_all = task.predicted_weight_all(_EXP_LOGITS, 0)
    assert torch.allclose(pred_all.gather(1, _EXP_Y.view(-1, 1)).squeeze(1), pred)

    metrics = task.metrics(_EXP_LOGITS, view)
    assert metrics["pred_mean"].item() == pytest.approx(pred.mean().item(), rel=1e-6)

    # the loss is that same prediction, back in standardized units
    expected = (((pred - _EXP_W) / z_event) ** 2).mean()
    assert task.loss(_EXP_LOGITS, view).item() == pytest.approx(expected.item(), rel=1e-6)


def test_exp_mean_defaults_off_and_leaves_the_mean_linear() -> None:
    """Pre-existing checkpoints emit the mean itself, so the flag must default to off."""
    task = _exp_task()
    assert task.exp_mean is False

    pred_all = task.predicted_weight_all(_EXP_LOGITS, 0)
    z_row = torch.tensor(_EXP_Z).view(1, -1)
    assert torch.allclose(pred_all, _EXP_LOGITS * z_row)


def test_exp_mean_keeps_the_predicted_weight_positive() -> None:
    """`w_bar > 0` for absurdly negative logits, so `log(w_bar)` in the composition is finite.

    This is the point of the reparameterization, but only down to the float32 underflow of `exp`:
    past that the composed posterior's `log(max(w_bar, eps * Z))` floor is still what keeps the
    logarithm finite, so the floor stays load-bearing.
    """
    task = _exp_task(exp_mean=True)
    logits = torch.full((4, 2), -30.0)

    pred_all = task.predicted_weight_all(logits, 0)
    assert bool((pred_all > 0.0).all())
    assert bool(torch.isfinite(torch.log(pred_all)).all())

    # exp(-120) underflows to exactly 0 in float32 -> log would be -inf without the floor
    underflowed = task.predicted_weight_all(torch.full((2, 2), -120.0), 0)
    assert bool((underflowed == 0.0).all())


def test_exp_mean_gradient_matches_the_chain_rule() -> None:
    """dL/df = 2 (e^f - t) e^f on the true-class column, zero elsewhere.

    f = ln 3, t = 1 -> 2 (3 - 1) 3 = 12.
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, exp_mean=True)
    logits = torch.tensor([[math.log(3.0), 0.0]], requires_grad=True)
    view = _View(y=torch.tensor([0]), w=torch.tensor([1.0]))

    task.loss(logits, view).backward()
    assert logits.grad is not None
    assert logits.grad[0, 0].item() == pytest.approx(12.0, rel=1e-5)
    assert logits.grad[0, 1].item() == 0.0


def test_exp_mean_leaves_the_nll_variance_block_alone() -> None:
    """In `nll` mode only the K means are exponentiated; `log Var` is already a logarithm."""
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, nll=True, exp_mean=True)
    logits = torch.tensor([[math.log(2.0), math.log(3.0), 0.0, math.log(4.0)]])
    view = _View(y=torch.tensor([0]), w=torch.tensor([1.5]))

    assert torch.allclose(task.predicted_weight_all(logits, 0), torch.tensor([[2.0, 3.0]]))
    assert torch.isfinite(task.loss(logits, view))

    variance = task.predicted_weight_variance_all(logits, 0)
    assert variance is not None
    assert torch.allclose(variance, torch.tensor([[1.0, 4.0]]))


def test_true_class_mean_rejects_an_out_of_range_class() -> None:
    """`y == K` must raise on the 2K nll layout, not silently read a log-variance column.

    Independent of `exp_mean`: it is the narrowing to the mean block that makes this raise.
    """
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, nll=True)
    logits = torch.zeros(1, 4)
    view = _View(y=torch.tensor([2]), w=torch.tensor([1.0]))

    with pytest.raises(RuntimeError):
        task.loss(logits, view)


def test_from_config_parses_exp_mean() -> None:
    base = {"n_classes": 3, "standardize_by_z": False}

    assert MeanWeightRegressionTask.from_config(dict(base)).exp_mean is False
    assert MeanWeightRegressionTask.from_config({**base, "exp_mean": True}).exp_mean is True


def test_from_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match=r"Unknown config keys \['n_components'\]"):
        MeanWeightRegressionTask.from_config({"n_classes": 3, "standardize_by_z": False, "n_components": 8})


# --------------------------------------------------------------------------------------
# max_weight_ratio: cap |W| at r * Z in the target
# --------------------------------------------------------------------------------------


def test_max_weight_ratio_caps_the_target_at_both_signs() -> None:
    """Z = [2, 5], r = 3: the targets [40/2, -30/5, 4/2] = [20, -6, 2] become [3, -3, 2]."""
    task = MeanWeightRegressionTask(n_classes=2, z_per_class=[2.0, 5.0], max_weight_ratio=3.0)
    view = _View(y=torch.tensor([0, 1, 0]), w=torch.tensor([40.0, -30.0, 4.0]))

    assert task.loss(torch.zeros(3, 2), view).item() == pytest.approx((9.0 + 9.0 + 4.0) / 3.0)


def test_max_weight_ratio_defaults_off() -> None:
    task = MeanWeightRegressionTask(n_classes=2, z_per_class=[2.0, 5.0])
    view = _View(y=torch.tensor([0]), w=torch.tensor([40.0]))

    assert task.max_weight_ratio is None
    assert task.loss(torch.zeros(1, 2), view).item() == pytest.approx(400.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"z_per_class": [2.0, 5.0], "max_weight_ratio": 0.5}, "at least 1"),
        ({"standardize_by_z": False, "max_weight_ratio": 20.0}, "standardize_by_z"),
    ],
)
def test_max_weight_ratio_validation_raises(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MeanWeightRegressionTask(n_classes=2, **kwargs)


def test_from_config_parses_max_weight_ratio() -> None:
    cfg = {"n_classes": 2, "z_per_class": [2.0, 5.0], "max_weight_ratio": 20}

    assert MeanWeightRegressionTask.from_config(cfg).max_weight_ratio == 20.0


def test_target_weight_is_the_capped_weight_in_physical_units() -> None:
    """Z = [2, 5], r = 3: |W| is capped at [6, 15], so W = [40, -30, 4] trains towards [6, -15, 4]."""
    task = MeanWeightRegressionTask(n_classes=2, z_per_class=[2.0, 5.0], max_weight_ratio=3.0)
    view = _View(y=torch.tensor([0, 1, 0]), w=torch.tensor([40.0, -30.0, 4.0]))

    assert torch.allclose(task.target_weight(view), torch.tensor([6.0, -15.0, 4.0]))


def test_target_weight_without_a_cap_is_the_weight() -> None:
    task = MeanWeightRegressionTask(n_classes=2, z_per_class=[2.0, 5.0])
    view = _View(y=torch.tensor([0, 1]), w=torch.tensor([40.0, -30.0]))

    assert torch.equal(task.target_weight(view), view.w)


# --------------------------------------------------------------------------------------
# binned_mean: the two-hot bins of each class
# --------------------------------------------------------------------------------------


def _w_bins() -> list[list[float]]:
    """12 bins for each of K = 2 classes: class 0 in [-1, 2], class 1 in [-10, 100] in steps of 10."""
    return [torch.linspace(-1.0, 2.0, 12).tolist(), torch.linspace(-10.0, 100.0, 12).tolist()]


def test_binned_mean_output_has_the_bins_of_every_class() -> None:
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, binned_mean=True, w_bins=_w_bins())

    assert task.output_dim == 2 * 12
    assert task.twohot_loss is not None
    assert task.twohot_loss.bins[:, -1].tolist() == pytest.approx([2.0, 100.0])


def test_twohot_loss_and_mean_use_the_bins_of_the_true_class() -> None:
    """W = 45 is outside the bins of class 0, so only the bins of class 1 give it back."""
    task = MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, binned_mean=True, w_bins=_w_bins())
    assert task.twohot_loss is not None
    twohot = task.twohot_loss._twohot(torch.tensor([45.0]), torch.tensor([1]))  # (1, 12)
    logits = torch.zeros(1, 2, 12)
    logits[:, 1] = torch.log(twohot + 1e-12)
    logits = logits.reshape(1, -1)
    view = _View(y=torch.tensor([1]), w=torch.tensor([45.0]))

    entropy = -(twohot * torch.log(twohot + 1e-12)).sum()
    assert task.loss(logits, view).item() == pytest.approx(entropy.item(), abs=1e-6)
    assert task.predicted_weight_all(logits, 0)[0, 1].item() == pytest.approx(45.0, rel=1e-5)


def test_binned_mean_mean_of_each_class_stays_in_its_bins() -> None:
    """With Z = [2, 5] all probability on the last bin gives Z_k times the last bin, on the first the first bin."""
    task = MeanWeightRegressionTask(n_classes=2, z_per_class=[2.0, 5.0], binned_mean=True, w_bins=_w_bins())
    logits = torch.zeros(2, 2, 12)
    logits[0, :, -1] = 100.0
    logits[1, :, 0] = 100.0

    means = task.predicted_weight_all(logits.reshape(2, -1), 0)
    assert means[0].tolist() == pytest.approx([4.0, 500.0], rel=1e-5)
    assert means[1].tolist() == pytest.approx([-2.0, -50.0], rel=1e-5)


@pytest.mark.parametrize(
    ("w_bins", "match"),
    [
        (None, "binned_mean requires w_bins"),
        ([[0.0, 1.0]], "w_bins needs the bins of each of the 2 classes, got 1"),
        ([[0.0, 1.0], [1.0, 1.0]], "The bins of group 1 must increase"),
    ],
)
def test_binned_mean_bins_validation_raises(w_bins: list[list[float]] | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, binned_mean=True, w_bins=w_bins)


def test_from_config_parses_the_bins_of_each_class() -> None:
    cfg = {
        "n_classes": 2,
        "standardize_by_z": False,
        "binned_mean": True,
        "w_bins": OmegaConf.create([[0.0, 1.0], [0.0, 2.0]]),
    }
    task = MeanWeightRegressionTask.from_config(cfg)

    assert task.twohot_loss is not None
    assert task.twohot_loss.bins.tolist() == [[0.0, 1.0], [0.0, 2.0]]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"binned_mean": True, "w_bin_spacing": "linear"},
            "w_bin_spacing is 'linear', it must be quantile or equidistant",
        ),
        ({"binned_mean": False, "w_bin_spacing": "equidistant"}, "w_bin_spacing: equidistant needs binned_mean"),
    ],
)
def test_w_bin_spacing_validation_raises(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MeanWeightRegressionTask(n_classes=2, standardize_by_z=False, w_bins=[[0.0, 1.0], [0.0, 1.0]], **kwargs)


def test_from_config_parses_w_bin_spacing() -> None:
    cfg = {
        "n_classes": 2,
        "standardize_by_z": False,
        "binned_mean": True,
        "w_bin_spacing": "equidistant",
        "w_bins": [[0.0, 1.0], [0.0, 2.0]],
    }
    assert MeanWeightRegressionTask.from_config(cfg).w_bin_spacing == "equidistant"
