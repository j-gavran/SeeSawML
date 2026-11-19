from typing import Any

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from seesawml.models.tasks.classification import ClassificationTask
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.models.tasks.weight_regression import MeanWeightRegressionTask
from seesawml.training.class_weights import add_class_weights
from seesawml.training.losses import FactorizedCrossEntropy, SymexpTwohotLoss, select_nn_loss


def _events(n_classes: int, n_events: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    logits = 3.0 * torch.randn(n_events, n_classes, generator=generator)
    target = torch.randint(0, n_classes, (n_events,), generator=generator)
    return logits, target


@pytest.mark.parametrize("signal_classes", [[0, 1, 2], [0, 1, 2, 3]])
def test_factorized_ce_with_weight_one_is_the_cross_entropy(signal_classes: list[int]) -> None:
    # 3 signal and 2 background classes, or 4 signal and 1 background class
    logits, target = _events(5)
    loss = FactorizedCrossEntropy(n_classes=5, signal_classes=signal_classes, weight=1.0)

    assert torch.allclose(loss(logits, target), F.cross_entropy(logits, target, reduction="none"), atol=1e-5)


def test_factorized_ce_weights_only_the_split_between_the_signal_classes() -> None:
    logits, target = _events(4)
    signal = torch.tensor([True, True, True, False])
    loss = FactorizedCrossEntropy(n_classes=4, signal_classes=[0, 1, 2], weight=0.1)(logits, target)

    log_p = F.log_softmax(logits, dim=-1)
    log_p_signal = torch.logsumexp(log_p[:, :3], dim=-1)
    log_p_class = log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)

    # a signal event: the signal-vs-background term, plus 0.1 of the term that picks its class among the signal classes
    expected = -log_p_signal - 0.1 * (log_p_class - log_p_signal)
    is_signal = signal[target]
    assert torch.allclose(loss[is_signal], expected[is_signal], atol=1e-5)

    # a background event of the only background class: its plain cross-entropy
    assert torch.allclose(loss[~is_signal], -log_p_class[~is_signal], atol=1e-5)


@pytest.mark.parametrize("weight", [0.02, 0.3, 1.0])
def test_factorized_ce_is_smallest_at_the_true_class_probabilities(weight: float) -> None:
    # the class probabilities of one point x: 3 signal classes, 2 background classes
    truth = torch.tensor([0.05, 0.15, 0.1, 0.3, 0.4])
    loss = FactorizedCrossEntropy(n_classes=5, signal_classes=[0, 1, 2], weight=weight)

    logits = torch.zeros(5, requires_grad=True)
    optimizer = torch.optim.LBFGS([logits], lr=1.0, max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14)
    targets = torch.arange(5)

    def expected_loss() -> torch.Tensor:
        optimizer.zero_grad()
        value = (truth * loss(logits.expand(5, 5), targets)).sum()
        value.backward()
        return value

    optimizer.step(expected_loss)

    assert torch.allclose(torch.softmax(logits.detach(), dim=-1), truth, atol=1e-4)


def test_factorized_ce_reduces_like_the_torch_losses() -> None:
    logits, target = _events(4)
    per_event = FactorizedCrossEntropy(n_classes=4, signal_classes=[0, 1], weight=0.5)(logits, target)

    mean = FactorizedCrossEntropy(n_classes=4, signal_classes=[0, 1], weight=0.5, reduction="mean")
    total = select_nn_loss("factorized_ce", reduction="sum", n_classes=4, signal_classes=[0, 1], weight=0.5)

    assert torch.allclose(mean(logits, target), per_event.mean())
    assert torch.allclose(total(logits, target), per_event.sum())


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"signal_classes": [0, 1], "weight": 0.0}, "above 0"),
        ({"signal_classes": []}, "at least one signal class"),
        ({"signal_classes": [0, 1, 2, 3]}, "at least one background class"),
        ({"signal_classes": [0, 4]}, "Signal class 4 is not a class index"),
    ],
)
def test_factorized_ce_refuses_bad_settings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FactorizedCrossEntropy(n_classes=4, **kwargs)


def _task_config(signal_classes: list[str], classes: list[str]) -> Any:
    loss = {"loss_name": "factorized_ce", "loss_params": {"signal_classes": signal_classes, "weight": 0.1}}
    return OmegaConf.create({"name": "classification", "classes": classes, "loss": loss})


def test_task_finds_the_signal_classes_by_name() -> None:
    task = ClassificationTask.from_config(_task_config(["m500", "m600"], ["m500", "m600", "background"]))

    assert isinstance(task.loss_func, FactorizedCrossEntropy)
    assert task.loss_func.is_signal.tolist() == [True, True, False]
    assert task.loss_func.weight == pytest.approx(0.1)

    with pytest.raises(ValueError, match="'m700' is not one of the classes"):
        ClassificationTask.from_config(_task_config(["m700"], ["m500", "m600", "background"]))


def test_task_refuses_the_factorized_ce_for_a_binary_task() -> None:
    with pytest.raises(ValueError, match="needs a multiclass task"):
        ClassificationTask.from_config(_task_config(["signal"], ["signal", "background"]))


def test_weight_head_composes_a_factorized_ce_classifier() -> None:
    # the minimum is the true class posterior, so the composition accepts the loss: 2 signal and 2 background classes
    loss_params = {"signal_classes": [0, 1], "weight": 0.1}
    classifier = ClassificationTask(n_classes=4, loss_name="factorized_ce", loss_params=loss_params)
    head = MeanWeightRegressionTask(n_classes=4, standardize_by_z=False, z_per_class=[0.5, 1.0, 2.0, 4.0])
    manager = WeightRegressionManager([classifier, head], "classification", head.name, 1.0e-4)

    logits, _ = _events(4, n_events=8)
    means = torch.full((8, 4), 1.5)
    composed = manager({"classification": logits, head.name: means}, 0)

    assert torch.allclose(composed, logits + torch.log(torch.tensor(1.5)))


def test_factorized_ce_weight_is_not_a_class_weight() -> None:
    # `class_weights: auto` gives per-source class weights, `weight` stays the weight of the split
    loss_params = {"signal_classes": [0, 1], "weight": 0.1}
    task = ClassificationTask(
        n_classes=4, loss_name="factorized_ce", loss_params=loss_params, per_source_class_weight=[[1.0, 2.0, 1.0, 0.5]]
    )

    assert task.manual_class_weight is None
    assert isinstance(task.loss_func, FactorizedCrossEntropy)
    assert task.loss_func.weight == pytest.approx(0.1)


def test_manual_class_weights_refuse_the_factorized_ce() -> None:
    task = {
        "name": "classification",
        "classes": ["m500", "m600", "background"],
        "loss": {"loss_name": "factorized_ce", "loss_params": {"signal_classes": ["m500", "m600"], "weight": 0.1}},
        "class_weights": {"m500": 1.0, "m600": 1.0, "background": 2.0},
    }
    model_conf = OmegaConf.create({"tasks": [task]})

    with pytest.raises(ValueError, match=r"takes no manual|has no manual"):
        add_class_weights(model_conf, OmegaConf.create({}))


# --------------------------------------------------------------------------------------
# SymexpTwohotLoss: given bins, one row for each group
# --------------------------------------------------------------------------------------

_BINS = torch.tensor([[-1.0, 0.0, 0.5, 2.0], [-10.0, 0.0, 40.0, 100.0]])


def test_symexp_twohot_keeps_the_target_on_the_bins_of_its_group() -> None:
    """The two-hot target sums to 1 and its expectation is the target, clamped to the bins of the group."""
    group = torch.tensor([0, 1, 1, 0])
    twohot = SymexpTwohotLoss(_BINS)._twohot(torch.tensor([0.25, 50.0, 200.0, -7.0]), group)

    assert twohot.sum(-1).tolist() == pytest.approx([1.0] * 4)
    assert (twohot * _BINS[group]).sum(-1).tolist() == pytest.approx([0.25, 50.0, 100.0, -1.0])


def test_symexp_inverse_reads_each_group_on_its_own_bins() -> None:
    """All probability on the last bin gives the last bin of each group."""
    logits = torch.zeros(1, 2, 4)
    logits[..., -1] = 100.0

    assert SymexpTwohotLoss(_BINS).inverse(logits)[0].tolist() == pytest.approx([2.0, 100.0])


def test_symexp_bins_are_a_buffer_outside_the_state_dict() -> None:
    """The bins move to the device with the module. A checkpoint does not store them, the config holds them."""
    loss = SymexpTwohotLoss(_BINS)

    assert "bins" in dict(loss.named_buffers())
    assert "bins" not in loss.state_dict()


@pytest.mark.parametrize(
    ("bins", "match"),
    [
        (torch.tensor([0.0, 1.0]), r"shape \(n_groups, n_bins >= 2\)"),
        (torch.tensor([[0.0, 1.0, 2.0], [0.0, 1.0, 1.0]]), "The bins of group 1 must increase"),
    ],
)
def test_symexp_bins_validation_raises(bins: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SymexpTwohotLoss(bins)
