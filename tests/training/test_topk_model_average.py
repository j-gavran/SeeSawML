from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from seesawml.inference.topk_model_average import CheckpointEnsemble, average_topk_checkpoints


def _make_ckpt(path: Path, weight: float, epoch: int, extra: dict | None = None) -> None:
    blob = {
        "state_dict": {
            "model.weight": torch.full((4, 4), weight),
            "model.bias": torch.full((4,), weight, dtype=torch.bfloat16),
            "model.num_batches_tracked": torch.tensor(epoch, dtype=torch.long),
        },
        "epoch": epoch,
        "global_step": epoch * 100,
        "optimizer_states": [{"dummy": True}],
        "lr_schedulers": [{"dummy": True}],
        "callbacks": {"dummy": True},
    }
    blob.update(extra or {})
    torch.save(blob, path)


@pytest.fixture
def ckpt_dir(tmp_path: Path) -> Path:
    _make_ckpt(tmp_path / "run_epoch=1_val_metrics_significance=0.10000.ckpt", weight=1.0, epoch=1)
    _make_ckpt(tmp_path / "run_epoch=2_val_metrics_significance=0.30000.ckpt", weight=2.0, epoch=2)
    _make_ckpt(tmp_path / "run_epoch=3_val_metrics_significance=0.20000.ckpt", weight=6.0, epoch=3)
    _make_ckpt(tmp_path / "last.ckpt", weight=100.0, epoch=4)
    return tmp_path


def test_averages_float_tensors_and_ignores_last(ckpt_dir: Path) -> None:
    out_path = average_topk_checkpoints(ckpt_dir)

    blob = torch.load(out_path, map_location="cpu", weights_only=False)
    state_dict = blob["state_dict"]

    # mean of 1, 2, 6 - last.ckpt (weight=100) must not contribute
    assert torch.allclose(state_dict["model.weight"], torch.full((4, 4), 3.0))
    assert state_dict["model.bias"].dtype == torch.bfloat16
    assert torch.allclose(state_dict["model.bias"].float(), torch.full((4,), 3.0))


def test_metadata_from_best_and_resume_state_stripped(ckpt_dir: Path) -> None:
    out_path = average_topk_checkpoints(ckpt_dir, top_k_mode="max")

    blob = torch.load(out_path, map_location="cpu", weights_only=False)

    # best (max) monitor value is 0.3 at epoch 2 - non-float buffers and metadata come from it
    assert blob["epoch"] == 2
    assert blob["global_step"] == 200
    assert blob["state_dict"]["model.num_batches_tracked"].item() == 2

    for key in ("optimizer_states", "lr_schedulers", "callbacks", "loops"):
        assert key not in blob


def test_metadata_from_best_min_mode(ckpt_dir: Path) -> None:
    out_path = average_topk_checkpoints(ckpt_dir)

    # default mode is min - best monitor value is 0.1 at epoch 1
    blob = torch.load(out_path, map_location="cpu", weights_only=False)
    assert blob["epoch"] == 1


def test_top_k_selects_best_subset_max(ckpt_dir: Path) -> None:
    out_path = average_topk_checkpoints(ckpt_dir, top_k=2, top_k_mode="max")

    # best 2 by max monitor: 0.3 (weight 2) and 0.2 (weight 6) -> mean 4
    blob = torch.load(out_path, map_location="cpu", weights_only=False)
    assert torch.allclose(blob["state_dict"]["model.weight"], torch.full((4, 4), 4.0))


def test_top_k_selects_best_subset_min(ckpt_dir: Path) -> None:
    out_path = average_topk_checkpoints(ckpt_dir, top_k=2, top_k_mode="min")

    # best 2 by min monitor: 0.1 (weight 1) and 0.2 (weight 6) -> mean 3.5
    blob = torch.load(out_path, map_location="cpu", weights_only=False)
    assert torch.allclose(blob["state_dict"]["model.weight"], torch.full((4, 4), 3.5))


def test_top_k_validation(ckpt_dir: Path) -> None:
    with pytest.raises(ValueError, match="top_k_mode"):
        average_topk_checkpoints(ckpt_dir, top_k_mode="best")
    with pytest.raises(ValueError, match="top_k must be"):
        average_topk_checkpoints(ckpt_dir, top_k=0)


def test_rerun_excludes_own_output(ckpt_dir: Path) -> None:
    first = average_topk_checkpoints(ckpt_dir)
    second = average_topk_checkpoints(ckpt_dir)

    blob = torch.load(second, map_location="cpu", weights_only=False)
    assert first == second
    assert torch.allclose(blob["state_dict"]["model.weight"], torch.full((4, 4), 3.0))


def test_empty_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        average_topk_checkpoints(tmp_path)


class _FixedLogitsModel(nn.Module):
    """Backbone stand-in: returns constant per-task logits regardless of input."""

    def __init__(self, logits: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.logits = logits
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, batch, source_ids=None, source_name=None):
        return {task: values.clone() for task, values in self.logits.items()}


@pytest.fixture
def members() -> list[_FixedLogitsModel]:
    # 2 members, 1 task, batch of 2 events, 3 classes
    a = torch.tensor([[4.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    b = torch.tensor([[0.0, 2.0, 1.0], [0.0, 0.5, 8.0]])
    return [_FixedLogitsModel({"classification": a}), _FixedLogitsModel({"classification": b})]


def test_ensemble_mean_logit(members) -> None:
    out = CheckpointEnsemble(members, mode="mean_logit")(batch={})["classification"]
    expected = (members[0].logits["classification"] + members[1].logits["classification"]) / 2
    assert torch.allclose(out, expected)


def test_ensemble_mean_prob(members) -> None:
    out = CheckpointEnsemble(members, mode="mean_prob")(batch={})["classification"]
    stacked = torch.stack([m.logits["classification"] for m in members])
    expected = F.softmax(stacked, dim=-1).mean(dim=0)
    # returned as log-probs: softmax over them reproduces the mean probability
    assert torch.allclose(F.softmax(out, dim=-1), expected, atol=1e-6)


def test_ensemble_max_confidence(members) -> None:
    out = CheckpointEnsemble(members, mode="max_confidence")(batch={})["classification"]
    # event 0: member a is more confident (top prob of [4,1,0] beats [0,2,1])
    # event 1: member b is more confident ([0,0.5,8] beats [0,1,2])
    assert torch.allclose(out[0], members[0].logits["classification"][0])
    assert torch.allclose(out[1], members[1].logits["classification"][1])


def test_ensemble_stays_in_eval_and_frozen(members) -> None:
    ens = CheckpointEnsemble(members).train()
    assert not ens.training
    assert all(not p.requires_grad for p in ens.parameters())


def test_ensemble_delegates_backbone_attributes(members) -> None:
    members[0].source_name_to_source_id = {"2L_Run2": 0}
    ens = CheckpointEnsemble(members)
    # unknown attributes resolve to the first member, own attributes stay its own
    assert ens.source_name_to_source_id == {"2L_Run2": 0}
    assert len(ens.models) == 2
    with pytest.raises(AttributeError):
        _ = ens.not_a_real_attribute


def test_ensemble_rejects_bad_mode_and_empty(members) -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        CheckpointEnsemble(members, mode="vote")
    with pytest.raises(ValueError, match="at least one"):
        CheckpointEnsemble([])


def test_mismatched_keys_raise(ckpt_dir: Path) -> None:
    _make_ckpt(
        ckpt_dir / "run_epoch=5_val_metrics_significance=0.05000.ckpt",
        weight=1.0,
        epoch=5,
        extra={"state_dict": {"other.weight": torch.zeros(2)}},
    )
    with pytest.raises(ValueError, match="keys differ"):
        average_topk_checkpoints(ckpt_dir)
