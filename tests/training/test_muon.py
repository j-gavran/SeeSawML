"""Tests for Muon: the hidden-matrix parameter groups, `BatchedMuon`, `MuonAdamW`, and a train-then-resume run."""

import argparse
import copy
from pathlib import Path

import pytest
import torch
from conftest import ttHcc2L
from omegaconf import OmegaConf
from seesawml.models.tasks.base import Head
from seesawml.training.lr_schedulers import WSDScheduler
from seesawml.training.optimizers import (
    BatchedMuon,
    MuonAdamW,
    _plan_stacks,
    get_optimizer,
    split_no_decay_param_groups,
)
from seesawml.training.train import _train_run
from seesawml.training.unified import UnifiedLightningModule, build_unified_module
from torch import nn

from tests.training.test_finetune_pipeline import _full_cfg, _latest_ckpt
from tests.training.test_pretrained import _config
from tests.training.test_tthcc_signal_training import _model_config, _sources_config


class _Model(nn.Module):
    """Stand-in with one parameter of every kind the Muon split tells apart."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(1, 8)
        self.table = nn.Embedding(3, 8)
        self.hidden = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.query = nn.Parameter(torch.randn(1, 8))
        self.head = Head(embedding_dim=8, dim_out=2)

    def forward(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x) + self.table(index)
        h = self.norm(self.hidden(h)) + self.query
        return self.head(h)


def _head_body_matrices(model: _Model) -> set[int]:
    ids: set[int] = set()
    for module in model.head.body.modules():
        if isinstance(module, nn.Linear):
            ids.add(id(module.weight))

    assert ids
    return ids


def _optimizer(model: nn.Module, **kwargs: object) -> MuonAdamW:
    groups = split_no_decay_param_groups(model, weight_decay=0.01, muon=True)
    return MuonAdamW(groups, lr=1.0e-2, weight_decay=0.01, **kwargs)  # type: ignore[arg-type]


def _train_step(model: _Model, optimizer: MuonAdamW, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 1, generator=generator)
    index = torch.randint(0, 3, (16,), generator=generator)
    target = torch.randint(0, 2, (16,), generator=generator)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x, index), target)
        loss.backward()
        return loss

    optimizer.step(closure)


# ---------------------------------------------------------------------------
# Parameter groups
# ---------------------------------------------------------------------------


class TestMuonParamGroups:
    def test_only_hidden_matrices_go_to_muon(self) -> None:
        model = _Model()
        groups = split_no_decay_param_groups(model, weight_decay=0.01, muon=True)

        muon_ids: set[int] = set()
        seen: list[int] = []
        for group in groups:
            for param in group["params"]:
                seen.append(id(param))
                if group["use_muon"]:
                    muon_ids.add(id(param))

        assert sorted(seen) == sorted(id(p) for p in model.parameters())
        assert muon_ids == {id(model.hidden.weight)} | _head_body_matrices(model)

        by_kind: dict[str, list[dict]] = {"muon": [], "decay": [], "no_decay": []}
        for group in groups:
            if group["use_muon"]:
                by_kind["muon"].append(group)
            elif group["weight_decay"] == 0.0:
                by_kind["no_decay"].append(group)
            else:
                by_kind["decay"].append(group)

        assert [group["weight_decay"] for group in by_kind["muon"]] == [0.01]
        # the output layer, the one-feature encoder and the raw token stay on AdamW with decay
        decay_ids = {id(param) for param in by_kind["decay"][0]["params"]}
        assert decay_ids == {id(model.encoder.weight), id(model.query), id(model.head.fc_out.weight)}
        no_decay_ids = {id(param) for param in by_kind["no_decay"][0]["params"]}
        assert id(model.table.weight) in no_decay_ids

    def test_block_names(self) -> None:
        model = _Model()

        def prefix_of(name: str) -> str:
            return "head" if name.startswith("head.") else ""

        groups = split_no_decay_param_groups(model, weight_decay=0.01, prefix_of=prefix_of, muon=True)

        names = [group["name"] for group in groups]
        assert len(names) == len(set(names))
        assert set(names) == {"rest.decay", "rest.no_decay", "rest.muon", "head.muon", "head.decay", "head.no_decay"}

        by_name = {group["name"]: group for group in groups}
        assert by_name["head.muon"]["prefix"] == "head"
        assert by_name["head.muon"]["use_muon"] is True
        assert by_name["head.decay"]["use_muon"] is False
        assert [param is model.head.fc_out.weight for param in by_name["head.decay"]["params"]] == [True]

    def test_without_muon_the_groups_carry_no_flag(self) -> None:
        groups = split_no_decay_param_groups(_Model(), weight_decay=0.01)

        assert [group["weight_decay"] for group in groups] == [0.01, 0.0]
        assert all("use_muon" not in group for group in groups)


# ---------------------------------------------------------------------------
# BatchedMuon
# ---------------------------------------------------------------------------

# square, tall and wide, and the thin shapes of the ParT heads, which get padding in the stack of the larger ones
_SHAPES = [(8, 8), (8, 8), (16, 8), (16, 8), (8, 16), (8, 16), (8, 2), (2, 8)]

# both run the Newton-Schulz iteration in bf16, each about 2% from an fp64 run of it (measured on CPU and GPU)
_BF16_RTOL = 5.0e-2

_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))]


def _matrices(device: str) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(0)
    matrices: list[nn.Parameter] = []
    for shape in _SHAPES:
        matrices.append(nn.Parameter((torch.randn(*shape, generator=generator) * 0.05).to(device)))

    return matrices


def _muon_groups(matrices: list[nn.Parameter]) -> list[dict]:
    """Two groups with their own lr and weight decay, as `split_no_decay_param_groups` makes per block."""
    return [{"params": matrices[:4]}, {"params": matrices[4:], "lr": 2.0e-2, "weight_decay": 0.1}]


def _set_grads(reference: list[nn.Parameter], batched: list[nn.Parameter], seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    for ref, new in zip(reference, batched, strict=True):
        grad = torch.randn(ref.shape, generator=generator).to(ref.device)
        ref.grad = grad.clone()
        new.grad = grad.clone()


class TestBatchedMuon:
    @pytest.mark.parametrize("device", _DEVICES)
    @pytest.mark.parametrize("nesterov", [True, False])
    @pytest.mark.parametrize("adjust_lr_fn", ["original", "match_rms_adamw"])
    def test_steps_match_torch_muon(self, device: str, nesterov: bool, adjust_lr_fn: str) -> None:
        reference, batched = _matrices(device), _matrices(device)
        initial = [param.detach().clone() for param in reference]

        settings = {"lr": 1.0e-2, "weight_decay": 0.01, "nesterov": nesterov, "adjust_lr_fn": adjust_lr_fn}
        reference_optimizer = torch.optim.Muon(_muon_groups(reference), **settings)  # type: ignore[arg-type]
        batched_optimizer = BatchedMuon(_muon_groups(batched), **settings)  # type: ignore[arg-type]

        for step in range(3):
            _set_grads(reference, batched, seed=step)
            reference_optimizer.step()
            batched_optimizer.step()

            for ref, new, start in zip(reference, batched, initial, strict=True):
                # the momentum is plain float32 arithmetic, the same as torch
                ref_buffer = reference_optimizer.state[ref]["momentum_buffer"]
                assert torch.equal(batched_optimizer.state[new]["momentum_buffer"], ref_buffer)

                # the updates went through bf16, they agree to its rounding
                ref_change = ref - start
                difference = float((new - start - ref_change).norm() / ref_change.norm())
                assert difference < _BF16_RTOL, f"shape {tuple(ref.shape)}, step {step}: {difference:.3e}"

    def test_a_shape_joins_a_larger_stack_while_the_padding_is_cheap(self) -> None:
        # the few small matrices fill up a stack, the many of (256, 256) would add too much padding to the first one
        shapes = tuple(torch.Size(shape) for shape in [(1024, 256), (8, 8), (2, 8), (8, 2), *[(256, 256)] * 200])
        assert _plan_stacks(shapes) == [((256, 1024), [0]), ((256, 256), [*range(4, 204), 1, 2, 3])]

    def test_state_loads_from_torch_muon(self) -> None:
        reference, batched = _matrices("cpu"), _matrices("cpu")
        reference_optimizer = torch.optim.Muon(_muon_groups(reference), lr=1.0e-2)

        for step in range(2):
            _set_grads(reference, batched, seed=step)
            reference_optimizer.step()

        # the same parameter values under the batched optimizer, with the state of torch
        for ref, new in zip(reference, batched, strict=True):
            new.data.copy_(ref.data)

        batched_optimizer = BatchedMuon(_muon_groups(batched), lr=1.0e-2)
        batched_optimizer.load_state_dict(copy.deepcopy(reference_optimizer.state_dict()))

        _set_grads(reference, batched, seed=2)
        reference_optimizer.step()
        batched_optimizer.step()

        for ref, new in zip(reference, batched, strict=True):
            buffer = batched_optimizer.state[new]["momentum_buffer"]
            assert set(batched_optimizer.state[new]) == {"momentum_buffer"}
            assert torch.equal(buffer, reference_optimizer.state[ref]["momentum_buffer"])
            torch.testing.assert_close(new, ref, rtol=_BF16_RTOL, atol=1.0e-4)

    def test_parameters_without_a_gradient_stay(self) -> None:
        matrices = _matrices("cpu")
        optimizer = BatchedMuon(matrices, lr=1.0e-2, weight_decay=0.1)
        frozen = matrices[0].detach().clone()

        for param in matrices[1:]:
            param.grad = torch.ones_like(param)
        optimizer.step()

        assert torch.equal(matrices[0], frozen)
        assert matrices[0] not in optimizer.state
        assert matrices[1] in optimizer.state


# ---------------------------------------------------------------------------
# MuonAdamW
# ---------------------------------------------------------------------------


class TestMuonAdamW:
    def test_hidden_matrices_run_batched_muon(self) -> None:
        assert isinstance(_optimizer(_Model()).muon, BatchedMuon)

    def test_adjust_lr_fn_defaults_to_match_rms_adamw(self) -> None:
        optimizer = _optimizer(_Model())
        assert [group["adjust_lr_fn"] for group in optimizer.muon.param_groups] == ["match_rms_adamw"]

        optimizer = _optimizer(_Model(), muon={"adjust_lr_fn": "original", "momentum": 0.9})
        assert optimizer.muon.param_groups[0]["adjust_lr_fn"] == "original"
        assert optimizer.muon.param_groups[0]["momentum"] == 0.9

    def test_lr_inside_an_inner_optimizer_raises(self) -> None:
        with pytest.raises(ValueError, match=r"optimizer_params\.muon\.lr is set"):
            _optimizer(_Model(), muon={"lr": 0.02})

        with pytest.raises(ValueError, match=r"optimizer_params\.adamw\.weight_decay"):
            _optimizer(_Model(), adamw={"weight_decay": 0.1})

    def test_the_name_is_case_insensitive(self) -> None:
        assert get_optimizer("Muon") is MuonAdamW
        assert get_optimizer("muon") is MuonAdamW

    def test_groups_without_the_flag_raise(self) -> None:
        groups = split_no_decay_param_groups(_Model(), weight_decay=0.01)

        with pytest.raises(ValueError, match="use_muon"):
            MuonAdamW(groups, lr=1.0e-2, weight_decay=0.01)

    def test_model_without_hidden_matrices_raises(self) -> None:
        with pytest.raises(ValueError, match="Muon needs hidden matrices"):
            _optimizer(nn.Sequential(nn.Linear(1, 4), nn.LayerNorm(4)))

    def test_step_moves_both_kinds_of_parameters(self) -> None:
        model = _Model()
        optimizer = _optimizer(model)
        hidden = model.hidden.weight.detach().clone()
        encoder = model.encoder.weight.detach().clone()

        _train_step(model, optimizer, seed=0)

        assert not torch.equal(model.hidden.weight, hidden)
        assert not torch.equal(model.encoder.weight, encoder)
        assert set(optimizer.state[model.hidden.weight]) == {"momentum_buffer"}
        assert set(optimizer.state[model.encoder.weight]) == {"step", "exp_avg", "exp_avg_sq"}

    def test_zero_lr_moves_nothing(self) -> None:
        model = _Model()
        optimizer = _optimizer(model)
        for group in optimizer.param_groups:
            group["lr"] = 0.0

        before = [param.detach().clone() for param in model.parameters()]
        _train_step(model, optimizer, seed=0)

        for old, new in zip(before, model.parameters(), strict=True):
            assert torch.equal(old, new)

    def test_scheduler_lr_reaches_both_inner_optimizers(self) -> None:
        model = _Model()
        optimizer = _optimizer(model)
        scheduler = WSDScheduler(optimizer, warmup_steps=4, max_lr=1.0e-2, min_lr=1.0e-4)

        for step in range(3):
            _train_step(model, optimizer, seed=step)
            scheduler.step()

        lr = scheduler.get_last_lr()[0]
        assert lr > 1.0e-4
        for inner in (optimizer.muon, optimizer.adamw):
            assert [group["lr"] for group in inner.param_groups] == [lr] * len(inner.param_groups)

    def test_state_dict_round_trip_resumes_identically(self) -> None:
        torch.manual_seed(0)
        model = _Model()
        optimizer = _optimizer(model)
        for step in range(3):
            _train_step(model, optimizer, seed=step)

        model_state = copy.deepcopy(model.state_dict())
        optimizer_state = copy.deepcopy(optimizer.state_dict())

        for step in range(3, 6):
            _train_step(model, optimizer, seed=step)

        resumed = _Model()
        resumed.load_state_dict(model_state)
        resumed_optimizer = _optimizer(resumed)
        resumed_optimizer.load_state_dict(optimizer_state)

        # loading swaps in new group and state objects, the inner optimizers must follow
        assert resumed_optimizer.muon.param_groups[0] is resumed_optimizer.param_groups[0]
        assert resumed_optimizer.adamw.state is resumed_optimizer.state

        for step in range(3, 6):
            _train_step(resumed, resumed_optimizer, seed=step)

        for expected, got in zip(model.parameters(), resumed.parameters(), strict=True):
            assert torch.equal(expected, got)


# ---------------------------------------------------------------------------
# Through the Lightning module and the train runner
# ---------------------------------------------------------------------------

_MUON = {"optimizer_name": "Muon", "optimizer_params": {"lr": 1.0e-3, "weight_decay": 1.0e-4, "no_decay_1d": True}}


@pytest.fixture(scope="module")
def sources_cfg(tthcc_2l: ttHcc2L) -> dict:
    return _sources_config(Path(tthcc_2l.root_data_dir), batch_size=32)


def _module(sources_cfg: dict, optimizer_name: str = "Muon") -> UnifiedLightningModule:
    optimizer = {**copy.deepcopy(_MUON), "optimizer_name": optimizer_name}
    cfg = _model_config(pooling="cross", pooling_mode="multi_query")
    cfg["training"] = {**cfg["training"], "optimizer": optimizer}
    return build_unified_module(
        OmegaConf.create(cfg),
        sources_cfg,
        dataset_conf=OmegaConf.create({}),
    )


@pytest.mark.parametrize("optimizer_name", ["Muon", "muon"])
def test_configure_optimizers_builds_muon_adamw(sources_cfg: dict, optimizer_name: str) -> None:
    module = _module(sources_cfg, optimizer_name)
    out = module.configure_optimizers()
    assert isinstance(out, dict)
    optimizer = out["optimizer"]

    assert isinstance(optimizer, MuonAdamW)
    assert optimizer.muon.param_groups

    muon_ids: set[int] = set()
    for group in optimizer.muon.param_groups:
        for param in group["params"]:
            muon_ids.add(id(param))

    heads = [module for module in module.modules() if isinstance(module, Head)]
    assert heads
    for head in heads:
        assert id(head.fc_out.weight) not in muon_ids


def test_muon_train_and_resume(
    tthcc_2l: ttHcc2L,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path_factory.mktemp("muon_outputs")
    models_dir = out_root / "models"
    for name in ("results", "models", "logs", "data"):
        (out_root / name).mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ANALYSIS_ML_RESULTS_DIR", str(out_root / "results"))
    monkeypatch.setenv("ANALYSIS_ML_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ANALYSIS_ML_LOGS_DIR", str(out_root / "logs"))
    monkeypatch.setenv("ANALYSIS_ML_DATA_DIR", str(out_root / "data"))
    monkeypatch.setenv("ANALYSIS_ML_USE_TMP", "0")

    root_data_dir = Path(tthcc_2l.root_data_dir)
    args = argparse.Namespace(resume=False)

    _train_run(_full_cfg(root_data_dir, _config(), run_name="muon", training_extra={"optimizer": _MUON}), args)

    ckpt_dir = models_dir / "checkpoints" / "muon"
    first_ckpt = _latest_ckpt(ckpt_dir)
    first = torch.load(first_ckpt, map_location="cpu", weights_only=False)
    buffers = [state for state in first["optimizer_states"][0]["state"].values() if "momentum_buffer" in state]
    assert buffers

    # a second epoch on top of the checkpoint: the optimizer state is loaded back and training goes on,
    # `last.ckpt` keeps the end of that epoch even when its validation loss is not the best
    resume = {"save_path": str(ckpt_dir), "load": first_ckpt.name, "continue_training": True}
    resume_training = {"optimizer": _MUON, "max_epochs": 2, "periodic_checkpointing": {"every_n_train_steps": 1}}
    _train_run(
        _full_cfg(root_data_dir, _config(), run_name="muon", training_extra=resume_training, checkpoint=resume),
        args,
    )

    second = torch.load(_latest_ckpt(ckpt_dir), map_location="cpu", weights_only=False)
    assert second["global_step"] > first["global_step"]

    hidden = "model.main_encoder.layers.0.attn.to_q.weight"
    assert not torch.equal(first["state_dict"][hidden], second["state_dict"][hidden])
