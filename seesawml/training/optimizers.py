from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_optimizer import get_supported_optimizers, load_optimizer
from torch.nn.parameter import Parameter
from torch.optim._muon import _adjust_lr

from seesawml.models.tasks.base import Head
from seesawml.utils.logging import logger

_BNB_OPTIMIZERS: dict[str, str] = {
    "Adam8bit": "Adam8bit",
    "AdamW8bit": "AdamW8bit",
}


def _load_bnb_optimizer(optimizer_name: str) -> type[torch.optim.Optimizer] | None:
    bnb_class_name = _BNB_OPTIMIZERS.get(optimizer_name)
    if bnb_class_name is None:
        return None

    # see: https://huggingface.co/docs/bitsandbytes/optimizers
    import bitsandbytes as bnb

    return getattr(bnb.optim, bnb_class_name)


PADDING_FLOP = 4.0e8


def _step_flop(rows: int, columns: int) -> float:
    """Flop of the three matrix products in a Newton-Schulz step of a wide matrix."""
    return 2.0 * (2 * rows * rows * columns + rows**3)


@lru_cache
def _plan_stacks(shapes: tuple[torch.Size, ...]) -> list[tuple[tuple[int, int], list[int]]]:
    """Put matrices of the `shapes` into few stacks. Returns the rows and columns of each stack and its matrices.

    The matrices in a stack are wide, tall ones are transposed, and padded with zeros to the largest of them.
    """
    by_shape: dict[tuple[int, int], list[int]] = {}
    for index, shape in enumerate(shapes):
        by_shape.setdefault((min(shape), max(shape)), []).append(index)

    stacks: dict[tuple[int, int], list[int]] = {}
    # the widest shapes first, so that every later one finds all stacks that it fits in
    for (rows, columns), indices in sorted(by_shape.items(), key=lambda item: item[0][::-1], reverse=True):
        larger = [stack for stack in stacks if stack[0] >= rows and stack[1] >= columns]
        best = min(larger, key=lambda stack: _step_flop(*stack), default=(rows, columns))
        if len(indices) * (_step_flop(*best) - _step_flop(rows, columns)) > PADDING_FLOP:
            best = (rows, columns)

        stacks.setdefault(best, []).extend(indices)

    return list(stacks.items())


@lru_cache
def _places_in_stack(shapes: tuple[torch.Size, ...], rows: int, columns: int, device: torch.device) -> torch.Tensor:
    """Where the elements of the matrices, one matrix after the other, are in their flattened stack."""
    numbers = torch.arange(len(shapes) * rows * columns).view(-1, rows, columns)
    places: list[torch.Tensor] = []
    for matrix, (n_rows, n_columns) in zip(numbers, shapes, strict=True):
        if n_rows <= n_columns:
            places.append(matrix[:n_rows, :n_columns].flatten())
        else:
            places.append(matrix[:n_columns, :n_rows].mT.flatten())

    return torch.cat(places).to(device)


class BatchedMuon(torch.optim.Muon):
    """`torch.optim.Muon` with few Newton-Schulz passes for all matrices instead of one per matrix.

    `torch.optim.Muon` loops over the matrices in Python, about 25 small kernels each, so a model with many
    small matrices spends its optimizer step on kernel launches. The matrices are stacked here and orthogonalised
    together with batched matrix products. Small matrices of different shapes share a stack, padded with zeros,
    which stay zeros in every step. The update is the one of `torch.optim.Muon` up to bf16 rounding, and the state
    is the same, so the checkpoints of the two load into each other.
    """

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            momentum_buffers: list[torch.Tensor] = []
            # skips the parameters without a gradient and makes the momentum buffers as torch does
            self._init_group(group, params, grads, momentum_buffers)
            if not params:
                continue

            lr = float(group["lr"])
            momentum = float(group["momentum"])

            torch._foreach_lerp_(momentum_buffers, grads, 1.0 - momentum)
            if group["nesterov"]:
                updates = list(torch._foreach_lerp(grads, momentum_buffers, momentum))
            else:
                updates = momentum_buffers

            torch._foreach_mul_(params, 1.0 - lr * float(group["weight_decay"]))

            for (rows, columns), indices in _plan_stacks(tuple(param.shape for param in params)):
                stack_params = [params[i] for i in indices]
                shapes = tuple(param.shape for param in stack_params)
                places = _places_in_stack(shapes, rows, columns, params[0].device)

                elements = torch.cat([updates[i].flatten() for i in indices])
                stack = elements.new_zeros(len(indices) * rows * columns)
                stack[places] = elements
                orthogonal = self._orthogonalize(stack.view(-1, rows, columns), group).flatten()[places]

                steps = orthogonal.to(elements.dtype).split([shape.numel() for shape in shapes])
                steps = [step.view(shape) for step, shape in zip(steps, shapes, strict=True)]
                torch._foreach_mul_(steps, [-_adjust_lr(lr, group["adjust_lr_fn"], shape) for shape in shapes])
                torch._foreach_add_(stack_params, steps)

        return loss

    @staticmethod
    def _orthogonalize(batch: torch.Tensor, group: dict[str, Any]) -> torch.Tensor:
        """`torch.optim._muon._zeropower_via_newtonschulz` on a stack of wide matrices, `[n, rows, cols]` in and out."""
        a, b, c = group["ns_coefficients"]

        orthogonal = batch.bfloat16()
        # a norm of at most 1 for every matrix bounds its spectral norm by 1
        orthogonal = orthogonal / orthogonal.norm(dim=(-2, -1), keepdim=True).clamp(min=group["eps"])
        for _ in range(int(group["ns_steps"])):
            gram = orthogonal @ orthogonal.mT
            gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            orthogonal = torch.baddbmm(orthogonal, gram_update, orthogonal, beta=a)

        return orthogonal


class MuonAdamW(torch.optim.Optimizer):
    """Run `BatchedMuon` on the hidden matrices and `torch.optim.AdamW` on every other parameter.

    `adjust_lr_fn` defaults to `match_rms_adamw`, which scales the Muon update to the size
    of an AdamW update, so both can share `lr` and `weight_decay`.
    """

    def __init__(
        self,
        params: list[dict[str, Any]],
        lr: float,
        weight_decay: float = 0.0,
        muon: dict[str, Any] | None = None,
        adamw: dict[str, Any] | None = None,
    ) -> None:
        muon_kwargs = dict(muon) if muon is not None else {}
        adamw_kwargs = dict(adamw) if adamw is not None else {}

        for name, kwargs in (("muon", muon_kwargs), ("adamw", adamw_kwargs)):
            for key in ("lr", "weight_decay"):
                if key in kwargs:
                    raise ValueError(f"optimizer_params.{name}.{key} is set, Muon and AdamW share one {key}.")

        muon_groups: list[dict[str, Any]] = []
        adamw_groups: list[dict[str, Any]] = []
        for group in params:
            if "use_muon" not in group:
                raise ValueError("Parameter group has no `use_muon` flag, split it with muon=True.")

            if group["use_muon"]:
                muon_groups.append(group)
            else:
                adamw_groups.append(group)

        if not muon_groups or not adamw_groups:
            raise ValueError(f"Muon needs hidden matrices and other parameters, got {len(muon_groups)} groups.")

        muon_kwargs.setdefault("adjust_lr_fn", "match_rms_adamw")

        self.muon = BatchedMuon(
            muon_groups,
            lr=float(lr),
            weight_decay=float(weight_decay),
            **muon_kwargs,
        )
        self.adamw = torch.optim.AdamW(
            adamw_groups,
            lr=float(lr),
            weight_decay=float(weight_decay),
            **adamw_kwargs,
        )

        super().__init__(self.muon.param_groups + self.adamw.param_groups, defaults={})
        self._share_groups_and_state()

    def _share_groups_and_state(self) -> None:
        """Point both inner optimizers at the groups and the state of this optimizer."""
        n_muon_groups = len(self.muon.param_groups)
        self.muon.param_groups = self.param_groups[:n_muon_groups]
        self.adamw.param_groups = self.param_groups[n_muon_groups:]
        self.muon.state = self.state
        self.adamw.state = self.state

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.muon.step()
        self.adamw.step()

        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._share_groups_and_state()


def get_optimizer(optimizer_name: str, prefer_torch: bool = True) -> type[torch.optim.Optimizer]:
    if optimizer_name.lower() == "muon":
        logger.info("Using Muon for hidden matrices and AdamW for all other parameters.")
        return MuonAdamW

    bnb_optimizer = _load_bnb_optimizer(optimizer_name)
    if bnb_optimizer is not None:
        logger.info(f"Using bitsandbytes 8-bit optimizer: {optimizer_name}")
        return bnb_optimizer

    try:
        torch_optimizer = getattr(torch.optim, optimizer_name)
    except AttributeError:
        torch_optimizer = None

    # see: https://github.com/kozistr/pytorch_optimizer
    if optimizer_name.lower() in get_supported_optimizers():
        lib_optimizer = load_optimizer(optimizer_name)
    else:
        lib_optimizer = None

    if prefer_torch and torch_optimizer is not None:
        logger.info(f"Using PyTorch optimizer: {optimizer_name}")
        return torch_optimizer

    if lib_optimizer is not None:
        logger.info(f"Using pytorch-optimizer optimizer: {optimizer_name}")
        return lib_optimizer

    raise ValueError(
        f"Optimizer {optimizer_name!r} not found in PyTorch, pytorch-optimizer, or bitsandbytes.\n"
        f"  Supported pytorch-optimizer optimizers: {get_supported_optimizers()}\n"
        f"  Supported bitsandbytes 8-bit optimizers: {sorted(_BNB_OPTIMIZERS)}"
    )


def split_no_decay_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    no_decay_1d: bool = True,
    prefix_of: Callable[[str], str] | None = None,
    muon: bool = False,
) -> list[dict[str, Any]]:
    """Build the AdamW-style parameter groups: `decay` and `no_decay`, split further by block.

    No-decay covers:

    * any parameter with `dim() < 2`
    * any parameter owned by an `nn.Embedding` module

    `prefix_of` maps a parameter name to its block (the finetune schedule), an
    empty string for the rest. Each block then gets its own pair of groups,
    labelled `prefix` and `name` (`main_encoder.decay`, `rest.no_decay`), the
    name being what the learning-rate monitor logs. Parameters with
    `requires_grad=False` are excluded from every group. A block frozen by
    `training.finetune` keeps its parameters here and trains at learning rate
    zero instead, so neither its update nor its weight decay moves anything.

    `muon` adds a third kind of group next to `decay` and `no_decay`, holding the
    hidden matrices that `MuonAdamW` trains with Muon: the weight of every
    `nn.Linear` with more than one input and more than one output, except the
    `fc_out` output layer of a task head. The groups are then labelled `muon`,
    `decay` and `no_decay`, and each one carries a `use_muon` flag saying which of
    the two optimizers trains it.
    """
    embedding_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            for param in module.parameters(recurse=False):
                embedding_param_ids.add(id(param))

    muon_param_ids: set[int] = set()
    if muon:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and min(module.weight.shape) > 1:
                muon_param_ids.add(id(module.weight))

        # Muon is for hidden layers, the layer that writes the logits stays on AdamW
        for module in model.modules():
            if isinstance(module, Head):
                muon_param_ids.discard(id(module.fc_out.weight))

    # (block, kind) -> params, in first-seen order
    grouped: dict[tuple[str, str], list[Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        prefix = prefix_of(name) if prefix_of is not None else ""
        if id(param) in muon_param_ids:
            kind = "muon"
        elif no_decay_1d and (param.dim() < 2 or id(param) in embedding_param_ids):
            kind = "no_decay"
        else:
            kind = "decay"

        key = (prefix, kind)
        if key not in grouped:
            grouped[key] = []

        grouped[key].append(param)

    groups: list[dict[str, Any]] = []
    counts: list[str] = []
    for (prefix, kind), params in grouped.items():
        group: dict[str, Any] = {"params": params, "weight_decay": 0.0 if kind == "no_decay" else weight_decay}
        if muon:
            group["use_muon"] = kind == "muon"

        label = kind
        if prefix_of is not None:
            block = prefix if prefix else "rest"
            label = f"{block}.{kind}"
            group["prefix"] = prefix
            group["name"] = label

        groups.append(group)
        counts.append(f"{label}={len(params)}")

    logger.info(f"Optimizer parameter groups: {', '.join(counts)}.")

    return groups


def select_nn_optimizer(
    optimizer_name: str,
    parameters: Iterator[Parameter] | list[dict[str, Any]],
    optimizer_params: dict[str, Any] | None = None,
) -> torch.optim.Optimizer:
    if optimizer_params is None:
        optimizer_params = {}

    optimizer = get_optimizer(optimizer_name, prefer_torch=True)

    return optimizer(parameters, **optimizer_params)


def build_optimizer(
    model: torch.nn.Module,
    opt_cfg: DictConfig,
    prefix_of: Callable[[str], str] | None = None,
) -> torch.optim.Optimizer:
    """Build the optimizer of the `training.optimizer` block for the parameters of a model.

    The parameters go into the groups of `split_no_decay_param_groups` for `no_decay_1d`, for Muon and for a
    finetune schedule. Otherwise the optimizer gets them as one group.

    Parameters
    ----------
    model : torch.nn.Module
        The model whose parameters the optimizer updates.
    opt_cfg : DictConfig
        The `training.optimizer` block: `optimizer_name`, `optimizer_params` and `no_decay_1d`.
    prefix_of : Callable[[str], str] | None
        Maps a parameter name to its block in a finetune schedule. `None` without a schedule.

    Returns
    -------
    torch.optim.Optimizer
        The optimizer named by `optimizer_name`, built with `optimizer_params`.
    """
    optimizer_params_src = opt_cfg.get("optimizer_params", None)
    optimizer_params: dict[str, Any] | None = None
    if optimizer_params_src is not None:
        optimizer_params = OmegaConf.to_container(optimizer_params_src, resolve=True)  # type: ignore[assignment]

    no_decay_1d = bool(opt_cfg.get("no_decay_1d", False))
    if optimizer_params is not None and "no_decay_1d" in optimizer_params:
        no_decay_1d = bool(optimizer_params.pop("no_decay_1d")) or no_decay_1d

    is_muon = str(opt_cfg.optimizer_name).lower() == "muon"

    params_or_groups: Iterator[Parameter] | list[dict[str, Any]]
    if no_decay_1d or is_muon or prefix_of is not None:
        wd = float(optimizer_params.get("weight_decay", 0.0)) if optimizer_params else 0.0
        params_or_groups = split_no_decay_param_groups(
            model,
            weight_decay=wd,
            no_decay_1d=no_decay_1d,
            prefix_of=prefix_of,
            muon=is_muon,
        )
    else:
        params_or_groups = model.parameters()

    return select_nn_optimizer(opt_cfg.optimizer_name, params_or_groups, optimizer_params)
