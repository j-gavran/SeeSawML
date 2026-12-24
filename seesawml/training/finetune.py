from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from lightning.pytorch.utilities.types import LRSchedulerTypeUnion
from torch import nn

from seesawml.utils.logging import logger


@dataclass(frozen=True)
class FinetuneSchedule:
    """The `training.finetune` block: which parts of the model train, when, and how fast.

    Parameters
    ----------
    freeze : tuple[str, ...]
        The blocks that train at learning rate zero during the first stage.
    unfreeze_after_steps : int | None
        Length of the first stage in optimizer steps. `None` keeps the frozen blocks frozen
        for the whole run.
    lr_scales : dict[str, float]
        Multiplier of the scheduled learning rate per block, once the block trains.
    """

    freeze: tuple[str, ...]
    unfreeze_after_steps: int | None
    lr_scales: dict[str, float]

    @staticmethod
    def _matches(param_name: str, prefix: str) -> bool:
        """Whether `param_name` is `prefix` itself or lives under it."""
        return param_name == prefix or param_name.startswith(prefix + ".")

    @classmethod
    def from_yaml(cls, cfg: Mapping[str, Any], model: nn.Module) -> FinetuneSchedule:
        """Parse a `training.finetune` block, checking every prefix against the parameters of `model`."""
        allowed = {"freeze", "unfreeze_after_steps", "lr_scales"}
        unknown = set(cfg.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown keys in `training.finetune`: {sorted(unknown)}. Allowed: {sorted(allowed)}.")

        freeze = tuple(str(prefix) for prefix in (cfg.get("freeze", None) or []))

        unfreeze_raw = cfg.get("unfreeze_after_steps", None)
        unfreeze_after_steps = None if unfreeze_raw is None else int(unfreeze_raw)
        if unfreeze_after_steps is not None and unfreeze_after_steps < 1:
            raise ValueError(
                f"training.finetune.unfreeze_after_steps must be >= 1 or null, got {unfreeze_after_steps}."
            )

        if unfreeze_after_steps is not None and not freeze:
            raise ValueError(
                "training.finetune.unfreeze_after_steps is set but `freeze` is empty. List the blocks to freeze."
            )

        lr_scales: dict[str, float] = {}
        for prefix, scale in dict(cfg.get("lr_scales", None) or {}).items():
            scale = float(scale)
            if scale < 0.0:
                raise ValueError(f"training.finetune.lr_scales[{prefix!r}] must be >= 0, got {scale}.")

            lr_scales[str(prefix)] = scale

        if not freeze and not lr_scales:
            raise ValueError("training.finetune sets neither `freeze` nor `lr_scales`. Fill one in or drop the block.")

        param_names = [name for name, _ in model.named_parameters()]
        for prefix in (*freeze, *lr_scales):
            matched = False
            for name in param_names:
                if cls._matches(name, prefix):
                    matched = True
                    break

            if not matched:
                raise ValueError(
                    f"training.finetune prefix {prefix!r} matches no parameter of the backbone. "
                    f"Top-level blocks: {sorted(dict(model.named_children()))}."
                )

        return cls(freeze=freeze, unfreeze_after_steps=unfreeze_after_steps, lr_scales=lr_scales)

    @property
    def prefixes(self) -> tuple[str, ...]:
        """Every block named in `freeze` or `lr_scales`."""
        return tuple(sorted(set(self.freeze) | set(self.lr_scales)))

    def prefix_of(self, param_name: str) -> str:
        """The longest block prefix matching `param_name`, empty when none does.

        The blocks are named within the backbone. The Lightning module holds the backbone as `model`, so a
        leading `model.` of its parameter names is dropped.

        Examples
        --------
        A schedule with `freeze: [main_encoder]` and `lr_scales: {main_encoder.layers.0: 1.0}`
        has the blocks `main_encoder` and `main_encoder.layers.0`. Then:

        - `prefix_of("main_encoder.layers.0.attn.to_q.weight")` is `"main_encoder.layers.0"`,
          both blocks match and the longer one wins
        - `prefix_of("main_encoder.layers.1.attn.to_q.weight")` is `"main_encoder"`
        - `prefix_of("heads.classification.fc_out.weight")` is `""`, no block matches
        """
        param_name = param_name.removeprefix("model.")

        best = ""
        for prefix in self.prefixes:
            if self._matches(param_name, prefix) and len(prefix) > len(best):
                best = prefix

        return best

    def scale_at(self, prefix: str, step: int) -> float:
        """Learning-rate scale of block `prefix` after `step` optimizer steps."""
        frozen = self.unfreeze_after_steps is None or step < self.unfreeze_after_steps
        if prefix in self.freeze and frozen:
            return 0.0

        return self.lr_scales.get(prefix, 1.0)

    def scale_learning_rates(self, scheduler: LRSchedulerTypeUnion, step: int) -> None:
        """Multiply the scheduled learning rate of every parameter group by the scale of its block.

        Parameters
        ----------
        scheduler : LRSchedulerTypeUnion
            The scheduler, which gives the unscaled learning rate of every group of its optimizer.
        step : int
            Number of optimizer steps done so far. A frozen block has the scale zero before `unfreeze_after_steps`.
        """
        for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
            group["lr"] = base_lr * self.scale_at(group.get("prefix", ""), step)

        if step == self.unfreeze_after_steps:
            logger.info(f"Finetune: {list(self.freeze)} unfrozen after {step} optimizer steps.")
