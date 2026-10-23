from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.commands import Command
from seesawml.utils.logging import logger

# trailing `=<value>.ckpt` written by the ModelCheckpoint filename template
_METRIC_RE = re.compile(r"=(-?\d+(?:\.\d+)?)\.ckpt$")

# training-resume state that no longer corresponds to the averaged weights
_STRIPPED_KEYS = ("optimizer_states", "lr_schedulers", "callbacks", "loops")


class CheckpointEnsemble(nn.Module):
    """Wrap N checkpoints of the same architecture into one inference module.

    `forward(batch)` has the same signature and return type as a single
    `Backbone` (a dict of per-task logits), but internally runs every member
    and combines their outputs per task.

    Combination modes:

    - `mean_prob`: average softmax probabilities, returned as log-probs so
      argmax/softmax/topk downstream behave exactly like logits.
    - `mean_logit`: average raw logits.
    - `max_confidence`: per event, return the logits of the member whose top
      class probability is highest.
    """

    MODES = ("mean_prob", "mean_logit", "max_confidence")

    def __init__(self, models: Iterable[nn.Module], mode: str = "mean_prob") -> None:
        super().__init__()

        self.models = nn.ModuleList(models)
        if len(self.models) == 0:
            raise ValueError("CheckpointEnsemble: need at least one member model.")

        if mode not in self.MODES:
            raise ValueError(f"CheckpointEnsemble: unknown mode {mode!r}, expected one of {self.MODES}.")

        self.mode = mode
        for param in self.models.parameters():
            param.requires_grad_(False)

    @classmethod
    def from_checkpoints(cls, checkpoint_paths: Iterable[str | Path], mode: str = "mean_prob") -> CheckpointEnsemble:
        """Build the ensemble by loading one `Backbone` per SeeSawML checkpoint."""
        from seesawml.training.train import load_checkpoint

        models = []
        for path in checkpoint_paths:
            lmodule = load_checkpoint(str(path), disable_compile=True, disable_trackers=True)
            models.append(lmodule.model)

        return cls(models, mode=mode)

    @classmethod
    def load(cls, ckpt_path: str | Path, map_location: str = "cpu", blob: dict | None = None) -> CheckpointEnsemble:
        """Rebuild an ensemble saved by `seesawml topk-model-average --ensemble`."""
        from seesawml.training.unified import build_unified_module

        if blob is None:
            blob = torch.load(ckpt_path, map_location=map_location, weights_only=False)

        meta = blob.get("ensemble", None)
        if meta is None:
            raise KeyError(f"{ckpt_path} has no `ensemble`, not an ensemble checkpoint.")

        hparams = blob.get("hyper_parameters", None)
        if hparams is None:
            raise KeyError(f"{ckpt_path} has no `hyper_parameters`.")

        model_conf = hparams["model_conf"]
        if OmegaConf.select(model_conf, "backbone.compile"):
            with open_dict(model_conf):
                model_conf.backbone.compile = False

        models = []
        for _ in meta["members"]:
            lmodule = build_unified_module(
                model_conf=model_conf,
                sources_conf=hparams["sources_conf"],
                dataset_conf=hparams["dataset_conf"],
                composer_aux=blob["composer_aux"],
            )
            models.append(lmodule.model)

        ensemble = cls(models, mode=str(meta["mode"]))
        # non-persistent tracker/scaler buffers are rebuilt at construction and
        # absent from the checkpoint, mirror `load_checkpoint` and load non-strictly
        ensemble.load_state_dict(blob["state_dict"], strict=False)
        ensemble.eval()

        logger.info(f"Loaded {len(models)}-member {meta['mode']} ensemble from {ckpt_path}.")
        return ensemble

    def train(self, training: bool = True) -> CheckpointEnsemble:
        super().train(False)
        return self

    def __getattr__(self, name: str) -> Any:
        """Delegate unknown attributes to the first member.

        The inference stack reads backbone attributes (`composer`,
        `source_name_to_source_id`, `tasks`, ...) off the model it wraps. All
        members share them, so the first member answers for the ensemble.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.models[0], name)

    def _combine(self, stacked: torch.Tensor) -> torch.Tensor:
        """Combine one task's stacked member logits of shape (M, B, C)."""
        if self.mode == "mean_logit":
            return stacked.mean(dim=0)

        elif self.mode == "mean_prob":
            probs = F.softmax(stacked, dim=-1).mean(dim=0)
            return torch.log(probs.clamp_min(1e-12))

        probs = F.softmax(stacked, dim=-1)
        confidence = probs.max(dim=-1).values
        best_member = confidence.argmax(dim=0)
        batch_idx = torch.arange(stacked.shape[1], device=stacked.device)

        return stacked[best_member, batch_idx]

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = [m(batch, source_ids=source_ids, source_name=source_name) for m in self.models]

        combined: dict[str, torch.Tensor] = {}
        for task in outputs[0]:
            stacked = torch.stack([out[task] for out in outputs], dim=0)
            combined[task] = self._combine(stacked)

        return combined


def _parse_monitor_value(path: Path) -> float | None:
    """Monitor value from the checkpoint filename, `None` when it has none."""
    match = _METRIC_RE.search(path.name)
    return float(match.group(1)) if match is not None else None


def _select_topk_paths(checkpoint_dir: Path, output_name: str, top_k: int | None, top_k_mode: str) -> list[Path]:
    """Collect the candidate checkpoints and rank them best first by monitor value."""
    if top_k_mode not in ("min", "max"):
        raise ValueError(f"topk-model-average: top_k_mode must be 'min' or 'max', got {top_k_mode!r}.")

    if top_k is not None and top_k < 1:
        raise ValueError(f"topk-model-average: top_k must be >= 1, got {top_k}.")

    if not checkpoint_dir.is_dir():
        raise NotADirectoryError(f"topk-model-average: {str(checkpoint_dir)!r} is not a directory.")

    monitor_values: dict[Path, float] = {}
    for p in checkpoint_dir.glob("*.ckpt"):
        if p.name == output_name:
            continue

        value = _parse_monitor_value(p)
        if value is not None:
            monitor_values[p] = value

    if not monitor_values:
        raise FileNotFoundError(f"topk-model-average: no top-k *.ckpt files found in {str(checkpoint_dir)!r}.")

    sign = 1.0 if top_k_mode == "min" else -1.0
    ranked = sorted(monitor_values, key=lambda p: sign * monitor_values[p])

    if top_k is not None:
        if top_k > len(ranked):
            logger.warning(f"topk-model-average: top_k={top_k} but only {len(ranked)} checkpoints found, using all.")

        ranked = ranked[:top_k]
        logger.info(f"Selected {len(ranked)} of {len(monitor_values)} checkpoints ({top_k_mode} monitor).")

    return ranked


def build_topk_ensemble(
    checkpoint_dir: Path,
    mode: str,
    output_name: str = "topk_ensemble.ckpt",
    top_k: int | None = None,
    top_k_mode: str = "min",
) -> Path:
    """Wrap the top-k checkpoints of a run directory into a `CheckpointEnsemble`.

    Writes a self-contained checkpoint holding all member weights plus the
    metadata needed to rebuild the ensemble via `CheckpointEnsemble.load`.
    Checkpoint metadata (`hyper_parameters`, `composer_aux`) is taken from the
    member with the best monitor value parsed from its filename.

    Parameters
    ----------
    checkpoint_dir
        Run checkpoint directory holding the top-k `*.ckpt` files.
    mode
        Combination mode, one of `CheckpointEnsemble.MODES`.
    output_name
        Filename of the ensemble checkpoint written into `checkpoint_dir`.
    top_k
        Keep only the `top_k` best checkpoints by filename monitor value.
        `None` uses every checkpoint in the directory.
    top_k_mode
        Whether a lower (`min`) or higher (`max`) monitor value is better.

    Returns
    -------
    Path of the written ensemble checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    ckpt_paths = _select_topk_paths(checkpoint_dir, output_name, top_k, top_k_mode)

    base_path = ckpt_paths[0]

    ensemble = CheckpointEnsemble.from_checkpoints(ckpt_paths, mode=mode)

    base_blob = torch.load(base_path, map_location="cpu", weights_only=False)
    blob = {
        "state_dict": ensemble.state_dict(),
        "hyper_parameters": base_blob["hyper_parameters"],
        "composer_aux": base_blob["composer_aux"],
        "epoch": base_blob.get("epoch"),
        "global_step": base_blob.get("global_step"),
        "ensemble": {"mode": mode, "members": [p.name for p in ckpt_paths]},
    }

    out_path = checkpoint_dir / output_name
    torch.save(blob, out_path)

    logger.info(f"Built {len(ckpt_paths)}-member {mode} ensemble (metadata from {base_path.name}) -> {out_path}.")
    return out_path


def average_topk_checkpoints(
    checkpoint_dir: Path,
    output_name: str = "topk_average.ckpt",
    top_k: int | None = None,
    top_k_mode: str = "min",
) -> Path:
    """Average the model weights of the top-k checkpoints in a run directory.

    Collects all `*.ckpt` files except `last.ckpt` (and a pre-existing output
    file), averages their `state_dict` float tensors and writes a new loadable
    checkpoint next to them. Everything except the weights (epoch counters,
    `hyper_parameters`, non-float buffers) is taken from the checkpoint with
    the best monitor value parsed from its filename. Training-resume state
    (optimizer, scheduler, callback and loop states) is dropped since it does
    not correspond to the averaged weights.

    Parameters
    ----------
    checkpoint_dir
        Run checkpoint directory holding the top-k `*.ckpt` files.
    output_name
        Filename of the averaged checkpoint written into `checkpoint_dir`.
    top_k
        Keep only the `top_k` best checkpoints by filename monitor value.
        `None` uses every checkpoint in the directory.
    top_k_mode
        Whether a lower (`min`) or higher (`max`) monitor value is better.

    Returns
    -------
    Path of the written averaged checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    ckpt_paths = _select_topk_paths(checkpoint_dir, output_name, top_k, top_k_mode)

    if len(ckpt_paths) == 1:
        logger.warning("topk-model-average: only one top-k checkpoint found, output equals its weights.")

    base_path = ckpt_paths[0]

    base_blob: dict | None = None
    sums: dict[str, torch.Tensor] = {}
    reference_keys: set[str] | None = None

    for path in ckpt_paths:
        logger.info(f"Loading {path.name} (monitor={_parse_monitor_value(path)}).")

        blob = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = blob.get("state_dict", None)
        if state_dict is None:
            raise KeyError(f"topk-model-average: {path.name} has no `state_dict`.")

        if reference_keys is None:
            reference_keys = set(state_dict)
        elif set(state_dict) != reference_keys:
            raise ValueError(f"topk-model-average: {path.name} state_dict keys differ from {ckpt_paths[0].name}.")

        for key, tensor in state_dict.items():
            if not tensor.is_floating_point():
                continue

            if key in sums:
                sums[key] += tensor.to(torch.float64)
            else:
                sums[key] = tensor.to(torch.float64)

        if path == base_path:
            base_blob = blob

    if base_blob is None:
        raise RuntimeError(f"topk-model-average: base checkpoint {base_path.name} was not loaded.")

    averaged = base_blob["state_dict"]
    for key, total in sums.items():
        averaged[key] = (total / len(ckpt_paths)).to(averaged[key].dtype)

    for key in _STRIPPED_KEYS:
        base_blob.pop(key, None)

    out_path = checkpoint_dir / output_name
    torch.save(base_blob, out_path)

    logger.info(
        f"Averaged {len(ckpt_paths)} checkpoints ({len(sums)} float tensors, "
        f"base metadata from {base_path.name}) -> {out_path}."
    )
    return out_path


def _topk_model_average_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "checkpoint_dir",
        type=Path,
        help="Run checkpoint directory holding the top-k *.ckpt files.",
    )
    parser.add_argument(
        "-o",
        "--output-name",
        type=str,
        default=None,
        help="Filename of the output checkpoint written into the directory "
        "(default: topk_average.ckpt, or topk_ensemble.ckpt with --ensemble).",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=None,
        help="Keep only the best K checkpoints by the monitor value in their filename (default: use all).",
    )
    parser.add_argument(
        "--top-k-mode",
        type=str,
        default="min",
        choices=("min", "max"),
        help="Whether a lower (min) or higher (max) monitor value is better.",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Build a CheckpointEnsemble over the top-k checkpoints instead of averaging their weights.",
    )
    parser.add_argument(
        "--ensemble-mode",
        type=str,
        default="mean_prob",
        choices=CheckpointEnsemble.MODES,
        help="How the ensemble combines member outputs per event (only with --ensemble).",
    )


def _topk_model_average_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    if args.ensemble:
        build_topk_ensemble(
            args.checkpoint_dir,
            mode=args.ensemble_mode,
            output_name=args.output_name or "topk_ensemble.ckpt",
            top_k=args.top_k,
            top_k_mode=args.top_k_mode,
        )
    else:
        average_topk_checkpoints(
            args.checkpoint_dir,
            output_name=args.output_name or "topk_average.ckpt",
            top_k=args.top_k,
            top_k_mode=args.top_k_mode,
        )


topk_model_average = Command(
    name="topk-model-average",
    help="Combine the top-k checkpoints of a run (ignoring last.ckpt) into a new checkpoint,\n"
    "either by weight averaging (default) or as a prediction ensemble (--ensemble).\n",
    add_args=_topk_model_average_add_args,
    run=_topk_model_average_run,
)
