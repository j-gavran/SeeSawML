import logging
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn


class _FixedMlMassMixin:
    """Common machinery: registers the mass hypotheses and rewrites the chosen column.

    Supports a list of hypotheses `[m_0, ..., m_{K-1}]`. With `K == 1` the
    wrapper behaves exactly like the single-mass version (output shape
    `(B, num_classes)`). With `K > 1` the input batch is tiled to `B * K`
    rows — each event replicated once per hypothesis with `mlmass` set
    accordingly — and the output is reshaped to `(B, K, num_classes)`.
    """

    ml_masses: torch.Tensor
    num_masses: int
    keep_mass_dim: bool

    def _init_fixed_mass(
        self,
        ml_mass_feature_idx: int,
        ml_mass: float | Sequence[float],
    ) -> None:
        self.ml_mass_feature_idx = int(ml_mass_feature_idx)

        if isinstance(ml_mass, (int, float)):
            mass_list = [float(ml_mass)]
            self.keep_mass_dim = False
        else:
            mass_list = [float(m) for m in ml_mass]
            self.keep_mass_dim = True

        if len(mass_list) == 0:
            raise ValueError("ml_mass must contain at least one hypothesis.")

        self.num_masses = len(mass_list)
        self.register_buffer(  # type: ignore[attr-defined]
            "ml_masses", torch.tensor(mass_list, dtype=torch.float32)
        )

    def _override_mass(self, X: torch.Tensor) -> torch.Tensor:
        """Return X (or its tiled copy) with the mlmass column overwritten."""
        if self.num_masses == 1:
            out = X.clone()
            out[:, self.ml_mass_feature_idx] = self.ml_masses[0].to(X.dtype)
            return out

        B = X.shape[0]
        out = X.repeat_interleave(self.num_masses, dim=0)
        out[:, self.ml_mass_feature_idx] = self.ml_masses.to(X.dtype).repeat(B)
        return out

    def _reshape_output(self, logits: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Collapse the tiled batch dimension back to `(B, K, ...)`."""
        if not self.keep_mass_dim:
            return logits

        return logits.view(batch_size, self.num_masses, *logits.shape[1:])


class FixedMlMassFlatModel(_FixedMlMassMixin, nn.Module):
    """Wrap a flat (events-only) parametrized model and pin the `mlmass` column."""

    def __init__(
        self,
        base_model: nn.Module,
        ml_mass_feature_idx: int,
        ml_mass: float | Sequence[float],
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self._init_fixed_mass(ml_mass_feature_idx, ml_mass)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        batch_size = X.shape[0]
        logits = self.base_model(self._override_mass(X))
        return self._reshape_output(logits, batch_size)


class FixedMlMassJaggedModel(_FixedMlMassMixin, nn.Module):
    """Wrap a jagged parametrized model and pin the `mlmass` column in `X_events`."""

    def __init__(
        self,
        base_model: nn.Module,
        ml_mass_feature_idx: int,
        ml_mass: float | Sequence[float],
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self._init_fixed_mass(ml_mass_feature_idx, ml_mass)

    def forward(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        valid: list[torch.Tensor],
    ) -> torch.Tensor:
        batch_size = X_events.shape[0]

        if self.num_masses == 1:
            logits = self.base_model(self._override_mass(X_events), Xs, valid=valid)
            return self._reshape_output(logits, batch_size)

        X_events_tiled = self._override_mass(X_events)
        Xs_tiled = [x.repeat_interleave(self.num_masses, dim=0) for x in Xs]
        valid_tiled = [v.repeat_interleave(self.num_masses, dim=0) for v in valid]

        logits = self.base_model(X_events_tiled, Xs_tiled, valid=valid_tiled)
        return self._reshape_output(logits, batch_size)


def detect_ml_mass_feature_idx(model_selection: Any) -> int | None:
    """Return the index of the `mlmass` column in the events selection, or `None`.

    Accepts either a `ColumnSelection` (training/closure path) or a plain
    dict loaded from the checkpoint JSON reports (ONNX export path).
    """
    events = model_selection["events"]
    if isinstance(events, dict):
        events_cols = list(events.get("offset_used_columns", []))
    else:
        events_cols = list(events.offset_used_columns)

    for i, col in enumerate(events_cols):
        if "mlmass" in col:
            return i
    return None


def wrap_fixed_ml_mass(
    model: nn.Module,
    model_selection: Any,
    events_only: bool,
    ml_mass: float | Sequence[float] | None,
) -> nn.Module:
    """Wrap `model` with a fixed-mass parametrized wrapper if `mlmass` is a feature."""
    ml_mass_feature_idx = detect_ml_mass_feature_idx(model_selection)

    if ml_mass_feature_idx is None or ml_mass is None:
        return model

    if isinstance(ml_mass, (int, float)):
        mass_desc = f"{float(ml_mass)} GeV"
    else:
        mass_list = [float(m) for m in ml_mass]

        if len(mass_list) == 0:
            return model

        mass_desc = (
            f"{mass_list[0]} GeV"
            if len(mass_list) == 1
            else f"{len(mass_list)} hypotheses {mass_list} GeV (batch-tiled)"
        )

    logging.info(f"Wrapping parametrized model: pinning mlmass column (idx={ml_mass_feature_idx}) to {mass_desc}.")

    if events_only:
        return FixedMlMassFlatModel(
            base_model=model,
            ml_mass_feature_idx=ml_mass_feature_idx,
            ml_mass=ml_mass,
        )

    return FixedMlMassJaggedModel(
        base_model=model,
        ml_mass_feature_idx=ml_mass_feature_idx,
        ml_mass=ml_mass,
    )
