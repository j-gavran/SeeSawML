"""Optional staged (decoupled) weight-regression training.

Off by default; enabled by `training.weight_regression_staged`. In the staged regime the backbone
and the non-weight heads are frozen so only the `mean_weight_regression` head trains, on a frozen
representation. Joint multitask training (the default) is untouched. See
`docs/evaluation/weight_correction.md`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from seesawml.training.unified import UnifiedLightningModule

# Registry name of the class-conditional signed-weight regression task.
_WEIGHT_REGRESSION_TASK_NAME = "mean_weight_regression"


def freeze_for_weight_regression(
    module: UnifiedLightningModule,
    freeze_backbone: bool = True,
    freeze_classifier: bool = True,
) -> None:
    """Freeze the backbone and/or the non-weight heads for staged weight-regression training.

    With both flags on, only the `mean_weight_regression` head(s) train (the decoupled regime).
    Only toggles `requires_grad` on `module.model` params; the optimizer/`_step` are untouched
    (PyTorch skips params with `requires_grad=False`). Raises if there is no such task (staged
    training would otherwise freeze everything).
    """
    weight_head_names = {t.name for t in module._tasks if type(t).name == _WEIGHT_REGRESSION_TASK_NAME}
    if not weight_head_names:
        raise ValueError(
            "freeze_for_weight_regression: no `mean_weight_regression` task is registered, so staged "
            "weight-regression training has nothing to keep trainable (it would freeze every parameter). "
            "Add a `mean_weight_regression` task or disable `training.weight_regression_staged`."
        )

    head_module = module.model.heads  # nn.ModuleDict keyed by task name

    n_backbone_frozen = 0
    if freeze_backbone:
        # Freeze every backbone-body parameter: everything in `module.model` not under `heads.`.
        for name, p in module.model.named_parameters():
            if name.startswith("heads."):
                continue
            if p.requires_grad:
                n_backbone_frozen += 1
            p.requires_grad_(False)

    n_classifier_heads_frozen = 0
    if freeze_classifier:
        for head_name, head in head_module.items():
            if head_name in weight_head_names:
                continue  # never freeze the weight-regression head(s)
            head.requires_grad_(False)
            n_classifier_heads_frozen += 1

    logging.info(
        f"freeze_for_weight_regression: staged weight-regression training enabled "
        f"(freeze_backbone={freeze_backbone}, freeze_classifier={freeze_classifier}). "
        f"Froze {n_backbone_frozen} backbone-body params and {n_classifier_heads_frozen} non-weight head(s); "
        f"trainable weight head(s): {sorted(weight_head_names)}."
    )
