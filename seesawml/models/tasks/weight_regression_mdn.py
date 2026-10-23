import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.tasks.base import HeadConfig, build_head_config, make_head
from seesawml.models.tasks.weight_head import WeightHead
from seesawml.registry import register_task

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


@register_task
class MDNWeightRegressionTask(WeightHead):
    """Gaussian-mixture density of the signed MC weight in asinh space.

    The head returns `K x M x 3` mixture parameters `(a, mu, s)` per class. Mixing
    logits, component means, and raw scales in `t = asinh(w / lambda_ks)` space, and
    trains with the mixture NLL (logsumexp form, float32). asinh is odd
    (negative weights handled natively), logarithmic in the tails, linear near zero.

    This fits the full conditional distribution of the signed MC weight per class, where
    `lambda_ks = median|w|` per (source, class) is a preprocessing constant.

    The head's product is the closed-form conditional mean E[w|x, k]:

        w_bar_k(x) = lambda_ks * sum_m pi_m sinh(mu_m) exp(sigma_m^2 / 2)

    Parameters
    ----------
    n_classes : int
        Number of classes `K` (`>= 2`); must match the classification task.
    loss_lambda : float, optional
        Per-task loss weight applied by the trainer (default 1.0).
    head_config : HeadConfig | None, optional
        Head architecture; defaults are used when None. `act_out` must stay None.
    learnable_weight : bool, optional
        Must be `False`. Uncertainty weighting is unsupported. Passing `True` raises.
    task_name : str | None, optional
        Registry/key name override (e.g. `"weight_reg"`).
    n_components : int, optional
        Mixture size `M` (default 8).
    sigma_eps : float, optional
        Floor added to the softplus component scales, in `t` units (default 0.05).
    entropy_tau : float, optional
        Training-only mixing-entropy bonus (default 0, disabled). A small positive
        value such as `1e-3` discourages components from dying without changing the
        validation/test NLL reported for model comparison.
    entropy_anneal_epochs : int, optional
        Linearly anneal the entropy coefficient to zero over this many epochs
        (default 0, constant). The trainer stamps the current epoch on the task.
    lambda_per_source_class : list[list[float]] | torch.Tensor | None, optional
        `[n_source_names, n_classes]` asinh scales `median|w|` per (source, class).
    head_mu_init : list[float] | torch.Tensor | None, optional
        Length-`K` component-mean seeds `asinh(mean_k / lambda_k)` from the same
        pre-pass. `None` -> flat `asinh(1)`.
    max_weight_ratio : float | None, optional
        Cap `|w|` in the target at this many times `lambda_ks = median|w|`, so a few very heavy
        events do not decide the mean. The mean is then too low only where those events are.
        `None` (default) keeps every weight.
    """

    lambda_per_source_class: torch.Tensor | None

    name = "mdn_weight_regression"

    _EXP_CLAMP = 80.0  # exp() overflow guard, float32 exp overflows at ~88.7
    _TINY = 1e-30  # floor for log(1 - exp(-2|mu|)) as mu -> 0

    def __init__(
        self,
        n_classes: int,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
        n_components: int = 8,
        sigma_eps: float = 0.05,
        sigma_max: float = 6.0,
        entropy_tau: float = 0.0,
        entropy_anneal_epochs: int = 0,
        lambda_per_source_class: list[list[float]] | torch.Tensor | None = None,
        head_mu_init: list[float] | torch.Tensor | None = None,
        max_weight_ratio: float | None = None,
    ) -> None:
        if learnable_weight:
            raise ValueError("`learnable_weight=True` is not supported.")

        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=False,
            task_name=task_name,
        )

        if n_classes < 2:
            raise ValueError(f"n_classes >= 2, got {n_classes}.")

        self.n_classes = int(n_classes)

        self.n_components = int(n_components)
        if self.n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {self.n_components}.")

        self.sigma_eps = float(sigma_eps)
        if self.sigma_eps <= 0.0:
            raise ValueError(f"sigma_eps must be > 0, got {self.sigma_eps}.")

        self.sigma_max = float(sigma_max)
        if self.sigma_max <= self.sigma_eps:
            raise ValueError(f"sigma_max must exceed sigma_eps, got {self.sigma_max} <= {self.sigma_eps}.")

        self.entropy_tau = float(entropy_tau)
        if self.entropy_tau < 0.0:
            raise ValueError(f"entropy_tau must be >= 0, got {self.entropy_tau}.")

        self.entropy_anneal_epochs = int(entropy_anneal_epochs)
        if self.entropy_anneal_epochs < 0:
            raise ValueError(f"entropy_anneal_epochs must be >= 0, got {self.entropy_anneal_epochs}.")

        self._anneal_epoch = 0

        self.max_weight_ratio = None if max_weight_ratio is None else float(max_weight_ratio)
        if self.max_weight_ratio is not None and self.max_weight_ratio < 1.0:
            raise ValueError(f"max_weight_ratio is {self.max_weight_ratio}, it must be at least 1.")

        if lambda_per_source_class is None:
            lam_t: torch.Tensor | None = None
        else:
            if isinstance(lambda_per_source_class, torch.Tensor):
                lam_t = lambda_per_source_class.detach().clone().to(dtype=torch.float32)
            else:
                lam_t = torch.tensor(lambda_per_source_class, dtype=torch.float32)

            if lam_t.dim() != 2 or lam_t.shape[1] != self.n_classes:
                raise ValueError(f"lambda_per_source_class must be [n_source_names, n_classes={self.n_classes}].")

            if not bool(torch.isfinite(lam_t).all()) or bool((lam_t <= 0.0).any()):
                raise ValueError("lambda_per_source_class must be finite and strictly positive (asinh scales).")

        self.register_buffer("lambda_per_source_class", lam_t, persistent=False)

        if head_mu_init is None:
            self._head_mu_init: torch.Tensor | None = None
        else:
            if isinstance(head_mu_init, torch.Tensor):
                mu_t = head_mu_init.detach().clone().to(dtype=torch.float32).reshape(-1)
            else:
                mu_t = torch.tensor(head_mu_init, dtype=torch.float32)

            if mu_t.numel() != self.n_classes:
                raise ValueError(f"head_mu_init must have length n_classes={self.n_classes}, got {mu_t.numel()}.")

            if not bool(torch.isfinite(mu_t).all()):
                raise ValueError(f"head_mu_init must be finite, got {mu_t.tolist()}.")

            self._head_mu_init = mu_t

    @property
    def output_dim(self) -> int:
        # per class: M x (mixing logit, mean, raw scale) in asinh space
        return self.n_classes * self.n_components * 3

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        # raw real outputs (mixture parameters) -> act_out must stay None
        cfg = self._resolve_head_config(head_config)
        if cfg is not None and cfg.act_out is not None:
            raise ValueError("MDNWeightRegressionTask: head act_out must be None.")

        head = make_head(embedding_dim, self.output_dim, cfg)

        mu0 = self._head_mu_init if self._head_mu_init is not None else torch.full((self.n_classes,), math.asinh(1.0))

        with torch.no_grad():
            bias = torch.zeros(self.n_classes, self.n_components, 3)

            if self.n_components > 1:
                spread = torch.zeros(1, self.n_components)
                spread[0, :-1] = torch.linspace(-0.75, 0.75, self.n_components - 1)
            else:
                spread = torch.zeros(1, 1)

            bias[:, :, 1] = mu0.view(-1, 1) + spread
            bias[:, :, 2] = 0.55  # softplus(0.55) ~ 1.0 in t units
            if self.n_components > 1:
                bias[:, -1, 2] = 1.85  # softplus(1.85) ~ 2.0

            head.fc_out.bias.copy_(bias.flatten())

        return self._wrap_head(head, embedding_dim, cfg)

    def _mdn_params_all(
        self,
        logits: torch.Tensor,
        *,
        cap_sigma: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """All-class mixture parameters `(a, mu, sigma)`, each `(B, K, M)`, float32."""
        B = logits.shape[0]
        a, mu, s = logits.view(B, self.n_classes, self.n_components, 3).float().unbind(-1)
        sigma = F.softplus(s) + self.sigma_eps
        if cap_sigma:
            sigma = sigma.clamp(max=self.sigma_max)
        return a, mu, sigma

    def mdn_true_class_params(self, logits: torch.Tensor, view: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """True-class mixture parameters `(a, mu, sigma)` in t units; each `(B, M)`."""
        a, mu, sigma = self._mdn_params_all(logits, cap_sigma=False)
        idx = view.y.long().view(-1, 1, 1).expand(-1, 1, self.n_components)
        return a.gather(1, idx).squeeze(1), mu.gather(1, idx).squeeze(1), sigma.gather(1, idx).squeeze(1)

    def floor_scale_rows(self) -> torch.Tensor | None:
        """`WeightHead`: the `(S, K)` asinh scales `lambda_{sk} = median|W|`."""
        return self.lambda_per_source_class

    def floor_scale_valid_rows(self) -> None:
        """Every lambda element is validated as finite and positive at construction."""
        return None

    def lambda_event(self, view: Any) -> torch.Tensor:
        """Per-event asinh scale `lambda_{s_i, y_i}`, shape `(B,)`. Unit scales when unset."""
        y = view.y.long().view(-1)
        if self.lambda_per_source_class is None:
            return torch.ones_like(y, dtype=torch.float32)

        lam = self.lambda_per_source_class.to(device=y.device)
        s = view.source_name_indices.long().view(-1).to(y.device)

        if bool((s < 0).any()) or bool((s >= lam.shape[0]).any()):
            raise ValueError(f"source_name_indices outside lambda rows [0, {lam.shape[0]}).")

        return lam[s, y]

    def set_training_epoch(self, epoch: int) -> None:
        """Set the epoch used by the optional entropy annealing schedule."""
        self._anneal_epoch = max(0, int(epoch))

    def _entropy_coeff(self) -> float:
        """Current entropy coefficient, linearly annealed to zero when configured."""
        if self.entropy_tau <= 0.0 or self.entropy_anneal_epochs <= 0:
            return self.entropy_tau

        fraction = 1.0 - self._anneal_epoch / self.entropy_anneal_epochs
        return self.entropy_tau * max(0.0, fraction)

    def target_weight(self, view: Any) -> torch.Tensor:
        w = view.w
        if self.max_weight_ratio is None:
            return w

        # |w| <= max_weight_ratio * lambda
        cap = self.max_weight_ratio * self.lambda_event(view).to(dtype=w.dtype, device=w.device)
        return w.clamp(-cap, cap)

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        """Mixture NLL of `t = asinh(w / lambda_ks)` under the true-class mixture."""
        with torch.autocast(device_type=logits.device.type, enabled=False):
            t = torch.asinh(self.target_weight(view).float() / self.lambda_event(view))
            a, mu, sigma = self.mdn_true_class_params(logits, view)
            log_pi = F.log_softmax(a, dim=-1)
            log_n = -0.5 * ((t.unsqueeze(-1) - mu) / sigma) ** 2 - torch.log(sigma) - _LOG_SQRT_2PI
            nll = -torch.logsumexp(log_pi + log_n, dim=-1)
            loss = nll.mean()
            entropy_tau = self._entropy_coeff()

            if stage == "train" and entropy_tau > 0.0:
                entropy = -(log_pi.exp() * log_pi).sum(dim=-1).mean()
                loss = loss - entropy_tau * entropy

            return loss

    def _normalized_moments_all(
        self,
        logits: torch.Tensor,
        *,
        need_variance: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(mean, variance)` of `sinh(t)` for every class, each `(B, K)`."""
        a, mu, sigma = self._mdn_params_all(logits)
        pi = torch.softmax(a, dim=-1)
        amu = mu.abs()

        # log|sinh(mu)| = |mu| + log(1 - exp(-2|mu|)) - log 2.
        log_sinh = amu + torch.log((-(-2.0 * amu).expm1()).clamp_min(self._TINY)) - math.log(2.0)
        log_mean_component = (0.5 * sigma.square() + log_sinh).clamp(max=self._EXP_CLAMP)
        mean_component = torch.sign(mu) * torch.exp(log_mean_component)
        mean = (pi * mean_component).sum(-1)

        if not need_variance:
            return mean, None

        # log(cosh(2 mu)) = 2|mu| + log(1 + exp(-4|mu|)) - log 2.
        log_cosh_2mu = 2.0 * amu + torch.log1p(torch.exp(-4.0 * amu)) - math.log(2.0)
        sigma2 = sigma.square()
        # log(expm1(x)) without constructing exp(x): the small branch retains
        # expm1 accuracy, while the large branch is x + log(1 - exp(-x)).
        small_log_expm1 = torch.log(torch.expm1(sigma2.clamp(max=1.0)).clamp_min(self._TINY))
        large_log_expm1 = sigma2 + torch.log1p(-torch.exp(-sigma2))
        log_expm1_sigma2 = torch.where(sigma2 <= 1.0, small_log_expm1, large_log_expm1)
        log_exp_sigma2_cosh_plus_one = torch.logaddexp(
            sigma2 + log_cosh_2mu,
            torch.zeros_like(sigma2),
        )
        log_component_variance = (log_expm1_sigma2 + log_exp_sigma2_cosh_plus_one - math.log(2.0)).clamp(
            max=self._EXP_CLAMP
        )
        component_variance = torch.exp(log_component_variance)
        within = (pi * component_variance).sum(-1)

        mean_component_for_variance = torch.sign(mu) * torch.exp(log_mean_component.clamp(max=0.5 * self._EXP_CLAMP))
        mixture_mean_for_variance = (pi * mean_component_for_variance).sum(-1, keepdim=True)
        between = (pi * (mean_component_for_variance - mixture_mean_for_variance).square()).sum(-1)
        variance = (within + between).clamp(max=torch.finfo(torch.float32).max)
        return mean, variance

    def predicted_weight_all(self, logits: torch.Tensor, source_name_indices: torch.Tensor | int) -> torch.Tensor:
        """`WeightHead`: closed-form conditional means in physical units, `(B, K)`."""
        mean_t, _ = self._normalized_moments_all(logits, need_variance=False)

        if self.lambda_per_source_class is None:
            return mean_t

        lam = self.lambda_per_source_class.to(device=mean_t.device)
        lam_rows = self.lookup_by_source(
            lam,
            source_name_indices,
            batch_size=mean_t.shape[0] if not isinstance(source_name_indices, int) else None,
        )

        return mean_t * lam_rows

    def predicted_weight_variance_all(
        self,
        logits: torch.Tensor,
        source_name_indices: torch.Tensor | int,
    ) -> torch.Tensor:
        _, variance_t_optional = self._normalized_moments_all(logits, need_variance=True)
        if variance_t_optional is None:
            raise RuntimeError("MDN variance readout did not produce a variance.")

        variance_t = variance_t_optional
        if self.lambda_per_source_class is None:
            return variance_t

        lam = self.lambda_per_source_class.to(device=variance_t.device, dtype=variance_t.dtype)
        lam_rows = self.lookup_by_source(
            lam,
            source_name_indices,
            batch_size=variance_t.shape[0] if not isinstance(source_name_indices, int) else None,
        )

        variance = variance_t * lam_rows.square()
        max_float = torch.finfo(variance.dtype).max
        return torch.nan_to_num(variance, nan=max_float, posinf=max_float).clamp(max=max_float)

    def predicted_weight(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """True-class conditional-mean prediction in physical units; shape `(B,)`."""
        src = getattr(view, "source_name_indices", None)
        if src is None or self.lambda_per_source_class is None:
            if self.lambda_per_source_class is not None and self.lambda_per_source_class.shape[0] > 1:
                raise ValueError("MDNWeightRegressionTask: per-source lambda requires view.source_name_indices.")

            means = self.predicted_weight_all(logits, 0)
        else:
            means = self.predicted_weight_all(logits, src)

        return means.gather(1, view.y.long().view(-1, 1)).squeeze(1)

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        """Scalar diagnostics: mean fit in physical units, calibration in t units."""
        pred = self.predicted_weight(logits, view)
        target = view.w.float()

        mae = (pred - target).abs().mean()

        t = torch.asinh(target / self.lambda_event(view))
        a, mu, sigma = self.mdn_true_class_params(logits, view)
        pi = torch.softmax(a, dim=-1)
        log_pi = F.log_softmax(a, dim=-1)
        cdf = 0.5 * (1.0 + torch.erf((t.unsqueeze(-1) - mu) / (sigma * math.sqrt(2.0))))
        pit = (pi * cdf).sum(-1)
        entropy = -(pi * log_pi).sum(dim=-1)

        return {
            "mae": mae,
            "pred_mean": pred.mean(),
            "target_mean": target.mean(),
            "pit_mean": pit.mean(),
            "pit_std": pit.std(),
            "mixture_entropy": entropy.mean(),
            "effective_components": torch.exp(entropy).mean(),
            "sigma_at_cap_frac": (sigma > self.sigma_max).float().mean(),
        }

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> "MDNWeightRegressionTask":
        """Parse a `tasks: [...]` YAML entry into a `MDNWeightRegressionTask`.

        Recognized keys (all optional except the class count):

        `classes`            ordered class-name list -> sets `n_classes` (must match
                             the classification task's `K`). Falls back to shared.
        `n_classes`          alternative when class names aren't needed.
        `lambda`             per-task loss weight (default 1.0).
        `n_components`       mixture size (default 8).
        `sigma_eps`          component-scale floor in t units (default 0.05).
        `sigma_max`          component-scale ceiling in t units (default 6.0); the mean
                             carries `exp(sigma^2/2)`, which the NLL does not penalise.
        `entropy_floor`      optional `{tau, anneal_epochs}` training-only mixing-
                             entropy bonus (default disabled).
        `lambda_from_weights`  set `true` in YAML; the unified statistics
                               pre-pass resolves it into the two keys below.
        `lambda_per_source_class`  `[S, K]` asinh scales, written by the pre-pass.
        `head_mu_init`       length-K component-mean seeds, written by the pre-pass.
        `max_weight_ratio`   cap `|w|` in the target at this many times lambda (default None).
        `head`               `HeadConfig` block (`act_out` must stay None).
        `task_name`          key/name override.
        """
        cfg, n_classes, loss_lambda, learnable_weight, task_name = cls._pop_shared_task_config(cfg, shared)

        n_components = int(cfg.pop("n_components", 8))
        sigma_eps = float(cfg.pop("sigma_eps", 0.05))
        sigma_max = float(cfg.pop("sigma_max", 6.0))
        raw_entropy = cls._resolve_config(cfg.pop("entropy_floor", None))

        if raw_entropy is not None:
            if not isinstance(raw_entropy, Mapping):
                raise ValueError("entropy_floor must be a mapping.")

            unknown_entropy = set(raw_entropy) - {"tau", "anneal_epochs"}
            if unknown_entropy:
                raise ValueError(f"Unknown entropy_floor keys {sorted(unknown_entropy)}.")

            entropy_tau = float(raw_entropy.get("tau", 0.0))
            entropy_anneal_epochs = int(raw_entropy.get("anneal_epochs", 0))
        else:
            entropy_tau = 0.0
            entropy_anneal_epochs = 0

        lam_spec = cfg.pop("lambda_from_weights", None)
        if lam_spec is not None and lam_spec != "resolved":
            raise ValueError("`lambda_from_weights` is unresolved.")

        raw_lam = cls._resolve_config(cfg.pop("lambda_per_source_class", None))
        if lam_spec == "resolved" and raw_lam is None:
            raise ValueError("`lambda_from_weights: resolved` requires `lambda_per_source_class`.")

        raw_mu = cls._resolve_config(cfg.pop("head_mu_init", None))
        max_weight_ratio = cfg.pop("max_weight_ratio", None)

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        if cfg:
            raise ValueError(f"Unknown config keys {sorted(cfg)}.")

        return cls(
            n_classes=n_classes,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            n_components=n_components,
            sigma_eps=sigma_eps,
            sigma_max=sigma_max,
            entropy_tau=entropy_tau,
            entropy_anneal_epochs=entropy_anneal_epochs,
            lambda_per_source_class=raw_lam,
            head_mu_init=raw_mu,
            max_weight_ratio=max_weight_ratio,
        )
