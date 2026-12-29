from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from seesawml.models.embeddings.config import VarlenTokenStream
from seesawml.models.tasks.base import Head, HeadConfig, Task
from seesawml.registry import register_task
from seesawml.training.batch import SourceBatchView
from seesawml.utils.constants import MOMENTUM_UNITS
from seesawml.utils.varlen_ops import varlen_seq_index

if TYPE_CHECKING:
    from seesawml.models.attention.attend import PairBias
    from seesawml.models.attention.particle_attention.config import ParticleAttentionConfig, ParticleFeatureSpec
    from seesawml.models.attention.particle_attention.particle_transformer import Kinematics


@dataclass(frozen=True)
class Binning:
    """Cut the range from `start` to `stop` into `n_bins` bins of the same width, with `log` of the same ratio.

    A value outside the range falls into the first or the last bin, and NaN into the first.
    """

    n_bins: int
    start: float
    stop: float
    log: bool = False

    def __post_init__(self) -> None:
        if self.n_bins < 1 or self.start >= self.stop:
            raise ValueError(f"A binning needs n_bins >= 1 and start < stop, got {self}.")

        if self.log and self.start <= 0.0:
            raise ValueError(f"A binning with log needs start > 0, got {self}.")

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        """Return the bin of every value."""
        start, stop = self.start, self.stop
        if self.log:
            values = values.clamp_min(start).log()
            start, stop = math.log(start), math.log(stop)

        # limited before the cast, which is not defined for NaN and infinity
        position = (values - start) / (stop - start) * self.n_bins
        return position.clamp(0, self.n_bins - 1).nan_to_num(0.0).long()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], default: Binning | None) -> Binning:
        """Parse a YAML block, a key that is not set takes the value of `default`. Without it only `log` is optional."""
        values: dict[str, Any] = {"log": False} if default is None else asdict(default)
        values.update(cfg)
        if values.keys() != {"n_bins", "start", "stop", "log"}:
            raise ValueError(f"A binning takes n_bins, start, stop and log, got {sorted(values)}.")

        return cls(int(values["n_bins"]), float(values["start"]), float(values["stop"]), bool(values["log"]))


# pt and mass in GeV
DEFAULT_BINS: dict[str, Binning] = {
    "pt": Binning(64, 5.0, 3000.0, log=True),
    "eta": Binning(64, -5.0, 5.0),
    "phi": Binning(64, -math.pi, math.pi),
    "mass": Binning(64, 1.0, 500.0, log=True),
}


@register_task
class HiddenObjectsTask(Task):
    """Guess objects that are hidden from a second pass of the `ParticleTransformer` from the rest of their event.

    Every object is hidden with the probability `share`, drawn again in every step. `hidden_dim` is the width of
    the networks that guess, and `bins` cuts the features that they guess. It adds to `DEFAULT_BINS`: `None` leaves a
    feature out, and any other name is an input feature of the objects. The backbone does the work in `HiddenObjects`,
    the loss is the mean cross-entropy of its guesses. The task only trains the encoder, so evaluation leaves it out.
    """

    name = "hidden_objects"
    train_only = True

    def __init__(
        self,
        share: float = 0.3,
        hidden_dim: int = 128,
        bins: Mapping[str, Binning | None] | None = None,
        loss_lambda: float = 1.0,
        task_name: str | None = None,
    ) -> None:
        super().__init__(loss_lambda=loss_lambda, task_name=task_name)

        # `HiddenObjects` guesses at most half of the tokens
        if not 0.0 < share <= 0.5:
            raise ValueError(f"hidden_objects.share must be in (0, 0.5], got {share}.")

        self.share = share
        self.hidden_dim = hidden_dim
        self.bins: dict[str, Binning] = {}
        for name, binning in {**DEFAULT_BINS, **(bins or {})}.items():
            if binning is not None:
                self.bins[name] = binning
            elif name not in DEFAULT_BINS:
                raise ValueError(f"hidden_objects.bins: only {list(DEFAULT_BINS)} can be null, not {name!r}.")

        if not self.bins:
            raise ValueError("hidden_objects.bins leaves nothing to guess.")

    @property
    def output_dim(self) -> int:
        return 2

    def build_head(self, embedding_dim: int, head_config: HeadConfig | None = None) -> nn.Module:
        raise ValueError("The hidden_objects task needs the ParticleTransformer backbone.")

    def loss(self, logits: torch.Tensor, view: SourceBatchView, stage: str | None = None) -> torch.Tensor:
        """Return the mean loss of the guesses, from its sum and their number in every event."""
        nll, n_guesses = logits.sum(dim=0).unbind()
        return nll / n_guesses.clamp_min(1.0)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> HiddenObjectsTask:
        """Parse a `tasks: [...]` YAML entry.

        Recognized keys, all optional: `share`, `hidden_dim`, `bins`, `lambda` and `task_name`.
        """
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        share = float(cfg.pop("share", 0.3))
        hidden_dim = int(cfg.pop("hidden_dim", 128))
        loss_lambda = float(cfg.pop("lambda", 1.0))
        task_name = cfg.pop("task_name", None)

        bins: dict[str, Binning | None] = {}
        for name, bin_cfg in (cfg.pop("bins", None) or {}).items():
            bins[name] = None if bin_cfg is None else Binning.from_config(bin_cfg, DEFAULT_BINS.get(name))

        if cfg:
            raise ValueError(f"hidden_objects: unknown config keys {sorted(cfg)}.")

        return cls(share, hidden_dim, bins, loss_lambda, None if task_name is None else str(task_name))


class HiddenObjects(nn.Module):
    """Hide objects from the encoder of a `ParticleTransformer`, and guess them from its output.

    A hidden object keeps its type and its place in the list of its event. `hide` replaces its embedding by a
    learned vector of that place, and the pair bias of all its pairs by a learned number per layer and head.

    `forward` guesses the b-tag and the features of `task.bins` of a hidden object from its state after the encoder.
    Each has its own small network, which also knows the true bins of the features before it. The b-tag counts only
    for a modality with an `ftag` block, the mass only for one with an `energy` column, and an input feature only for
    a modality and a source that have it.

    Parameters
    ----------
    task : HiddenObjectsTask
        The share of objects to hide, the bins of their features and the width of the networks.
    particle_attention : ParticleAttentionConfig
        The settings of the pair features, for the momentum unit and the b-tag.
    specs : list[ParticleFeatureSpec]
        The modalities with pair features, in the order of `Kinematics.modality_ids`.
    dim : int
        Width of the encoder.
    heads : int
        Attention heads of the encoder.
    depth : int
        Layers of the encoder.
    """

    _N_PLACES = 128  # objects after this many in an event share the last vector

    counted: torch.Tensor

    def __init__(
        self,
        task: HiddenObjectsTask,
        particle_attention: ParticleAttentionConfig,
        specs: list[ParticleFeatureSpec],
        dim: int,
        heads: int,
        depth: int,
    ) -> None:
        super().__init__()
        self.name = task.name
        self.share = task.share

        self.place_table = nn.Embedding(self._N_PLACES, dim)
        nn.init.normal_(self.place_table.weight, std=0.02)

        # one 1-D (heads,) vector per layer, so the optimizer keeps them out of weight decay
        self.pair_bias = nn.ParameterList([nn.Parameter(torch.zeros(heads)) for _ in range(depth)])

        self.to_gev = MOMENTUM_UNITS[particle_attention.momentum_unit]
        self.bins: dict[str, Binning] = dict(task.bins)
        self.columns = [name for name in self.bins if name not in DEFAULT_BINS]  # what `Kinematics.guessed` holds
        ftag = particle_attention.ftag_config
        if ftag is not None:
            # the b-tag is -1 without a tag, then 0, 1, ...
            self.bins = {"flavor": Binning(ftag.ftag_num_bins, -1.5, ftag.ftag_num_bins - 1.5), **self.bins}

        # `counted[m, f]` is whether the feature `f` of an object of modality `m` counts
        counted: list[list[bool]] = []
        for spec in specs:
            own = {"flavor": spec.ftag is not None, "mass": spec.energy is not None}
            counted.append([own.get(name, True) for name in self.bins])
        self.register_buffer("counted", torch.tensor(counted, dtype=torch.bool), persistent=False)

        self.project = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, task.hidden_dim))
        self.heads = nn.ModuleDict()
        self.known = nn.ModuleDict()
        for i, (name, binning) in enumerate(self.bins.items()):
            self.heads[name] = Head(task.hidden_dim, binning.n_bins, mult=1.0)
            if i < len(self.bins) - 1:  # no network follows the last feature
                known = nn.Embedding(binning.n_bins, task.hidden_dim)
                nn.init.normal_(known.weight, std=0.02)
                self.known[name] = known

    def hide(
        self,
        stream: VarlenTokenStream,
        bias: PairBias | list[PairBias],
        types: torch.Tensor,
        kin: Kinematics,
        n_pre: int,
    ) -> tuple[torch.Tensor, VarlenTokenStream, list[PairBias]]:
        """Hide a random share of the objects.

        Parameters
        ----------
        stream : VarlenTokenStream
            The tokens in front of the encoder, `(T, D)`.
        bias : PairBias | list[PairBias]
            The pair bias of all layers or of each, with a row for each of `kin.pairs`.
        types : torch.Tensor
            The vector of the type of every token, `(T, D)`.
        kin : Kinematics
            The objects of the events, `(B, N)`. Those that are `invalid` are never hidden.
        n_pre : int
            Number of tokens in front of the objects of every event, they are never hidden.

        Returns
        -------
        tuple[torch.Tensor, VarlenTokenStream, list[PairBias]]
            Which objects are hidden, `(B, N)`, and the stream and the bias of every layer without them.
        """
        hidden = ~kin.invalid & (torch.rand(kin.invalid.shape, device=kin.invalid.device) < self.share)

        of_event = F.pad(hidden, (n_pre, 0))  # (B, n_pre + N)
        events, position = varlen_seq_index(stream.cu_seqlens, stream.tokens.shape[0])  # (T,) each
        is_hidden = of_event[events, position.clamp(max=of_event.shape[1] - 1)]  # the filler counts on past the end

        place = (position - n_pre).clamp(0, self._N_PLACES - 1)
        unknown = (self.place_table(place) + types).to(stream.tokens.dtype)
        tokens = torch.where(is_hidden.unsqueeze(1), unknown, stream.tokens)

        # the bias of a pair with a hidden object would give it away
        batch_idx, row_idx, col_idx = kin.pairs
        in_pair = (hidden[batch_idx, row_idx] | hidden[batch_idx, col_idx]).unsqueeze(1)  # (P, 1)
        layers = bias if isinstance(bias, list) else [bias] * len(self.pair_bias)
        hidden_bias: list[PairBias] = []
        for own, layer in zip(self.pair_bias, layers, strict=True):
            hidden_bias.append(replace(layer, rows=torch.where(in_pair, own.to(layer.rows.dtype), layer.rows)))

        return hidden, replace(stream, tokens=tokens), hidden_bias

    def forward(self, stream: VarlenTokenStream, hidden: torch.Tensor, kin: Kinematics, n_pre: int) -> torch.Tensor:
        """Return the summed loss of the guesses of every event and their number, `(B, 2)`.

        `stream` comes out of the encoder that ran on the output of `hide`, `hidden` says what it hid.
        """
        n_tokens = stream.tokens.shape[0]

        # a fixed number of rows keeps the shapes static, the rare objects past it are not guessed
        events, slots = hidden.nonzero_static(size=n_tokens // 2, fill_value=-1).unbind(1)  # (R,) each
        is_guess = events >= 0
        events, slots = events.clamp_min(0), slots.clamp_min(0)

        rows = (stream.cu_seqlens[events] + n_pre + slots).clamp(max=n_tokens - 1)
        x = self.project(stream.tokens[rows])  # (R, hidden_dim)

        pt, eta, phi, energy = (column[events, slots] for column in (kin.pt, kin.eta, kin.phi, kin.energy))
        mass = (energy.square() - (pt * torch.cosh(eta)).square()).clamp_min(0.0).sqrt()
        values = {"pt": pt * self.to_gev, "eta": eta, "phi": phi, "mass": mass * self.to_gev}
        if kin.flavor is not None:
            values["flavor"] = kin.flavor[events, slots]
        if kin.guessed is not None:
            values.update(zip(self.columns, kin.guessed[events, slots].unbind(1), strict=True))

        losses: list[torch.Tensor] = []
        exists: list[torch.Tensor] = []
        for name, binning in self.bins.items():
            target = binning(values[name])  # (R,)
            losses.append(F.cross_entropy(self.heads[name](x), target, reduction="none"))
            exists.append(~values[name].isnan())
            if name in self.known:
                x = x + self.known[name](target)

        nll = torch.stack(losses, dim=1)  # (R, F)
        counted = is_guess.unsqueeze(1) & self.counted[kin.modality_ids[events, slots]] & torch.stack(exists, dim=1)
        counted = counted.to(nll.dtype)
        guesses = torch.stack([(nll * counted).sum(dim=1), counted.sum(dim=1)], dim=1)  # (R, 2)
        return guesses.new_zeros(hidden.shape[0], 2).index_add(0, events, guesses)
