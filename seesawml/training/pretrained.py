from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from omegaconf import OmegaConf, open_dict

from seesawml.configuration import Configuration
from seesawml.models.attention.particle_attention.config import ParticleAttentionConfig, build_particle_attention
from seesawml.models.backbone import Backbone
from seesawml.models.embeddings.composer import Composer
from seesawml.models.embeddings.scaler import collect_categorical_columns
from seesawml.training.unified import UnifiedLightningModule
from seesawml.utils.logging import logger

# `backbone` keys the pretrained checkpoint does not decide
_FREE_BACKBONE_KEYS = (
    "compile",
    "compile_kwargs",
    "recompile_limit",
    "source_conditioning_mode",
    "attention.attn_dropout",
    "attention.drop_path_rate",
    "attention.drop_path_rates",
    "attention.gradient_checkpointing",
    "attention.varlen_backend",
    "pooling.query_dropout",
    "particle_attention",
)

# `particle_attention` keys taken from the checkpoint when `pairwise_embedder` is transferred
_PAIRWISE_KEYS = ("log_kind", "pairwise_embedder")
_PAIRWISE_FREE_KEYS = ("pairwise_embedder.zero_init_head",)

# embedder keys that set how the fields are combined, taken from the checkpoint for a mapped embedder
_EMBEDDER_ARCHITECTURE_KEYS = ("fuse", "skip_embedder")

# the tensors of an embedder that have the same number of rows for each of its fields
_GATE_KEYS = ("fuse.gate.weight", "fuse.gate.bias", "fuse.gate_out.weight", "fuse.gate_out.bias")

# the only tensor a transferred block may lack on either side: source conditioning is a per-run choice
_SOURCE_TABLE_KEY = "model.token_conditioning.source_table.weight"
_MODALITY_TABLE_KEY = "model.token_conditioning.modality_table.weight"

# the bins of a `quantile_piecewise` field, fitted to the data of one source
_QUANTILE_BINS_SUFFIX = "._finite_bins"

# the only part of a block that `transfer` can copy on its own, because `composer` needs the same sources
_CLS_PREFIX = "composer.cls"


def _as_container(conf: Any) -> dict[str, Any]:
    if OmegaConf.is_config(conf):
        return OmegaConf.to_container(conf, resolve=True)  # type: ignore[return-value]

    return dict(conf)


def _table_rows(
    state: Mapping[str, torch.Tensor], embedders: Mapping[str, Any], modality: str, field: str
) -> dict[float, int]:
    """The row of each category in the table of `field`, as fitted for the source with the most categories.

    The fit numbers the categories that it finds in the data. If all events have at least two jets, the first row of
    `njets` stands for 2 jets, otherwise for 0.
    """
    column = collect_categorical_columns(embedders)[modality].index(field)

    longest: list[float] = []
    for key, fitted in state.items():
        if key.startswith("model.composer.nn_scalers.") and key.endswith(f".categ_scalers.{modality}.category_keys"):
            categories = fitted[column]
            categories = categories[~categories.isnan()]  # the end of a shorter column is filled with NaN
            longest = max(longest, categories.tolist(), key=len)

    return {category: row for row, category in enumerate(longest)}


def _log_changes(what: str, changes: list[str]) -> None:
    if not changes:
        return None

    lines = "\n  ".join(changes)
    logger.info(f"Pretrained architecture: {what}, {len(changes)} key(s) changed:\n  {lines}")


@dataclass(frozen=True)
class EmbedderMap:
    """Reuse the pretrained `source` embedder for the current `target` modality, fields matched by name."""

    target: str
    source: str
    fields: dict[str, str]  # target field -> pretrained field, the same name when absent

    def pretrained_field(self, field: str) -> str:
        return self.fields.get(field, field)


@dataclass(frozen=True)
class PretrainedConfig:
    """The `backbone_config.pretrained` block: which parts of a pretrained checkpoint seed a fresh run.

    Parameters
    ----------
    path : str
        Absolute path of the pretrained `.ckpt`. A checkpoint ensemble is refused.
    transfer : tuple[str, ...]
        Top-level blocks of the model copied whole, by attribute name (`main_encoder`,
        `pool`, ...), and `composer.cls` for the class token alone. Every tensor of a block must
        exist with the same shape on both sides.
    embedder_maps : tuple[EmbedderMap, ...]
        Pretrained embedders reused for modalities of the current run, fields matched by name.
        Together with `transfer` these decide which architecture keys the checkpoint dictates.

    Examples
    --------
    A JetClass checkpoint embeds constituents (`part`) and one jet-level token (`events`).
    A ttHcc run reuses that jet-level embedder for its `jet` modality, `jet_e` taking the
    encoder of `jet_energy`, while the fields the checkpoint never had start fresh:

    ```yaml
    pretrained:
      path: /path/to/jetclass.ckpt
      transfer: [main_encoder, pool, query_combiner]
      embedder_map:
        jet: {from: events, fields: {jet_e: jet_energy}}
        el: part            # the short form, every field by its own name (just an example)
    ```

    which parses into `embedder_maps == (EmbedderMap("jet", "events", {"jet_e": "jet_energy"}),
    EmbedderMap("el", "part", {}))`.
    """

    path: str
    transfer: tuple[str, ...]
    embedder_maps: tuple[EmbedderMap, ...]

    @classmethod
    def from_yaml(cls, cfg: Mapping[str, Any]) -> PretrainedConfig:
        allowed = {"path", "transfer", "embedder_map"}
        unknown = set(cfg.keys()) - allowed
        if unknown:
            raise ValueError(
                f"Unknown keys in `backbone_config.pretrained`: {sorted(unknown)}. Allowed: {sorted(allowed)}."
            )

        path = cfg.get("path", None)
        if not path:
            raise ValueError("backbone_config.pretrained.path is required.")

        path = str(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"backbone_config.pretrained.path: no checkpoint at {path}.")

        transfer_raw = cfg.get("transfer", None)
        if transfer_raw is None:
            transfer_raw = []

        transfer: list[str] = []
        for name in transfer_raw:
            transfer.append(str(name))

        embedder_maps: list[EmbedderMap] = []
        for target, block in dict(cfg.get("embedder_map", None) or {}).items():
            if isinstance(block, str):
                source: Any = block
                fields_raw: dict[str, Any] = {}
            else:
                source = block.get("from", None)
                fields_raw = dict(block.get("fields", None) or {})

            if source is None:
                raise ValueError(
                    f"backbone_config.pretrained.embedder_map.{target}: set `from`, the pretrained modality to reuse."
                )

            fields: dict[str, str] = {}
            for field, pretrained_field in fields_raw.items():
                fields[str(field)] = str(pretrained_field)

            embedder_maps.append(
                EmbedderMap(
                    target=str(target),
                    source=str(source),
                    fields=fields,
                )
            )

        if not transfer and not embedder_maps:
            raise ValueError("backbone_config.pretrained names nothing to copy. Set `transfer` or `embedder_map`.")

        return cls(path=path, transfer=tuple(transfer), embedder_maps=tuple(embedder_maps))


class ConfigBlock:
    """One config block, for example `backbone`, with its nested keys joined into paths.

    `attention: {heads: 8}` becomes the single key `attention.heads`, so every setting of the
    block can be compared by name. Some keys are free: changing them changes no tensor
    (dropouts, compile settings). All the other keys shape the model, so they must follow the
    pretrained checkpoint. `taking` builds the block that does, `changes_to` lists what moved,
    `require_same_as` refuses a mismatch.

    Parameters
    ----------
    mapping : Mapping[str, Any]
        The block as read from the YAML or from a checkpoint's `model_conf`, nested. Lists
        (for example `particle_attention.modalities`) stay whole, they are compared as values.
    free_keys : tuple[str, ...]
        The paths that are free. A path names one key (`attention.attn_dropout`) or a whole
        sub-block (`particle_attention`, everything below it is free too).
    """

    def __init__(self, mapping: Mapping[str, Any], free_keys: tuple[str, ...]) -> None:
        self.flat = self._flatten(mapping)
        self.free_keys = free_keys

    @classmethod
    def _flatten(cls, mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
        """Flatten nested mappings into `{"a.b.c": value}`."""
        out: dict[str, Any] = {}
        for key, value in mapping.items():
            path = f"{prefix}{key}"
            if isinstance(value, Mapping):
                out.update(cls._flatten(value, f"{path}."))
            else:
                out[path] = value

        return out

    @staticmethod
    def _unflatten(flat: Mapping[str, Any]) -> dict[str, Any]:
        """Nest `{"a.b.c": value}` back into mappings, in insertion order."""
        out: dict[str, Any] = {}
        for path, value in flat.items():
            *parents, key = path.split(".")
            node = out
            for parent in parents:
                node = node.setdefault(parent, {})
                if not isinstance(node, dict):
                    raise ValueError(f"backbone_config.pretrained: `{parent}` is a value here and a block in `{path}`.")

            node[key] = value

        return out

    def is_free(self, path: str) -> bool:
        for free in self.free_keys:
            if path == free or path.startswith(free + "."):
                return True

        return False

    def taking(self, pretrained: ConfigBlock) -> dict[str, Any]:
        """This block with every non-free key taken from `pretrained` (replaced, added or removed), nested again."""
        # the current order first, so the written config keeps its layout
        merged_flat: dict[str, Any] = {}
        for path, value in self.flat.items():
            if self.is_free(path):
                merged_flat[path] = value
            elif path in pretrained.flat:
                merged_flat[path] = pretrained.flat[path]

        for path, value in pretrained.flat.items():
            if not self.is_free(path) and path not in merged_flat:
                merged_flat[path] = value

        return self._unflatten(merged_flat)

    def changes_to(self, merged: Mapping[str, Any]) -> list[str]:
        """`key: old -> new` for every flat key that differs from `merged`, `<absent>` on the side that lacks it."""
        merged_flat = self._flatten(merged)

        lines: list[str] = []
        for path in sorted(set(self.flat) | set(merged_flat)):
            old = self.flat.get(path, "<absent>")
            new = merged_flat.get(path, "<absent>")
            if old != new:
                lines.append(f"{path}: {old} -> {new}")

        return lines

    def require_same_as(self, pretrained: ConfigBlock, what: str) -> None:
        """Raise when a non-free key of `what` differs between this block and the pretrained one."""
        differing: list[str] = []
        for path in sorted(set(self.flat) | set(pretrained.flat)):
            if self.is_free(path):
                continue

            pretrained_value = pretrained.flat.get(path, "<absent>")
            current_value = self.flat.get(path, "<absent>")
            if pretrained_value != current_value:
                differing.append(f"{path}: pretrained={pretrained_value!r}, current={current_value!r}")

        if differing:
            raise ValueError(f"backbone_config.pretrained: {what} differs from the checkpoint, {', '.join(differing)}.")


class TargetModel:
    """The freshly built module the checkpoint is copied into.

    Parameters
    ----------
    module : UnifiedLightningModule
        The module built from the current config, before any weight is copied.
    """

    def __init__(self, module: UnifiedLightningModule) -> None:
        self.module = module
        self.model_conf = _as_container(module.model_conf)
        self.blocks = dict(module.model.named_children())
        self.state: dict[str, torch.Tensor] = module.state_dict()  # its tensors share storage with the parameters

    @property
    def composer(self) -> Composer:
        backbone = self.module.model
        if not isinstance(backbone, Backbone) or backbone.composer is None:
            raise ValueError("backbone_config.pretrained needs a backbone with a composer.")

        return backbone.composer

    @property
    def particle_attention(self) -> ParticleAttentionConfig | None:
        particle_attention = getattr(self.module.model, "particle_attention", None)
        if particle_attention is None:
            return None

        if not isinstance(particle_attention, ParticleAttentionConfig):
            raise TypeError(
                f"Expected a ParticleAttentionConfig on the backbone, got {type(particle_attention).__name__}."
            )

        return particle_attention

    def copy_tensor(self, source: Mapping[str, torch.Tensor], source_key: str, target_key: str, hint: str) -> int:
        """Copy one checkpoint tensor in place, returning its element count."""
        if target_key not in self.state:
            raise ValueError(f"backbone_config.pretrained ({hint}): {source_key!r} has no counterpart in the model.")

        tensor = source[source_key]
        target = self.state[target_key]
        shape = tuple(target.shape)
        expected = tuple(tensor.shape)
        if shape != expected:
            raise ValueError(f"backbone_config.pretrained ({hint}): {target_key!r} has shape {shape}, not {expected}.")

        with torch.no_grad():
            target.copy_(tensor)

        return target.numel()

    def copy_modality_row(self, source: Mapping[str, torch.Tensor], source_row: int, target_row: int) -> int:
        """Copy the role of a token, its row in the modality table, returning the element count."""
        row = source[_MODALITY_TABLE_KEY][source_row]
        with torch.no_grad():
            self.state[_MODALITY_TABLE_KEY][target_row].copy_(row)

        return row.numel()

    def copy_table(
        self, table: torch.Tensor, rows: Mapping[float, int], target_key: str, target_rows: Mapping[float, int]
    ) -> int:
        """Copy a categorical table row by row, each category to its own row, returning the element count."""
        # the last row is the one of the invalid values
        copied, written = [-1], [-1]
        for category, row in target_rows.items():
            if category in rows:
                copied.append(rows[category])
                written.append(row)

        with torch.no_grad():
            self.state[target_key][written] = table[copied]

        return table[copied].numel()


class BlockTransfer:
    """One entry of `pretrained.transfer`: a top-level block of the model copied whole from the checkpoint.

    Parameters
    ----------
    prefix : str
        The block, an attribute of the backbone such as `main_encoder` or `pool`, or the class
        token `composer.cls`. Its tensors are the keys `model.<prefix>.*` of the state dict, the
        class token is the tensor `model.composer.cls`.
    checkpoint : PretrainedCheckpoint
        The checkpoint the tensors come from, with the config it was trained with.
    """

    def __init__(self, prefix: str, checkpoint: PretrainedCheckpoint) -> None:
        self.prefix = prefix
        self.checkpoint = checkpoint
        self.head = f"model.{prefix}"
        self.hint = f"transfer block {prefix!r}"

    def _keys(self, state: Mapping[str, torch.Tensor]) -> list[str]:
        """The tensors of the block in `state`."""
        return [key for key in state if key == self.head or key.startswith(f"{self.head}.")]

    def check(self, target: TargetModel) -> None:
        """Refuse the blocks whose tensors keep their shape but change their meaning with the data."""
        blocks = [*target.blocks, _CLS_PREFIX]
        if self.prefix not in blocks:
            raise ValueError(
                f"backbone_config.pretrained.transfer: {self.prefix!r} is not a block of the model. "
                f"Blocks: {sorted(blocks)}."
            )

        if self.prefix == "composer" and self.checkpoint.config.embedder_maps:
            raise ValueError(
                "backbone_config.pretrained: `composer` cannot be in `transfer` together with `embedder_map`. "
                "Copy embedders through the map."
            )

        if self.prefix == "token_conditioning":
            pretrained_modalities = list(self.checkpoint.model_conf["embedders"].keys())
            current_modalities = list(target.composer.modality_registry.keys())
            if pretrained_modalities != current_modalities:
                raise ValueError(
                    "backbone_config.pretrained: `token_conditioning` needs the same embedders in the same declaration "
                    f"order, checkpoint {pretrained_modalities} vs config {current_modalities}. Use `embedder_map`."
                )

        if self.prefix == "pairwise_embedder":
            self._check_pairwise(target)

    def _check_pairwise(self, target: TargetModel) -> None:
        pretrained_conf = self.checkpoint.model_conf
        pretrained_attention = build_particle_attention(pretrained_conf["backbone"], pretrained_conf["embedders"])
        current_attention = target.particle_attention
        if pretrained_attention is None or current_attention is None:
            raise ValueError(
                "backbone_config.pretrained: `pairwise_embedder` needs `particle_attention` on both sides."
            )

        expected = pretrained_attention.all_quantities
        channels = current_attention.all_quantities
        if expected != channels:
            raise ValueError(
                "backbone_config.pretrained: `pairwise_embedder` needs the same pairwise channels, the pairwise "
                f"channels differ: checkpoint {expected} vs config {channels}. Drop it from `transfer` and let the "
                "pair bias start fresh (`zero_init_head`)."
            )

        # the unit describes the data, so it is checked, never taken from the checkpoint like `_PAIRWISE_KEYS`
        unit = pretrained_attention.momentum_unit
        if current_attention.momentum_unit != unit:
            raise ValueError(f"backbone_config.pretrained: `pairwise_embedder` needs momentum_unit {unit!r}.")

        met_unit = pretrained_attention.met_unit or unit
        if current_attention.met_scale != pretrained_attention.met_scale:
            raise ValueError(f"backbone_config.pretrained: `pairwise_embedder` needs met_unit {met_unit!r}.")

        current_pairwise = self.checkpoint.pairwise_keys(target.model_conf["backbone"])
        pretrained_pairwise = self.checkpoint.pairwise_keys(pretrained_conf["backbone"])
        ConfigBlock(current_pairwise, _PAIRWISE_FREE_KEYS).require_same_as(
            ConfigBlock(pretrained_pairwise, _PAIRWISE_FREE_KEYS), "pairwise embedder"
        )

    def copy(self, target: TargetModel) -> int:
        """Copy every checkpoint tensor under the block, both sides must hold the same keys."""
        source = self.checkpoint.state_dict
        source_keys = self._keys(source)
        if not source_keys:
            raise ValueError(
                f"backbone_config.pretrained: the checkpoint has no tensors under {self.head!r}. "
                "Drop it from `transfer`."
            )

        n_params = 0
        written: set[str] = set()
        for key in source_keys:
            if key == _SOURCE_TABLE_KEY and key not in target.state:
                logger.info(f"The pretrained checkpoint's {key!r} is dropped, the current run has no source table.")
                continue

            n_params += target.copy_tensor(source, key, key, self.hint)
            written.add(key)

        missing: list[str] = []
        for key in self._keys(target.state):
            if key not in written and key != _SOURCE_TABLE_KEY:
                missing.append(key)

        if missing:
            raise ValueError(
                f"backbone_config.pretrained ({self.hint}): the model has tensors the checkpoint lacks: {missing}. "
                "Match the pretrained architecture keys or drop the block from `transfer`."
            )

        if self.prefix == _CLS_PREFIX:
            n_params += target.copy_modality_row(source, Composer.CLS_ID, Composer.CLS_ID)

        logger.info(f"Pretrained transfer: block {self.prefix!r}, {len(written)} tensors, {n_params} parameters.")
        return n_params


class EmbedderTransfer:
    """One entry of `pretrained.embedder_map`: a pretrained embedder reused for one modality of the current run.

    Parameters
    ----------
    emap : EmbedderMap
        The target modality, the pretrained modality and the field renames.
    pretrained_embedders : Mapping[str, Any]
        The `embedders` block of the checkpoint's `model_conf`, in declaration order (the order
        is the modality table's row order).
    """

    def __init__(self, emap: EmbedderMap, pretrained_embedders: Mapping[str, Any]) -> None:
        self.emap = emap
        self.hint = f"embedder_map {emap.target!r} <- {emap.source!r}"
        if emap.source not in pretrained_embedders:
            raise ValueError(
                f"backbone_config.pretrained ({self.hint}): the pretrained checkpoint has no embedder {emap.source!r}, "
                f"known {sorted(pretrained_embedders)}."
            )

        self.pretrained_embedders = dict(pretrained_embedders)
        self.pretrained: dict[str, Any] = dict(pretrained_embedders[emap.source])
        self.pretrained_fields = [str(field["name"]) for field in self.pretrained["fields"]]

    def settings(self, current: Mapping[str, Any]) -> dict[str, Any]:
        """The current embedder with the `fuse` and `skip_embedder` of the pretrained one."""
        merged: dict[str, Any] = {}
        for key, value in current.items():
            if key not in _EMBEDDER_ARCHITECTURE_KEYS:
                merged[key] = value
            elif key in self.pretrained:
                merged[key] = self.pretrained[key]

        for key in _EMBEDDER_ARCHITECTURE_KEYS:
            if key in self.pretrained and key not in merged:
                merged[key] = self.pretrained[key]

        return merged

    @staticmethod
    def _learned_keys(state: Mapping[str, torch.Tensor], head: str) -> list[str]:
        """The tensors under `head`, without the quantile bins: a copied embedder uses the bins of the current run."""
        keys: list[str] = []
        for key in state:
            if key.startswith(head) and not key.endswith(_QUANTILE_BINS_SUFFIX):
                keys.append(key[len(head) :])

        return keys

    @staticmethod
    def _is_field_key(key: str, field: str | None = None) -> bool:
        """Whether a `field_embed` tensor key belongs to a per-field encoder or norm (of `field`, when given)."""
        for group in ("encoders", "per_field_norm"):
            head = f"{group}." if field is None else f"{group}.{field}."
            if key.startswith(head):
                return True

        return False

    @staticmethod
    def _rename_field_key(key: str, pretrained_field: str, field: str) -> str:
        group, rest = key.split(".", 1)
        return f"{group}.{field}.{rest[len(pretrained_field) + 1 :]}"

    def copy(self, source: Mapping[str, torch.Tensor], target: TargetModel) -> int:
        """Copy what the fields share, their encoders and gates by name, and the modality-table row of the embedder.

        The fits to the data stay those of the current run: it keeps its quantile bins, and the rows of a categorical
        table are copied by category.
        """
        emap = self.emap
        registry = target.composer.modality_registry
        if emap.target not in registry:
            raise ValueError(
                f"backbone_config.pretrained ({self.hint}): the model has no embedder {emap.target!r}, "
                f"known {sorted(registry)}."
            )

        pretrained_head = f"model.composer.embedders.{emap.source}.field_embed."
        target_head = f"model.composer.embedders.{emap.target}.field_embed."

        pretrained_keys = self._learned_keys(source, pretrained_head)
        target_keys = self._learned_keys(target.state, target_head)
        if not pretrained_keys:
            raise ValueError(
                f"backbone_config.pretrained ({self.hint}): the checkpoint has no tensors under {pretrained_head!r}."
            )

        target_fields = [str(field["name"]) for field in target.model_conf["embedders"][emap.target]["fields"]]

        renamed_fields = [emap.pretrained_field(field) for field in target_fields]
        if self.pretrained.get("fuse") == "cat" and renamed_fields != self.pretrained_fields:
            raise ValueError(
                f"backbone_config.pretrained ({self.hint}): `fuse: cat` needs the fields of the pretrained embedder in "
                f"the same order, {self.pretrained_fields}."
            )

        n_tensors = 0
        n_params = 0

        # what the fields share: everything that is not a per-field encoder or norm
        pretrained_shared = [key for key in pretrained_keys if not self._is_field_key(key)]
        target_shared = [key for key in target_keys if not self._is_field_key(key)]
        if sorted(pretrained_shared) != sorted(target_shared):
            raise ValueError(
                f"backbone_config.pretrained ({self.hint}): the way to combine the fields differs, pretrained "
                f"tensors {sorted(pretrained_shared)} vs model tensors {sorted(target_shared)}. Declare the pretrained "
                "`fuse`."
            )

        for key in pretrained_shared:
            if key not in _GATE_KEYS:
                n_params += target.copy_tensor(source, pretrained_head + key, target_head + key, self.hint)

            n_tensors += 1

        reused: list[str] = []
        fresh: list[str] = []
        for field in target_fields:
            pretrained_field = emap.pretrained_field(field)
            pretrained_field_keys = [key for key in pretrained_keys if self._is_field_key(key, pretrained_field)]
            if pretrained_field not in self.pretrained_fields or not pretrained_field_keys:
                fresh.append(field)
                continue

            target_field_keys = [key for key in target_keys if self._is_field_key(key, field)]
            renamed = [self._rename_field_key(key, pretrained_field, field) for key in pretrained_field_keys]
            if sorted(renamed) != sorted(target_field_keys):
                raise ValueError(
                    f"backbone_config.pretrained ({self.hint}): field {field!r} has tensors {sorted(target_field_keys)} "
                    f"in the model but the pretrained field {pretrained_field!r} has {sorted(renamed)}. Declare "
                    f"{field!r} like the pretrained field (`kind`, `transform`, `encoder`)."
                )

            for source_key, target_key in zip(pretrained_field_keys, renamed, strict=True):
                if target_key == f"encoders.{field}.table.weight":
                    rows = _table_rows(source, self.pretrained_embedders, emap.source, pretrained_field)
                    target_rows = _table_rows(target.state, target.model_conf["embedders"], emap.target, field)
                    table = source[pretrained_head + source_key]
                    n_params += target.copy_table(table, rows, target_head + target_key, target_rows)
                    fresh.extend(f"{field}={category:g}" for category in target_rows if category not in rows)
                else:
                    n_params += target.copy_tensor(
                        source, pretrained_head + source_key, target_head + target_key, self.hint
                    )

                n_tensors += 1

            # the two embedders can have other fields, or the same ones in another order
            for key in _GATE_KEYS:
                if key in pretrained_shared:
                    old = source[pretrained_head + key].unflatten(0, (len(self.pretrained_fields), -1))
                    new = target.state[target_head + key].unflatten(0, (len(target_fields), -1))
                    gates = old[self.pretrained_fields.index(pretrained_field)]
                    with torch.no_grad():
                        new[target_fields.index(field)] = gates

                    n_params += gates.numel()

            reused.append(field)

        used = {emap.pretrained_field(field) for field in reused}
        dropped = [field for field in self.pretrained_fields if field not in used]

        # the modality row goes with the embedder: the token keeps the role the pretrained model learned for it
        pretrained_registry = {name: index for index, name in enumerate(self.pretrained_embedders)}
        pretrained_row = pretrained_registry[emap.source]
        target_row = registry[emap.target]
        n_params += target.copy_modality_row(source, pretrained_row, target_row)
        n_tensors += 1

        logger.info(
            f"Pretrained transfer: {self.hint}, fields reused {reused}, fresh {fresh}, pretrained fields dropped "
            f"{dropped}, modality row {target_row} <- {pretrained_row}, {n_tensors} tensors, {n_params} parameters."
        )
        return n_params


@dataclass(frozen=True)
class PretrainedCheckpoint:
    """A pretrained checkpoint, read once, and the two steps that seed a fresh run from it.

    `apply_architecture` runs before the model is built: it writes the shape-defining keys of
    the checkpoint's own config into the run's config, so the finetune YAML holds only what the
    checkpoint does not define. `load_weights` runs after the build: it copies the `transfer`
    blocks and the mapped embedders into the model, every tensor by name and shape, and leaves
    the rest fresh. `load` is the only way to make one.

    Parameters
    ----------
    config : PretrainedConfig
        The `backbone_config.pretrained` block: the path, the blocks to transfer, the embedders to map.
    state_dict : dict[str, torch.Tensor]
        The checkpoint's tensors, the averaged weights when that run trained with EMA.
    model_conf : dict[str, Any]
        The resolved config the checkpoint was trained with (`hyper_parameters.model_conf`),
        the source of the architecture keys and of the embedder declaration order.
    """

    config: PretrainedConfig
    state_dict: dict[str, torch.Tensor]
    model_conf: dict[str, Any]

    @classmethod
    def load(cls, config: PretrainedConfig) -> PretrainedCheckpoint:
        logger.info(f"Reading the pretrained checkpoint {config.path}.")
        torch_blob = torch.load(config.path, map_location="cpu", weights_only=False)

        if "ensemble" in torch_blob:
            raise ValueError(f"backbone_config.pretrained.path: {config.path} is a checkpoint ensemble.")

        state_dict = torch_blob.get("state_dict", None)
        hyper_parameters = torch_blob.get("hyper_parameters", None)
        if hyper_parameters is None:
            hyper_parameters = {}

        model_conf_raw = hyper_parameters.get("model_conf", None)
        if state_dict is None or model_conf_raw is None:
            raise RuntimeError(
                f"backbone_config.pretrained.path: {config.path} has no `state_dict` or `hyper_parameters.model_conf`."
            )

        return cls(config=config, state_dict=state_dict, model_conf=_as_container(model_conf_raw))

    @staticmethod
    def pairwise_keys(backbone: Mapping[str, Any]) -> dict[str, Any]:
        """The `particle_attention` keys that shape the pairwise net, from one `backbone` block."""
        particle_attention = backbone.get("particle_attention", None) or {}
        return {key: particle_attention[key] for key in _PAIRWISE_KEYS if key in particle_attention}

    @staticmethod
    def _token_width(backbone: Mapping[str, Any]) -> int:
        """The width a top-level `backbone_config.embedding_dim`."""
        attention = backbone.get("attention", None)
        block = attention if isinstance(attention, Mapping) else backbone
        if "embedding_dim" not in block:
            raise ValueError(
                "backbone_config.pretrained: the pretrained checkpoint sets no `embedding_dim`. Drop the top-level "
                "`backbone_config.embedding_dim` and set `composer.dim` yourself."
            )

        return int(block["embedding_dim"])

    def _backbone_settings(self, current: Mapping[str, Any]) -> dict[str, Any]:
        """The current `backbone` block with every shape-defining key taken from the checkpoint."""
        pretrained = self.model_conf["backbone"]
        merged = ConfigBlock(current, _FREE_BACKBONE_KEYS).taking(ConfigBlock(pretrained, _FREE_BACKBONE_KEYS))
        if "pairwise_embedder" not in self.config.transfer:
            return merged

        # the pairwise net is transferred, so its shape follows the checkpoint too
        current_pairwise = ConfigBlock(self.pairwise_keys(current), _PAIRWISE_FREE_KEYS)
        merged_pairwise = current_pairwise.taking(ConfigBlock(self.pairwise_keys(pretrained), _PAIRWISE_FREE_KEYS))

        particle_attention = dict(current.get("particle_attention", None) or {})
        for key in _PAIRWISE_KEYS:
            particle_attention.pop(key, None)
            if key in merged_pairwise:
                particle_attention[key] = merged_pairwise[key]

        merged["particle_attention"] = particle_attention
        return merged

    def apply_architecture(self, config: Configuration) -> None:
        """Write the pretrained shape-defining keys into `config`, every change logged as `key: old -> new`."""
        current = _as_container(config.backbone_config.backbone)
        pretrained_backbone = self.model_conf["backbone"]
        model = current.get("model", None)
        expected = pretrained_backbone.get("model", None)
        if model != expected:
            raise ValueError(
                f"backbone_config.pretrained: `backbone.model` is {model!r}, the checkpoint's is {expected!r}. "
                f"Set `backbone.model` to {expected!r}."
            )

        merged = self._backbone_settings(current)
        changes = ConfigBlock(current, _FREE_BACKBONE_KEYS).changes_to(merged)
        with open_dict(config.backbone_config):
            config.backbone_config.backbone = merged
            # the `${backbone_config.embedding_dim}` convention of the composer, stream fuser and head widths
            if "embedding_dim" in config.backbone_config:
                width = self._token_width(merged)
                old_width = config.backbone_config.embedding_dim
                if old_width != width:
                    changes.append(f"backbone_config.embedding_dim: {old_width} -> {width}")

                config.backbone_config.embedding_dim = width

        _log_changes("`backbone` follows the pretrained checkpoint", changes)

        for emap in self.config.embedder_maps:
            transfer = EmbedderTransfer(emap, self.model_conf["embedders"])
            if emap.target not in config.features_config.embedders:
                raise ValueError(
                    f"backbone_config.pretrained ({transfer.hint}): the config has no embedder {emap.target!r}, "
                    f"known {sorted(config.features_config.embedders)}."
                )

            current_embedder = _as_container(config.features_config.embedders[emap.target])
            merged_embedder = transfer.settings(current_embedder)
            with open_dict(config.features_config):
                config.features_config.embedders[emap.target] = merged_embedder

            _log_changes(
                f"`embedders.{emap.target}` follows the pretrained `{emap.source}` embedder",
                ConfigBlock(current_embedder, ()).changes_to(merged_embedder),
            )

    def load_weights(self, module: UnifiedLightningModule) -> dict[str, int]:
        """Copy the transferred blocks and mapped embedders into `module`, returning the parameters copied per block.

        Everything else keeps its fresh initialisation. Every copied tensor must
        exist with the same shape on both sides, so nothing is silently left fresh.
        Only the tables of an embedder may differ in size, the log lists their fresh rows.
        """
        logger.info(f"Loading pretrained weights from {self.config.path}.")
        target = TargetModel(module)
        ConfigBlock(target.model_conf["backbone"], _FREE_BACKBONE_KEYS).require_same_as(
            ConfigBlock(self.model_conf["backbone"], _FREE_BACKBONE_KEYS), "backbone architecture"
        )

        copied: dict[str, int] = {}
        for prefix in self.config.transfer:
            block = BlockTransfer(prefix, self)
            block.check(target)
            copied[prefix] = block.copy(target)

        for emap in self.config.embedder_maps:
            transfer = EmbedderTransfer(emap, self.model_conf["embedders"])
            copied[f"composer.embedders.{emap.target}"] = transfer.copy(self.state_dict, target)

        rest = sorted(name for name in target.blocks if name not in self.config.transfer)
        logger.info(f"Pretrained transfer done: {sum(copied.values())} parameters copied. Not copied whole: {rest}.")
        return copied
