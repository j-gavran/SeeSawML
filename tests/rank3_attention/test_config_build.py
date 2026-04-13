"""Regression coverage for config-driven CANDY construction.

These tests cover the public candy config wrapper functions used by
``seesawml.models.utils`` and the ``_build_jagged_network`` wiring path,
without relying on direct manual ``CANDY(...)`` construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pytest
from omegaconf import OmegaConf

import seesawml.models.utils as model_utils
from seesawml.models.transformers.rank3_attention.config import (
    build_rank3_config_from_particle_attention,
    build_routing_config_from_particle_attention,
)
from seesawml.models.transformers.rank3_attention.candy import CANDY
from seesawml.models.transformers.rank3_attention.rank3_config import Rank3Config
from seesawml.models.transformers.rank3_attention.routing import RoutingConfig
from seesawml.models.transformers.ff_blocks import ReLUNet
from seesawml.models.transformers.norms import LayerNorm, RMSNorm


@dataclass
class _FakeDatasetColumn:
    offset_used_columns: list[str]
    shape: tuple[int, ...]
    pad_value: float | None = 0.0

    @property
    def numer_columns(self) -> list[str]:
        return self.offset_used_columns

    @property
    def categ_columns(self) -> list[str]:
        return []

    @property
    def offset_numer_columns_idx(self) -> np.ndarray:
        return np.arange(len(self.offset_used_columns))

    @property
    def offset_categ_columns_idx(self) -> np.ndarray:
        return np.array([], dtype=int)

    @property
    def used_columns(self) -> list[str]:
        return self.offset_used_columns


class _FakeSelection(dict[str, _FakeDatasetColumn]):
    def is_varlen(self) -> bool:
        return False


def _make_selection() -> _FakeSelection:
    return _FakeSelection(
        {
            "events": _FakeDatasetColumn(
                offset_used_columns=["event_ht", "event_met"],
                shape=(8, 2),
                pad_value=None,
            ),
            "jets": _FakeDatasetColumn(
                offset_used_columns=["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_tag"],
                shape=(8, 6, 5),
            ),
        }
    )


def _make_dataset_conf():
    return OmegaConf.create(
        {
            "classes": ["signal", "background"],
            "varlen_to_padded": False,
        }
    )


def _make_architecture_config(
    *,
    qk_norm_type: str = "RMSNorm",
    ff_block_variant: str = "ReLU",
    class_attention: bool = True,
    routing: bool = True,
):
    particle_attention = {
        "objects": ["jets"],
        "embedding_dim": 12,
        "embedding_layers": 1,
        "rank3": {
            "enabled": True,
            "num_blocks": 1,
            "scoring": "esp",
            "class_attention": class_attention,
        },
    }
    if routing:
        particle_attention["routing"] = {
            "enabled": True,
            "rank3_k": 3,
            "gate_init_bias": -1.25,
        }

    return OmegaConf.create(
        {
            "model": "CANDY",
            "embedding_dim": 32,
            "heads": 2,
            "dim_head": 16,
            "particle_blocks": 1,
            "class_blocks": 1,
            "ff_hidden_mult": 2,
            "ff_block_variant": ff_block_variant,
            "norm_type": "RMSNorm",
            "qk_norm_type": qk_norm_type,
            "attn_dropout": 0.0,
            "ff_dropout": 0.0,
            "particle_attention": particle_attention,
        }
    )


def _build_config_driven_candy(
    monkeypatch: pytest.MonkeyPatch,
    *,
    qk_norm_type: str = "RMSNorm",
    ff_block_variant: str = "ReLU",
    class_attention: bool = True,
    routing: bool = True,
) -> CANDY:
    monkeypatch.setattr(model_utils, "get_nn_dataset_scaler", lambda *args, **kwargs: None)

    model = model_utils._build_jagged_network(
        selection=cast(Any, _make_selection()),
        dataset_conf=_make_dataset_conf(),
        architecture_config=_make_architecture_config(
            qk_norm_type=qk_norm_type,
            ff_block_variant=ff_block_variant,
            class_attention=class_attention,
            routing=routing,
        ),
    )
    assert isinstance(model, CANDY)
    return model


def test_public_candy_config_wrappers_extract_nested_blocks() -> None:
    particle_attention_cfg = OmegaConf.create(
        {
            "rank3": {
                "enabled": True,
                "num_blocks": 2,
                "scoring": "hadamard",
                "class_attention": True,
            },
            "routing": {
                "enabled": True,
                "rank3_k": 5,
                "gate_init_bias": -0.75,
            },
        }
    )

    rank3_cfg = build_rank3_config_from_particle_attention(particle_attention_cfg)
    routing_cfg = build_routing_config_from_particle_attention(particle_attention_cfg)

    assert rank3_cfg == Rank3Config(enabled=True, num_blocks=2, scoring="hadamard", class_attention=True)
    assert routing_cfg == RoutingConfig(rank3_k=5, gate_init_bias=-0.75)


def test_build_jagged_network_propagates_ff_block_variant_to_higher_order_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_config_driven_candy(
        monkeypatch,
        ff_block_variant="ReLU",
        qk_norm_type="RMSNorm",
        class_attention=True,
    )

    assert isinstance(model.rank3_blocks[0].ff, ReLUNet)
    assert isinstance(model.rank3_class_blocks[0].ff, ReLUNet)


def test_build_jagged_network_propagates_qk_norm_type_to_rank3_particle_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_config_driven_candy(
        monkeypatch,
        qk_norm_type="RMSNorm",
        class_attention=False,
    )

    rank3_attn = cast(Any, model.rank3_blocks[0].attn)
    assert isinstance(rank3_attn.attend_rank2.q_norm, RMSNorm)
    assert isinstance(rank3_attn.attend_rank2.k_norm, RMSNorm)
    assert isinstance(rank3_attn.attend_rank3.q_norm, RMSNorm)
    assert isinstance(rank3_attn.attend_rank3.key_norm, RMSNorm)


def test_build_jagged_network_propagates_qk_norm_type_to_rank3_class_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_config_driven_candy(
        monkeypatch,
        qk_norm_type="LayerNorm",
        class_attention=True,
    )

    rank3_class_block = cast(Any, model.rank3_class_blocks[0])
    class_attn = cast(Any, rank3_class_block.attn_r2.attend)
    assert isinstance(class_attn.q_norm, LayerNorm)
    assert isinstance(class_attn.k_norm, LayerNorm)


def test_build_jagged_network_uses_public_routing_builder_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    architecture_config = _make_architecture_config(
        qk_norm_type="RMSNorm",
        ff_block_variant="ReLU",
        class_attention=False,
        routing=True,
    )
    expected_routing = build_routing_config_from_particle_attention(architecture_config.particle_attention)
    assert expected_routing is not None

    monkeypatch.setattr(model_utils, "get_nn_dataset_scaler", lambda *args, **kwargs: None)
    model = model_utils._build_jagged_network(
        selection=cast(Any, _make_selection()),
        dataset_conf=_make_dataset_conf(),
        architecture_config=architecture_config,
    )

    assert isinstance(model, CANDY)
    assert model._routing_config == expected_routing
    assert model.scatter_combiner.gate.bias[0].item() == pytest.approx(expected_routing.gate_init_bias)
