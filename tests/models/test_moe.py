"""Tests of `ModalityMoEFFN`, its adapter and `MoEConfig`.

Coverage:

* Each packed token runs the FFN of its modality, a token of an unlisted modality gets zeros.
* An empty pack.
* Expert dropout in train and eval mode.
* The adapter reads the modality ids that the backbone keeps.
* Parsing of `backbone.moe`: defaults, every key, the required `layers`, unknown keys.

`tests/models/test_particle_transformer_varlen.py` runs the per-modality FFNs in a ParticleTransformer (each event of a
pack gets the logits it gets alone) and `tests/inference/test_onnx_export.py` exports one.
"""

import pytest
import torch
from seesawml.models.components.moe import ModalityMoEFFN, ModalityMoEFFNAdapter, MoEConfig
from torch import nn


def _constant_experts(moe: ModalityMoEFFN) -> None:
    """Make the FFN of modality `m` give `m + 1` on every token."""
    with torch.no_grad():
        for mid_str, expert in moe.experts_by_modality.items():
            final = expert[-1]  # type: ignore[index]
            final.weight.zero_()
            final.bias.fill_(float(int(mid_str) + 1))


def test_each_token_runs_the_ffn_of_its_modality() -> None:
    """Tokens of modality 0 get 1, tokens of modality 1 get 2 and a token of an unlisted modality (99) gets 0."""
    moe = ModalityMoEFFN(dim=4, modality_ids=[0, 1], expert_hidden_dim=8)
    _constant_experts(moe)

    out = moe(torch.randn(6, 4), torch.tensor([0, 1, 0, 1, 0, 99]))

    expected = torch.tensor([1.0, 2.0, 1.0, 2.0, 1.0, 0.0]).unsqueeze(-1).expand(6, 4)
    torch.testing.assert_close(out, expected)


def test_an_empty_pack_gives_no_tokens() -> None:
    moe = ModalityMoEFFN(dim=4, modality_ids=[0, 1], expert_hidden_dim=8)

    out = moe(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))

    assert out.shape == (0, 4)


def test_at_least_one_modality_is_required() -> None:
    with pytest.raises(ValueError, match="at least one modality"):
        ModalityMoEFFN(dim=4, modality_ids=[])


def test_dropout_is_stochastic_in_train_and_deterministic_in_eval() -> None:
    torch.manual_seed(0)
    moe = ModalityMoEFFN(dim=8, modality_ids=[0, 1], expert_hidden_dim=16, dropout=0.5)
    x = torch.randn(15, 8)
    modality_ids = torch.zeros(15, dtype=torch.long)

    moe.train()
    assert not torch.allclose(moe(x, modality_ids), moe(x, modality_ids))

    moe.eval()
    torch.testing.assert_close(moe(x, modality_ids), moe(x, modality_ids))


def test_no_dropout_layer_by_default() -> None:
    moe = ModalityMoEFFN(dim=8, modality_ids=[0, 1], expert_hidden_dim=16)

    assert not any(isinstance(m, nn.Dropout) for m in moe.modules())


def test_the_adapter_reads_the_modality_ids_the_backbone_keeps() -> None:
    moe = ModalityMoEFFN(dim=4, modality_ids=[0, 1], expert_hidden_dim=8)
    _constant_experts(moe)
    backbone = nn.Module()
    adapter = ModalityMoEFFNAdapter(moe, backbone)

    backbone._current_modality_ids = torch.tensor([1, 0, 1])
    out = adapter(torch.randn(3, 4))

    torch.testing.assert_close(out, torch.tensor([2.0, 1.0, 2.0]).unsqueeze(-1).expand(3, 4))
    # the backbone stays out of the modules of its own FFN
    assert list(adapter.children()) == [moe]


def test_the_config_is_none_without_the_block() -> None:
    assert MoEConfig.from_yaml(None) is None


def test_the_config_defaults() -> None:
    assert MoEConfig.from_yaml({"layers": [1, 0, 1]}) == MoEConfig(layers=[0, 1])


def test_the_config_reads_every_key() -> None:
    cfg = MoEConfig.from_yaml(
        {
            "layers": [2],
            "modality_ids": [0, 3],
            "expert_hidden_dim": 64,
            "dropout": 0.1,
            "disable_drop_path": False,
            "disable_layer_dropout": False,
        }
    )

    assert cfg == MoEConfig(
        layers=[2],
        modality_ids=[0, 3],
        expert_hidden_dim=64,
        dropout=0.1,
        disable_drop_path=False,
        disable_layer_dropout=False,
    )


def test_the_config_needs_layers() -> None:
    with pytest.raises(ValueError, match="needs `layers`"):
        MoEConfig.from_yaml({"expert_hidden_dim": 64})


def test_the_config_refuses_unknown_keys() -> None:
    """A key of the removed learned router stops the run rather than giving a per-modality FFN silently."""
    with pytest.raises(ValueError, match=r"unknown keys \['n_experts'\]"):
        MoEConfig.from_yaml({"layers": [0], "n_experts": 8})
