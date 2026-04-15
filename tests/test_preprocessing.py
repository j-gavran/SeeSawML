"""Preprocessing & Inference Wrappers.

Covers JaggedNumEmbeddingModel, JaggedPLENumEmbeddingModel, JaggedCatEmbeddingModel,
IdentityEmbedder, MaskedSequential, Attention2DPoolingReduction,
Conv1dJaggedEmbedding, and JaggedPreprocessor.

"""

import numpy as np
import pytest
import torch
from seesawml.models.embeddings.config import JaggedPreprocessorConfig, PostEmbeddingsConfig
from seesawml.models.embeddings.embedders import (
    JaggedCatEmbeddingModel,
    JaggedNumEmbeddingModel,
    JaggedPLENumEmbeddingModel,
)
from seesawml.models.embeddings.embedders import JaggedIdentityEmbedder as IdentityEmbedder
from seesawml.models.embeddings.preprocessors import JaggedPreprocessor
from seesawml.models.embeddings.reducers import Conv1dJaggedEmbedding, MaskedSequential
from seesawml.models.embeddings.reducers import JaggedAttentionPoolingReduction as Attention2DPoolingReduction
from torch import nn

B, N, D = 2, 5, 16
F_NUM = 4  # number of numerical features


def _seed() -> None:
    torch.manual_seed(42)


def _make_preprocessor_args(
    *,
    num_objects: int = 2,
    num_numer: int = 3,
    num_categ: int = 1,
    num_cat_values: int = 5,
    embedding_dim: int = D,
    numer_feature_wise_linear: bool = False,
    reduction: str = "mean",
    valid_type_values: dict[str, list[int]] | None = None,
) -> dict:
    """Build the minimal set of kwargs needed by JaggedPreprocessor."""
    obj_names = [f"obj{i}" for i in range(num_objects)]

    # Total feature columns per object = num_numer + num_categ
    total_feats = num_numer + num_categ

    numer_idx: dict[str, np.ndarray] = {"events": np.array([], dtype=np.int64)}
    categ_idx: dict[str, np.ndarray] = {"events": np.array([], dtype=np.int64)}
    categories: dict[str, np.ndarray] = {"events": np.zeros((0, 0), dtype=np.int64)}
    numer_padding_tokens: dict[str, float | None] = {}
    categ_padding_tokens: dict[str, int | None] = {}

    for name in obj_names:
        numer_idx[name] = np.arange(num_numer, dtype=np.int64)
        categ_idx[name] = np.arange(num_numer, total_feats, dtype=np.int64)

        # categories array: shape (num_samples_dummy, num_categ) with max value
        if num_categ > 0:
            categories[name] = np.full((1, num_categ), num_cat_values, dtype=np.int64)
        else:
            categories[name] = np.zeros((1, 0), dtype=np.int64)

        numer_padding_tokens[name] = 0.0
        categ_padding_tokens[name] = 0

    config = JaggedPreprocessorConfig(
        embedding_dim=embedding_dim,
        numer_feature_wise_linear=numer_feature_wise_linear,
        reduction=reduction,
        valid_type_values=valid_type_values,
    )

    return dict(
        config=config,
        numer_idx=numer_idx,
        categ_idx=categ_idx,
        categories=categories,
        numer_padding_tokens=numer_padding_tokens,
        categ_padding_tokens=categ_padding_tokens,
    )


def _make_preprocessor_inputs(
    *,
    batch: int = B,
    max_obj: int = N,
    num_numer: int = 3,
    num_categ: int = 1,
    num_objects: int = 2,
    num_cat_values: int = 5,
) -> list[torch.Tensor]:
    """Generate random input tensors for JaggedPreprocessor.forward."""
    total_feats = num_numer + num_categ
    inputs = []
    for _ in range(num_objects):
        x = torch.randn(batch, max_obj, total_feats)
        # Set categorical columns to valid integer indices (in float tensor)
        if num_categ > 0:
            x[:, :, num_numer:] = torch.randint(0, num_cat_values, (batch, max_obj, num_categ)).float()
        inputs.append(x)
    return inputs


# ===========================================================================
# JaggedNumEmbeddingModel.forward — output shape
# ===========================================================================
class TestJaggedNumEmbeddingForward:
    def test_output_shape(self) -> None:
        _seed()
        model = JaggedNumEmbeddingModel(
            embedding_dim=D,
            num_numerical_types=F_NUM,
            feature_wise_linear=False,
            bias=True,
        )
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D), f"Expected (B, N, F, D) = ({B}, {N}, {F_NUM}, {D}), got {out.shape}"

    def test_output_shape_no_bias(self) -> None:
        _seed()
        model = JaggedNumEmbeddingModel(
            embedding_dim=D,
            num_numerical_types=F_NUM,
            feature_wise_linear=False,
            bias=False,
        )
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D)

    def test_output_dtype_float32(self) -> None:
        _seed()
        model = JaggedNumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM)
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.dtype == torch.float32

    def test_gradient_flows(self) -> None:
        _seed()
        model = JaggedNumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM)
        x = torch.randn(B, N, F_NUM, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_with_layernorm(self) -> None:
        _seed()
        model = JaggedNumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, norm_type="LayerNorm")
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D)


# ===========================================================================
# JaggedNumEmbeddingModel with feature_wise_linear=True
# ===========================================================================
class TestFeatureWiseLinear:
    def test_fwl_output_shape(self) -> None:
        """FeatureWiseLinear path: feature_idx=1 unbinds on dim=1 (objects).

        The FeatureWiseLinear is created with n_features=num_numerical_types
        and default feature_idx=1. So the forward unbinds on dim 1 of the
        input, requiring that dimension's size == n_features. For (b, o, f)
        input, that means o == num_numerical_types.  We construct the test
        accordingly.
        """
        _seed()
        num_feats = F_NUM
        # Objects dim must equal num_feats because FeatureWiseLinear unbinds dim=1
        model = JaggedNumEmbeddingModel(
            embedding_dim=D,
            num_numerical_types=num_feats,
            feature_wise_linear=True,
            bias=True,
        )
        x = torch.randn(B, num_feats, num_feats)  # (B, O=num_feats, F=num_feats)
        out = model(x)
        # FeatureWiseLinear produces (B, n_features, F, D) via stack on dim=feature_idx
        assert out.shape == (B, num_feats, num_feats, D)

    def test_fwl_differs_from_default(self) -> None:
        """Output from feature_wise_linear=True should differ from False path."""
        _seed()
        num_feats = F_NUM
        model_fwl = JaggedNumEmbeddingModel(embedding_dim=D, num_numerical_types=num_feats, feature_wise_linear=True)
        torch.manual_seed(42)
        model_default = JaggedNumEmbeddingModel(
            embedding_dim=D,
            num_numerical_types=num_feats,
            feature_wise_linear=False,
        )
        x = torch.randn(B, num_feats, num_feats)
        out_fwl = model_fwl(x)
        out_def = model_default(x)
        # Shapes should match but values should differ (different parameterisation)
        assert out_fwl.shape == out_def.shape
        assert not torch.allclose(out_fwl, out_def, atol=1e-5), "FWL and default embedding outputs should differ"


# ===========================================================================
# JaggedPLENumEmbeddingModel.forward — PLE with learnable bins
# ===========================================================================
class TestPLENumEmbedding:
    def test_ple_output_shape_learnable(self) -> None:
        _seed()
        ple_dct = {"learn_bins": True, "n_bins": 8}
        model = JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        # Each PLE per feature outputs (B, N, D) -> stacked -> (B, N, F_NUM, D)
        assert out.shape == (B, N, F_NUM, D), f"Expected (B, N, F, D), got {out.shape}"

    def test_ple_output_shape_uniform(self) -> None:
        _seed()
        ple_dct = {"uniform_bins": True, "n_bins": 8}
        model = JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D)

    def test_ple_with_pad_value(self) -> None:
        _seed()
        ple_dct = {"learn_bins": True, "n_bins": 8}
        model = JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)
        x = torch.randn(B, N, F_NUM)
        pad_val = torch.tensor(-1.0)
        out = model(x, pad_value=pad_val)
        assert out.shape == (B, N, F_NUM, D)

    def test_ple_with_layernorm(self) -> None:
        _seed()
        ple_dct = {"learn_bins": True, "n_bins": 8, "norm_type": "LayerNorm"}
        model = JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D)

    def test_ple_with_dropout(self) -> None:
        _seed()
        ple_dct = {"learn_bins": True, "n_bins": 8, "dropout": 0.1}
        model = JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)
        model.train()
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D)

    def test_ple_learn_and_uniform_raises(self) -> None:
        _seed()
        ple_dct = {"learn_bins": True, "uniform_bins": True, "n_bins": 8}
        with pytest.raises(ValueError, match="Only one"):
            JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)

    def test_ple_gradient_flows(self) -> None:
        _seed()
        ple_dct = {"learn_bins": True, "n_bins": 8}
        model = JaggedPLENumEmbeddingModel(embedding_dim=D, num_numerical_types=F_NUM, ple_dct=ple_dct)
        x = torch.randn(B, N, F_NUM, requires_grad=True)
        out = model(x)
        out.sum().backward()
        assert x.grad is not None


# ===========================================================================
# JaggedCatEmbeddingModel.forward — categorical encoding output shape
# ===========================================================================
class TestJaggedCatEmbedding:
    def test_output_shape(self) -> None:
        _seed()
        num_categories_per_feat = np.array([5, 8, 3])
        emb_dim = D
        pad_token = -1
        model = JaggedCatEmbeddingModel(num_categories_per_feat, embedding_dim=emb_dim, pad_token=pad_token)

        num_cat_feats = len(num_categories_per_feat)
        # x_cat: (B, N, num_cat_feats) with valid int indices
        x_cat = torch.stack(
            [torch.randint(0, int(nc), (B, N)) for nc in num_categories_per_feat],
            dim=-1,
        )
        out = model(x_cat)
        assert out.shape == (B, N, num_cat_feats, emb_dim)

    def test_with_layernorm(self) -> None:
        _seed()
        num_categories = np.array([5, 8])
        model = JaggedCatEmbeddingModel(num_categories, embedding_dim=D, pad_token=-1, norm_type="LayerNorm")
        x_cat = torch.stack([torch.randint(0, int(nc), (B, N)) for nc in num_categories], dim=-1)
        out = model(x_cat)
        assert out.shape == (B, N, 2, D)

    def test_single_feature(self) -> None:
        _seed()
        num_categories = np.array([10])
        model = JaggedCatEmbeddingModel(num_categories, embedding_dim=D, pad_token=-1)
        x_cat = torch.randint(0, 10, (B, N, 1))
        out = model(x_cat)
        assert out.shape == (B, N, 1, D)


# ===========================================================================
# IdentityEmbedder.forward — pass-through
# ===========================================================================
class TestIdentityEmbedder:
    def test_identity_passthrough(self) -> None:
        _seed()
        model = IdentityEmbedder(embedding_dim=D)
        # IdentityEmbedder expands last dim: (b, o, f) -> (b, o, f, embedding_dim)
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        assert out.shape == (B, N, F_NUM, D)

    def test_identity_values_are_broadcast(self) -> None:
        """Each feature value is broadcast across all D dimensions."""
        _seed()
        model = IdentityEmbedder(embedding_dim=D)
        x = torch.randn(B, N, F_NUM)
        out = model(x)
        # out[:,:,:,j] should equal x for all j
        for j in range(D):
            assert torch.allclose(out[:, :, :, j], x)

    def test_identity_zero_objects(self) -> None:
        """IdentityEmbedder handles zero-length sequences (ONNX edge case)."""
        _seed()
        model = IdentityEmbedder(embedding_dim=D)
        x = torch.randn(B, 0, F_NUM)
        out = model(x)
        assert out.shape == (B, 0, F_NUM, D)


# ===========================================================================
# MaskedSequential.forward — applies layers with mask
# ===========================================================================
class TestMaskedSequential:
    def test_forward_without_mask(self) -> None:
        _seed()
        seq = nn.Sequential(nn.Linear(D, D), nn.ReLU())
        model = MaskedSequential(seq=seq)
        x = torch.randn(B, N, D)
        out = model(x, mask=None)
        assert out.shape == (B, N, D)

    def test_forward_with_mask(self) -> None:
        """Masked positions should be zeroed out before and after the sequential."""
        _seed()
        seq = nn.Sequential(nn.Linear(D, D), nn.ReLU())
        model = MaskedSequential(seq=seq)
        x = torch.randn(B, N, D)
        mask = torch.zeros(B, N, D, dtype=torch.bool)
        mask[:, 0, :] = True  # Mask first object
        out = model(x, mask=mask)
        # First object should be zeroed
        assert (out[:, 0, :] == 0.0).all()
        assert out.shape == (B, N, D)

    def test_forward_with_mask_rearranges(self) -> None:
        """Test with first_mask_rearrange and second_mask_rearrange."""
        from einops.layers.torch import Rearrange

        _seed()
        seq = nn.Sequential(
            Rearrange("b o f e -> b o (f e)"),
            nn.Linear(F_NUM * D, D),
        )
        model = MaskedSequential(
            seq=seq,
            first_mask_rearrange=Rearrange("b o -> b o 1 1"),
            second_mask_rearrange=Rearrange("b o -> b o 1"),
        )
        x = torch.randn(B, N, F_NUM, D)
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, 0] = True  # Mask first object
        out = model(x, mask=mask)
        assert out.shape == (B, N, D)
        # Masked position should be zero
        assert (out[:, 0, :] == 0.0).all()

    def test_skip_second_mask(self) -> None:
        """When skip_second_mask=True, output is not re-masked."""
        _seed()
        seq = nn.Sequential(nn.Linear(D, D))
        model = MaskedSequential(seq=seq, skip_second_mask=True)
        x = torch.randn(B, N, D)
        mask = torch.zeros(B, N, D, dtype=torch.bool)
        mask[:, 0, :] = True  # Mask first object
        out = model(x, mask=mask)
        assert out.shape == (B, N, D)
        # First object's input was zeroed but output was NOT re-masked,
        # so the output contains bias terms from the linear layer (not necessarily zero)


# ===========================================================================
# Attention2DPoolingReduction.forward — pooling output shape
# ===========================================================================
class TestAttention2DPooling:
    def test_output_shape(self) -> None:
        _seed()
        model = Attention2DPoolingReduction(embedding_dim=D)
        # x: (B, O, F, E)
        x = torch.randn(B, N, F_NUM, D)
        out = model(x)
        # Output: (B, O, E)
        assert out.shape == (B, N, D), f"Expected ({B}, {N}, {D}), got {out.shape}"

    def test_with_object_mask(self) -> None:
        _seed()
        model = Attention2DPoolingReduction(embedding_dim=D)
        x = torch.randn(B, N, F_NUM, D)
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, -1] = True  # Mask last object
        out = model(x, object_mask=mask)
        assert out.shape == (B, N, D)
        # Masked objects should have attention weights set to -inf -> nan_to_num -> 0
        # so their contribution to the weighted sum is zero

    def test_all_masked(self) -> None:
        """When all objects are masked, nan_to_num should prevent NaN."""
        _seed()
        model = Attention2DPoolingReduction(embedding_dim=D)
        x = torch.randn(B, N, F_NUM, D)
        mask = torch.ones(B, N, dtype=torch.bool)  # All masked
        out = model(x, object_mask=mask)
        assert out.shape == (B, N, D)
        assert not torch.isnan(out).any(), "All-masked case produced NaN"

    def test_gradient_flows(self) -> None:
        _seed()
        model = Attention2DPoolingReduction(embedding_dim=D)
        x = torch.randn(B, N, F_NUM, D, requires_grad=True)
        out = model(x)
        out.sum().backward()
        assert x.grad is not None


# ===========================================================================
# Conv1dJaggedEmbedding — correct BN with masking
# ===========================================================================
class TestMaskedBN1dJaggedEmbedding:
    def test_output_shape(self) -> None:
        _seed()
        input_dim = F_NUM
        output_dim = D
        model = Conv1dJaggedEmbedding(input_dim, output_dim)
        model.train()
        x = torch.randn(B, N, input_dim)
        mask = torch.zeros(B, N, dtype=torch.bool)
        out = model(x, mask=mask)
        assert out.shape == (B, N, output_dim)

    def test_masked_positions_are_zeroed(self) -> None:
        _seed()
        input_dim = F_NUM
        output_dim = D
        model = Conv1dJaggedEmbedding(input_dim, output_dim)
        model.train()
        x = torch.randn(B, N, input_dim)
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, 0] = True  # Mask first object
        out = model(x, mask=mask)
        assert (out[:, 0, :] == 0.0).all(), "Masked position should be zeroed"

    def test_eval_mode(self) -> None:
        """Eval mode uses running statistics."""
        _seed()
        input_dim = F_NUM
        output_dim = D
        model = Conv1dJaggedEmbedding(input_dim, output_dim)

        # First do a forward pass in train mode to populate running stats
        model.train()
        x_train = torch.randn(B, N, input_dim)
        mask_train = torch.zeros(B, N, dtype=torch.bool)
        _ = model(x_train, mask=mask_train)

        # Then eval mode
        model.eval()
        x_eval = torch.randn(B, N, input_dim)
        mask_eval = torch.zeros(B, N, dtype=torch.bool)
        out = model(x_eval, mask=mask_eval)
        assert out.shape == (B, N, output_dim)
        assert not torch.isnan(out).any()

    def test_all_masked_no_nan(self) -> None:
        """All-masked batch should not produce NaN due to clamped denominator."""
        _seed()
        input_dim = F_NUM
        output_dim = D
        model = Conv1dJaggedEmbedding(input_dim, output_dim)
        model.train()
        x = torch.randn(B, N, input_dim)
        mask = torch.ones(B, N, dtype=torch.bool)  # All masked
        out = model(x, mask=mask)
        # Output should be all zeros since everything is masked
        assert (out == 0.0).all() or not torch.isnan(out).any()


# ===========================================================================
# Conv1dJaggedEmbedding — LayerNorm / RMSNorm / SetNorm variants
# ===========================================================================
class TestMaskedBN1dJaggedEmbeddingNormTypes:
    @pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm", "setnorm"])
    def test_output_shape(self, norm_type: str) -> None:
        _seed()
        model = Conv1dJaggedEmbedding(F_NUM, D, norm_type=norm_type)
        model.train()
        x = torch.randn(B, N, F_NUM)
        mask = torch.zeros(B, N, dtype=torch.bool)
        out = model(x, mask=mask)
        assert out.shape == (B, N, D)

    @pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm", "setnorm"])
    def test_masked_positions_are_zeroed(self, norm_type: str) -> None:
        _seed()
        model = Conv1dJaggedEmbedding(F_NUM, D, norm_type=norm_type)
        model.train()
        x = torch.randn(B, N, F_NUM)
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, 0] = True
        out = model(x, mask=mask)
        assert (out[:, 0, :] == 0.0).all(), "Masked position should be zeroed"

    @pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm", "setnorm"])
    def test_no_mask(self, norm_type: str) -> None:
        _seed()
        model = Conv1dJaggedEmbedding(F_NUM, D, norm_type=norm_type)
        model.eval()
        x = torch.randn(B, N, F_NUM)
        out = model(x, mask=None)
        assert out.shape == (B, N, D)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm", "setnorm"])
    def test_varlen_forward(self, norm_type: str) -> None:
        _seed()
        model = Conv1dJaggedEmbedding(F_NUM, D, norm_type=norm_type)
        model.eval()
        x = torch.randn(N, F_NUM)
        out = model.varlen_forward(x)
        assert out.shape == (N, D)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm", "setnorm"])
    def test_gradient_flow(self, norm_type: str) -> None:
        _seed()
        model = Conv1dJaggedEmbedding(F_NUM, D, norm_type=norm_type)
        model.train()
        x = torch.randn(B, N, F_NUM, requires_grad=True)
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, -1] = True
        out = model(x, mask=mask)
        out.sum().backward()
        assert x.grad is not None

    def test_invalid_norm_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported normalization type"):
            Conv1dJaggedEmbedding(F_NUM, D, norm_type="invalid")

    @pytest.mark.parametrize("norm_type", ["batchnorm", "layernorm", "rmsnorm", "setnorm"])
    def test_masked_does_not_affect_valid(self, norm_type: str) -> None:
        """Changing masked object values should not affect valid object outputs."""
        _seed()
        model = Conv1dJaggedEmbedding(F_NUM, D, norm_type=norm_type)
        model.eval()

        x1 = torch.randn(B, N, F_NUM)
        mask = torch.zeros(B, N, dtype=torch.bool)
        mask[:, -1] = True

        x2 = x1.clone()
        x2[:, -1, :] = 999.0  # change masked object

        out1 = model(x1, mask=mask)
        out2 = model(x2, mask=mask)

        # valid positions (0..N-2) should be identical
        assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-5)


# ===========================================================================
# JaggedPreprocessor.forward — full pipeline smoke test
# ===========================================================================
class TestJaggedPreprocessor:
    def test_smoke_mean_reduction(self) -> None:
        _seed()
        num_obj = 2
        num_numer = 3
        num_categ = 1
        max_obj = N

        args = _make_preprocessor_args(num_objects=num_obj, num_numer=num_numer, num_categ=num_categ, reduction="mean")
        model = JaggedPreprocessor(**args)
        model.train()

        inputs = _make_preprocessor_inputs(
            batch=B,
            max_obj=max_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            num_objects=num_obj,
        )
        x_jagged, x_masks = model(inputs)

        total_objects = num_obj * max_obj
        assert x_jagged.shape == (B, total_objects, D), f"Expected ({B}, {total_objects}, {D}), got {x_jagged.shape}"
        assert x_masks.shape == (B, total_objects), f"Expected ({B}, {total_objects}), got {x_masks.shape}"
        assert x_masks.dtype == torch.bool

    def test_smoke_reshape_reduction(self) -> None:
        _seed()
        num_obj = 2
        num_numer = 3
        num_categ = 1
        max_obj = N

        args = _make_preprocessor_args(
            num_objects=num_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            reduction="reshape",
        )
        model = JaggedPreprocessor(**args)
        model.train()

        inputs = _make_preprocessor_inputs(
            batch=B,
            max_obj=max_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            num_objects=num_obj,
        )
        x_jagged, x_masks = model(inputs)

        total_objects = num_obj * max_obj
        assert x_jagged.shape == (B, total_objects, D)
        assert x_masks.shape == (B, total_objects)

    def test_smoke_attn_reduction(self) -> None:
        _seed()
        num_obj = 2
        num_numer = 3
        num_categ = 1
        max_obj = N

        args = _make_preprocessor_args(num_objects=num_obj, num_numer=num_numer, num_categ=num_categ, reduction="attn")
        model = JaggedPreprocessor(**args)
        model.train()

        inputs = _make_preprocessor_inputs(
            batch=B,
            max_obj=max_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            num_objects=num_obj,
        )
        x_jagged, x_masks = model(inputs)
        total_objects = num_obj * max_obj
        assert x_jagged.shape == (B, total_objects, D)

    def test_smoke_conv1d_reduction(self) -> None:
        _seed()
        num_obj = 2
        num_numer = 3
        num_categ = 1
        max_obj = N

        args = _make_preprocessor_args(
            num_objects=num_obj,
            num_numer=num_numer,
            num_categ=num_categ,
        )
        # conv1d_embedding overrides reduction
        import dataclasses as _dc

        args["config"] = _dc.replace(args["config"], conv1d_embedding=True)
        model = JaggedPreprocessor(**args)
        model.train()

        inputs = _make_preprocessor_inputs(
            batch=B,
            max_obj=max_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            num_objects=num_obj,
        )
        x_jagged, x_masks = model(inputs)
        total_objects = num_obj * max_obj
        assert x_jagged.shape == (B, total_objects, D)

    def test_padding_detection(self) -> None:
        """Objects that are fully padded should be masked."""
        _seed()
        num_obj = 1
        num_numer = 3
        num_categ = 0
        max_obj = N
        pad_val = 0.0

        args = _make_preprocessor_args(num_objects=num_obj, num_numer=num_numer, num_categ=num_categ, reduction="mean")
        model = JaggedPreprocessor(**args)
        model.eval()

        # Create input where last 2 objects are fully padded
        x = torch.randn(B, max_obj, num_numer)
        x[:, -2:, :] = pad_val

        x_jagged, x_masks = model([x])

        # Last 2 positions should be masked (True = padded)
        assert x_masks[:, -2:].all(), "Fully padded objects should be masked"
        # First 3 should be valid (False)
        assert not x_masks[:, :3].any(), "Non-padded objects should not be masked"

    def test_no_nans(self) -> None:
        _seed()
        args = _make_preprocessor_args(num_objects=2, num_numer=3, num_categ=1, reduction="mean")
        model = JaggedPreprocessor(**args)
        model.eval()
        inputs = _make_preprocessor_inputs(batch=B, max_obj=N, num_numer=3, num_categ=1, num_objects=2)
        x_jagged, _ = model(inputs)
        assert not torch.isnan(x_jagged).any(), "Output contains NaN"

    def test_post_embeddings(self) -> None:
        """Test that post_embeddings_dct applies LayerNorm + activation."""
        _seed()
        args = _make_preprocessor_args(num_objects=1, num_numer=3, num_categ=0, reduction="mean")
        import dataclasses

        args["config"] = dataclasses.replace(
            args["config"], post_embeddings=PostEmbeddingsConfig(norm_type="LayerNorm", act="GELU")
        )
        model = JaggedPreprocessor(**args)
        model.train()
        inputs = _make_preprocessor_inputs(batch=B, max_obj=N, num_numer=3, num_categ=0, num_objects=1)
        x_jagged, x_masks = model(inputs)
        assert x_jagged.shape == (B, N, D)


# ===========================================================================
# JaggedPreprocessor with type_tensors — type-field masking path
# ===========================================================================
class TestTypeFieldMasking:
    def test_type_masking_basic(self) -> None:
        """Passing type_tensors should change which objects are masked."""
        _seed()
        num_obj = 1
        num_numer = 3
        num_categ = 0
        max_obj = N

        valid_type_values = {"obj0": [1, 2, 3]}
        args = _make_preprocessor_args(
            num_objects=num_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            reduction="mean",
            valid_type_values=valid_type_values,
        )
        model = JaggedPreprocessor(**args)
        model.eval()

        x = torch.randn(B, max_obj, num_numer)
        # Type tensor: objects 0,1 have valid type (1), objects 2,3,4 have invalid type (99)
        type_t = torch.zeros(B, max_obj)
        type_t[:, :2] = 1.0
        type_t[:, 2:] = 99.0

        x_jagged, x_masks = model([x], type_tensors=[type_t])
        assert x_masks.shape == (B, max_obj)
        # First 2 objects should be valid (False), rest masked (True)
        assert not x_masks[:, :2].any(), "Valid-type objects should not be masked"
        assert x_masks[:, 2:].all(), "Invalid-type objects should be masked"

    def test_type_masking_differs_from_padding(self) -> None:
        """Type-based masking can differ from padding-based masking."""
        _seed()
        num_obj = 1
        num_numer = 3
        num_categ = 0
        max_obj = N

        valid_type_values = {"obj0": [1, 2]}
        args = _make_preprocessor_args(
            num_objects=num_obj,
            num_numer=num_numer,
            num_categ=num_categ,
            reduction="mean",
            valid_type_values=valid_type_values,
        )
        model = JaggedPreprocessor(**args)
        model.eval()

        # Non-zero features (so padding detection would mark them as valid),
        # but type tensor says they're invalid
        x = torch.randn(B, max_obj, num_numer) + 5.0  # Ensure non-zero
        type_t = torch.zeros(B, max_obj)
        type_t[:, 0] = 1.0  # Valid type
        type_t[:, 1:] = 99.0  # Invalid type

        x_jagged_typed, masks_typed = model([x], type_tensors=[type_t])

        # Without type tensors (uses padding fallback)
        x_jagged_pad, masks_pad = model([x], type_tensors=None)

        # Padding-based: all objects have non-zero features, so none masked
        assert not masks_pad.any(), "Non-zero features should not be padding-masked"
        # Type-based: only first object is valid
        assert masks_typed[:, 1:].all(), "Invalid-type objects should be type-masked"
        # So masks differ
        assert not torch.equal(masks_typed, masks_pad), "Type masking should differ from padding masking"

    def test_missing_valid_types_raises(self) -> None:
        """If valid_type_values misses an object name, constructor should raise."""
        _seed()
        # obj0 and obj1 are the expected names; only provide obj0
        args = _make_preprocessor_args(
            num_objects=2,
            num_numer=3,
            num_categ=0,
            valid_type_values={"obj0": [1, 2]},  # obj1 missing
        )
        with pytest.raises(ValueError, match="Missing/empty entries"):
            JaggedPreprocessor(**args)

    def test_type_masking_flag_stored(self) -> None:
        """Verify use_type_field_masking flag is set correctly."""
        _seed()
        # Without valid_type_values
        args_no_type = _make_preprocessor_args(
            num_objects=1,
            num_numer=3,
            num_categ=0,
            valid_type_values=None,
        )
        model_no_type = JaggedPreprocessor(**args_no_type)
        assert model_no_type.use_type_field_masking is False

        # With valid_type_values
        args_type = _make_preprocessor_args(
            num_objects=1,
            num_numer=3,
            num_categ=0,
            valid_type_values={"obj0": [1, 2, 3]},
        )
        model_type = JaggedPreprocessor(**args_type)
        assert model_type.use_type_field_masking is True
