from typing import Any

import torch
from einops import rearrange
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.transformers.attention import CrossAttention


class FeedForwardLayer(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_out: int,
        act: str | None,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
        pre_act: bool = False,
        act_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if act_kwargs is None:
            act_kwargs = {}

        self.layers = nn.ModuleList()

        if pre_act:
            if use_batchnorm:
                self.layers.append(nn.BatchNorm1d(n_in))

            self.layers.append(get_activation(act, **act_kwargs))
            self.layers.append(nn.Linear(n_in, n_out))

            if dropout > 0.0:
                self.layers.append(nn.Dropout(dropout))
        else:
            self.layers.append(nn.Linear(n_in, n_out))

            if dropout > 0.0:
                self.layers.append(nn.Dropout(dropout))

            if use_batchnorm:
                self.layers.append(nn.BatchNorm1d(n_out))

            self.layers.append(get_activation(act, **act_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResidualFeedForwardLayer(nn.Module):
    def __init__(
        self,
        layers_dim: list[int],
        act: str | None,
        use_batchnorm: bool = True,
        dropout: float = 0.0,
        **act_kwargs: Any,
    ) -> None:
        super().__init__()

        self.layers = nn.ModuleList()

        for i in range(len(layers_dim) - 1):
            _n_in, _n_out = layers_dim[i], layers_dim[i + 1]

            layer = FeedForwardLayer(
                n_in=_n_in,
                n_out=_n_out,
                act=act,
                use_batchnorm=use_batchnorm,
                dropout=0.0,
                pre_act=True,
                **act_kwargs,
            )
            self.layers.add_module(f"layer{i}", layer)

            if i < len(layers_dim) - 2 and dropout > 0.0:
                self.layers.add_module(f"dropout{i}", nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        for layer in self.layers:
            x = layer(x)
        return x + z


class FeatureWiseLinear(nn.Module):
    def __init__(self, n_features: int, n_out: int, feature_idx: int = 1, bias: bool = True) -> None:
        """Layer that applies a separate linear transformation to each feature independently.

        Parameters
        ----------
        n_features : int
            Number of features to transform.
        n_out : int
            Output dimension for each feature.
        feature_idx : int, optional
            Index of the feature dimension in the input tensor, by default 1.
        bias : bool, optional
            Whether to include a bias term in the linear transformations, by default True.
        """
        super().__init__()
        self.feature_idx = feature_idx
        self.n_features = n_features

        self.linear_layers = nn.ModuleList([nn.Linear(1, n_out, bias=bias) for _ in range(n_features)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_split = torch.unbind(x, dim=self.feature_idx)

        x_lin = [self.linear_layers[i](x_split[i].unsqueeze(-1)) for i in range(self.n_features)]

        return torch.stack(x_lin, dim=self.feature_idx)


class MeanPoolingLayer(nn.Module):
    def __init__(self, dim: int, keepdim: bool = False) -> None:
        """Mean pooling layer.

        Parameters
        ----------
        dim : int | None, optional
            Dimension along which to compute the mean, by default None.
        keepdim : bool, optional
            Whether to keep the dimension after reduction, by default False.

        Note
        ----
        If a mask is provided during the forward pass, the mean is computed only over the valid elements.

        """
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return torch.mean(x, dim=self.dim, keepdim=self.keepdim)

        x = x.masked_fill(mask, 0.0)
        valid = (~mask).sum(dim=self.dim, keepdim=True).clamp(min=1)
        x = x.sum(dim=self.dim, keepdim=True) / valid

        return x.squeeze(self.dim) if not self.keepdim else x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward for varlen (no padding, no batch dim). Reduces dim-1 vs padded dim."""
        return torch.mean(x, dim=self.dim - 1, keepdim=self.keepdim)


class FlatJaggedModelFuser(nn.Module):
    _VALID_MODES = {"add", "cat", "learn", "gate", "attn"}

    def __init__(self, fuse_mode: str, output_dim: int | None, fuse_kwargs: dict[str, Any] | None = None) -> None:
        """Fusing layer to combine flat and jagged inputs coming from a flat model and a jagged model.

        Parameters
        ----------
        fuse_mode : str
            Mode of fusion. Options are 'add', 'cat' (recommended), 'learn', 'gate', 'attn' (experimental).
        output_dim : int | None
            Expected output dimension. If None, will be 1.
        fuse_kwargs : dict[str, Any] | None, optional
            Additional keyword arguments for specific fusion modes, by default None.

        Note
        ----
        Should be used at the end of a model combining flat and jagged inputs.

        """
        super().__init__()
        if fuse_mode not in self._VALID_MODES:
            raise ValueError(f"Invalid fuse_mode '{fuse_mode}'. Valid options: {sorted(self._VALID_MODES)}")

        if output_dim is None:
            output_dim = 1

        if fuse_kwargs is None:
            fuse_kwargs = {}

        self.fuse_add = fuse_mode == "add"
        self.fuse_cat = fuse_mode == "cat"
        self.fuse_learn = fuse_mode == "learn"
        self.fuse_gate = fuse_mode == "gate"
        self.fuse_attn = fuse_mode == "attn"

        if self.fuse_cat:
            self.cat_model = nn.Linear(2 * output_dim, output_dim)

        if self.fuse_learn:
            self.alpha_param = nn.Parameter(torch.tensor(0.5), requires_grad=True)

        if self.fuse_gate:
            self.gate = nn.Sequential(nn.Linear(2 * output_dim, output_dim), nn.Sigmoid())

        if self.fuse_attn:
            embedding_dim = fuse_kwargs.get("embedding_dim", 64)

            self.flat_proj = nn.Linear(output_dim, embedding_dim)
            self.jagged_proj = nn.Linear(output_dim, embedding_dim)

            self.attn_layer = CrossAttention(
                dim=embedding_dim,
                heads=fuse_kwargs.get("heads", 4),
                dim_head=fuse_kwargs.get("dim_head", 16),
                attn_dropout=fuse_kwargs.get("dropout", 0.1),
                normalize_q=True,
                dim_out=output_dim,
                sdp_backend=fuse_kwargs.get("sdp_backend", None),
            )

    def forward(self, flat_x: torch.Tensor, jagged_x: torch.Tensor) -> torch.Tensor:
        if self.fuse_add:
            return flat_x + jagged_x
        elif self.fuse_cat:
            return self.cat_model(torch.cat([flat_x, jagged_x], dim=-1))
        elif self.fuse_learn:
            alpha = torch.sigmoid(self.alpha_param)
            return alpha * flat_x + (1 - alpha) * jagged_x
        elif self.fuse_gate:
            gate_score = self.gate(torch.cat([flat_x, jagged_x], dim=-1))
            return gate_score * flat_x + (1 - gate_score) * jagged_x
        elif self.fuse_attn:
            flat_x_proj = self.flat_proj(flat_x).unsqueeze(1)
            jagged_x_proj = self.jagged_proj(jagged_x).unsqueeze(1)

            attn = self.attn_layer(jagged_x_proj, flat_x_proj)
            return attn.squeeze(1)
        else:
            raise RuntimeError("Fuse mode not recognized (this should not happen — check _VALID_MODES)")


class FlatJaggedEmbeddingsFuser(nn.Module):
    _VALID_MODES = {"add", "cat_proj", "learn", "gate", "attn", "res_attn"}

    def __init__(
        self,
        fuse_mode: str,
        output_dim: int,
        fuse_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Fusing layer to combine flat and jagged inputs coming from flat embeddings and jagged embeddings.

        Parameters
        ----------
        fuse_mode : str
            Mode of fusion. Options are 'add', 'cat_proj', 'learn', 'gate',
            'attn' (experimental), 'res_attn' (experimental).
        output_dim : int
            Expected output dimension.
        fuse_kwargs : dict[str, Any] | None, optional
            Additional keyword arguments for specific fusion modes, by default None.

        Note
        ----
        Should be used at the end of a model combining flat and jagged inputs.

        """
        super().__init__()

        if fuse_mode not in self._VALID_MODES:
            raise ValueError(f"Invalid fuse_mode '{fuse_mode}'. Valid options: {sorted(self._VALID_MODES)}")

        self.fuse_mode = fuse_mode

        if fuse_kwargs is None:
            fuse_kwargs = {}

        # For cat_proj/gate modes: flat_dim may differ from output_dim (jagged_dim)
        flat_dim = fuse_kwargs.get("flat_dim", output_dim)

        # Project flat_x to output_dim when dimensions differ (e.g. conv1d/conv2d reduction)
        self.flat_proj = nn.Linear(flat_dim, output_dim) if flat_dim != output_dim else None

        if fuse_mode == "cat_proj":
            self.cat_project = nn.Linear(output_dim + output_dim, output_dim)

        if fuse_mode == "learn":
            self.alpha_param = nn.Parameter(torch.tensor(0.5), requires_grad=True)

        if fuse_mode == "gate":
            self.gate = nn.Sequential(nn.Linear(output_dim + output_dim, output_dim), nn.Sigmoid())

        if fuse_mode in ("attn", "res_attn"):
            self.attn_layer = CrossAttention(
                dim=output_dim,
                heads=fuse_kwargs.get("heads", 4),
                dim_head=fuse_kwargs.get("dim_head", 16),
                attn_dropout=fuse_kwargs.get("dropout", 0.1),
                normalize_q=True,
                dim_out=output_dim,
                sdp_backend=fuse_kwargs.get("sdp_backend", None),
            )

    def forward(self, flat_x: torch.Tensor, jagged_x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        mode = self.fuse_mode

        if mode not in ("attn", "res_attn"):
            flat_x = rearrange(flat_x, "b e -> b 1 e")

        if self.flat_proj is not None:
            flat_x = self.flat_proj(flat_x)

        if mode == "add":
            fused = flat_x + jagged_x
        elif mode == "cat_proj":
            flat_x_expanded = flat_x.expand(-1, jagged_x.shape[1], -1)
            fused = self.cat_project(torch.cat([flat_x_expanded, jagged_x], dim=-1))
        elif mode == "learn":
            alpha = torch.sigmoid(self.alpha_param)
            fused = alpha * flat_x + (1 - alpha) * jagged_x
        elif mode == "gate":
            flat_x_expanded = flat_x.expand(-1, jagged_x.shape[1], -1)
            gate_score = self.gate(torch.cat([flat_x_expanded, jagged_x], dim=-1))
            fused = gate_score * flat_x + (1 - gate_score) * jagged_x
        elif mode == "attn":
            fused = self.attn_layer(jagged_x, context=flat_x)
        elif mode == "res_attn":
            attn_out = self.attn_layer(jagged_x, context=flat_x)
            fused = jagged_x + attn_out
        else:
            raise RuntimeError(f"Fuse mode '{mode}' not recognized")

        if mask is not None:
            mask = rearrange(mask, "b o -> b o 1")
            fused = fused.masked_fill(mask, 0.0)

        return fused

    def varlen_forward(self, flat_x: torch.Tensor, jagged_x: torch.Tensor, culens: torch.Tensor) -> torch.Tensor:
        mode = self.fuse_mode

        if self.flat_proj is not None:
            flat_x = self.flat_proj(flat_x)

        # flat_x: [batch, embed_dim] -> repeat each event's embedding for all its particles
        # culens: [batch+1] cumulative sequence lengths
        seq_lens = culens[1:] - culens[:-1]
        flat_x_expanded = torch.repeat_interleave(flat_x, seq_lens, dim=0)

        if mode == "add":
            fused = flat_x_expanded + jagged_x
        elif mode == "cat_proj":
            fused = self.cat_project(torch.cat([flat_x_expanded, jagged_x], dim=-1))
        elif mode == "learn":
            alpha = torch.sigmoid(self.alpha_param)
            fused = alpha * flat_x_expanded + (1 - alpha) * jagged_x
        elif mode == "gate":
            gate_score = self.gate(torch.cat([flat_x_expanded, jagged_x], dim=-1))
            fused = gate_score * flat_x_expanded + (1 - gate_score) * jagged_x
        else:
            raise NotImplementedError(f"Varlen forward not implemented for fuse mode '{mode}'")

        return fused


class VarlenCLS(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_seqs = len(cu_seqlens) - 1
        total_new = x.shape[0] + num_seqs

        # new cu_seqlens: each seq grows by 1
        new_cu_seqlens = cu_seqlens + torch.arange(num_seqs + 1, device=x.device, dtype=cu_seqlens.dtype)

        # CLS positions: start of each new sequence
        cls_indices = new_cu_seqlens[:-1]  # (num_seqs,)

        # event positions: everything else
        mask = torch.ones(total_new, dtype=torch.bool, device=x.device)
        mask[cls_indices] = False
        event_indices = mask.nonzero(as_tuple=True)[0]

        # scatter into output
        out = x.new_zeros(total_new, x.size(-1))
        out[cls_indices] = self.cls_token.to(dtype=out.dtype).expand(num_seqs, -1)
        out[event_indices] = x  # [CLS, p1, p2, ..., CLS, p1, ...]

        return out, new_cu_seqlens
