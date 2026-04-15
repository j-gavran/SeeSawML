import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from seesawml.models.masked_batchnorm import MaskedBatchNorm1d
from seesawml.models.transformers.norms import select_norm


class FlatAttentionPoolingReduction(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int | None = None,
        norm_type: str = "RMSNorm",
        dropout: float = 0.1,
        residual: str = "none",
        learnable_residual_scale: bool = True,
        init_residual_scale: float = 1.0,
    ) -> None:
        super().__init__()

        hidden_dim = hidden_dim or embedding_dim

        self.use_dropout = dropout > 0.0
        self.residual = residual
        self.use_residual = residual != "none"

        if residual not in {"none", "mean", "sum"}:
            raise ValueError(f"Invalid residual type: {residual}")

        self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

        self.score = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        if self.use_dropout:
            self.dropout = nn.Dropout(dropout)

        if self.use_residual:
            if learnable_residual_scale:
                self.res_scale = nn.Parameter(torch.tensor(init_residual_scale))
            else:
                self.register_buffer("res_scale", torch.tensor(init_residual_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (b, f, e)
        x_in = x

        x = self.norm(x)

        scores = self.score(x)  # (b, f, 1)
        weights = torch.softmax(scores, dim=1)  # softmax over features

        if self.use_dropout:
            x_weighted = self.dropout(x)
        else:
            x_weighted = x

        pooled = (weights * x_weighted).sum(dim=1)  # (b, e)

        if self.use_residual:
            if self.residual == "mean":
                res = x_in.mean(dim=1)
            else:
                res = x_in.sum(dim=1)

            pooled = pooled + self.res_scale * res

        return pooled


class MaskedSequential(nn.Module):
    def __init__(
        self,
        seq: nn.Sequential,
        first_mask_rearrange: Rearrange | None = None,
        second_mask_rearrange: Rearrange | None = None,
        skip_second_mask: bool = False,
    ) -> None:
        super().__init__()
        self.seq = seq
        self.first_mask_rearrange = first_mask_rearrange
        self.second_mask_rearrange = second_mask_rearrange
        self.skip_second_mask = skip_second_mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            x = self.seq(x)
            return x

        if self.first_mask_rearrange is not None:
            first_mask = self.first_mask_rearrange(mask)
        else:
            first_mask = mask

        x = x.masked_fill(first_mask, 0.0)

        x = self.seq(x)

        if self.skip_second_mask:
            return x

        if self.second_mask_rearrange is not None:
            second_mask = self.second_mask_rearrange(mask)
        else:
            second_mask = first_mask

        x = x.masked_fill(second_mask, 0.0)

        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seq(x.unsqueeze(0)).squeeze(0)


class JaggedAttentionPoolingReduction(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int | None = None,
        norm_type: str = "RMSNorm",
        dropout: float = 0.1,
        residual: str = "none",
        learnable_residual_scale: bool = True,
        init_residual_scale: float = 1.0,
    ) -> None:
        super().__init__()

        hidden_dim = hidden_dim or embedding_dim

        self.use_dropout = dropout > 0.0
        self.residual = residual
        self.use_residual = residual != "none"

        if residual not in {"none", "mean", "sum"}:
            raise ValueError(f"Invalid residual type: {residual}")

        self.norm, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})

        self.score = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        if self.use_dropout:
            self.dropout = nn.Dropout(dropout)

        if self.use_residual:
            if learnable_residual_scale:
                self.res_scale = nn.Parameter(torch.tensor(init_residual_scale))
            else:
                self.register_buffer("res_scale", torch.tensor(init_residual_scale))

    def _compute_residual(self, x: torch.Tensor, object_mask: torch.Tensor | None) -> torch.Tensor | None:
        if not self.use_residual:
            return None

        if object_mask is not None:
            mask = rearrange(object_mask, "b o -> b o 1 1")
            x = x.masked_fill(mask, 0.0)

        if self.residual == "mean":
            return x.mean(dim=2)
        else:
            return x.sum(dim=2)

    def forward(self, x: torch.Tensor, object_mask: torch.Tensor | None = None) -> torch.Tensor:
        # preserve pre-norm signal for residual
        x_in = x

        x = self.norm(x)

        # gated attention
        scores = self.score(x)  # (b, o, f, 1)

        if object_mask is not None:
            mask = rearrange(object_mask, "b o -> b o 1 1")
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        weights = torch.softmax(scores, dim=2)

        # weighted pooling (dropout on values, not weights)
        if self.use_dropout:
            x_weighted = self.dropout(x)
        else:
            x_weighted = x

        pooled = (weights * x_weighted).sum(dim=2)  # (b, o, e)

        # residual (pre-norm)
        res = self._compute_residual(x_in, object_mask)

        if res is not None:
            pooled = pooled + self.res_scale * res

        # zero padded objects to prevent NaN from softmax of masked-out scores
        if object_mask is not None:
            pooled = pooled.masked_fill(rearrange(object_mask, "b o -> b o 1"), 0.0)

        return pooled

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x

        x = self.norm(x)

        scores = self.score(x)  # (n_tokens, f, 1)
        weights = torch.softmax(scores, dim=1)

        if self.use_dropout:
            x_weighted = self.dropout(x)
        else:
            x_weighted = x

        pooled = (weights * x_weighted).sum(dim=1)  # (n_tokens, e)

        if self.use_residual:
            if self.residual == "mean":
                res = x_in.mean(dim=1)
            else:
                res = x_in.sum(dim=1)

            pooled = pooled + self.res_scale * res

        return pooled


class Conv1dJaggedEmbedding(nn.Module):
    VALID_NORM_TYPES = {"batchnorm", "layernorm", "rmsnorm", "setnorm"}

    def __init__(self, input_dim: int, output_dim: int, norm_type: str = "rmsnorm") -> None:
        super().__init__()
        norm_type = norm_type.lower()

        self.norm: nn.Module

        if norm_type == "batchnorm":
            self.norm = MaskedBatchNorm1d(input_dim)
        else:
            self.norm, _ = select_norm(norm_type, input_dim)

        self.norm_type = norm_type
        self.input_rearrange = Rearrange("b o f -> b f o")

        self.seq = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=output_dim, kernel_size=1),
            Rearrange("b e o -> b o e"),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.norm_type == "batchnorm":
            x = self.input_rearrange(x)

            if mask is not None:
                x_mask = rearrange(mask, "b o -> b o 1")
                bn_mask = (~rearrange(mask, "b o -> b 1 o")).to(dtype=x.dtype)

                x = x.masked_fill(rearrange(mask, "b o -> b 1 o"), 0.0)
                x = self.norm(x, bn_mask)
                x = self.seq(x)
                x = x.masked_fill(x_mask, 0.0)
            else:
                x = self.norm(x, None)
                x = self.seq(x)
        elif self.norm_type == "setnorm":
            # SetNorm expects (b, o, f) and mask with True=valid (inverted from ours)
            valid_mask = ~mask if mask is not None else None
            x = self.norm(x, mask=valid_mask)  # (b, o, f)
            x = self.input_rearrange(x)  # (b, f, o)
            x = self.seq(x)

            if mask is not None:
                x = x.masked_fill(rearrange(mask, "b o -> b o 1"), 0.0)
        else:
            # LayerNorm / RMSNorm: normalizes over feature dim independently per token
            # padded objects don't affect valid ones — only mask the output
            x = self.norm(x)  # (b, o, f) — normalizes over f
            x = self.input_rearrange(x)  # (b, f, o)
            x = self.seq(x)

            if mask is not None:
                x = x.masked_fill(rearrange(mask, "b o -> b o 1"), 0.0)

        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x.unsqueeze(0), mask=None).squeeze(0)
