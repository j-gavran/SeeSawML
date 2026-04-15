import torch
from einops import rearrange
from torch import nn

from seesawml.models.transformers.attention import Attention
from seesawml.models.transformers.ff_blocks import select_ff_block
from seesawml.models.transformers.norms import select_norm


class _JaggedMixerLayer(nn.Module):
    """Single mixer layer: token-mixing (across F) + channel-mixing (across E)."""

    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        feature_hidden: int,
        channel_hidden: int,
        norm_type: str,
        dropout: float,
    ) -> None:
        super().__init__()

        # token-mixing: transpose to (B, O, E, F), MLP over F, transpose back
        self.norm1, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})
        self.feature_mlp = nn.Sequential(
            nn.Linear(num_features, feature_hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(feature_hidden, num_features),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        # channel-mixing: MLP over E
        self.norm2, _ = select_norm(norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})
        self.channel_mlp = nn.Sequential(
            nn.Linear(embedding_dim, channel_hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(channel_hidden, embedding_dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor, object_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, O, F, E)

        # token-mixing (feature dimension)
        residual = x
        x = self.norm1(x)  # norm over E
        # transpose to (B, O, E, F), mix features, transpose back
        x = rearrange(x, "b o f e -> b o e f")
        x = self.feature_mlp(x)
        x = rearrange(x, "b o e f -> b o f e")
        x = residual + x

        # channel-mixing (embedding dimension)
        residual = x
        x = self.norm2(x)  # norm over E
        x = self.channel_mlp(x)
        x = residual + x

        # zero out padded objects
        if object_mask is not None:
            mask = rearrange(object_mask, "b o -> b o 1 1")
            x = x.masked_fill(mask, 0.0)

        return x


class JaggedMLPMixer(nn.Module):
    """MLP-Mixer block for intra-object feature interactions.

    Operates on (B, O, F, E) tensors, mixing across the feature dimension (F)
    and the embedding/channel dimension (E) in alternating sub-layers with
    pre-norm residual connections.

    Insert between embedding and pooling reduction
    to let features interact before the pooling bottleneck.

    Parameters
    ----------
    num_features : int
        Number of features F (sequence length for token-mixing).
    embedding_dim : int
        Embedding dimension E (channel dimension).
    num_layers : int
        Number of mixer layers (each = one token-mix + one channel-mix).
    feature_expansion : float
        Hidden-dim expansion factor for the feature-mixing MLP.
    channel_expansion : float
        Hidden-dim expansion factor for the channel-mixing MLP.
    norm_type : str
        Normalization type: "RMSNorm" or "LayerNorm".
    dropout : float
        Dropout probability applied inside each MLP.
    """

    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        num_layers: int = 1,
        feature_expansion: float = 2.0,
        channel_expansion: float = 2.0,
        norm_type: str = "RMSNorm",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        feature_hidden = int(num_features * feature_expansion)
        channel_hidden = int(embedding_dim * channel_expansion)

        layers: list[nn.Module] = []
        for _ in range(num_layers):
            layers.append(
                _JaggedMixerLayer(
                    num_features=num_features,
                    embedding_dim=embedding_dim,
                    feature_hidden=feature_hidden,
                    channel_hidden=channel_hidden,
                    norm_type=norm_type,
                    dropout=dropout,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, object_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape (B, O, F, E).
        object_mask : torch.Tensor | None
            Boolean mask (B, O) where True = padded/invalid.

        Returns
        -------
        torch.Tensor
            Shape (B, O, F, E) with feature interactions mixed in.
        """
        for layer in self.layers:
            x = layer(x, object_mask)
        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward for variable-length (no padding) input.

        Parameters
        ----------
        x : torch.Tensor
            Shape (N, F, E) where N is the total number of tokens.

        Returns
        -------
        torch.Tensor
            Shape (N, F, E).
        """
        # add dummy batch+object dims -> (1, N, F, E), process, squeeze back
        x = x.unsqueeze(0)
        for layer in self.layers:
            x = layer(x, None)
        return x.squeeze(0)


class _JaggedTransformerLayer(nn.Module):
    """Single intra-object transformer layer: self-attention over F + FFN over E.

    Uses the project's Attention and FF blocks for consistency with the
    main transformer stack.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        channel_expansion: float,
        norm_type: str,
        dropout: float,
        ff_block_variant: str = "SwiGLU",
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        dim_head = embedding_dim // num_heads

        self.attn = Attention(
            dim=embedding_dim,
            heads=num_heads,
            dim_head=dim_head,
            dropout=dropout,
            pre_norm=True,
            norm_type=norm_type,
            sdp_backend=sdp_backend,
        )

        self.ff = select_ff_block(
            ff_block_variant,
            embedding_dim,
            mult=channel_expansion,
            dropout=dropout,
            norm_type=norm_type,
            output_dropout=False,
        )

    def forward(self, x: torch.Tensor, object_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, O, F, E)
        b, o, _, _ = x.shape

        # zero padded objects before attention to avoid processing garbage
        if object_mask is not None:
            x = x.masked_fill(rearrange(object_mask, "b o -> b o 1 1"), 0.0)

        # merge batch and object dims: (B*O, F, E)
        x = rearrange(x, "b o f e -> (b o) f e")

        # self-attention over features + residual
        x = x + self.attn(x)

        # FFN + residual
        x = x + self.ff(x)

        # restore shape: (B, O, F, E)
        x = rearrange(x, "(b o) f e -> b o f e", b=b, o=o)

        # zero out padded objects
        if object_mask is not None:
            mask = rearrange(object_mask, "b o -> b o 1 1")
            x = x.masked_fill(mask, 0.0)

        return x


class JaggedIntraObjectTransformer(nn.Module):
    """Intra-object self-attention for feature interactions.

    Treats the F feature embeddings within each object as a sequence and
    applies standard transformer self-attention, allowing dynamic,
    input-dependent feature mixing.

    Parameters
    ----------
    embedding_dim : int
        Embedding dimension E.
    num_layers : int
        Number of transformer layers.
    num_heads : int
        Number of attention heads.
    channel_expansion : float
        Hidden-dim expansion factor for the FFN.
    norm_type : str
        Normalization type: "RMSNorm" or "LayerNorm".
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_layers: int = 1,
        num_heads: int = 4,
        channel_expansion: float = 2.0,
        norm_type: str = "RMSNorm",
        dropout: float = 0.1,
        ff_block_variant: str = "SwiGLU",
        sdp_backend: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})")

        layers: list[nn.Module] = []
        for _ in range(num_layers):
            layers.append(
                _JaggedTransformerLayer(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    channel_expansion=channel_expansion,
                    norm_type=norm_type,
                    dropout=dropout,
                    ff_block_variant=ff_block_variant,
                    sdp_backend=sdp_backend,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, object_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape (B, O, F, E).
        object_mask : torch.Tensor | None
            Boolean mask (B, O) where True = padded/invalid.

        Returns
        -------
        torch.Tensor
            Shape (B, O, F, E).
        """
        for layer in self.layers:
            x = layer(x, object_mask)
        return x

    def varlen_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward for variable-length (no padding) input.

        Parameters
        ----------
        x : torch.Tensor
            Shape (N, F, E).

        Returns
        -------
        torch.Tensor
            Shape (N, F, E).
        """
        x = x.unsqueeze(0)
        for layer in self.layers:
            x = layer(x, None)
        return x.squeeze(0)
