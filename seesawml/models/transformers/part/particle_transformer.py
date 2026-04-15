import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from einops import rearrange
from f9columnar.ml.nn_scalers import NNDatasetScaler
from torch import nn

from seesawml.models.activations import get_activation
from seesawml.models.jagged_preprocessor import JaggedPreprocessor
from seesawml.models.layers import FlatJaggedEmbeddingsFuser, FlatJaggedModelFuser, VarlenCLS
from seesawml.models.transformers.attention import (
    AttentionBlock,
    VarlenAttentionBlock,
    build_adjacency_attention_mask,
)
from seesawml.models.transformers.attention_config import AttentionEncoderConfig
from seesawml.models.transformers.norms import select_norm
from seesawml.models.transformers.part.config import METConfig, ParticleAttentionConfig, ParticleFeatureSpec
from seesawml.models.transformers.part.met import (
    METFeatureEmbedder,
    METInjector,
    METPairwiseBias,
    METParticleFeatureCalculator,
)
from seesawml.models.transformers.part.pairwise_features import (
    PairwiseFeaturesCalculator,
    PairwiseFeaturesEmbedder,
    derive_energy_from_mass,
)


@dataclass
class EncoderOutput:
    """Output of `ParticleTransformer._encode()`."""

    # (B, N_total, D) particle embeddings after all particle attention blocks
    x_jagged: torch.Tensor

    # (B, N_total) bool mask, or None for varlen inputs
    x_jagged_valid: torch.Tensor | None

    # (B, 1, N_total, N_total) bool attention mask, or None for varlen inputs
    particle_adjacency_mask: torch.Tensor | None

    # (B, H, N_total, N_total) combined pairwise + MET bias, or None
    pairwise_bias: torch.Tensor | None

    # (pt, eta, phi, energy, sub_mask) for participating particles, or None
    kinematics: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None


class ParticleTransformer(nn.Module):
    _participating_idx: torch.Tensor

    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        numer_idx: dict[str, np.ndarray],
        categ_idx: dict[str, np.ndarray],
        categories: dict[str, np.ndarray | None],
        numer_padding_tokens: dict[str, float | None],
        categ_padding_tokens: dict[str, int | None],
        object_dimensions: dict[str, int],
        act_out: str | None = None,
        particle_blocks: int = 3,
        class_blocks: int = 2,
        dim_out: int = 1,
        embedding_config_dct: dict[str, Any] | None = None,
        flat_embeddings: nn.Module | None = None,
        flat_embeddings_fuse: dict[str, Any] | None = None,
        flat_model: nn.Module | None = None,
        flat_model_fuse: dict[str, Any] | None = None,
        particle_attention: ParticleAttentionConfig | None = None,
        logits_norm_type: str = "RMSNorm",
        valid_type_values: dict[str, list[int]] | None = None,
        nn_scaler: NNDatasetScaler | None = None,
        use_varlen: bool = False,
    ) -> None:
        super().__init__()

        block_config = attn_config.block
        embedding_dim = block_config.embedding_dim

        if embedding_config_dct is None:
            embedding_config_dct = {}

        if flat_embeddings_fuse is None:
            flat_embeddings_fuse = {}

        if flat_model_fuse is None:
            flat_model_fuse = {}

        self.flat_model = flat_model

        self.object_names = [name for name in numer_idx.keys() if name != "events"]
        self.object_name_to_tensor_idx = {name: idx for idx, name in enumerate(self.object_names)}
        self.object_slices: dict[str, slice] = {}
        start_idx = 0
        for name in self.object_names:
            length = object_dimensions[name]
            self.object_slices[name] = slice(start_idx, start_idx + length)
            start_idx += length

        self.use_varlen = use_varlen

        # Pairwise attention setup
        self.particle_attention = particle_attention
        self._particle_attention_specs: list[ParticleFeatureSpec] = []
        self._met_config: METConfig | None = None
        self.pairwise_feature_dim: int | None = None

        self._setup_particle_attention(embedding_dim, block_config.heads)

        self.jagged_preprocessor = JaggedPreprocessor(
            embedding_dim=embedding_dim,
            numer_idx=numer_idx,
            categ_idx=categ_idx,
            categories=categories,
            numer_padding_tokens=numer_padding_tokens,
            categ_padding_tokens=categ_padding_tokens,
            numer_feature_wise_linear=embedding_config_dct.get("numer_feature_wise_linear", False),
            reduction=embedding_config_dct.get("reduction", "mean"),
            conv1d_embedding=embedding_config_dct.get("conv1d_embedding", False),
            conv1d_norm_type=embedding_config_dct.get("conv1d_norm_type", "rmsnorm"),
            post_embeddings_dct=embedding_config_dct.get("post_embeddings_dct", None),
            ple_dct=embedding_config_dct.get("ple_config", None),
            valid_type_values=valid_type_values,
            nn_scaler=nn_scaler,
        )

        attn_block = VarlenAttentionBlock if self.use_varlen else AttentionBlock

        self.particle_blocks = nn.ModuleList()
        for i in range(particle_blocks):
            self.particle_blocks.append(
                attn_block(
                    embedding_dim=embedding_dim,
                    heads=block_config.heads,
                    dim_head=block_config.dim_head,
                    mlp_dim=block_config.mlp_dim,
                    attn_dropout=block_config.attn_dropout,
                    ff_dropout=block_config.ff_dropout,
                    ff_block_variant=block_config.ff_block_variant,
                    class_attention=False,
                    residual=not (attn_config.first_attn_no_residual and i == 0),
                    pre_norm=not (attn_config.first_attn_no_layernorm and i == 0),
                    norm_type=block_config.norm_type,
                    qk_norm_type=block_config.qk_norm_type,
                    talking_heads=block_config.talking_heads,
                    drop_path_rate=attn_config.drop_path_rates[i] if attn_config.drop_path_rates is not None else 0.0,
                    sdp_backend=block_config.sdp_backend,
                )
            )

        self.final_particle_norm, self.is_masked_norm = select_norm(block_config.norm_type, embedding_dim)

        if self.use_varlen:
            self.varlen_cls_token = VarlenCLS(embedding_dim)
        else:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.class_blocks = nn.ModuleList(
            [
                attn_block(
                    embedding_dim=embedding_dim,
                    heads=block_config.heads,
                    dim_head=block_config.dim_head,
                    mlp_dim=block_config.mlp_dim,
                    attn_dropout=0.0,
                    ff_dropout=block_config.ff_dropout,
                    ff_block_variant=block_config.ff_block_variant,
                    class_attention=True,
                    pre_norm=True,
                    norm_type=block_config.norm_type,
                    qk_norm_type=block_config.qk_norm_type,
                    talking_heads=False,
                    drop_path_rate=0.0,
                    sdp_backend=block_config.sdp_backend,
                )
                for _ in range(class_blocks)
            ]
        )

        self.to_logits = nn.Sequential(
            select_norm(logits_norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})[0],
            nn.Linear(embedding_dim, block_config.mlp_dim),
            nn.GELU(),
            nn.Dropout(block_config.ff_dropout),
            nn.Linear(block_config.mlp_dim, dim_out),
            get_activation(act_out),
        )

        self.flat_embeddings = flat_embeddings
        self.disable_flat_embeddings_mask = True if embedding_config_dct.get("ple_config", None) is not None else False

        if flat_embeddings is not None:
            fuse_kwargs = flat_embeddings_fuse.get("fuse_kwargs", None) or {}
            if "flat_dim" not in fuse_kwargs:
                fuse_kwargs["flat_dim"] = flat_embeddings.output_dim

            self.embeddings_fuser = FlatJaggedEmbeddingsFuser(
                flat_embeddings_fuse.get("mode", "add"),
                output_dim=embedding_dim,
                fuse_kwargs=fuse_kwargs,
            )

        self.flat_model = flat_model

        if flat_model is not None:
            self.model_fuser = FlatJaggedModelFuser(
                flat_model_fuse.get("mode", "add"),
                output_dim=dim_out,
                fuse_kwargs=flat_model_fuse.get("fuse_kwargs", None),
            )

    def _setup_particle_attention(self, embedding_dim: int, heads: int) -> None:
        if self.particle_attention is None:
            return None

        if self.use_varlen:
            logging.warning("Pairwise features are not compatible with varlen input. Disabling particle attention!")
            self.particle_attention = None
            return None

        spec_by_name = self.particle_attention.as_dict()

        # Particle-particle pairwise features (no MET here)
        self.pairwise_calculator = PairwiseFeaturesCalculator(quantities=self.particle_attention.quantities)

        # Only include specs for participating objects, preserving sequence order
        self._particle_attention_specs = [spec_by_name[name] for name in self.object_names if name in spec_by_name]

        # Precompute indices of participating positions in full sequence
        participating_idx: list[int] = []
        for spec in self._particle_attention_specs:
            s = self.object_slices[spec.object_name]
            participating_idx.extend(range(s.start, s.stop))

        self.register_buffer(
            "_participating_idx",
            torch.tensor(participating_idx, dtype=torch.long),
            persistent=False,
        )
        self._partial_participation = len(self._particle_attention_specs) < len(self.object_names)

        self.pairwise_embedder = PairwiseFeaturesEmbedder(
            input_dim=len(self.particle_attention.quantities),
            embed_dims=self.particle_attention.embed_dims,
        )
        self.pairwise_feature_dim = self.pairwise_embedder.output_dim

        # MET-particle features: separate pathway with dedicated MLP
        self._met_config = self.particle_attention.met_config
        self._setup_met(embedding_dim=embedding_dim, heads=heads)

    def _setup_met(self, embedding_dim: int, heads: int) -> None:
        if self._met_config is None:
            return None

        self.met_calculator = METParticleFeatureCalculator(
            quantities=self._met_config.quantities,
        )
        self.met_embedder = METFeatureEmbedder(
            input_dim=self.met_calculator.feature_dim,
            embed_dims=(self._met_config.embedding_dim, self._met_config.embedding_dim),
            output_dim=embedding_dim,
        )
        self.met_injector = METInjector(
            mode=self._met_config.injection_mode,
            embed_dim=embedding_dim,
            gate_init_bias=self._met_config.gate_init_bias,
        )

        # Optional MET pairwise attention bias
        self.met_pairwise: METPairwiseBias | None = None
        if self._met_config.pairwise_bias:
            self.met_pairwise = METPairwiseBias(
                input_dim=self.met_calculator.feature_dim,
                num_heads=heads,
                hidden_dim=self._met_config.pairwise_dim,
                symmetric=self._met_config.pairwise_symmetric,
            )

    def convert_varlen_cls_to_batched(self) -> None:
        """Convert VarlenCLS token to a batched cls_token parameter."""
        if not self.use_varlen:
            return

        varlen_cls_weight = self.varlen_cls_token.cls_token.data  # (1, D)
        self.cls_token = nn.Parameter(varlen_cls_weight.unsqueeze(0))  # (1, 1, D)

        del self.varlen_cls_token
        self.use_varlen = False

    def _encode_padded(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        type_tensors: list[torch.Tensor | None] | None = None,
    ) -> EncoderOutput:
        x_jagged, x_jagged_valid = self.jagged_preprocessor(Xs, type_tensors=type_tensors)
        particle_adjacency_mask = build_adjacency_attention_mask(x_jagged_valid)

        if self.particle_attention is not None:
            # Extract kinematics once for both pairwise and MET paths.
            pt, eta, phi, energy, sub_mask = self._extract_kinematics(Xs, x_jagged_valid)
            kinematics = (pt, eta, phi, energy, sub_mask)

            # Particle-particle pairwise features -> attention bias
            pairwise_raw, pairwise_mask = self._build_pairwise_features(pt, eta, phi, energy, sub_mask)
            pairwise_bias = self.pairwise_embedder(pairwise_raw, pairwise_mask.unsqueeze(1))

            # Scatter sub-matrix bias into full N_total x N_total if partial participation
            if self._partial_participation:
                pairwise_bias = self._scatter_pairwise_bias(pairwise_bias, x_jagged.shape[1])

            # MET-particle features -> per-particle embedding (separate pathway)
            if self._met_config is not None:
                met_embedding, met_features, met_sub_mask = self._build_met_embedding(pt, phi, sub_mask, X_events)

                # Optional: MET pairwise attention bias (from raw features, not embeddings)
                if self.met_pairwise is not None:
                    met_bias = self.met_pairwise(met_features, met_sub_mask)
                    if self._partial_participation:
                        met_bias = self._scatter_pairwise_bias(met_bias, x_jagged.shape[1])

                    pairwise_bias = pairwise_bias + met_bias

                # Expand met_embedding to full sequence length for injection
                if self._partial_participation:
                    full_met = met_embedding.new_zeros(x_jagged.shape[0], x_jagged.shape[1], met_embedding.shape[-1])
                    full_met[:, self._participating_idx, :] = met_embedding
                    met_embedding = full_met

                # Inject MET embeddings into particle embeddings.
                x_jagged = self.met_injector(x_jagged, met_embedding)

        if self.flat_embeddings is not None:
            x_flat = self.flat_embeddings(X_events)
            x_jagged = self.embeddings_fuser(
                x_flat,
                x_jagged,
                mask=None if self.disable_flat_embeddings_mask else x_jagged_valid,
            )

        for block in self.particle_blocks:
            x_jagged = block(x_jagged, mask=particle_adjacency_mask, bias=pairwise_bias)

        return EncoderOutput(
            x_jagged=x_jagged,
            x_jagged_valid=x_jagged_valid,
            particle_adjacency_mask=particle_adjacency_mask,
            pairwise_bias=pairwise_bias if self.particle_attention is not None else None,
            kinematics=kinematics if self.particle_attention is not None else None,
        )

    def _encode_varlen(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        culens: torch.Tensor,
        culens_perm: torch.Tensor,
        max_len: int,
    ) -> EncoderOutput:
        if self.particle_attention is not None:
            raise RuntimeError("Variable-length input (culens) is not supported with particle attention!")

        x_jagged, _ = self.jagged_preprocessor(Xs, culens_perm=culens_perm)

        if self.flat_embeddings is not None:
            x_flat = self.flat_embeddings(X_events)
            x_jagged = self.embeddings_fuser.varlen_forward(x_flat, x_jagged, culens)

        for block in self.particle_blocks:
            x_jagged = block(x_jagged, culens_q=culens, max_len_q=max_len)

        return EncoderOutput(
            x_jagged=x_jagged,
            x_jagged_valid=None,
            particle_adjacency_mask=None,
            pairwise_bias=None,
            kinematics=None,
        )

    def _encode(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        type_tensors: list[torch.Tensor | None] | None = None,
        culens: torch.Tensor | None = None,
        culens_perm: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> EncoderOutput:
        if culens is not None and culens_perm is not None and max_len is not None:
            return self._encode_varlen(
                X_events,
                Xs,
                culens=culens,
                culens_perm=culens_perm,
                max_len=max_len,
            )
        return self._encode_padded(X_events, Xs, type_tensors=type_tensors)

    def _classify_padded(self, enc: EncoderOutput) -> torch.Tensor:
        if enc.x_jagged_valid is None:
            raise RuntimeError("Batched classification requires padded validity masks.")

        norm_mask = ~enc.x_jagged_valid if self.is_masked_norm else None
        x_jagged = self.final_particle_norm(enc.x_jagged, mask=norm_mask)

        cls_token = self.cls_token.expand(x_jagged.shape[0], -1, -1)

        cls_mask = torch.zeros(x_jagged.shape[0], 1, dtype=torch.bool, device=x_jagged.device)
        cls_mask = torch.cat([cls_mask, enc.x_jagged_valid], dim=1)
        cls_mask = rearrange(cls_mask, "b n -> b 1 1 n")

        for block in self.class_blocks:
            cls_token = block(cls_token, x_jagged, mask=cls_mask)

        return self.to_logits(cls_token.squeeze(1))

    def _classify_varlen(
        self,
        enc: EncoderOutput,
        culens: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        x_jagged = self.final_particle_norm.varlen_forward(enc.x_jagged, culens)
        x_combined, cls_culens = self.varlen_cls_token(x_jagged, culens)

        cls_indices = cls_culens[:-1]
        num_seqs = len(culens) - 1
        cu_seq_q = torch.arange(num_seqs + 1, device=x_combined.device, dtype=cls_culens.dtype)

        cls_tokens = x_combined[cls_indices]

        for block in self.class_blocks:
            cls_tokens = block(
                cls_tokens,
                culens_q=cu_seq_q,
                max_len_q=1,
                context=x_combined,
                culens_k=cls_culens,
                max_len_k=max_len + 1,
            )

        return self.to_logits(cls_tokens)

    def _classify(
        self,
        enc: EncoderOutput,
        X_events: torch.Tensor,
        culens: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        if culens is not None and max_len is not None:
            logits = self._classify_varlen(enc, culens=culens, max_len=max_len)
        else:
            logits = self._classify_padded(enc)

        if self.flat_model is not None:
            flat_out = self.flat_model(X_events)
            return self.model_fuser(flat_out, logits)

        return logits

    def forward(
        self,
        X_events: torch.Tensor,
        Xs: list[torch.Tensor],
        type_tensors: list[torch.Tensor | None] | None = None,
        culens: torch.Tensor | None = None,
        culens_perm: torch.Tensor | None = None,
        max_len: int | None = None,
    ) -> torch.Tensor:
        enc = self._encode(
            X_events,
            Xs,
            type_tensors=type_tensors,
            culens=culens,
            culens_perm=culens_perm,
            max_len=max_len,
        )
        return self._classify(enc, X_events, culens=culens, max_len=max_len)

    def _extract_kinematics(
        self,
        jagged_inputs: list[torch.Tensor],
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract kinematic variables for all participating particles.

        Returns concatenated (pt, eta, phi, energy, mask) tensors, extracted
        once and shared by both pairwise feature computation and MET embedding.
        """
        pt_parts: list[torch.Tensor] = []
        eta_parts: list[torch.Tensor] = []
        phi_parts: list[torch.Tensor] = []
        energy_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []

        for spec in self._particle_attention_specs:
            tensor_idx = self.object_name_to_tensor_idx[spec.object_name]
            x_obj = jagged_inputs[tensor_idx]

            mask_slice = self.object_slices[spec.object_name]
            obj_mask = valid_mask[:, mask_slice]

            pt = x_obj[:, :, spec.pt_index].masked_fill(obj_mask, 0.0)
            eta = x_obj[:, :, spec.eta_index].masked_fill(obj_mask, 0.0)
            phi = x_obj[:, :, spec.phi_index].masked_fill(obj_mask, 0.0)

            if spec.energy_index is not None:
                energy = x_obj[:, :, spec.energy_index]
            else:
                energy = derive_energy_from_mass(pt, eta, spec.rest_mass)  # type: ignore[arg-type]

            energy = energy.masked_fill(obj_mask, 0.0)

            pt_parts.append(pt)
            eta_parts.append(eta)
            phi_parts.append(phi)
            energy_parts.append(energy)
            mask_parts.append(obj_mask)

        return (
            torch.cat(pt_parts, dim=1),
            torch.cat(eta_parts, dim=1),
            torch.cat(phi_parts, dim=1),
            torch.cat(energy_parts, dim=1),
            torch.cat(mask_parts, dim=1),
        )

    def _build_pairwise_features(
        self,
        pt: torch.Tensor,
        eta: torch.Tensor,
        phi: torch.Tensor,
        energy: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build particle-particle pairwise features (B, N, N, C) and pair mask.

        Uses pre-extracted kinematics from _extract_kinematics.
        """
        return self.pairwise_calculator(pt=pt, eta=eta, phi=phi, energy=energy, mask=mask)

    def _build_met_embedding(
        self,
        particle_pt: torch.Tensor,
        particle_phi: torch.Tensor,
        sub_mask: torch.Tensor,
        X_events: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build MET-particle embeddings using pre-extracted kinematics.

        Parameters
        ----------
        particle_pt : torch.Tensor
            Shape (B, N_sub) — pt for participating particles (padded zeroed).
        particle_phi : torch.Tensor
            Shape (B, N_sub) — phi for participating particles (padded zeroed).
        sub_mask : torch.Tensor
            Shape (B, N_sub) — mask for participating particles (True=padded).
        X_events : torch.Tensor
            Event-level features containing MET.

        Returns
        -------
        met_embedding : torch.Tensor
            Shape (B, N_sub, D) — embeddings for participating particles only.
        met_features : torch.Tensor
            Shape (B, N_sub, C) — raw MET-particle features (for pairwise bias).
        sub_mask : torch.Tensor
            Shape (B, N_sub) — mask for participating particles (True=padded).
        """
        if self._met_config is None:
            raise ValueError("MET config not set")

        # Extract MET from event features (MET is always valid)
        met_spec = self._met_config.spec
        met_pt = X_events[:, met_spec.pt_index]  # (B,)
        met_phi = X_events[:, met_spec.phi_index]  # (B,)

        # Compute MET-particle features: (B, N_sub, C)
        met_features = self.met_calculator(
            particle_pt=particle_pt,
            particle_phi=particle_phi,
            met_pt=met_pt,
            met_phi=met_phi,
        )

        # Zero raw features for padded particles (for pairwise bias consistency)
        met_features = met_features.masked_fill(sub_mask.unsqueeze(-1), 0.0)

        # Embed to particle dimension: (B, N_sub, D)
        # Pass sub_mask so BN excludes padded particles from statistics
        met_embedding = self.met_embedder(met_features, mask=sub_mask)

        # Zero embeddings for padded particles — MET is valid but
        # MET-enrichment of an invalid particle should not contribute
        met_embedding = met_embedding.masked_fill(sub_mask.unsqueeze(-1), 0.0)

        return met_embedding, met_features, sub_mask

    def _scatter_pairwise_bias(self, bias: torch.Tensor, n_total: int) -> torch.Tensor:
        """Scatter (B, H, N_sub, N_sub) bias into (B, H, N_total, N_total) zero tensor."""
        b, h = bias.shape[:2]
        idx = self._participating_idx
        full = bias.new_zeros(b, h, n_total, n_total)
        full[:, :, idx.unsqueeze(1), idx.unsqueeze(0)] = bias  # type: ignore[operator]
        return full
