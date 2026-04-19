"""ParticleTransformer — stream-based particle backbone.

Pipeline::

    batch (per-modality dict)
        └── Composer ──────────────────┐
                                        │ (stream: Dense or Varlen)
                                        ▼
                              (optional) particle_attention
                              → raw kinematics extracted from `batch`
                                BEFORE composer scaling; feeds
                                `PairwiseFeaturesCalculator/Embedder`
                                → produces per-head attention bias
                                        │
                                        ▼
                              (optional) StreamFuser.pre_backbone
                                → prepends `pre_backbone_groups`
                                  (e.g. `event` side tokens) into main
                                        │
                                        ▼
                              AttentionEncoder / VarlenAttentionEncoder
                                → self-attention stack
                                        │
                                        ▼
                              (optional) StreamFuser.post_backbone
                                → splits prepended groups back and
                                  runs cross-attention for
                                  `cross_attn_groups`
                                        │
                                        ▼
                              class-attention tail (`class_blocks` of
                              CaiT-style blocks; CLS queries attend
                              over main)
                                        │
                                        ▼
                              final norm → to_logits → logits

The transformer does not own tokenization, CLS creation, or scaling — those
live in the Composer. It does not own per-group side-token routing beyond
the class-attention tail — that's StreamFuser's job. The transformer is the
backbone and the classification head.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor, nn

from seesawml.models.activations import get_activation
from seesawml.models.new_embeddings import Composer, DenseTokenStream, VarlenTokenStream
from seesawml.models.stream_fuser import StreamFuser
from seesawml.models.transformers.attention import (
    AttentionBlock,
    AttentionEncoder,
    VarlenAttentionBlock,
    VarlenAttentionEncoder,
)
from seesawml.models.transformers.attention_config import AttentionEncoderConfig
from seesawml.models.transformers.norms import select_norm
from seesawml.models.transformers.part.config import OBJECTS_SHORT_NAMES, ParticleAttentionConfig, ParticleFeatureSpec
from seesawml.models.transformers.part.pairwise_features import (
    PairwiseFeaturesCalculator,
    PairwiseFeaturesEmbedder,
    derive_energy_from_mass,
)


class ParticleTransformer(nn.Module):
    """Stream-native particle backbone.

    Required wiring (any combination is fine; see the pipeline diagram at
    the top of this module for the order):

    * ``composer`` — a :class:`Composer` that tokenises a per-modality
      batch dict. Supplied at construction or attached later via
      ``model.composer = ...``. ``composer.dim`` must match the attention
      ``embedding_dim``.
    * ``stream_fuser`` — optional :class:`StreamFuser` that decides which
      side-token groups get prepended into the main stream before the
      backbone runs and which are handled after. If ``None``, side tokens
      (other than the class-attention tail's own CLS) are left untouched.
    * ``particle_attention`` — optional per-head pairwise-feature bias
      (``delta_r``, ``kt``, ``z``, ``m2`` …). Dense layout only. Kinematics
      are extracted from the **raw** batch (before the composer's
      ``nn_scaler`` runs) so the bias sees physical units.

    The legacy positional API (``X_events``, ``Xs``, ``valid`` …) and the
    associated ``JaggedPreprocessor`` / ``flat_embeddings`` /
    ``nn_scaler`` plumbing has been removed — the composer supersedes all
    of it. Legacy kwargs are still accepted by ``__init__`` (for
    compatibility with older ``utils.build_network`` call-sites) but
    silently ignored.
    """

    _participating_idx: Tensor

    def __init__(
        self,
        attn_config: AttentionEncoderConfig,
        composer: Composer | None = None,
        stream_fuser: StreamFuser | None = None,
        particle_blocks: int = 3,
        class_blocks: int = 2,
        dim_out: int = 1,
        act_out: str | None = None,
        logits_norm_type: str = "RMSNorm",
        particle_attention: ParticleAttentionConfig | None = None,
        use_varlen: bool = False,
        layer_scale_init: float | None = None,
    ) -> None:
        super().__init__()

        block_config = attn_config.block
        embedding_dim = block_config.embedding_dim

        self._setup_composer(composer, embedding_dim=embedding_dim)
        self.stream_fuser = stream_fuser
        self.use_varlen = use_varlen

        # ----- Particle attention (pairwise-bias) -----
        self.particle_attention = particle_attention
        self._particle_attention_specs: list[ParticleFeatureSpec] = []
        self._partial_participation = False
        self._setup_particle_attention()

        # ----- Main self-attention encoder -----
        encoder_cls: type[nn.Module] = VarlenAttentionEncoder if use_varlen else AttentionEncoder
        self.main_encoder = encoder_cls(
            embedding_dim=embedding_dim,
            depth=particle_blocks,
            heads=block_config.heads,
            dim_head=block_config.dim_head,
            mlp_dim=block_config.mlp_dim,
            attn_dropout=block_config.attn_dropout,
            ff_dropout=block_config.ff_dropout,
            ff_block_variant=block_config.ff_block_variant,
            class_attention=False,
            first_attn_no_residual=attn_config.first_attn_no_residual,
            first_attn_no_layernorm=attn_config.first_attn_no_layernorm,
            norm_type=block_config.norm_type,
            qk_norm_type=block_config.qk_norm_type,
            talking_heads=block_config.talking_heads,
            drop_path_rates=attn_config.drop_path_rates,
            layer_scale_init=layer_scale_init,
            sdp_backend=block_config.sdp_backend,
        )

        # ----- Class-attention tail (CLS queries attend over main) -----
        # Stacked as a ModuleList rather than using
        # AttentionEncoder(class_attention=True, depth=K), because the
        # encoder only makes the *last* block a class-attn block
        # (CaiT-style). Here we want every tail block to be class-attn.
        class_block_cls: type[nn.Module] = VarlenAttentionBlock if use_varlen else AttentionBlock
        self.class_blocks = nn.ModuleList(
            [
                class_block_cls(
                    embedding_dim=embedding_dim,
                    heads=block_config.heads,
                    dim_head=block_config.dim_head,
                    mlp_dim=block_config.mlp_dim,
                    attn_dropout=0.0,
                    ff_dropout=block_config.ff_dropout,
                    ff_block_variant=block_config.ff_block_variant,
                    class_attention=True,
                    residual=True,
                    pre_norm=True,
                    norm_type=block_config.norm_type,
                    qk_norm_type=block_config.qk_norm_type,
                    talking_heads=False,
                    drop_path_rate=0.0,
                    layer_scale_init=layer_scale_init,
                    sdp_backend=block_config.sdp_backend,
                )
                for _ in range(class_blocks)
            ]
        )

        # ----- Final logits head -----
        self.to_logits = nn.Sequential(
            select_norm(logits_norm_type, embedding_dim, allowed={"LayerNorm", "RMSNorm"})[0],
            nn.Linear(embedding_dim, block_config.mlp_dim),
            nn.GELU(),
            nn.Dropout(block_config.ff_dropout),
            nn.Linear(block_config.mlp_dim, dim_out),
            get_activation(act_out),
        )

    # -------------------------------------------------------------------
    # Setup helpers
    # -------------------------------------------------------------------

    def _setup_composer(self, composer: Composer | None, embedding_dim: int) -> None:
        """Register the optional per-batch :class:`Composer` as a submodule.

        The composer owns tokenization, feature scaling, and side tokens
        (CLS, registers, event-level tokens). If supplied, ``composer.dim``
        must match the backbone's ``embedding_dim``.
        """
        self.composer = composer
        if composer is not None and composer.dim != embedding_dim:
            raise ValueError(
                f"Composer `dim`={composer.dim} must match ParticleTransformer "
                f"embedding_dim={embedding_dim}."
            )

    def _setup_particle_attention(self) -> None:
        """Build pairwise-feature calculator and embedder for the optional
        per-head attention bias. Dense layout only — the FlashAttention
        varlen kernel has no bias hook.
        """
        if self.particle_attention is None:
            return

        if self.use_varlen:
            logging.warning(
                "particle_attention is not compatible with varlen streams (no bias hook in "
                "FlashAttention); disabling."
            )
            self.particle_attention = None
            return

        spec_by_name = self.particle_attention.as_dict()

        self.pairwise_calculator = PairwiseFeaturesCalculator(
            quantities=self.particle_attention.quantities
        )
        # Only keep specs whose modality is actually referenced by the user's
        # composer. The `composer.main_names` gives the authoritative list of
        # main-stream modality order.
        if self.composer is None:
            raise ValueError(
                "particle_attention requires a composer to resolve modality order; "
                "pass `composer=...` or attach it before constructing the transformer."
            )

        ordered_mains: list[str] = list(self.composer.main_names)
        self._particle_attention_specs = [spec_by_name[name] for name in ordered_mains if name in spec_by_name]
        self._partial_participation = len(self._particle_attention_specs) < len(ordered_mains)

        self.pairwise_embedder = PairwiseFeaturesEmbedder(
            input_dim=len(self.particle_attention.quantities),
            embed_dims=self.particle_attention.embed_dims,
        )

        if self.particle_attention.met_config is not None:
            logging.warning(
                "MET injection is not yet ported to the stream backbone; `met_config` will be ignored."
            )

    # -------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------

    def forward(self, batch: dict[str, dict[str, Tensor]]) -> Tensor:
        """Run ``batch`` through composer → (optional fuser pre) → encoder
        → (optional fuser post) → class-attention tail → logits head.
        """
        if self.composer is None:
            raise RuntimeError(
                "ParticleTransformer.forward(batch) requires a composer. "
                "Attach via `utils.build_network` or pass `composer=...` to __init__."
            )

        # 1. Extract raw (pre-scaling) kinematics BEFORE the composer runs,
        #    so pairwise features see physical units even when the composer's
        #    nn_scaler has a `standard` / `minmax` / `logit` transform
        #    configured for pt/eta/phi.
        kin = self._extract_kinematics(batch) if self.particle_attention is not None else None

        # 2. Composer → DenseTokenStream | VarlenTokenStream
        stream = self.composer(batch)

        # 3. Build optional pairwise bias (dense only).
        bias: Tensor | None = None
        if kin is not None:
            if isinstance(stream, VarlenTokenStream):
                raise RuntimeError(
                    "particle_attention is only supported on dense streams; "
                    "set `use_varlen=False` or disable particle_attention."
                )
            bias = self._build_pairwise_bias(kin, stream.tokens.shape[1])

        # 4. Optional StreamFuser pre-backbone (e.g. prepend `event` into main).
        fusion_ctx = None
        if self.stream_fuser is not None:
            stream, fusion_ctx = self.stream_fuser.pre_backbone(stream)

        # 5. Main self-attention encoder.
        stream = self.main_encoder(stream) if isinstance(stream, VarlenTokenStream) else self.main_encoder(stream, bias=bias)

        # 6. StreamFuser post-backbone (split prepended groups, cross-attend CLS
        #    for `cross_attn_groups`).
        if self.stream_fuser is not None:
            stream = self.stream_fuser.post_backbone(stream, fusion_ctx)

        # 7. Class-attention tail — CLS (from stream.side) queries main.
        for block in self.class_blocks:
            stream = block(stream)

        # 8. Logits head on the CLS side token.
        return self._logits_from_cls(stream)

    # -------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------

    def _logits_from_cls(self, stream: DenseTokenStream | VarlenTokenStream) -> Tensor:
        if stream.side is None or "cls" not in stream.side.slices:
            raise RuntimeError(
                "ParticleTransformer expects the composer to emit a CLS side token "
                "(set `add_cls: true` in the composer config)."
            )
        start, stop = stream.side.slices["cls"]
        cls_tokens = stream.side.tokens[:, start:stop]  # [B, n_cls, D]
        # Use the first CLS token as the pooled representation. Composer emits
        # n_cls=1 by default; if a user opts into n_cls>1 they should subclass
        # the head.
        pooled = cls_tokens[:, 0]  # [B, D]
        return self.to_logits(pooled)

    def _extract_kinematics(
        self, batch: dict[str, dict[str, Tensor]]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Extract ``(pt, eta, phi, energy, invalid_mask)`` for participating
        modalities from the **raw** batch, concatenated in composer
        ``main_names`` order.

        Column names follow the ``{short}_{var}`` convention (e.g. ``jet_pt``,
        ``el_eta``), where ``short`` is taken from
        :data:`OBJECTS_SHORT_NAMES`. Padded slots are zeroed before handing
        to the pairwise calculator.
        """
        pts: list[Tensor] = []
        etas: list[Tensor] = []
        phis: list[Tensor] = []
        energies: list[Tensor] = []
        invalids: list[Tensor] = []

        for spec in self._particle_attention_specs:
            mod_name = spec.object_name
            short = OBJECTS_SHORT_NAMES[mod_name]
            mod = batch[mod_name]

            pt = mod[f"{short}_pt"].to(torch.float32)
            eta = mod[f"{short}_eta"].to(torch.float32)
            phi = mod[f"{short}_phi"].to(torch.float32)

            e_key = f"{short}_e"
            if e_key in mod:
                energy = mod[e_key].to(torch.float32)
            elif spec.rest_mass is not None:
                energy = derive_energy_from_mass(pt, eta, spec.rest_mass)
            else:
                raise ValueError(
                    f"Modality {mod_name!r} has no '{e_key}' column and no rest_mass in its spec; "
                    "cannot derive energy for pairwise features."
                )

            valid = mod.get("valid")
            if valid is None:
                invalid = torch.zeros_like(pt, dtype=torch.bool)
            else:
                invalid = ~valid

            pt = pt.masked_fill(invalid, 0.0)
            eta = eta.masked_fill(invalid, 0.0)
            phi = phi.masked_fill(invalid, 0.0)
            energy = energy.masked_fill(invalid, 0.0)

            pts.append(pt)
            etas.append(eta)
            phis.append(phi)
            energies.append(energy)
            invalids.append(invalid)

        return (
            torch.cat(pts, dim=1),
            torch.cat(etas, dim=1),
            torch.cat(phis, dim=1),
            torch.cat(energies, dim=1),
            torch.cat(invalids, dim=1),
        )

    def _build_pairwise_bias(
        self,
        kin: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
        n_total: int,
    ) -> Tensor:
        pt, eta, phi, energy, invalid = kin
        pair_raw, pair_mask = self.pairwise_calculator(pt, eta, phi, energy, invalid)
        bias = self.pairwise_embedder(pair_raw, pair_mask.unsqueeze(1))  # (B, H, N_part, N_part)

        if self._partial_participation:
            bias = self._scatter_pairwise_bias(bias, n_total)
        return bias

    def _scatter_pairwise_bias(self, bias: Tensor, n_total: int) -> Tensor:
        """Scatter ``(B, H, N_sub, N_sub)`` bias into ``(B, H, N_total, N_total)``
        zeroed at non-participating positions."""
        b, h = bias.shape[:2]
        # Positions in the main stream covered by the pairwise specs, in the
        # same composer-main order used during concat.
        starts: list[int] = []
        pos = 0
        for name in self.composer.main_names:  # type: ignore[union-attr]
            ns = [s for s in self._particle_attention_specs if s.object_name == name]
            # Participating segments aren't directly recorded here because the
            # composer doesn't expose per-modality token counts at construction
            # time; fall back to raising — this path is only hit if the
            # composer's main_names set is a strict superset of the specs.
            if ns:
                starts.append(pos)
            # We can't compute `pos` without knowing per-modality token counts
            # from the composer's expected_max_tokens or the actual stream shape.
            # When partial participation is used, callers should provide
            # matching `expected_max_tokens` so we can compute segment offsets.
            cap = self.composer.expected_max_tokens.get(name)  # type: ignore[union-attr]
            if cap is None:
                raise RuntimeError(
                    f"scatter_pairwise_bias requires `expected_max_tokens[{name!r}]` to be set "
                    "on the composer when particle_attention does partial participation."
                )
            pos += cap
        idx: list[int] = []
        pos = 0
        for name in self.composer.main_names:  # type: ignore[union-attr]
            cap = self.composer.expected_max_tokens[name]  # type: ignore[union-attr,index]
            if any(s.object_name == name for s in self._particle_attention_specs):
                idx.extend(range(pos, pos + cap))
            pos += cap
        index = torch.tensor(idx, dtype=torch.long, device=bias.device)

        full = bias.new_zeros(b, h, n_total, n_total)
        full[:, :, index.unsqueeze(1), index.unsqueeze(0)] = bias
        return full
