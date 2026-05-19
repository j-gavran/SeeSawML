import torch
import torch.nn as nn

from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream


class LayoutConverter(nn.Module):
    """Converter between packed varlen and padded dense token streams."""

    def forward(self, stream: DenseTokenStream | VarlenTokenStream) -> DenseTokenStream | VarlenTokenStream:
        if isinstance(stream, VarlenTokenStream):
            return LayoutConverter._varlen_to_dense(stream)

        return LayoutConverter._dense_to_varlen(stream)

    @staticmethod
    def _varlen_to_dense(stream: VarlenTokenStream) -> DenseTokenStream:
        tokens = stream.tokens  # [T, D]
        cu_seqlens = stream.cu_seqlens  # [B+1] int32
        T, D = tokens.shape
        device = tokens.device

        cu_long = cu_seqlens.to(torch.long)
        lens = cu_long[1:] - cu_long[:-1]  # [B]
        B = int(lens.shape[0])
        N = stream.max_seqlen

        seq_id = torch.repeat_interleave(torch.arange(B, device=device), lens)  # [T]
        local_pos = torch.arange(T, device=device) - cu_long[:-1].repeat_interleave(lens)  # [T]

        tokens_d = torch.zeros(B, N, D, device=device, dtype=tokens.dtype)
        tokens_d[seq_id, local_pos] = tokens

        valid = torch.zeros(B, N, dtype=torch.bool, device=device)
        valid[seq_id, local_pos] = True

        mids_d = torch.zeros(B, N, dtype=stream.modality_ids.dtype, device=device)
        mids_d[seq_id, local_pos] = stream.modality_ids

        kin_d: torch.Tensor | None = None
        if stream.kinematics is not None:
            K = stream.kinematics.shape[-1]
            kin_d = torch.zeros(B, N, K, device=device, dtype=stream.kinematics.dtype)
            kin_d[seq_id, local_pos] = stream.kinematics

        has_kin_d: torch.Tensor | None = None
        if stream.has_kin is not None:
            has_kin_d = torch.zeros(B, N, dtype=torch.bool, device=device)
            has_kin_d[seq_id, local_pos] = stream.has_kin

        return DenseTokenStream(
            tokens=tokens_d,
            valid=valid,
            modality_ids=mids_d,
            kinematics=kin_d,
            has_kin=has_kin_d,
            side=stream.side,
            known_max_seqlen=stream.max_seqlen,
        )

    @staticmethod
    def _dense_to_varlen(stream: DenseTokenStream) -> VarlenTokenStream:
        tokens = stream.tokens  # [B, N, D]
        valid = stream.valid  # [B, N] bool
        B = tokens.shape[0]
        device = tokens.device

        lens = valid.sum(dim=1)  # [B] long
        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = lens.cumsum(0).to(torch.int32)

        max_seqlen = stream.known_max_seqlen

        tokens_v = tokens[valid]  # [T, D]
        mids_v = stream.modality_ids[valid]  # [T]

        kin_v = stream.kinematics[valid] if stream.kinematics is not None else None
        has_kin_v = stream.has_kin[valid] if stream.has_kin is not None else None

        return VarlenTokenStream(
            tokens=tokens_v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            modality_ids=mids_v,
            kinematics=kin_v,
            has_kin=has_kin_v,
            side=stream.side,
        )

    @staticmethod
    def dense_bias_to_varlen(bias: torch.Tensor, valid: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        """Compact a `(B, H, N, N)` dense pairwise bias into `(B, H, max_seqlen, max_seqlen)`
        per-sample local-position layout that matches `_dense_to_varlen`.

        For sample `b`, rows and cols in the output at local positions
        `0..L_b-1` correspond (in order) to dense positions where
        `valid[b]` is True. Remaining slots are zero.
        """
        B, H, N, _ = bias.shape
        device = bias.device

        # stable sort: valid positions (key part 0) first in ascending dense-pos order,
        # invalid positions (key part 1) afterwards
        # picking the first max_seqlen columns yields, per sample, the dense indices
        # of the first max_seqlen valid tokens
        arange_n = torch.arange(N, device=device, dtype=torch.long)
        key = (~valid).long() * (N + 1) + arange_n.unsqueeze(0)  # [B, N]
        sorted_idx = key.argsort(dim=1)[:, :max_seqlen]  # [B, max_seqlen]

        # slots past each sample's own valid count are filler - the gathered
        # dense index is still in-range, but we mask them out at the end
        is_valid_slot = valid.gather(1, sorted_idx)  # [B, max_seqlen]

        row_idx = sorted_idx.unsqueeze(1).unsqueeze(-1).expand(B, H, max_seqlen, N)
        rows = bias.gather(dim=2, index=row_idx)  # [B, H, max_seqlen, N]

        col_idx = sorted_idx.unsqueeze(1).unsqueeze(2).expand(B, H, max_seqlen, max_seqlen)
        out = rows.gather(dim=3, index=col_idx)  # [B, H, max_seqlen, max_seqlen]

        keep = is_valid_slot.unsqueeze(1).unsqueeze(-1) & is_valid_slot.unsqueeze(1).unsqueeze(-2)
        return out * keep.to(out.dtype)
