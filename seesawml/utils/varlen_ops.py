from collections.abc import Sequence

import torch

from seesawml.models.embeddings.config import SideTokens, VarlenTokenStream


def varlen_seq_index(cu_seqlens: torch.Tensor, t_total: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(seq_id, local_pos)` long tensors of shape `(t_total,)`.

    `seq_id[i]` is the sample index of packed token `i`, `local_pos[i]` its
    position within that sample. Use clamp for compile stability, so idle
    threads get the last sample and position.
    """
    device = cu_seqlens.device
    n_samples = cu_seqlens.shape[0] - 1
    position = torch.arange(t_total, device=device)
    if n_samples == 1:  # one sequence, such as an exported event
        return torch.zeros_like(position), position

    cu_long = cu_seqlens.to(torch.long)
    if not torch.jit.is_tracing():
        # the last sequence takes the filler after it: the lengths have to add up to `t_total`
        cu_long = torch.cat([cu_long[:-1], cu_long.new_full((1,), t_total)])

    lens = cu_long[1:] - cu_long[:-1]

    # `output_size` makes the shapes static, so nothing here syncs or breaks a compiled graph
    seq_id = torch.repeat_interleave(torch.arange(n_samples, device=device), lens, output_size=t_total)
    local_pos = position - cu_long[:-1].repeat_interleave(lens, output_size=t_total)
    # in range on every real token, clamped for the idle threads
    return seq_id.clamp(min=0, max=n_samples - 1), local_pos.clamp(min=0)


def real_rows(cu_seqlens: torch.Tensor, t_total: int) -> torch.Tensor:
    """Return which rows of a pack belong to a sequence, `(t_total,)` bool. The rows after the last one are filler."""
    return torch.arange(t_total, device=cu_seqlens.device) < cu_seqlens[-1]


def pad_sequences(values: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the sequences of the pack `(T, ...)` as `(B, max_seqlen, ...)`, zero past the end of each, and the
    `(B, max_seqlen)` bool mask of the real entries."""
    starts = cu_seqlens.to(torch.long)
    rank = torch.arange(max_seqlen, device=values.device)
    valid = rank < (starts[1:] - starts[:-1]).unsqueeze(1)

    # the row of every entry in the pack, and row 0, a zero row put before the pack, for the missing ones
    rows = torch.where(valid, starts[:-1].unsqueeze(1) + rank + 1, 0)
    return torch.cat([values.new_zeros((1, *values.shape[1:])), values])[rows], valid


def prepend_values_per_sample(
    values: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pre: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert `n` per-sample values at the start of every packed sequence.

    Parameters
    ----------
    values : torch.Tensor
        Packed per-token values `(T, ...)`.
    cu_seqlens : torch.Tensor
        `(B + 1,)` int32 boundaries of the pack.
    pre : torch.Tensor
        Dense per-sample values `(B, n, ...)` to insert at each sequence
        start, in order.

    Returns
    -------
    (torch.Tensor, torch.Tensor)
        The new pack `(T + B * n, ...)` and its new `(B + 1,)` int32
        `cu_seqlens`.
    """
    b, n = pre.shape[0], pre.shape[1]
    device = values.device
    t = values.shape[0]

    new_cu = cu_seqlens + (torch.arange(b + 1, device=device, dtype=torch.int32) * n)
    if b == 1:  # one sequence, such as an exported event
        return torch.cat([pre[0], values]), new_cu

    cu_long = cu_seqlens.to(torch.long)
    t_out = t + b * n

    # token i of sample s moves to position i + (s + 1) * n, clamped for the idle threads
    seq_id, _ = varlen_seq_index(cu_seqlens, t)
    dst_old = (torch.arange(t, device=device) + (seq_id + 1) * n).clamp(min=0, max=t_out - 1)

    out = values.new_zeros((t_out, *values.shape[1:]))
    out[dst_old] = values

    # slot j of sample s goes to new_cu[s] + j
    dst_pre = (cu_long[:-1] + torch.arange(b, device=device) * n).unsqueeze(1) + torch.arange(
        n, device=device
    ).unsqueeze(0)
    out[dst_pre.reshape(-1).clamp(min=0, max=t_out - 1)] = pre.reshape(b * n, *pre.shape[2:])

    return out, new_cu


def split_prepended_values(
    values: torch.Tensor,
    cu_seqlens: torch.Tensor,
    n_pre: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of `prepend_values_per_sample`.

    Returns `(pre, main, cu_seqlens_main)` where `pre` is `(B, n_pre, ...)`
    dense and `main` is the remaining pack.
    """
    b = cu_seqlens.shape[0] - 1
    device = values.device

    cu_main = cu_seqlens - (torch.arange(b + 1, device=device, dtype=torch.int32) * n_pre)
    if b == 1:  # one sequence, such as an exported event
        return values[:n_pre].unsqueeze(0), values[n_pre:], cu_main

    cu_long = cu_seqlens.to(torch.long)
    t_all = values.shape[0]

    # the n_pre slots of sample s start at cu[s], clamped for the idle threads (see `varlen_seq_index`)
    pre_idx = (cu_long[:-1].unsqueeze(1) + torch.arange(n_pre, device=device).unsqueeze(0)).clamp(min=0, max=t_all - 1)
    pre = values[pre_idx.reshape(-1)].reshape(b, n_pre, *values.shape[1:])

    # token i of sample s sits at i + (s + 1) * n_pre, the inverse of the prepend, clamped likewise
    t_main = t_all - b * n_pre
    seq_id, _ = varlen_seq_index(cu_main, t_main)
    src_main = (torch.arange(t_main, device=device) + (seq_id + 1) * n_pre).clamp(min=0, max=t_all - 1)
    return pre, values[src_main], cu_main


def prepend_stream_per_sample(
    stream: VarlenTokenStream,
    pre_tokens: torch.Tensor,
    pre_modality_ids: torch.Tensor,
) -> VarlenTokenStream:
    """Insert dense `(B, n, D)` side tokens at the start of every sequence, the `side` tokens stay as they are."""
    new_tokens, new_cu = prepend_values_per_sample(stream.tokens, stream.cu_seqlens, pre_tokens)
    new_mids, _ = prepend_values_per_sample(stream.modality_ids, stream.cu_seqlens, pre_modality_ids)

    return VarlenTokenStream(
        tokens=new_tokens,
        cu_seqlens=new_cu,
        max_seqlen=stream.max_seqlen + pre_tokens.shape[1],
        modality_ids=new_mids,
        side=stream.side,
    )


def split_prepended_stream(
    stream: VarlenTokenStream,
    n_pre: int,
) -> tuple[torch.Tensor, VarlenTokenStream]:
    """Inverse of `prepend_stream_per_sample`.

    Returns the dense `(B, n_pre, D)` prepended tokens and the main stream without them.
    """
    pre_tokens, main_tokens, cu_main = split_prepended_values(stream.tokens, stream.cu_seqlens, n_pre)
    _, main_mids, _ = split_prepended_values(stream.modality_ids, stream.cu_seqlens, n_pre)

    main = VarlenTokenStream(
        tokens=main_tokens,
        cu_seqlens=cu_main,
        max_seqlen=stream.max_seqlen - n_pre,
        modality_ids=main_mids,
        side=stream.side,
    )
    return pre_tokens, main


def join_streams(streams: Sequence[VarlenTokenStream]) -> VarlenTokenStream:
    """Return one stream with the samples of all streams, one stream after the other, and all filler at the end.

    The streams need the same groups of side tokens.
    """
    if len(streams) == 1:
        return streams[0]

    tokens = torch.cat([stream.tokens for stream in streams])
    position = torch.arange(tokens.shape[0], device=tokens.device)

    rows = position
    cu_seqlens = [streams[0].cu_seqlens[:1]]
    for stream in streams:
        cu_seqlens.append(stream.cu_seqlens[1:] + cu_seqlens[-1][-1])
        # the rows after this stream come from behind its filler
        n_filler = stream.tokens.shape[0] - stream.cu_seqlens[-1]
        rows = rows + torch.where(position >= cu_seqlens[-1][-1], n_filler, 0)

    # past the last sample, where nothing reads them, they all repeat the last row
    rows = rows.clamp(max=tokens.shape[0] - 1)

    side: SideTokens | None = None
    sides = [stream.side for stream in streams if stream.side is not None]
    if sides:
        side = SideTokens(
            tokens=torch.cat([s.tokens for s in sides]),
            modality_ids=torch.cat([s.modality_ids for s in sides]),
            slices=sides[0].slices,
        )

    return VarlenTokenStream(
        tokens=tokens[rows],
        cu_seqlens=torch.cat(cu_seqlens),
        max_seqlen=max(stream.max_seqlen for stream in streams),
        modality_ids=torch.cat([stream.modality_ids for stream in streams])[rows],
        side=side,
    )


def pad_stream_to_dense(stream: VarlenTokenStream) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad the main tokens to `(B, max_seqlen, D)` and return them with the bool mask of the real ones.

    Only for backbones that are dense-internal by design (DeepSets). The
    attention path never converts - it stays packed end to end.
    """
    return pad_sequences(stream.tokens, stream.cu_seqlens, stream.max_seqlen)
