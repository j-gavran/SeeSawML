import torch

from seesawml.models.embeddings.config import DenseTokenStream, VarlenTokenStream


def varlen_seq_index(cu_seqlens: torch.Tensor, t_total: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(seq_id, local_pos)` long tensors of shape `(t_total,)`.

    `seq_id[i]` is the sample index of packed token `i`, `local_pos[i]` its
    position within that sample. Use clamp for compile stability, so idle
    threads get the last sample and position.
    """
    device = cu_seqlens.device
    cu_long = cu_seqlens.to(torch.long)
    lens = cu_long[1:] - cu_long[:-1]
    n_samples = int(cu_long.shape[0] - 1)

    # `output_size` makes the shapes static, so nothing here syncs or breaks a compiled graph
    seq_id = torch.repeat_interleave(torch.arange(n_samples, device=device), lens, output_size=t_total)
    local_pos = torch.arange(t_total, device=device) - cu_long[:-1].repeat_interleave(lens, output_size=t_total)
    # in range on every real token, clamped for the idle threads
    return seq_id.clamp(min=0, max=n_samples - 1), local_pos.clamp(min=0)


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

    cu_long = cu_seqlens.to(torch.long)
    lens = cu_long[1:] - cu_long[:-1]

    new_cu = cu_seqlens + (torch.arange(b + 1, device=device, dtype=torch.int32) * n)

    t_out = t + b * n

    # token i of sample s moves to position i + (s + 1) * n, clamped for the idle threads
    seq_id = torch.repeat_interleave(torch.arange(b, device=device), lens, output_size=t)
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

    cu_long = cu_seqlens.to(torch.long)
    lens_main = cu_long[1:] - cu_long[:-1] - n_pre

    t_all = values.shape[0]

    # the n_pre slots of sample s start at cu[s], clamped for the idle threads (see `varlen_seq_index`)
    pre_idx = (cu_long[:-1].unsqueeze(1) + torch.arange(n_pre, device=device).unsqueeze(0)).clamp(min=0, max=t_all - 1)
    pre = values[pre_idx.reshape(-1)].reshape(b, n_pre, *values.shape[1:])

    # token i of sample s sits at i + (s + 1) * n_pre, the inverse of the prepend, clamped likewise
    t_main = t_all - b * n_pre
    seq_id = torch.repeat_interleave(torch.arange(b, device=device), lens_main, output_size=t_main)
    src_main = (torch.arange(t_main, device=device) + (seq_id + 1) * n_pre).clamp(min=0, max=t_all - 1)
    main = values[src_main]

    cu_main = cu_seqlens - (torch.arange(b + 1, device=device, dtype=torch.int32) * n_pre)
    return pre, main, cu_main


def prepend_stream_per_sample(
    stream: VarlenTokenStream,
    pre_tokens: torch.Tensor,
    pre_modality_ids: torch.Tensor,
) -> VarlenTokenStream:
    """Insert dense `(B, n, D)` side tokens at the start of every sequence.

    Prepended slots get zero kinematics and `has_kin=False`. `side`,
    `source_ids` and `source_name_indices` pass through untouched (they are
    per-sample, not per-token layouts).
    """
    n = pre_tokens.shape[1]
    new_tokens, new_cu = prepend_values_per_sample(stream.tokens, stream.cu_seqlens, pre_tokens)
    new_mids, _ = prepend_values_per_sample(stream.modality_ids, stream.cu_seqlens, pre_modality_ids)

    new_kin: torch.Tensor | None = None
    new_has_kin: torch.Tensor | None = None
    if stream.kinematics is not None:
        b = pre_tokens.shape[0]
        pre_kin = stream.kinematics.new_zeros(b, n, stream.kinematics.shape[-1])
        new_kin, _ = prepend_values_per_sample(stream.kinematics, stream.cu_seqlens, pre_kin)

        has_kin = stream.has_kin
        if has_kin is None:
            has_kin = torch.ones(stream.tokens.shape[0], dtype=torch.bool, device=stream.tokens.device)

        pre_has = torch.zeros(b, n, dtype=torch.bool, device=stream.tokens.device)
        new_has_kin, _ = prepend_values_per_sample(has_kin, stream.cu_seqlens, pre_has)

    return VarlenTokenStream(
        tokens=new_tokens,
        cu_seqlens=new_cu,
        max_seqlen=stream.max_seqlen + n,
        modality_ids=new_mids,
        kinematics=new_kin,
        has_kin=new_has_kin,
        side=stream.side,
        source_ids=stream.source_ids,
        source_name_indices=stream.source_name_indices,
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

    main_kin: torch.Tensor | None = None
    main_has_kin: torch.Tensor | None = None
    if stream.kinematics is not None:
        _, main_kin, _ = split_prepended_values(stream.kinematics, stream.cu_seqlens, n_pre)
    if stream.has_kin is not None:
        _, main_has_kin, _ = split_prepended_values(stream.has_kin, stream.cu_seqlens, n_pre)

    main = VarlenTokenStream(
        tokens=main_tokens,
        cu_seqlens=cu_main,
        max_seqlen=stream.max_seqlen - n_pre,
        modality_ids=main_mids,
        kinematics=main_kin,
        has_kin=main_has_kin,
        side=stream.side,
        source_ids=stream.source_ids,
        source_name_indices=stream.source_name_indices,
    )
    return pre_tokens, main


def pad_stream_to_dense(stream: VarlenTokenStream) -> DenseTokenStream:
    """Pad a packed stream to a `(B, max_seqlen, D)` dense stream.

    Only for backbones that are dense-internal by design (DeepSets). The
    attention path never converts - it stays packed end to end.
    """
    tokens = stream.tokens  # [T, D]
    T, D = tokens.shape
    device = tokens.device

    B = stream.cu_seqlens.shape[0] - 1
    N = stream.max_seqlen
    seq_id, local_pos = varlen_seq_index(stream.cu_seqlens, T)
    local_pos = local_pos.clamp(max=N - 1)  # idle threads again (see `varlen_seq_index`)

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
        source_ids=stream.source_ids,
        source_name_indices=stream.source_name_indices,
    )
