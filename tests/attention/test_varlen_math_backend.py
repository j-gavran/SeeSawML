"""Tests for the plain-torch `math` varlen kernel: pad each sequence, run SDPA with the bias, unpad.

It is the reference kernel, and every backend runs it off CUDA, such as on a CPU and in the ONNX
export. So it must match a per-sample SDPA loop on every layout a pack can take.
"""

from dataclasses import replace
from pathlib import Path

import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
from seesawml.models.attention.attend import (
    VARLEN_BACKENDS,
    PairBias,
    _flash_attn_kernel,
    math_varlen_attention,
    varlen_attention,
)
from seesawml.models.attention.layers import VarlenAttention

from tests.pair_bias import full_table, random_pair_bias

H, DIM_HEAD, DIM = 3, 8, 24

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the triton kernel requires CUDA")

# (query lengths, key lengths, with a bias)
LAYOUTS = [
    ([3, 0, 4], [3, 0, 4], False),
    ([3, 0, 4], [3, 0, 4], True),
    ([2, 2, 2], [3, 0, 5], False),
    ([5], [5], False),
    ([5], [5], True),
    ([0], [0], False),
    ([0], [0], True),
    ([2], [0], False),
    ([0, 0], [0, 0], False),
    ([0, 0], [0, 0], True),
    ([1, 2], [0, 0], False),
]
LAYOUT_IDS = [
    "empty-sequence",
    "empty-sequence-bias",
    "cross-without-keys",
    "one-sequence",
    "one-sequence-bias",
    "one-empty-sequence",
    "one-empty-sequence-bias",
    "one-sequence-without-keys",
    "no-tokens",
    "no-tokens-bias",
    "no-keys",
]


def _cu_seqlens(lengths: list[int], device: torch.device | str = "cpu") -> torch.Tensor:
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=device)
    cu[1:] = torch.tensor(lengths, dtype=torch.int32, device=device).cumsum(0)
    return cu


def _make_inputs(
    lengths_q: list[int],
    lengths_k: list[int],
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make the packs `q`, `k` and `v`."""
    torch.manual_seed(sum(lengths_q) + 3 * sum(lengths_k))
    q = torch.randn(sum(lengths_q), H, DIM_HEAD, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(sum(lengths_k), H, DIM_HEAD, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(sum(lengths_k), H, DIM_HEAD, dtype=dtype, device=device, requires_grad=True)
    return q, k, v


def _per_sample_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    bias: torch.Tensor | None,
    causal: bool = False,
) -> torch.Tensor:
    """Run SDPA on each sequence by itself, with zeros for a sequence without keys."""
    out = q * 0  # keeps the autograd graph when no sequence has keys
    for b in range(cu_seqlens_q.shape[0] - 1):
        start_q, stop_q = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        start_k, stop_k = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
        if stop_q == start_q or stop_k == start_k:
            continue

        mask = q.new_zeros(1, 1, stop_q - start_q, stop_k - start_k)
        if bias is not None:
            mask = mask + bias[b : b + 1, :, : stop_q - start_q, : stop_k - start_k]
        if causal:
            mask = mask.masked_fill(torch.ones_like(mask, dtype=torch.bool).triu(diagonal=1), float("-inf"))

        sample = F.scaled_dot_product_attention(
            q[start_q:stop_q].transpose(0, 1).unsqueeze(0),
            k[start_k:stop_k].transpose(0, 1).unsqueeze(0),
            v[start_k:stop_k].transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            scale=DIM_HEAD**-0.5,
        )
        out[start_q:stop_q] = sample[0].transpose(0, 1)

    return out


def _gradients(out: torch.Tensor, inputs: list[torch.Tensor], weight: torch.Tensor) -> list[torch.Tensor]:
    """Return the gradients of `(out * weight).sum()`, with zeros for an input it does not read."""
    grads = torch.autograd.grad((out * weight).sum(), inputs, allow_unused=True)
    result = []
    for grad, tensor in zip(grads, inputs, strict=True):
        result.append(torch.zeros_like(tensor) if grad is None else grad)
    return result


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(("lengths_q", "lengths_k", "with_bias"), LAYOUTS, ids=LAYOUT_IDS)
def test_math_kernel_matches_a_per_sample_loop(
    lengths_q: list[int], lengths_k: list[int], with_bias: bool, causal: bool
) -> None:
    """The output and the gradients equal SDPA run on each sequence alone, and stay finite."""
    q, k, v = _make_inputs(lengths_q, lengths_k)
    cu_q, cu_k = _cu_seqlens(lengths_q), _cu_seqlens(lengths_k)
    inputs = [q, k, v]
    bias = table = None
    if with_bias:
        bias = random_pair_bias(lengths_q, H, n_free=1, dtype=torch.float64)
        table = full_table(bias, lengths_q)
        inputs.append(bias.rows)

    sizes = (cu_q, cu_k, max(lengths_q), max(lengths_k), DIM_HEAD**-0.5)
    out = math_varlen_attention(q, k, v, *sizes, bias=bias, causal=causal)
    ref = _per_sample_attention(q, k, v, cu_q, cu_k, table, causal)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=0)

    weight = torch.randn_like(out)
    for grad, ref_grad in zip(_gradients(out, inputs, weight), _gradients(ref, inputs, weight), strict=True):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, ref_grad, atol=1e-12, rtol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_exported_event_matches_a_per_sample_loop(tmp_path: Path, causal: bool) -> None:
    """An export traces one event without padding, and its graph takes an event of another length."""

    class Attend(torch.nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            cu = _cu_seqlens([6])
            return math_varlen_attention(q, k, v, cu, cu, 6, 6, DIM_HEAD**-0.5, causal=causal)

    names = ["q", "k", "v"]
    path = tmp_path / "attention.onnx"
    torch.onnx.export(
        Attend(),
        _make_inputs([6], [6], torch.float32),
        path,
        input_names=names,
        dynamic_axes={name: {0: "tokens"} for name in names},
        opset_version=17,
        dynamo=False,
    )

    q, k, v = _make_inputs([4], [4], torch.float32)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {name: x.detach().numpy() for name, x in zip(names, (q, k, v), strict=True)})

    cu = _cu_seqlens([4])
    ref = _per_sample_attention(q, k, v, cu, cu, None, causal)
    torch.testing.assert_close(torch.from_numpy(out), ref.detach(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", VARLEN_BACKENDS)
def test_every_backend_runs_the_math_kernel_off_cuda(backend: str) -> None:
    """Off CUDA no other kernel can run, so every backend gives the `math` result, bias included."""
    q, k, v = _make_inputs([3, 0, 4], [3, 0, 4], dtype=torch.float32)
    bias = random_pair_bias([3, 0, 4], H)
    cu = _cu_seqlens([3, 0, 4])

    out = varlen_attention(q, k, v, cu, cu, 4, 4, DIM_HEAD**-0.5, backend, bias=bias)
    ref = math_varlen_attention(q, k, v, cu, cu, 4, 4, DIM_HEAD**-0.5, bias=bias)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize(("lengths_q", "lengths_k"), [([3, 0, 4, 1], [3, 0, 4, 1]), ([2, 2, 2], [3, 0, 5])])
def test_math_kernel_matches_triton_on_cuda(lengths_q: list[int], lengths_k: list[int]) -> None:
    """On CUDA the `math` kernel gives the output and the gradients of the triton kernel."""
    q, k, v = _make_inputs(lengths_q, lengths_k, dtype=torch.float32, device="cuda")
    bias = random_pair_bias(lengths_q, H, n_free=1, device="cuda") if lengths_q == lengths_k else None
    inputs = [q, k, v] if bias is None else [q, k, v, bias.rows]
    cu_q, cu_k = _cu_seqlens(lengths_q, "cuda"), _cu_seqlens(lengths_k, "cuda")
    args = (q, k, v, cu_q, cu_k, max(lengths_q), max(lengths_k), DIM_HEAD**-0.5)

    out_math = varlen_attention(*args, "math", bias=bias)
    out_triton = varlen_attention(*args, "triton", bias=bias)
    torch.testing.assert_close(out_math, out_triton, atol=1e-4, rtol=1e-4)

    weight = torch.randn_like(out_math)
    grads_math = _gradients(out_math, inputs, weight)
    grads_triton = _gradients(out_triton, inputs, weight)
    for grad_math, grad_triton in zip(grads_math, grads_triton, strict=True):
        assert torch.isfinite(grad_math).all()
        torch.testing.assert_close(grad_math, grad_triton, atol=1e-4, rtol=1e-4)


@requires_cuda
def test_math_kernel_compiles_in_one_graph() -> None:
    """A layer on the `math` kernel compiles with `fullgraph` and matches eager on several packs and one sequence."""
    layer = VarlenAttention(DIM, heads=H, dim_head=DIM_HEAD, dropout=0.0, varlen_backend="math").cuda()

    torch._dynamo.reset()
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)

    for lengths in ([3, 0, 4, 1], [2, 5], [6]):
        torch.manual_seed(len(lengths))
        x = torch.randn(sum(lengths), DIM, device="cuda")
        bias = random_pair_bias(lengths, H, device="cuda")
        cu = _cu_seqlens(lengths, "cuda")
        torch.testing.assert_close(compiled(x, cu, max(lengths), bias=bias), layer(x, cu, max(lengths), bias=bias))


def _skip_if_missing(backend: str) -> None:
    """Skip the test when the kernel cannot run here."""
    if backend != "math" and not torch.cuda.is_available():
        pytest.skip("the kernel requires CUDA")
    if backend == "kernels":
        try:
            _flash_attn_kernel()
        except Exception as err:  # noqa: BLE001 - hub unreachable or no matching build
            pytest.skip(f"kernels-community/flash-attn2 unavailable: {err}")


@pytest.mark.parametrize("backend", ["kernels", "flash", "mem_efficient"])
def test_every_kernel_without_a_bias_is_causal(backend: str) -> None:
    """The output and the gradients equal a causal SDPA run on each sequence alone."""
    _skip_if_missing(backend)
    dtype, tolerance = (torch.float32, 1e-4) if backend == "mem_efficient" else (torch.bfloat16, 3e-2)
    lengths = [5, 1, 70, 3]
    inputs = _make_inputs(lengths, lengths, dtype, "cuda")
    cu = _cu_seqlens(lengths, "cuda")

    out = varlen_attention(*inputs, cu, cu, 70, 70, DIM_HEAD**-0.5, backend, causal=True).float()
    q, k, v = (x.float() for x in inputs)
    ref = _per_sample_attention(q, k, v, cu, cu, None, causal=True)
    torch.testing.assert_close(out, ref, atol=tolerance, rtol=tolerance)

    weight = torch.randn_like(ref)
    grads, ref_grads = (_gradients(x, list(inputs), weight) for x in (out, ref))
    for grad, ref_grad in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(grad, ref_grad, atol=4 * tolerance, rtol=tolerance)


@pytest.mark.parametrize("cross", [False, True], ids=["self", "cross"])
@pytest.mark.parametrize("backend", [name for name in VARLEN_BACKENDS if name != "cudnn"])
def test_no_kernel_reads_the_padding_after_the_last_sequence(backend: str, cross: bool) -> None:
    """A pack with rows after its last sequence gives the output and the gradients of the pack without them.

    Without `cudnn`, which hangs or is missing on some GPUs.
    """
    _skip_if_missing(backend)
    device = "cpu" if backend == "math" else "cuda"
    dtype = torch.float32 if backend in ("math", "mem_efficient") else torch.bfloat16
    lengths_k = [3, 1, 4]
    lengths_q = [2, 2, 2] if cross else lengths_k
    q, k, v = _make_inputs(lengths_q, lengths_k, dtype, device)
    cu_q, cu_k = _cu_seqlens(lengths_q, device), _cu_seqlens(lengths_k, device)
    sizes = (cu_q, cu_k, max(lengths_q), max(lengths_k), DIM_HEAD**-0.5, backend)
    bias = padded_bias = None
    if backend in ("math", "triton") and not cross:
        bias = random_pair_bias(lengths_q, H, dtype=dtype, device=device)
        padded_bias = replace(bias, slots=torch.cat([bias.slots, torch.arange(7, device=device)]))

    out = varlen_attention(q, k, v, *sizes, bias=bias)
    weight = torch.randn_like(out)
    grads = _gradients(out, [q, k, v], weight)

    # values that would show in every output
    padded = [
        torch.cat([x.detach(), torch.full_like(x[:1], 1e3).expand(7, -1, -1)]).requires_grad_() for x in (q, k, v)
    ]
    q_padded, k_padded, v_padded = padded
    out_padded = varlen_attention(q_padded, k_padded, v_padded, *sizes, bias=padded_bias)
    assert out_padded.shape == q_padded.shape and torch.isfinite(out_padded).all()
    torch.testing.assert_close(out_padded[: len(out)], out)

    # the layers after it give the padding no gradient
    weight = torch.cat([weight, torch.zeros_like(q_padded[len(out) :])])
    for grad, exact in zip(_gradients(out_padded, padded, weight), grads, strict=True):
        torch.testing.assert_close(grad[: len(exact)], exact)
        assert (grad[len(exact) :] == 0).all()


def _padded_slots(bias: PairBias, lens: list[int]) -> torch.Tensor:
    """Return the slots of the events as `(B, L)`, -1 behind the last token of each."""
    slots = torch.full((len(lens), max(lens)), -1)
    for event, own in enumerate(bias.slots.split(lens)):
        slots[event, : len(own)] = own

    return slots


def test_dense_of_one_event() -> None:
    """The second token is the object 0 and the third the object 1, the first token has no object."""
    rows = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])  # the pairs 0-0, 1-0 and 1-1
    bias = PairBias(rows, starts=torch.tensor([0]), slots=torch.tensor([-1, 0, 1]))
    dense = bias.dense(bias.slots.unsqueeze(0))

    want = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 3.0]])
    assert torch.equal(dense, torch.stack([want, 10.0 * want]).unsqueeze(0))


@pytest.mark.parametrize("n_free", [0, 2])
@pytest.mark.parametrize("lens", [[3, 12, 1, 7], [1], [0, 4, 0, 2, 0], [2, 2]])
def test_dense_matches_the_table(lens: list[int], n_free: int) -> None:
    """Every entry and the gradient of every row are those of the table, also without any object."""
    bias = random_pair_bias(lens, heads=3, n_free=n_free)
    got, want = bias.dense(_padded_slots(bias, lens)), full_table(bias, lens)
    assert torch.equal(got, want)
    assert torch.equal(got, got.transpose(-1, -2))

    weight = torch.randn_like(want)
    grads = [torch.autograd.grad((out * weight).sum(), bias.rows)[0] for out in (got, want)]
    torch.testing.assert_close(*grads)
