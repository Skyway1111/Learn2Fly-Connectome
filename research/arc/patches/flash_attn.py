"""Zero-compile FlashAttention-2 varlen shim backed by PyTorch 2.9's native C++/CUDA
`aten._flash_attention_forward` and `aten._flash_attention_backward` (Blackwell sm_120 native).
"""

from typing import Optional
import torch


@torch.library.custom_op("mdlarc_fa::varlen_fwd", mutates_args=())
def _varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    scale: Optional[float],
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        int(max_seqlen_q), int(max_seqlen_k),
        float(dropout_p), bool(causal), False, scale=scale,
    )
    return out, lse, rng_state, unused


@_varlen_fwd.register_fake
def _varlen_fwd_fake(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, scale, causal):
    out = torch.empty_like(q)
    # lse shape for packed varlen is (n_heads, total_q)
    lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
    _rng_dtype = torch.uint64 if tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 10) else torch.int64
    rng_state = torch.empty((2,), dtype=_rng_dtype, device="cpu")
    unused = torch.empty((), dtype=torch.float32, device=q.device)
    return out, lse, rng_state, unused


@torch.library.custom_op("mdlarc_fa::varlen_bwd", mutates_args=())
def _varlen_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    scale: Optional[float],
    causal: bool,
    rng_state: torch.Tensor,
    unused: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv = torch.ops.aten._flash_attention_backward(
        dout.contiguous(), q, k, v, out, lse,
        cu_seqlens_q, cu_seqlens_k,
        int(max_seqlen_q), int(max_seqlen_k),
        float(dropout_p), bool(causal),
        rng_state, unused, scale=scale,
    )
    return dq, dk, dv


@_varlen_bwd.register_fake
def _varlen_bwd_fake(dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, scale, causal, rng_state, unused):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, scale, causal = inputs
    out, lse, rng_state, unused = output
    ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng_state, unused)
    ctx.max_q = int(max_q)
    ctx.max_k = int(max_k)
    ctx.dropout_p = float(dropout_p)
    ctx.scale = scale
    ctx.causal = bool(causal)


def _backward(ctx, dout, _dlse, _drng, _dunused):
    q, k, v, out, lse, cu_q, cu_k, rng_state, unused = ctx.saved_tensors
    dq, dk, dv = _varlen_bwd(
        dout, q, k, v, out, lse, cu_q, cu_k,
        ctx.max_q, ctx.max_k, ctx.dropout_p, ctx.scale, ctx.causal,
        rng_state, unused,
    )
    return dq, dk, dv, None, None, None, None, None, None, None


_varlen_fwd.register_autograd(_backward, setup_context=_setup_context)


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    **kwargs,
) -> torch.Tensor:
    out, _, _, _ = _varlen_fwd(
        q.contiguous(), k.contiguous(), v.contiguous(),
        cu_seqlens_q, cu_seqlens_k,
        int(max_seqlen_q), int(max_seqlen_k),
        float(dropout_p), softmax_scale, bool(causal),
    )
    return out


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    return flash_attn_varlen_func(
        qkv[:, 0], qkv[:, 1], qkv[:, 2],
        cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
    )


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    return flash_attn_varlen_func(
        q, kv[:, 0], kv[:, 1],
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
    )
