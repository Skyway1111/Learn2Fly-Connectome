"""
Autoresearch pretraining script. Single-GPU, single-file.
Cherry-picked and simplified from nanochat.
Usage: uv run train.py
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import math
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# CorticoFly-BPE v11 (Phase 5D): Asymmetric 1L(2x)+4U(4x) Cortex + 147k PK + 8.4M Bouton + Causal Gamma
# ---------------------------------------------------------------------------

MB_DIM = 64
MB_LR = 0.25
MB_WD = 0.01
MB_V_DECAY = 0.995
MB_TRUST_C0 = 2.0


@triton.jit
def _claw_hash_kernel(
    x_ptr, idx_ptr, sgn_ptr, B, T,
    mask_bg, mask_tg, mask_sk,
    off_bg2, off_tg1, off_sk1,
    BLOCK: tl.constexpr,
):
    """Fused uint32 Murmur3 causal BPE claws: 2x Bigram + 1x Trigram + 1x Skip-Bigram(t0,t2) (K=4)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    N = B * T
    m = offs < N
    t = offs % T
    base = (offs // T) * T

    t0 = tl.load(x_ptr + offs, mask=m, other=0).to(tl.uint32)
    t1 = tl.load(x_ptr + base + tl.maximum(t - 1, 0), mask=m & (t >= 1), other=0).to(tl.uint32)
    t2 = tl.load(x_ptr + base + tl.maximum(t - 2, 0), mask=m & (t >= 2), other=0).to(tl.uint32)

    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)

    # Bigram 1 (t0, t1)
    h1 = t0 ^ (t1 * tl.full((), 2654435761, tl.uint32))
    h1 = (h1 ^ (h1 >> 16)) * c1
    h1 = (h1 ^ (h1 >> 13)) * c2
    h1 = h1 ^ (h1 >> 16)

    # Bigram 2 (t0, t1) independent salt
    h2 = (t0 * tl.full((), 2246822519, tl.uint32)) ^ (t1 * tl.full((), 3266489917, tl.uint32))
    h2 = (h2 ^ (h2 >> 16)) * c1
    h2 = (h2 ^ (h2 >> 13)) * c2
    h2 = h2 ^ (h2 >> 16)

    # Trigram (t0, t1, t2)
    h3 = h1 ^ (t2 * tl.full((), 2246822519, tl.uint32))
    h3 = (h3 ^ (h3 >> 16)) * c1
    h3 = (h3 ^ (h3 >> 13)) * c2
    h3 = h3 ^ (h3 >> 16)

    # Skip-Bigram (t0, t2) for gapped syntactic templates
    h4 = (t0 * tl.full((), 3266489917, tl.uint32)) ^ (t2 * tl.full((), 2654435761, tl.uint32))
    h4 = (h4 ^ (h4 >> 16)) * c1
    h4 = (h4 ^ (h4 >> 13)) * c2
    h4 = h4 ^ (h4 >> 16)

    out_base = offs * 4
    tl.store(idx_ptr + out_base + 0, (h1 & mask_bg).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 1, ((h2 & mask_bg) + off_bg2).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 2, ((h3 & mask_tg) + off_tg1).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 3, ((h4 & mask_sk) + off_sk1).to(tl.int32), mask=m)

    # L2-normalized multi-scale claw amplitudes (2*0.54^2 + 0.50^2 + 0.41^2 = 1.001)
    s_bg = 0.54
    s_tg = 0.50
    s_sk = 0.41
    tl.store(sgn_ptr + out_base + 0, tl.where((h1 >> 31) != 0, s_bg, -s_bg).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 1, tl.where((h2 >> 31) != 0, s_bg, -s_bg).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 2, tl.where((h3 >> 31) != 0, s_tg, -s_tg).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 3, tl.where((h4 >> 31) != 0, s_sk, -s_sk).to(tl.bfloat16), mask=m)


@triton.jit
def _mbon_gather_kernel(W_ptr, idx_ptr, sgn_ptr, out_ptr, N_tok, K: tl.constexpr, D: tl.constexpr):
    """Fused zero-allocation sparse MBON gather across all N_tok tokens."""
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    d = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    base_k = tok * K
    for ki in range(K):
        row = tl.load(idx_ptr + base_k + ki).to(tl.int64)
        s = tl.load(sgn_ptr + base_k + ki).to(tl.float32)
        w = tl.load(W_ptr + row * D + d)
        acc += s * w
    tl.store(out_ptr + tok * D + d, acc.to(tl.bfloat16))


@triton.jit
def _mbon_bwd_claim_slots(
    idx_ptr, last_step_ptr, slot_map_ptr, active_rows_ptr,
    slot_cnt_ptr, g_acc_ptr, n_active_ptr,
    N_pairs, cur_step, D: tl.constexpr,
):
    """Pass 1A: Lock-free compact slot claim per unique row (zero sort, zero spin, zero sync)."""
    pair = tl.program_id(0)
    if pair >= N_pairs:
        return
    r = tl.load(idx_ptr + pair).to(tl.int64)
    old_step = tl.atomic_xchg(last_step_ptr + r, cur_step)
    if old_step == cur_step:
        return
    slot = tl.atomic_add(n_active_ptr, 1)
    tl.store(slot_map_ptr + r, slot)
    tl.store(active_rows_ptr + slot, r.to(tl.int32))
    tl.store(slot_cnt_ptr + slot, 0)
    d = tl.arange(0, D)
    tl.store(g_acc_ptr + slot.to(tl.int64) * D + d, 0.0)


@triton.jit
def _mbon_bwd_accum_grads(
    idx_ptr, sgn_ptr, grad_out_ptr, slot_map_ptr, slot_cnt_ptr, g_acc_ptr,
    N_pairs, K: tl.constexpr, D: tl.constexpr,
):
    """Pass 1B: Accumulate exact summed gradient g_sum & true token count per active slot."""
    pair = tl.program_id(0)
    if pair >= N_pairs:
        return
    r = tl.load(idx_ptr + pair).to(tl.int64)
    s = tl.load(sgn_ptr + pair).to(tl.float32)
    slot = tl.load(slot_map_ptr + r).to(tl.int64)
    tl.atomic_add(slot_cnt_ptr + slot, 1)
    tok = pair // K
    d = tl.arange(0, D)
    g = tl.load(grad_out_ptr + tok * D + d).to(tl.float32) * s
    tl.atomic_add(g_acc_ptr + slot * D + d, g)


@triton.jit
def _mbon_bwd_apply_rmsprop(
    W_ptr, v_ptr, cnt_ptr, ucnt_ptr,
    active_rows_ptr, slot_cnt_ptr, g_acc_ptr, n_active_ptr,
    lr, wd,
    BETA2: tl.constexpr, C0: tl.constexpr, D: tl.constexpr,
):
    """Pass 2: Exact per-unique-row Leaky-Floor Adagrad (Benna-Fusi consolidation, no atomics on W!)."""
    slot = tl.program_id(0)
    n_act = tl.load(n_active_ptr)
    if slot >= n_act:
        return
    r = tl.load(active_rows_ptr + slot).to(tl.int64)
    n = tl.load(slot_cnt_ptr + slot)

    d = tl.arange(0, D)
    g_sum = tl.load(g_acc_ptr + slot.to(tl.int64) * D + d)
    g_sq = tl.sum(g_sum * g_sum, axis=0) / D

    c_new = tl.load(cnt_ptr + r) + n
    tl.store(cnt_ptr + r, c_new)

    u_new = tl.load(ucnt_ptr + r) + 1
    tl.store(ucnt_ptr + r, u_new)

    v_old = tl.load(v_ptr + r)
    # Leaky-floor Adagrad (Benna-Fusi consolidation): exact 1/sqrt(u) for rare/medium KCs, saturates at 1/sqrt(200) so frequent KCs never freeze!
    v_new = BETA2 * v_old + g_sq
    tl.store(v_ptr + r, v_new)

    # Empirical-Bayes trust (update-step warmup prevents memorizing step-0 random lm_head!)
    u_f = u_new.to(tl.float32)
    trust = u_f / (u_f + C0)
    step_scale = lr * trust * tl.rsqrt(v_new + 1e-14)

    w = tl.load(W_ptr + r * D + d)
    w = w * (1.0 - lr * wd) - step_scale * g_sum
    tl.store(W_ptr + r * D + d, w)


_MB_STAGE_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}


def _get_mb_stage(N_pairs: int, D: int, dev: torch.device) -> tuple[torch.Tensor, ...]:
    key = (N_pairs, D, dev.index or 0)
    buf = _MB_STAGE_CACHE.get(key)
    if buf is None:
        buf = (
            torch.zeros(1, dtype=torch.int32, device=dev),
            torch.empty(N_pairs, dtype=torch.int32, device=dev),
            torch.empty(N_pairs, dtype=torch.int32, device=dev),
            torch.empty((N_pairs, D), dtype=torch.float32, device=dev),
        )
        _MB_STAGE_CACHE[key] = buf
    return buf


@torch.library.custom_op("corticofly::claw_hash", mutates_args=())
def _claw_hash_op(
    idx: torch.Tensor,
    mask_bg: int, mask_tg: int, mask_sk: int,
    off_bg2: int, off_tg1: int, off_sk1: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = idx.shape
    k_idx = torch.empty((B, T, 4), dtype=torch.int32, device=idx.device)
    k_sgn = torch.empty((B, T, 4), dtype=torch.bfloat16, device=idx.device)
    grid = (triton.cdiv(B * T, 256),)
    _claw_hash_kernel[grid](
        idx, k_idx, k_sgn, B, T,
        mask_bg, mask_tg, mask_sk,
        off_bg2, off_tg1, off_sk1,
        BLOCK=256,
    )
    return k_idx, k_sgn


@_claw_hash_op.register_fake
def _claw_hash_fake(
    idx: torch.Tensor,
    mask_bg: int, mask_tg: int, mask_sk: int,
    off_bg2: int, off_tg1: int, off_sk1: int,
):
    B, T = idx.shape
    return (
        torch.empty((B, T, 4), dtype=torch.int32, device=idx.device),
        torch.empty((B, T, 4), dtype=torch.bfloat16, device=idx.device),
    )


@torch.library.custom_op("corticofly::mbon_gather", mutates_args=())
def _mbon_gather_op(W: torch.Tensor, idx: torch.Tensor, sgn: torch.Tensor) -> torch.Tensor:
    N_tok, K = idx.shape
    D = W.shape[1]
    out = torch.empty((N_tok, D), dtype=torch.bfloat16, device=W.device)
    _mbon_gather_kernel[(N_tok,)](W, idx, sgn, out, N_tok, K=K, D=D, num_warps=2)
    return out


@_mbon_gather_op.register_fake
def _mbon_gather_fake(W: torch.Tensor, idx: torch.Tensor, sgn: torch.Tensor):
    return torch.empty((idx.shape[0], W.shape[1]), dtype=torch.bfloat16, device=W.device)


@torch.library.custom_op(
    "corticofly::mbon_sparse_update",
    mutates_args=("W", "v", "cnt", "ucnt", "last_step", "slot_map", "step_t"),
)
def _mbon_sparse_update_op(
    W: torch.Tensor,
    v: torch.Tensor,
    cnt: torch.Tensor,
    ucnt: torch.Tensor,
    last_step: torch.Tensor,
    slot_map: torch.Tensor,
    idx: torch.Tensor,
    sgn: torch.Tensor,
    grad_out: torch.Tensor,
    lr_t: torch.Tensor,
    wd_t: torch.Tensor,
    step_t: torch.Tensor,
) -> None:
    """Zero-sync compact-slot Triton Sparse RMSProp (exact g_sum, zero torch.unique, zero D2H sync)."""
    N_tok, K = idx.shape
    D = grad_out.size(-1)
    N_pairs = N_tok * K
    idx_flat = idx.contiguous().view(-1)
    sgn_flat = sgn.contiguous().view(-1)
    grad_c = grad_out.contiguous()

    step_t.add_(1)
    cur_step = int(step_t.item())
    lr = float(lr_t.item())
    wd = float(wd_t.item())
    if lr <= 0.0:
        return

    n_active, active_rows, slot_cnt, g_acc = _get_mb_stage(N_pairs, D, W.device)
    n_active.zero_()

    _mbon_bwd_claim_slots[(N_pairs,)](
        idx_flat, last_step, slot_map, active_rows,
        slot_cnt, g_acc, n_active,
        N_pairs, cur_step, D=D, num_warps=2,
    )
    _mbon_bwd_accum_grads[(N_pairs,)](
        idx_flat, sgn_flat, grad_c, slot_map, slot_cnt, g_acc,
        N_pairs, K=K, D=D, num_warps=2,
    )
    _mbon_bwd_apply_rmsprop[(N_pairs,)](
        W, v, cnt, ucnt,
        active_rows, slot_cnt, g_acc, n_active,
        lr, wd,
        BETA2=MB_V_DECAY, C0=MB_TRUST_C0, D=D, num_warps=2,
    )


@_mbon_sparse_update_op.register_fake
def _mbon_sparse_update_fake(
    W, v, cnt, ucnt, last_step, slot_map, idx, sgn, grad_out, lr_t, wd_t, step_t,
):
    return None


@torch.library.custom_op("corticofly::mbon_lookup", mutates_args=())
def _mbon_lookup_op(
    W: torch.Tensor,
    v: torch.Tensor,
    cnt: torch.Tensor,
    ucnt: torch.Tensor,
    last_step: torch.Tensor,
    slot_map: torch.Tensor,
    idx: torch.Tensor,
    sgn: torch.Tensor,
    lr_t: torch.Tensor,
    wd_t: torch.Tensor,
    step_t: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    return _mbon_gather_op(W, idx, sgn)


@_mbon_lookup_op.register_fake
def _mbon_lookup_fake(
    W, v, cnt, ucnt, last_step, slot_map, idx, sgn, lr_t, wd_t, step_t, anchor,
):
    return torch.empty((idx.shape[0], W.shape[1]), dtype=torch.bfloat16, device=W.device)


def _mbon_setup_context(ctx, inputs, output):
    W, v, cnt, ucnt, last_step, slot_map, idx, sgn, lr_t, wd_t, step_t, _anchor = inputs
    ctx.save_for_backward(W, v, cnt, ucnt, last_step, slot_map, idx, sgn, lr_t, wd_t, step_t)


@triton.jit
def _mbon_grad_w_kernel(W_ptr, idx_ptr, grad_out_ptr, grad_w_ptr, N_tok, K: tl.constexpr, D: tl.constexpr):
    """Fused Triton gradient w.r.t. differentiable APL weights w: grad_w[tok, k] = dot(grad_out[tok], W[idx[tok, k]])."""
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    d = tl.arange(0, D)
    g = tl.load(grad_out_ptr + tok * D + d).to(tl.float32)
    base_k = tok * K
    for ki in range(K):
        row = tl.load(idx_ptr + base_k + ki).to(tl.int64)
        w = tl.load(W_ptr + row * D + d)
        dot = tl.sum(g * w, axis=0)
        tl.store(grad_w_ptr + base_k + ki, dot.to(tl.bfloat16))


@triton.jit
def _causal_gamma_kernel(
    x_ptr, out_tok_ptr, out_str_ptr,
    g_tag_ptr, g_tok_ptr, g_pos_ptr, g_cnt_ptr,
    T, bos_id, base_gen,
    M: tl.constexpr, MASK: tl.constexpr,
):
    """Strictly causal per-sequence within-document gamma-lobe episodic induction cache: grid=(B, 3).

    Runs Trigram (o=0), Bigram (o=1), and Unigram (o=2) in parallel on separate SMs!
    Resets instantaneously on bos_id via O(1) generation tag.
    """
    b = tl.program_id(0)
    order = tl.program_id(1)  # 0=trigram, 1=bigram, 2=unigram
    x_base = b.to(tl.int64) * T
    out_base = x_base * 3 + order
    tbl_base = (b.to(tl.int64) * 3 + order) * M

    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)
    pA = tl.full((), 2654435761, tl.uint32)
    pB = tl.full((), 2246822519, tl.uint32)
    pG = tl.full((), 0x9E3779B9, tl.uint32)

    doc_gen = base_gen.to(tl.uint32)
    doc_len = 0
    p1 = tl.full((), 0, tl.uint32)
    p2 = tl.full((), 0, tl.uint32)
    p3 = tl.full((), 0, tl.uint32)

    min_w = 4 if order == 0 else (3 if order == 1 else 2)
    min_q = 3 if order == 0 else (2 if order == 1 else 1)
    base_w = 0.65 if order == 0 else (0.60 if order == 1 else 0.50)
    decay_w = 1.0 - base_w
    inv_tau = (1.0 / 512.0) if order < 2 else (1.0 / 256.0)

    for t in range(T):
        t0_i = tl.load(x_ptr + x_base + t).to(tl.int32)
        t0 = t0_i.to(tl.uint32)
        if t0_i == bos_id:
            doc_gen = doc_gen + 1
            doc_len = 0
        else:
            doc_len = doc_len + 1

        gen_salt = doc_gen * pG

        # 1) WRITE completed causal transition ending at x[t] (strictly <= t)
        if doc_len >= min_w:
            if order == 0:
                hw = (p1 ^ (p2 * pA) ^ (p3 * pB)) ^ gen_salt
            elif order == 1:
                hw = (p1 ^ (p2 * pA)) ^ gen_salt
            else:
                hw = (p1 * pA) ^ gen_salt
            hw = (hw ^ (hw >> 16)) * c1
            hw = (hw ^ (hw >> 13)) * c2
            hw = hw ^ (hw >> 16)
            slot_w = (hw & MASK).to(tl.int64)
            tag_w = (hw | 1).to(tl.int32)
            off_w = tbl_base + slot_w
            old_t = tl.load(g_tag_ptr + off_w)
            old_tok = tl.load(g_tok_ptr + off_w)
            old_c = tl.load(g_cnt_ptr + off_w)
            new_c = tl.where((old_t == tag_w) & (old_tok == t0_i), old_c + 1, 1)
            tl.store(g_tag_ptr + off_w, tag_w)
            tl.store(g_tok_ptr + off_w, t0_i)
            tl.store(g_pos_ptr + off_w, t - 1)
            tl.store(g_cnt_ptr + off_w, new_c)

        # 2) QUERY current cue at t to predict y[t] = x[t+1]
        o_tok = 0
        o_str = 0.0
        if doc_len >= min_q:
            if order == 0:
                hq = (t0 ^ (p1 * pA) ^ (p2 * pB)) ^ gen_salt
            elif order == 1:
                hq = (t0 ^ (p1 * pA)) ^ gen_salt
            else:
                hq = (t0 * pA) ^ gen_salt
            hq = (hq ^ (hq >> 16)) * c1
            hq = (hq ^ (hq >> 13)) * c2
            hq = hq ^ (hq >> 16)
            slot_q = (hq & MASK).to(tl.int64)
            tag_q = (hq | 1).to(tl.int32)
            off_q = tbl_base + slot_q
            if tl.load(g_tag_ptr + off_q) == tag_q:
                o_tok = tl.load(g_tok_ptr + off_q)
                dt = tl.maximum(t - tl.load(g_pos_ptr + off_q), 1).to(tl.float32)
                cv = tl.load(g_cnt_ptr + off_q).to(tl.float32)
                o_str = (base_w + decay_w * tl.exp(-dt * inv_tau)) * tl.minimum(tl.log(1.0 + cv), 3.0)

        ob = out_base + t * 3
        tl.store(out_tok_ptr + ob, o_tok)
        tl.store(out_str_ptr + ob, o_str.to(tl.bfloat16))

        p3 = p2
        p2 = p1
        p1 = t0


@triton.jit
def _bouton_lookup_kernel(
    x_ptr, bt_tag_ptr, bt_tot_ptr, bt_tok_ptr, bt_cnt_ptr,
    out_tok_ptr, out_val_ptr,
    B, T, mask_tg, mask_fg, off_fg,
    BLOCK: tl.constexpr,
):
    """Tag-verified full-rank-8192 Sparse Bouton Head lookup: 4 Trigram + 4 4-gram slots (K=8, zero collision!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    N = B * T
    m = offs < N
    t = offs % T
    base = (offs // T) * T

    t0 = tl.load(x_ptr + offs, mask=m, other=0).to(tl.uint32)
    t1 = tl.load(x_ptr + base + tl.maximum(t - 1, 0), mask=m & (t >= 1), other=0).to(tl.uint32)
    t2 = tl.load(x_ptr + base + tl.maximum(t - 2, 0), mask=m & (t >= 2), other=0).to(tl.uint32)
    t3 = tl.load(x_ptr + base + tl.maximum(t - 3, 0), mask=m & (t >= 3), other=0).to(tl.uint32)

    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)

    # Trigram hash + independent 32-bit verification tag
    h_tg = t0 ^ (t1 * tl.full((), 2654435761, tl.uint32)) ^ (t2 * tl.full((), 2246822519, tl.uint32))
    h_tg = (h_tg ^ (h_tg >> 16)) * c1
    h_tg = (h_tg ^ (h_tg >> 13)) * c2
    h_tg = h_tg ^ (h_tg >> 16)
    tag_tg = ((h_tg * tl.full((), 3266489917, tl.uint32)) ^ (t0 * tl.full((), 668265263, tl.uint32)) | 1).to(tl.int32)
    b_tg = (h_tg & mask_tg).to(tl.int64)

    # 4-gram hash + independent 32-bit verification tag
    h_fg = h_tg ^ (t3 * tl.full((), 374761393, tl.uint32))
    h_fg = (h_fg ^ (h_fg >> 16)) * c1
    h_fg = (h_fg ^ (h_fg >> 13)) * c2
    h_fg = h_fg ^ (h_fg >> 16)
    tag_fg = ((h_fg * tl.full((), 2246822519, tl.uint32)) ^ (t3 * tl.full((), 2654435761, tl.uint32)) | 1).to(tl.int32)
    b_fg = ((h_fg & mask_fg) + off_fg).to(tl.int64)

    hit_tg = m & (t >= 2) & (tl.load(bt_tag_ptr + b_tg, mask=m, other=0) == tag_tg)
    tot_tg = tl.load(bt_tot_ptr + b_tg, mask=hit_tg, other=0.0)
    hit_tg = hit_tg & (tot_tg >= 5.0)

    hit_fg = m & (t >= 3) & (tl.load(bt_tag_ptr + b_fg, mask=m, other=0) == tag_fg)
    tot_fg = tl.load(bt_tot_ptr + b_fg, mask=hit_fg, other=0.0)
    hit_fg = hit_fg & (tot_fg >= 5.0)

    ob = offs.to(tl.int64) * 8
    for s in tl.static_range(4):
        tk_t = tl.load(bt_tok_ptr + b_tg * 4 + s, mask=hit_tg, other=-1).to(tl.int32)
        cn_t = tl.load(bt_cnt_ptr + b_tg * 4 + s, mask=hit_tg, other=0.0)
        ok_t = hit_tg & (tk_t >= 0) & (cn_t >= 2.0)
        # Strictly bounded Empirical-Bayes probability in [0, 1] (scale-invariant across corpus length, no 1-doc overfit!)
        val_t = tl.where(ok_t, cn_t / (tot_tg + 8.0), 0.0)
        tl.store(out_tok_ptr + ob + s, tl.where(ok_t, tk_t, 0), mask=m)
        tl.store(out_val_ptr + ob + s, val_t.to(tl.bfloat16), mask=m)

        tk_f = tl.load(bt_tok_ptr + b_fg * 4 + s, mask=hit_fg, other=-1).to(tl.int32)
        cn_f = tl.load(bt_cnt_ptr + b_fg * 4 + s, mask=hit_fg, other=0.0)
        ok_f = hit_fg & (tk_f >= 0) & (cn_f >= 2.0)
        val_f = tl.where(ok_f, cn_f / (tot_fg + 8.0), 0.0)
        tl.store(out_tok_ptr + ob + 4 + s, tl.where(ok_f, tk_f, 0), mask=m)
        tl.store(out_val_ptr + ob + 4 + s, val_f.to(tl.bfloat16), mask=m)


@triton.jit
def _bouton_update_kernel(
    x_ptr, y_ptr, bt_tag_ptr, bt_tot_ptr, bt_tok_ptr, bt_cnt_ptr,
    B, T, mask_tg, mask_fg, off_fg,
):
    """Space-Saving heavy-hitter structural bouton plasticity (1 threadblock per token, runs post-loss in train only)."""
    tok = tl.program_id(0)
    N = B * T
    if tok >= N:
        return
    t = tok % T
    base = (tok // T) * T
    y_val = tl.load(y_ptr + tok).to(tl.int32)
    if y_val < 0:
        return

    t0 = tl.load(x_ptr + tok).to(tl.uint32)
    t1 = tl.load(x_ptr + base + tl.maximum(t - 1, 0)).to(tl.uint32) if t >= 1 else tl.full((), 0, tl.uint32)
    t2 = tl.load(x_ptr + base + tl.maximum(t - 2, 0)).to(tl.uint32) if t >= 2 else tl.full((), 0, tl.uint32)
    t3 = tl.load(x_ptr + base + tl.maximum(t - 3, 0)).to(tl.uint32) if t >= 3 else tl.full((), 0, tl.uint32)

    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)

    h_tg = t0 ^ (t1 * tl.full((), 2654435761, tl.uint32)) ^ (t2 * tl.full((), 2246822519, tl.uint32))
    h_tg = (h_tg ^ (h_tg >> 16)) * c1
    h_tg = (h_tg ^ (h_tg >> 13)) * c2
    h_tg = h_tg ^ (h_tg >> 16)
    tag_tg = ((h_tg * tl.full((), 3266489917, tl.uint32)) ^ (t0 * tl.full((), 668265263, tl.uint32)) | 1).to(tl.int32)
    b_tg = (h_tg & mask_tg).to(tl.int64)

    h_fg = h_tg ^ (t3 * tl.full((), 374761393, tl.uint32))
    h_fg = (h_fg ^ (h_fg >> 16)) * c1
    h_fg = (h_fg ^ (h_fg >> 13)) * c2
    h_fg = h_fg ^ (h_fg >> 16)
    tag_fg = ((h_fg * tl.full((), 2246822519, tl.uint32)) ^ (t3 * tl.full((), 2654435761, tl.uint32)) | 1).to(tl.int32)
    b_fg = ((h_fg & mask_fg) + off_fg).to(tl.int64)

    for order in tl.static_range(2):
        do_upd = (t >= 2) if order == 0 else (t >= 3)
        if do_upd:
            b = b_tg if order == 0 else b_fg
            tag = tag_tg if order == 0 else tag_fg
            cur_tag = tl.load(bt_tag_ptr + b)
            cur_tot = tl.load(bt_tot_ptr + b)
            if cur_tag == tag:
                tl.store(bt_tot_ptr + b, cur_tot + 1.0)
                k0 = tl.load(bt_tok_ptr + b * 4 + 0).to(tl.int32)
                k1 = tl.load(bt_tok_ptr + b * 4 + 1).to(tl.int32)
                k2 = tl.load(bt_tok_ptr + b * 4 + 2).to(tl.int32)
                k3 = tl.load(bt_tok_ptr + b * 4 + 3).to(tl.int32)
                v0 = tl.load(bt_cnt_ptr + b * 4 + 0)
                v1 = tl.load(bt_cnt_ptr + b * 4 + 1)
                v2 = tl.load(bt_cnt_ptr + b * 4 + 2)
                v3 = tl.load(bt_cnt_ptr + b * 4 + 3)
                if k0 == y_val:
                    tl.store(bt_cnt_ptr + b * 4 + 0, v0 + 1.0)
                elif k1 == y_val:
                    tl.store(bt_cnt_ptr + b * 4 + 1, v1 + 1.0)
                elif k2 == y_val:
                    tl.store(bt_cnt_ptr + b * 4 + 2, v2 + 1.0)
                elif k3 == y_val:
                    tl.store(bt_cnt_ptr + b * 4 + 3, v3 + 1.0)
                elif k0 < 0:
                    tl.store(bt_tok_ptr + b * 4 + 0, y_val.to(tl.int16))
                    tl.store(bt_cnt_ptr + b * 4 + 0, 1.0)
                elif k1 < 0:
                    tl.store(bt_tok_ptr + b * 4 + 1, y_val.to(tl.int16))
                    tl.store(bt_cnt_ptr + b * 4 + 1, 1.0)
                elif k2 < 0:
                    tl.store(bt_tok_ptr + b * 4 + 2, y_val.to(tl.int16))
                    tl.store(bt_cnt_ptr + b * 4 + 2, 1.0)
                elif k3 < 0:
                    tl.store(bt_tok_ptr + b * 4 + 3, y_val.to(tl.int16))
                    tl.store(bt_cnt_ptr + b * 4 + 3, 1.0)
                else:
                    # Space-Saving bouton turnover: gently decay all 4 & replace minimum if <= 1.0
                    min_v = tl.minimum(tl.minimum(v0, v1), tl.minimum(v2, v3))
                    if min_v <= 1.0:
                        if v0 <= min_v:
                            tl.store(bt_tok_ptr + b * 4 + 0, y_val.to(tl.int16))
                            tl.store(bt_cnt_ptr + b * 4 + 0, 1.0)
                        elif v1 <= min_v:
                            tl.store(bt_tok_ptr + b * 4 + 1, y_val.to(tl.int16))
                            tl.store(bt_cnt_ptr + b * 4 + 1, 1.0)
                        elif v2 <= min_v:
                            tl.store(bt_tok_ptr + b * 4 + 2, y_val.to(tl.int16))
                            tl.store(bt_cnt_ptr + b * 4 + 2, 1.0)
                        else:
                            tl.store(bt_tok_ptr + b * 4 + 3, y_val.to(tl.int16))
                            tl.store(bt_cnt_ptr + b * 4 + 3, 1.0)
                    else:
                        tl.store(bt_cnt_ptr + b * 4 + 0, v0 * 0.92)
                        tl.store(bt_cnt_ptr + b * 4 + 1, v1 * 0.92)
                        tl.store(bt_cnt_ptr + b * 4 + 2, v2 * 0.92)
                        tl.store(bt_cnt_ptr + b * 4 + 3, v3 * 0.92)
            elif cur_tag == 0 or cur_tot <= 1.0:
                tl.store(bt_tag_ptr + b, tag)
                tl.store(bt_tot_ptr + b, 1.0)
                tl.store(bt_tok_ptr + b * 4 + 0, y_val.to(tl.int16))
                tl.store(bt_cnt_ptr + b * 4 + 0, 1.0)
                tl.store(bt_tok_ptr + b * 4 + 1, tl.full((), -1, tl.int16))
                tl.store(bt_cnt_ptr + b * 4 + 1, 0.0)
                tl.store(bt_tok_ptr + b * 4 + 2, tl.full((), -1, tl.int16))
                tl.store(bt_cnt_ptr + b * 4 + 2, 0.0)
                tl.store(bt_tok_ptr + b * 4 + 3, tl.full((), -1, tl.int16))
                tl.store(bt_cnt_ptr + b * 4 + 3, 0.0)
            else:
                # Space-Saving heavy-hitter protection: decay incumbent slowly so frequent phrases never get evicted by 1-offs
                tl.store(bt_tot_ptr + b, cur_tot - 0.5)


@triton.jit
def _sparse_logit_add_kernel(logits_ptr, cand_tok_ptr, cand_val_ptr, N_tok, V, K: tl.constexpr):
    """Zero-copy in-place sparse logit addition (writes K floats/tok instead of copying 1.07 GB!)."""
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    base_l = tok.to(tl.int64) * V
    base_k = tok.to(tl.int64) * K
    for ki in tl.static_range(K):
        v = tl.load(cand_val_ptr + base_k + ki).to(tl.float32)
        if v != 0.0:
            tk = tl.load(cand_tok_ptr + base_k + ki).to(tl.int64)
            cur = tl.load(logits_ptr + base_l + tk)
            tl.store(logits_ptr + base_l + tk, cur + v)


@triton.jit
def _sparse_logit_gather_grad_kernel(grad_logits_ptr, cand_tok_ptr, grad_val_ptr, N_tok, V, K: tl.constexpr):
    """Exact backward gather for sparse logit additions."""
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    base_l = tok.to(tl.int64) * V
    base_k = tok.to(tl.int64) * K
    for ki in tl.static_range(K):
        tk = tl.load(cand_tok_ptr + base_k + ki).to(tl.int64)
        g = tl.load(grad_logits_ptr + base_l + tk)
        tl.store(grad_val_ptr + base_k + ki, g.to(tl.float32))


@torch.library.custom_op("corticofly::causal_gamma", mutates_args=("g_tag", "g_tok", "g_pos", "g_cnt", "gen_t"))
def _causal_gamma_op(
    idx: torch.Tensor,
    g_tag: torch.Tensor,
    g_tok: torch.Tensor,
    g_pos: torch.Tensor,
    g_cnt: torch.Tensor,
    gen_t: torch.Tensor,
    bos_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = idx.shape
    M = g_tag.size(-1)
    # Ensure g_tag buffer matches B (in case eval uses different batch size)
    if g_tag.size(0) < B:
        raise ValueError(f"gamma buffer B={g_tag.size(0)} < {B}")
    gen_t.add_(4096)
    base_gen = int(gen_t.item())
    if base_gen >= 0x70000000:
        g_tag.zero_()
        gen_t.fill_(4096)
        base_gen = 4096
    out_tok = torch.empty((B, T, 3), dtype=torch.int32, device=idx.device)
    out_str = torch.empty((B, T, 3), dtype=torch.bfloat16, device=idx.device)
    _causal_gamma_kernel[(B, 3)](
        idx.contiguous(), out_tok, out_str,
        g_tag, g_tok, g_pos, g_cnt,
        T, bos_id, base_gen, M=M, MASK=M - 1, num_warps=1,
    )
    return out_tok, out_str


@_causal_gamma_op.register_fake
def _causal_gamma_fake(idx, g_tag, g_tok, g_pos, g_cnt, gen_t, bos_id):
    B, T = idx.shape
    return (
        torch.empty((B, T, 3), dtype=torch.int32, device=idx.device),
        torch.empty((B, T, 3), dtype=torch.bfloat16, device=idx.device),
    )


@torch.library.custom_op("corticofly::bouton_lookup", mutates_args=())
def _bouton_lookup_op(
    idx: torch.Tensor,
    bt_tag: torch.Tensor,
    bt_tot: torch.Tensor,
    bt_tok: torch.Tensor,
    bt_cnt: torch.Tensor,
    mask_tg: int,
    mask_fg: int,
    off_fg: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = idx.shape
    out_tok = torch.empty((B, T, 8), dtype=torch.int32, device=idx.device)
    out_val = torch.empty((B, T, 8), dtype=torch.bfloat16, device=idx.device)
    grid = (triton.cdiv(B * T, 256),)
    _bouton_lookup_kernel[grid](
        idx.contiguous(), bt_tag, bt_tot, bt_tok, bt_cnt,
        out_tok, out_val, B, T, mask_tg, mask_fg, off_fg, BLOCK=256,
    )
    return out_tok, out_val


@_bouton_lookup_op.register_fake
def _bouton_lookup_fake(idx, bt_tag, bt_tot, bt_tok, bt_cnt, mask_tg, mask_fg, off_fg):
    B, T = idx.shape
    return (
        torch.empty((B, T, 8), dtype=torch.int32, device=idx.device),
        torch.empty((B, T, 8), dtype=torch.bfloat16, device=idx.device),
    )


@torch.library.custom_op("corticofly::bouton_update", mutates_args=("bt_tag", "bt_tot", "bt_tok", "bt_cnt"))
def _bouton_update_op(
    idx: torch.Tensor,
    targets: torch.Tensor,
    bt_tag: torch.Tensor,
    bt_tot: torch.Tensor,
    bt_tok: torch.Tensor,
    bt_cnt: torch.Tensor,
    mask_tg: int,
    mask_fg: int,
    off_fg: int,
) -> None:
    B, T = idx.shape
    _bouton_update_kernel[(B * T,)](
        idx.contiguous(), targets.contiguous(),
        bt_tag, bt_tot, bt_tok, bt_cnt,
        B, T, mask_tg, mask_fg, off_fg, num_warps=1,
    )


@_bouton_update_op.register_fake
def _bouton_update_fake(idx, targets, bt_tag, bt_tot, bt_tok, bt_cnt, mask_tg, mask_fg, off_fg):
    return None


@triton.jit
def _bf16_to_fp32_softcap_kernel(in_ptr, out_ptr, N_el, SOFTCAP: tl.constexpr, BLOCK: tl.constexpr):
    """Single-pass bf16 -> fp32 + softcap(15) (eliminates extra 1.07 GB HBM round-trip!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_el
    x = tl.load(in_ptr + offs, mask=m, other=0.0).to(tl.float32)
    z = tl.maximum(tl.minimum(x * (1.0 / SOFTCAP), 10.0), -10.0)
    e2z = tl.exp(2.0 * z)
    y = SOFTCAP * ((e2z - 1.0) / (e2z + 1.0))
    tl.store(out_ptr + offs, y, mask=m)


@triton.jit
def _sparse_logit_add_softcap_kernel(
    in_bf16_ptr, out_fp32_ptr, cand_tok_ptr, cand_val_ptr,
    N_tok, V, K: tl.constexpr, SOFTCAP: tl.constexpr,
):
    """Recompute exact softcap(in_bf16[tk] + sum_matching_cand_val) ONLY at the <=K touched vocab indices (0.02 ms!)."""
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    base_l = tok.to(tl.int64) * V
    base_k = tok.to(tl.int64) * K
    # First accumulate raw pre-softcap values at touched positions by reading in_bf16 once + adding matching cand_vals
    for ki in tl.static_range(K):
        v = tl.load(cand_val_ptr + base_k + ki).to(tl.float32)
        if v != 0.0:
            tk = tl.load(cand_tok_ptr + base_k + ki).to(tl.int64)
            # Recover exact pre-softcap value from out_fp32? Even cleaner: accumulate into out_fp32 via raw!
            # Wait: two slots in K=11 might point to the SAME tk (e.g. trigram & bigram both predict the same token)!
            # So we sum all matching cand_val[kj] for kj in 0..K-1 where cand_tok[kj]==tk, and apply softcap ONCE!
            tot_v = 0.0
            first_hit = True
            for kj in tl.static_range(K):
                tk_j = tl.load(cand_tok_ptr + base_k + kj).to(tl.int64)
                vj = tl.load(cand_val_ptr + base_k + kj).to(tl.float32)
                if tk_j == tk and vj != 0.0:
                    tot_v += vj
                    if kj < ki:
                        first_hit = False
            if first_hit:
                raw = tl.load(in_bf16_ptr + base_l + tk).to(tl.float32) + tot_v
                z = tl.maximum(tl.minimum(raw * (1.0 / SOFTCAP), 10.0), -10.0)
                e2z = tl.exp(2.0 * z)
                y = SOFTCAP * ((e2z - 1.0) / (e2z + 1.0))
                tl.store(out_fp32_ptr + base_l + tk, y)


@triton.jit
def _softcap_bwd_to_bf16_kernel(grad_out_ptr, y_ptr, grad_bf16_ptr, N_el, INV_SC: tl.constexpr, BLOCK: tl.constexpr):
    """Fused backward: grad_pre = grad_out * (1 - (y / SOFTCAP)^2) -> cast directly to bf16 (zero extra 1.07 GB alloc!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N_el
    g = tl.load(grad_out_ptr + offs, mask=m, other=0.0)
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    t = y * INV_SC
    g_pre = g * (1.0 - t * t)
    tl.store(grad_bf16_ptr + offs, g_pre.to(tl.bfloat16), mask=m)


@triton.jit
def _sparse_softcap_gather_grad_kernel(
    grad_out_ptr, y_ptr, cand_tok_ptr, grad_val_ptr,
    N_tok, V, K: tl.constexpr, INV_SC: tl.constexpr,
):
    """Exact sparse backward grad for cand_val: grad_out[tk] * (1 - (y[tk]/SOFTCAP)^2)."""
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    base_l = tok.to(tl.int64) * V
    base_k = tok.to(tl.int64) * K
    for ki in tl.static_range(K):
        tk = tl.load(cand_tok_ptr + base_k + ki).to(tl.int64)
        g = tl.load(grad_out_ptr + base_l + tk)
        y = tl.load(y_ptr + base_l + tk)
        t = y * INV_SC
        tl.store(grad_val_ptr + base_k + ki, g * (1.0 - t * t))


@torch.library.custom_op("corticofly::add_sparse_logits", mutates_args=())
def _add_sparse_logits_op(logits_bf16: torch.Tensor, cand_tok: torch.Tensor, cand_val: torch.Tensor) -> torch.Tensor:
    B, T, V = logits_bf16.shape
    K = cand_tok.size(-1)
    N_el = B * T * V
    # 1-pass bf16->fp32 softcap + 0.02ms exact sparse override at <=K touched indices (ZERO extra 1.07 GB pass!)
    in_c = logits_bf16.contiguous()
    out = torch.empty((B, T, V), dtype=torch.float32, device=logits_bf16.device)
    _bf16_to_fp32_softcap_kernel[(triton.cdiv(N_el, 1024),)](in_c, out, N_el, SOFTCAP=15.0, BLOCK=1024, num_warps=4)
    _sparse_logit_add_softcap_kernel[(B * T,)](
        in_c, out, cand_tok.contiguous(), cand_val.contiguous(), B * T, V, K=K, SOFTCAP=15.0, num_warps=1,
    )
    return out


@_add_sparse_logits_op.register_fake
def _add_sparse_logits_fake(logits_bf16, cand_tok, cand_val):
    return torch.empty(logits_bf16.shape, dtype=torch.float32, device=logits_bf16.device)


@torch.library.custom_op("corticofly::add_sparse_logits_bwd", mutates_args=())
def _add_sparse_logits_bwd_op(
    grad_out: torch.Tensor, y: torch.Tensor, cand_tok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, V = grad_out.shape
    K = cand_tok.size(-1)
    N_el = B * T * V
    grad_bf16 = torch.empty((B, T, V), dtype=torch.bfloat16, device=grad_out.device)
    grad_val = torch.empty((B, T, K), dtype=torch.float32, device=grad_out.device)
    g_c = grad_out.contiguous()
    y_c = y.contiguous()
    _softcap_bwd_to_bf16_kernel[(triton.cdiv(N_el, 1024),)](
        g_c, y_c, grad_bf16, N_el, INV_SC=1.0 / 15.0, BLOCK=1024, num_warps=4,
    )
    _sparse_softcap_gather_grad_kernel[(B * T,)](
        g_c, y_c, cand_tok.contiguous(), grad_val, B * T, V, K=K, INV_SC=1.0 / 15.0, num_warps=1,
    )
    return grad_bf16, grad_val


@_add_sparse_logits_bwd_op.register_fake
def _add_sparse_logits_bwd_fake(grad_out, y, cand_tok):
    return (
        torch.empty(grad_out.shape, dtype=torch.bfloat16, device=grad_out.device),
        torch.empty(cand_tok.shape, dtype=torch.float32, device=grad_out.device),
    )


def _add_sparse_logits_setup(ctx, inputs, output):
    _logits_bf16, cand_tok, _cand_val = inputs
    ctx.save_for_backward(output, cand_tok)


def _add_sparse_logits_bwd(ctx, grad_out):
    y, cand_tok = ctx.saved_tensors
    grad_bf16, grad_val = _add_sparse_logits_bwd_op(grad_out, y, cand_tok)
    return grad_bf16, None, grad_val


_add_sparse_logits_op.register_autograd(_add_sparse_logits_bwd, setup_context=_add_sparse_logits_setup)


@torch.library.custom_op("corticofly::mbon_grad_w", mutates_args=())
def _mbon_grad_w_op(W: torch.Tensor, idx: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    N_tok, K = idx.shape
    D = W.shape[1]
    grad_w = torch.empty((N_tok, K), dtype=torch.bfloat16, device=W.device)
    _mbon_grad_w_kernel[(N_tok,)](W, idx.contiguous(), grad_out.contiguous(), grad_w, N_tok, K=K, D=D, num_warps=2)
    return grad_w


@_mbon_grad_w_op.register_fake
def _mbon_grad_w_fake(W: torch.Tensor, idx: torch.Tensor, grad_out: torch.Tensor):
    return torch.empty(idx.shape, dtype=torch.bfloat16, device=W.device)


def _mbon_backward(ctx, grad_out):
    W, v, cnt, ucnt, last_step, slot_map, idx, sgn, lr_t, wd_t, step_t = ctx.saved_tensors
    # Compute grad w.r.t. differentiable APL weights BEFORE mutating W!
    grad_sgn = _mbon_grad_w_op(W, idx, grad_out) if ctx.needs_input_grad[7] else None
    _mbon_sparse_update_op(W, v, cnt, ucnt, last_step, slot_map, idx, sgn, grad_out, lr_t, wd_t, step_t)
    return (None, None, None, None, None, None, None, grad_sgn, None, None, None, None)


_mbon_lookup_op.register_autograd(_mbon_backward, setup_context=_mbon_setup_context)


class SparseMBONBank(nn.Module):
    """Zero-graph-break, zero-sync compact-slot Triton FP32 Mushroom Body bank."""

    def __init__(self, n_kc: int, dim: int = MB_DIM):
        super().__init__()
        self.n_kc = n_kc
        self.dim = dim
        self.register_buffer("W", torch.zeros(n_kc, dim, dtype=torch.float32), persistent=False)
        self.register_buffer("v", torch.zeros(n_kc, dtype=torch.float32), persistent=False)
        self.register_buffer("cnt", torch.zeros(n_kc, dtype=torch.int32), persistent=False)
        self.register_buffer("ucnt", torch.zeros(n_kc, dtype=torch.int32), persistent=False)
        self.register_buffer("last_step", torch.zeros(n_kc, dtype=torch.int32), persistent=False)
        self.register_buffer("slot_map", torch.zeros(n_kc, dtype=torch.int32), persistent=False)
        self.grad_anchor = nn.Parameter(torch.zeros(1), requires_grad=True)
        self.lr_t = torch.tensor(MB_LR, dtype=torch.float32, device="cpu")
        self.wd_t = torch.tensor(MB_WD, dtype=torch.float32, device="cpu")
        self.step_t = torch.tensor(0, dtype=torch.int32, device="cpu")

    def reset_buffers(self):
        self.W.zero_()
        self.v.zero_()
        self.cnt.zero_()
        self.ucnt.zero_()
        self.last_step.zero_()
        self.slot_map.zero_()
        self.grad_anchor.zero_()
        self.step_t.zero_()

    def lookup(self, idx: torch.Tensor, sgn: torch.Tensor) -> torch.Tensor:
        B, T, K = idx.shape
        idx_f = idx.reshape(B * T, K).to(torch.int32)
        sgn_f = sgn.reshape(B * T, K).to(torch.bfloat16)
        if torch.is_grad_enabled() and self.training:
            out = _mbon_lookup_op(
                self.W, self.v, self.cnt, self.ucnt, self.last_step, self.slot_map,
                idx_f, sgn_f, self.lr_t, self.wd_t, self.step_t, self.grad_anchor,
            )
        else:
            out = _mbon_gather_op(self.W, idx_f, sgn_f)
        return out.view(B, T, self.dim)


# ---------------------------------------------------------------------------
# GPT + CorticoFly-BPE Hybrid Model
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
    split_layer: int = 4
    lower_mlp_mult: int = 2
    upper_mlp_mult: int = 4
    mb_dim: int = MB_DIM
    bos_token_id: int = 8188
    max_batch_size: int = 16


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        ).transpose(1, 2)
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        mult = config.lower_mlp_mult if layer_idx < config.split_layer else config.upper_mlp_mult
        hidden = mult * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config, layer_idx)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        # Value embeddings
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        # Rotary embeddings
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # CorticoFly-BPE v10 Mushroom Body (Phase 5C):
        # 1) High-recurrence BPE Claw MBON (K=4): 2x Bigram(2^20) + Trigram(2^22) + Skip-Bigram(2^20) = 7.34M KCs x 64
        self.bg_size = 1 << 20
        self.tg_size = 1 << 22
        self.sk_size = 1 << 20
        claw_total_kc = 2 * self.bg_size + self.tg_size + self.sk_size
        self.mb_claw = SparseMBONBank(claw_total_kc, dim=config.mb_dim)
        self.claw_in = nn.Linear(config.mb_dim, config.n_embd, bias=False)
        self.claw_out = nn.Linear(config.mb_dim, config.n_embd, bias=False)
        # Lightweight 64-channel context gate on final readout (zero-init -> 2*sigmoid(0)=1.0 neutral start)
        self.claw_out_gate = nn.Linear(config.n_embd, config.mb_dim, bias=False)

        # 2) Differentiable 2-Claw Product-Key Semantic MB + Biological APL Homeostasis (replaces frozen SimHash!)
        #    Single ultra-fast cuBLAS 2-claw tree: 384 x 384 = 147,456 virtual semantic KCs x 64d = 9.44M syn (37.7 MB -> L2 resident!)
        self.split_layer = min(config.split_layer, max(1, config.n_layer // 2))
        self.pk_sub = 384
        self.pk_dk = 64
        self.pk_m = 4    # top-m candidates per dendritic claw -> 4x4=16 coincidence grid
        self.pk_k = 4    # top-k winning 2-claw KCs (K=4)
        pk_total_kc = self.pk_sub * self.pk_sub
        self.mb_pk = SparseMBONBank(pk_total_kc, dim=config.mb_dim)
        self.pk_q = nn.Linear(config.n_embd, 2 * self.pk_dk, bias=False)
        self.pk_c1 = nn.Parameter(torch.empty(self.pk_sub, self.pk_dk))
        self.pk_c2 = nn.Parameter(torch.empty(self.pk_sub, self.pk_dk))
        self.pk_in = nn.Linear(config.mb_dim, config.n_embd, bias=False)
        self.pk_out = nn.Linear(config.mb_dim, config.n_embd, bias=False)
        self.pk_out_gate = nn.Linear(config.n_embd, config.mb_dim, bias=False)
        # Biological intrinsic excitability homeostasis biases (auxiliary-loss-free 100% uniform KC utilization!)
        self.register_buffer("pk_homeo1", torch.zeros(self.pk_sub, dtype=torch.float32), persistent=False)
        self.register_buffer("pk_homeo2", torch.zeros(self.pk_sub, dtype=torch.float32), persistent=False)

        # 3) Phase 4A: Tag-Verified Full-Rank-8192 Sparse Bouton Head (2^22 Trigram + 2^22 4-gram = 8.39M buckets, 268 MB)
        self.bt_tg_size = 1 << 22
        self.bt_fg_size = 1 << 22
        bt_total = self.bt_tg_size + self.bt_fg_size
        self.register_buffer("bt_tag", torch.zeros(bt_total, dtype=torch.int32), persistent=False)
        self.register_buffer("bt_tot", torch.zeros(bt_total, dtype=torch.float32), persistent=False)
        self.register_buffer("bt_tok", torch.full((bt_total, 4), -1, dtype=torch.int16), persistent=False)
        self.register_buffer("bt_cnt", torch.zeros((bt_total, 4), dtype=torch.float32), persistent=False)

        # 4) Phase 4B: Strictly Causal Within-Sequence Gamma-Lobe Episodic Induction (1.57 MB L2 workspace, O(1) BOS reset!)
        self.gamma_slots = 2048
        self.register_buffer("g_tag", torch.zeros((config.max_batch_size, 3, self.gamma_slots), dtype=torch.int32), persistent=False)
        self.register_buffer("g_tok", torch.zeros((config.max_batch_size, 3, self.gamma_slots), dtype=torch.int32), persistent=False)
        self.register_buffer("g_pos", torch.zeros((config.max_batch_size, 3, self.gamma_slots), dtype=torch.int32), persistent=False)
        self.register_buffer("g_cnt", torch.zeros((config.max_batch_size, 3, self.gamma_slots), dtype=torch.int32), persistent=False)
        self.gamma_gen_t = torch.tensor(0, dtype=torch.int32, device="cpu")
        # Context-dependent scalar gates for Bouton (tg, fg) + Gamma (tg, bg, ug) sparse full-rank logits (5 gates!)
        self.sparse_logit_gate = nn.Linear(config.n_embd, 5, bias=True)
        # Top-down gamma episodic embedding gate into split_layer (2 scalars for trigram/bigram wte recall)
        self.gamma_emb_gate = nn.Linear(config.n_embd, 2, bias=True)

    def set_mb_lr(self, lr: float):
        self.mb_claw.lr_t.fill_(lr)
        self.mb_pk.lr_t.fill_(lr)

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # Transformer blocks
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        # Per-layer scalars
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        # Value embeddings
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        # Gate weights init to zero (sigmoid(0)=0.5, scaled by 2 -> 1.0 = neutral)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        # Cast embeddings to bf16
        self.transformer.wte.to(dtype=torch.bfloat16)
        for ve in self.value_embeds.values():
            ve.to(dtype=torch.bfloat16)
        # Initialize CorticoFly Mushroom Body buffers, Product-Key codebooks & projections (W=0 -> exact GPT start!)
        self.mb_claw.reset_buffers()
        self.mb_pk.reset_buffers()
        for proj in (self.claw_in, self.claw_out, self.pk_in, self.pk_out):
            torch.nn.init.normal_(proj.weight, mean=0.0, std=0.12)
        torch.nn.init.normal_(self.pk_q.weight, mean=0.0, std=n_embd**-0.5)
        torch.nn.init.normal_(self.pk_c1, mean=0.0, std=self.pk_dk**-0.5)
        torch.nn.init.normal_(self.pk_c2, mean=0.0, std=self.pk_dk**-0.5)
        torch.nn.init.zeros_(self.claw_out_gate.weight)
        torch.nn.init.zeros_(self.pk_out_gate.weight)
        self.pk_homeo1.zero_()
        self.pk_homeo2.zero_()
        # Reset Phase 4 Bouton & Gamma buffers + neutral small-positive gates
        self.bt_tag.zero_()
        self.bt_tot.zero_()
        self.bt_tok.fill_(-1)
        self.bt_cnt.zero_()
        self.g_tag.zero_()
        self.g_tok.zero_()
        self.g_pos.zero_()
        self.g_cnt.zero_()
        self.gamma_gen_t.zero_()
        torch.nn.init.zeros_(self.sparse_logit_gate.weight)
        torch.nn.init.constant_(self.sparse_logit_gate.bias, -1.5)  # softplus(-1.5) ~ 0.20 smooth gentle start!
        torch.nn.init.zeros_(self.gamma_emb_gate.weight)
        torch.nn.init.constant_(self.gamma_emb_gate.bias, -3.0)     # sigmoid(-3.0) ~ 0.047 gentle start!

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def estimate_flops(self):
        """Estimated FLOPs per token (forward + backward)."""
        nparams = sum(p.numel() for p in self.parameters())
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        nparams_exclude = (self.transformer.wte.weight.numel() + value_embeds_numel +
                          self.resid_lambdas.numel() + self.x0_lambdas.numel())
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def _mb_proj_params(self):
        return (
            list(self.claw_in.parameters()) + list(self.claw_out.parameters()) +
            list(self.claw_out_gate.parameters()) + list(self.pk_q.parameters()) +
            [self.pk_c1, self.pk_c2] +
            list(self.pk_in.parameters()) + list(self.pk_out.parameters()) +
            list(self.pk_out_gate.parameters()) +
            list(self.sparse_logit_gate.parameters()) +
            list(self.gamma_emb_gate.parameters())
        )

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        mb_proj = sum(p.numel() for p in self._mb_proj_params())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + mb_proj + scalars
        mb_sparse = self.mb_claw.W.numel() + self.mb_pk.W.numel()
        return {
            'wte': wte, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'transformer_matrices': transformer_matrices, 'mb_proj': mb_proj,
            'scalars': scalars, 'total': total, 'mb_sparse_synapses': mb_sparse,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
        model_dim = self.config.n_embd
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        mb_proj_params = self._mb_proj_params()
        mb_anchor_params = [self.mb_claw.grad_anchor, self.mb_pk.grad_anchor]
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        assert len(list(self.parameters())) == (len(matrix_params) + len(embedding_params) +
            len(lm_head_params) + len(value_embeds_params) + len(mb_proj_params) + len(mb_anchor_params) + len(resid_params) + len(x0_params))
        # Scale LR ∝ 1/√dmodel (tuned at 768 dim)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=mb_proj_params, lr=0.03 * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=mb_anchor_params, lr=0.0, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    @torch.no_grad()
    def _encode_claws(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused Triton uint32 causal BPE claw hash: 2x Bigram + Trigram + Skip-Bigram (K=4)."""
        off_bg2 = self.bg_size
        off_tg1 = 2 * self.bg_size
        off_sk1 = off_tg1 + self.tg_size
        return _claw_hash_op(
            idx,
            self.bg_size - 1,
            self.tg_size - 1,
            self.sk_size - 1,
            off_bg2,
            off_tg1,
            off_sk1,
        )

    def _encode_product_keys(self, h_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Ultra-fast cuBLAS Differentiable 2-Claw Product-Key KC addressing + APL softmax + excitability homeostasis."""
        B, T, _ = h_mid.shape
        S, dk, m, k = self.pk_sub, self.pk_dk, self.pk_m, self.pk_k
        N = B * T
        q1, q2 = self.pk_q(h_mid).view(N, 2 * dk).chunk(2, dim=-1)
        q1 = norm(q1)
        q2 = norm(q2)
        c1 = norm(self.pk_c1).to(q1.dtype)
        c2 = norm(self.pk_c2).to(q2.dtype)

        scale = 8.0 / dk
        s1_clean = F.linear(q1, c1) * scale  # [N, S]
        s2_clean = F.linear(q2, c2) * scale  # [N, S]

        # Biological homeostatic bias shifts selection only (auxiliary-loss-free uniform utilization!)
        s1_sel = s1_clean + self.pk_homeo1.to(s1_clean.dtype)
        s2_sel = s2_clean + self.pk_homeo2.to(s2_clean.dtype)
        _, i1 = torch.topk(s1_sel, m, dim=-1)  # [N, m]
        _, i2 = torch.topk(s2_sel, m, dim=-1)  # [N, m]

        v1 = torch.gather(s1_clean, -1, i1)
        v2 = torch.gather(s2_clean, -1, i2)
        v1_s = torch.gather(s1_sel, -1, i1)
        v2_s = torch.gather(s2_sel, -1, i2)

        # 2-Claw coincidence grid (m x m = 16 pairs) -> top-k=4 winning KCs + APL divisive softmax
        grid_sel = (v1_s.unsqueeze(-1) + v2_s.unsqueeze(-2)).view(N, m * m)
        grid_clean = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(N, m * m)
        _, top_pos = torch.topk(grid_sel, k, dim=-1)
        top_clean = torch.gather(grid_clean, -1, top_pos)
        w = F.softmax(top_clean.float(), dim=-1).to(torch.bfloat16)

        k1 = torch.gather(i1, -1, top_pos // m).to(torch.int32)
        k2 = torch.gather(i2, -1, top_pos % m).to(torch.int32)
        kc_idx = (k1 * S + k2).view(B, T, k)
        kc_w = w.view(B, T, k)

        if self.training:
            with torch.no_grad():
                target_rate = float(k) / float(S)
                ones = torch.ones(N * k, dtype=torch.float32, device=h_mid.device)
                h1 = torch.zeros(S, dtype=torch.float32, device=h_mid.device)
                h2 = torch.zeros(S, dtype=torch.float32, device=h_mid.device)
                h1.scatter_add_(0, k1.reshape(-1).long(), ones)
                h2.scatter_add_(0, k2.reshape(-1).long(), ones)
                self.pk_homeo1.add_(torch.sign(target_rate - h1 / float(N)), alpha=0.005).clamp_(-2.0, 2.0)
                self.pk_homeo2.add_(torch.sign(target_rate - h2 / float(N)), alpha=0.005).clamp_(-2.0, 2.0)

        return kc_idx, kc_w

    def forward(self, idx, targets=None, reduction='mean'):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        # 1) Surface BPE Claw Mushroom Body (full 64d!) -> Lower Cortex & gated readout
        claw_idx, claw_sgn = self._encode_claws(idx)
        mbon_claw = self.mb_claw.lookup(claw_idx, claw_sgn)

        # 4A/4B) Strictly Causal Within-Sequence Gamma-Lobe + Tag-Verified Full-Rank Bouton Lookup (zero future leak!)
        with torch.no_grad():
            gam_tok, gam_str = _causal_gamma_op(
                idx, self.g_tag, self.g_tok, self.g_pos, self.g_cnt,
                self.gamma_gen_t, self.config.bos_token_id,
            )
            bt_tok, bt_val = _bouton_lookup_op(
                idx, self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size,
            )

        x = self.transformer.wte(idx) + self.claw_in(mbon_claw)
        x = norm(x)
        x0 = x
        mbon_pk = None
        for i, block in enumerate(self.transformer.h):
            if i == self.split_layer:
                x_mid_n = norm(x)
                # 2) Differentiable 2-Claw Product-Key Semantic MB -> Upper Cortex
                pk_idx, pk_w = self._encode_product_keys(x_mid_n)
                mbon_pk = self.mb_pk.lookup(pk_idx, pk_w)
                # Top-down gamma episodic recall embedding (what followed this trigram/bigram earlier in the doc!)
                g_emb = torch.sigmoid(self.gamma_emb_gate(x_mid_n))  # [B, T, 2]
                gam_e0 = self.transformer.wte(gam_tok[..., 0]) * (gam_str[..., 0:1] * g_emb[..., 0:1])
                gam_e1 = self.transformer.wte(gam_tok[..., 1]) * (gam_str[..., 1:2] * g_emb[..., 1:2])
                x = x + self.pk_in(mbon_pk) + (gam_e0 + gam_e1).to(x.dtype)
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])

        # 3) Full-64d context-gated readout before lm_head!
        x_top = norm(x)
        g_claw = 2.0 * torch.sigmoid(self.claw_out_gate(x_top))
        x = x_top + self.claw_out(g_claw * mbon_claw)
        if mbon_pk is not None:
            g_pk = 2.0 * torch.sigmoid(self.pk_out_gate(x_top))
            x = x + self.pk_out(g_pk * mbon_pk)

        # 4) Zero-copy Full-Rank-8192 Sparse Logit Fusion (Bouton 8 slots + Causal Gamma 3 slots = 11 slots!)
        g_sp = F.softplus(self.sparse_logit_gate(x_top).float())  # [B, T, 5]: bt_tg, bt_fg, gam_tg, gam_bg, gam_ug
        bt_f = bt_val.float()
        if self.training:
            # 20% per-token Bouton dropout keeps sparse_logit_gate calibrated against shard-local repetition!
            bt_drop = (torch.rand((B, T, 1), device=x_top.device) > 0.20).float()
            bt_f = bt_f * bt_drop
        bt_scaled = torch.cat([
            bt_f[..., :4] * g_sp[..., 0:1],
            bt_f[..., 4:8] * g_sp[..., 1:2],
        ], dim=-1)
        gam_scaled = gam_str.float() * g_sp[..., 2:5]
        cand_tok = torch.cat([bt_tok, gam_tok], dim=-1)    # [B, T, 11] int32
        cand_val = torch.cat([bt_scaled, gam_scaled], dim=-1)  # [B, T, 11] fp32

        # Fused single-buffer bf16->fp32 + sparse logit add + softcap(15)
        logits = self.lm_head(x)
        logits = _add_sparse_logits_op(logits, cand_tok, cand_val)

        # Post-loss strictly causal online Bouton update (ONLY during training, NEVER during eval!)
        if self.training and targets is not None:
            with torch.no_grad():
                _bouton_update_op(
                    idx, targets, self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                    self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size,
                )

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=reduction)
            return loss
        return logits

# ---------------------------------------------------------------------------
# Optimizer (MuonAdamW, single GPU only)
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # Polar express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # NorMuon variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        for p in group['params']:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p, grad, state['exp_avg'], state['exp_avg_sq'],
                            self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                            self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)

    def _step_muon(self, group):
        params = group['params']
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        muon_step_fused(stacked_grads, stacked_params,
                        state["momentum_buffer"], state["second_momentum_buffer"],
                        self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                        self._muon_beta2_t, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model architecture
ASPECT_RATIO = 64       # model_dim = depth * ASPECT_RATIO
HEAD_DIM = 128          # target head dimension for attention
WINDOW_PATTERN = "SSSL" # sliding window pattern: L=full, S=half context

# Optimization
TOTAL_BATCH_SIZE = 2**17 # ~131K tokens per optimizer step (RTX 5080 optimal: ~660 steps in 5 min)
EMBEDDING_LR = 0.6      # learning rate for token embeddings (Adam)
UNEMBEDDING_LR = 0.004  # learning rate for lm_head (Adam)
MATRIX_LR = 0.04        # learning rate for matrix parameters (Muon)
SCALAR_LR = 0.5         # learning rate for per-layer scalars (Adam)
WEIGHT_DECAY = 0.2      # cautious weight decay for Muon
ADAM_BETAS = (0.8, 0.95) # Adam beta1, beta2
WARMUP_RATIO = 0.0      # fraction of time budget for LR warmup
WARMDOWN_RATIO = 0.5    # fraction of time budget for LR warmdown
FINAL_LR_FRAC = 0.0     # final LR as fraction of initial

# Model size
DEPTH = 5               # Asymmetric CorticoFly v11: 1 lean Sensory (2x MLP) + 4 rich Associative Upper (4x MLP) layers
SPLIT_LAYER = 1         # Mid-depth Product-Key + Causal Gamma injection after Layer 0
DEVICE_BATCH_SIZE = 16  # per-device batch size (RTX 5080 16GB; grad_accum keeps TOTAL_BATCH_SIZE=2**17)

# ---------------------------------------------------------------------------
# Setup: tokenizer, model, optimizer, dataloader
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.set_float32_matmul_precision("high")
torch._dynamo.config.cache_size_limit = 32
device = torch.device("cuda")
autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
H100_BF16_PEAK_FLOPS = 989.5e12

tokenizer = Tokenizer.from_directory()
vocab_size = tokenizer.get_vocab_size()
print(f"Vocab size: {vocab_size:,}")

def build_model_config(depth):
    # Keep fixed width=512 (4x128 heads) while reallocating lower-layer depth/MLP into extra Muon steps!
    model_dim = 512
    num_heads = model_dim // HEAD_DIM
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=WINDOW_PATTERN,
        split_layer=SPLIT_LAYER,
        lower_mlp_mult=2,
        upper_mlp_mult=4,
        bos_token_id=tokenizer.get_bos_token_id(),
        max_batch_size=DEVICE_BATCH_SIZE,
    )

config = build_model_config(DEPTH)
print(f"Model config: {asdict(config)}")

with torch.device("meta"):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()

param_counts = model.num_scaling_params()
print("Parameter counts:")
for key, value in param_counts.items():
    print(f"  {key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print(f"Estimated FLOPs per token: {num_flops_per_token:e}")

tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

optimizer = model.setup_optimizer(
    unembedding_lr=UNEMBEDDING_LR,
    embedding_lr=EMBEDDING_LR,
    scalar_lr=SCALAR_LR,
    adam_betas=ADAM_BETAS,
    matrix_lr=MATRIX_LR,
    weight_decay=WEIGHT_DECAY,
)

model = torch.compile(model, dynamic=False)

train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
copy_stream = torch.cuda.Stream(device=device)
_ring_x = torch.empty((grad_accum_steps + 1, DEVICE_BATCH_SIZE, MAX_SEQ_LEN), dtype=torch.long, device=device)
_ring_y = torch.empty((grad_accum_steps + 1, DEVICE_BATCH_SIZE, MAX_SEQ_LEN), dtype=torch.long, device=device)
_ring_slot = 0

def next_batch_safe():
    """Copy prepare.py's reused cpu/gpu buffers into a ring slot on copy_stream (~20us, zero race, zero compute stall)."""
    global _ring_slot
    slot = _ring_slot
    _ring_slot = (_ring_slot + 1) % (grad_accum_steps + 1)
    with torch.cuda.stream(copy_stream):
        bx, by, ep = next(train_loader)
        _ring_x[slot].copy_(bx)
        _ring_y[slot].copy_(by)
    copy_stream.synchronize()
    torch.cuda.current_stream().wait_stream(copy_stream)
    return _ring_x[slot], _ring_y[slot], ep

x, y, epoch = next_batch_safe()  # prefetch first batch

print(f"Time budget: {TIME_BUDGET}s")
print(f"Gradient accumulation steps: {grad_accum_steps}")

# Schedules (all based on progress = training_time / TIME_BUDGET)

def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

def get_muon_momentum(step):
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95

def get_weight_decay(progress):
    return WEIGHT_DECAY * (1 - progress)

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

t_start_training = time.time()
smooth_train_loss = 0
total_training_time = 0
step = 0

while True:
    torch.cuda.synchronize()
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            loss = model(x, y)
        train_loss = loss.detach()
        loss = loss / grad_accum_steps
        loss.backward()
        x, y, epoch = next_batch_safe()

    # Progress and schedules
    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = get_lr_multiplier(progress)
    model.set_mb_lr(MB_LR * lrm)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(progress)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    optimizer.step()
    model.zero_grad(set_to_none=True)

    train_loss_f = train_loss.item()

    # Fast fail: abort if loss is exploding or NaN
    if math.isnan(train_loss_f) or train_loss_f > 100:
        print("FAIL")
        exit(1)

    torch.cuda.synchronize()
    t1 = time.time()
    dt = t1 - t0

    if step > 10:
        total_training_time += dt

    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
    pct_done = 100 * progress
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
    mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / H100_BF16_PEAK_FLOPS
    remaining = max(0, TIME_BUDGET - total_training_time)

    print(f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ", end="", flush=True)

    # GC management (Python's GC causes ~500ms stalls)
    if step == 0:
        gc.collect()
        gc.freeze()
        gc.disable()
    elif (step + 1) % 5000 == 0:
        gc.collect()

    step += 1

    # Time's up — but only stop after warmup steps so we don't count compilation
    if step > 10 and total_training_time >= TIME_BUDGET:
        break

print()  # newline after \r training log

total_tokens = step * TOTAL_BATCH_SIZE

# Final eval
model.eval()
with autocast_ctx:
    val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)

# Final summary
t_end = time.time()
startup_time = t_start_training - t_start
steady_state_mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE * (step - 10) / total_training_time / H100_BF16_PEAK_FLOPS if total_training_time > 0 else 0
peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

print("---")
print(f"val_bpb:          {val_bpb:.6f}")
print(f"training_seconds: {total_training_time:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"mfu_percent:      {steady_state_mfu:.2f}")
print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
print(f"num_steps:        {step}")
print(f"num_params_M:     {num_params / 1e6:.1f}")
print(f"depth:            {DEPTH}")
