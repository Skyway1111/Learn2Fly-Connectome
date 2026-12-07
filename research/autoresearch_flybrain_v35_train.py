"""FlyBrainLM v3.5-BPE: 100% Zero-Backprop, Zero-KV-Cache Brain on karpathy/autoresearch (V=8192).

Strictly ZERO `loss.backward()`, ZERO PyTorch autograd (`torch.no_grad()` everywhere),
ZERO BPTT, ZERO weight transport, ZERO quadratic attention, ZERO KV cache (`O(1)` state):
  - Frozen `prepare.py` contract: ClimbMix-400B, V=8192 rustbpe, T=2048, TIME_BUDGET=300s,
    frozen `evaluate_bpb` over 20,971,520 validation tokens (strictly causal, zero test-time learning).
  - Pre-LN 6-Layer Selective-Write Multi-Tau `e-prop` + Causal Conv4 + Dual 8-Head Hebbian
    DeltaNet `CA3` + Kolen-Pollack Reciprocal Pyramidal Cortex (`H=768`, `BF16` Tensor Cores).
  - Factorized `D=64` Sparse MBON (`7.34M` BPE claws + `65,536` Cortical-Fed Competitive Oja
    Product-Key KCs = `474M` sparse synapses) updated via lock-free compact-slot Triton
    Leaky-Floor Adagrad driven strictly by local Kolen-Pollack feedback `B_mb`.
  - Tag-Verified Full-Rank-8192 Sparse Bouton Head (`8.39M` buckets, bounded EB-probability +
    20% train dropout) + Strictly Causal Within-Sequence Gamma-Lobe (`O(1)` `<|bos|>` reset).
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb


# ---------------------------------------------------------------------------
# 1. Fused Triton Kernels (Claws, Lock-Free MB, Bouton, Causal Gamma, Membrane, DeltaNet)
# ---------------------------------------------------------------------------

MB_DIM = 64
MB_LR = 0.25
MB_WD = 0.01
MB_V_DECAY = 0.995
MB_TRUST_C0 = 2.0


@triton.jit
def _claw_hash_kernel(
    x_ptr, idx_ptr, sgn_ptr, B, T,
    mask_bg, mask_tg, mask_sk, off_bg2, off_tg1, off_sk1,
    BLOCK: tl.constexpr,
):
    """Fused uint32 Murmur3 causal BPE claws: 2x Bigram + 1x Trigram + 1x Skip-Bigram (K=4)."""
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

    h1 = t0 ^ (t1 * tl.full((), 2654435761, tl.uint32))
    h1 = (h1 ^ (h1 >> 16)) * c1; h1 = (h1 ^ (h1 >> 13)) * c2; h1 = h1 ^ (h1 >> 16)

    h2 = (t0 * tl.full((), 2246822519, tl.uint32)) ^ (t1 * tl.full((), 3266489917, tl.uint32))
    h2 = (h2 ^ (h2 >> 16)) * c1; h2 = (h2 ^ (h2 >> 13)) * c2; h2 = h2 ^ (h2 >> 16)

    h3 = h1 ^ (t2 * tl.full((), 2246822519, tl.uint32))
    h3 = (h3 ^ (h3 >> 16)) * c1; h3 = (h3 ^ (h3 >> 13)) * c2; h3 = h3 ^ (h3 >> 16)

    h4 = (t0 * tl.full((), 3266489917, tl.uint32)) ^ (t2 * tl.full((), 2654435761, tl.uint32))
    h4 = (h4 ^ (h4 >> 16)) * c1; h4 = (h4 ^ (h4 >> 13)) * c2; h4 = h4 ^ (h4 >> 16)

    out_base = offs * 4
    tl.store(idx_ptr + out_base + 0, (h1 & mask_bg).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 1, ((h2 & mask_bg) + off_bg2).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 2, ((h3 & mask_tg) + off_tg1).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 3, ((h4 & mask_sk) + off_sk1).to(tl.int32), mask=m)

    tl.store(sgn_ptr + out_base + 0, tl.where((h1 >> 31) != 0, 0.54, -0.54).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 1, tl.where((h2 >> 31) != 0, 0.54, -0.54).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 2, tl.where((h3 >> 31) != 0, 0.50, -0.50).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 3, tl.where((h4 >> 31) != 0, 0.41, -0.41).to(tl.bfloat16), mask=m)


@triton.jit
def _mbon_gather_kernel(W_ptr, idx_ptr, sgn_ptr, out_ptr, N_tok, K: tl.constexpr, D: tl.constexpr):
    tok = tl.program_id(0)
    if tok >= N_tok:
        return
    d = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    base_k = tok * K
    for ki in range(K):
        row = tl.load(idx_ptr + base_k + ki).to(tl.int64)
        s = tl.load(sgn_ptr + base_k + ki).to(tl.float32)
        acc += s * tl.load(W_ptr + row * D + d)
    tl.store(out_ptr + tok * D + d, acc.to(tl.bfloat16))


@triton.jit
def _mbon_bwd_claim_slots(
    idx_ptr, last_step_ptr, slot_map_ptr, active_rows_ptr, slot_cnt_ptr, g_acc_ptr, n_active_ptr,
    N_pairs, cur_step, D: tl.constexpr,
):
    pair = tl.program_id(0)
    if pair >= N_pairs:
        return
    r = tl.load(idx_ptr + pair).to(tl.int64)
    if tl.atomic_xchg(last_step_ptr + r, cur_step) == cur_step:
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
    W_ptr, v_ptr, cnt_ptr, ucnt_ptr, active_rows_ptr, slot_cnt_ptr, g_acc_ptr, n_active_ptr,
    lr, wd, BETA2: tl.constexpr, C0: tl.constexpr, D: tl.constexpr,
):
    slot = tl.program_id(0)
    if slot >= tl.load(n_active_ptr):
        return
    r = tl.load(active_rows_ptr + slot).to(tl.int64)
    n = tl.load(slot_cnt_ptr + slot)
    d = tl.arange(0, D)
    g_sum = tl.load(g_acc_ptr + slot.to(tl.int64) * D + d)
    g_sq = tl.sum(g_sum * g_sum, axis=0) / D
    tl.store(cnt_ptr + r, tl.load(cnt_ptr + r) + n)
    u_new = tl.load(ucnt_ptr + r) + 1
    tl.store(ucnt_ptr + r, u_new)
    v_new = BETA2 * tl.load(v_ptr + r) + g_sq
    tl.store(v_ptr + r, v_new)
    u_f = u_new.to(tl.float32)
    step_scale = lr * (u_f / (u_f + C0)) * tl.rsqrt(v_new + 1e-14)
    w = tl.load(W_ptr + r * D + d)
    tl.store(W_ptr + r * D + d, w * (1.0 - lr * wd) - step_scale * g_sum)


@triton.jit
def _causal_gamma_kernel(
    x_ptr, g_tag_ptr, g_tok_ptr, g_pos_ptr, g_cnt_ptr, out_tok_ptr, out_str_ptr,
    B, T, bos_id, base_gen, SLOTS: tl.constexpr,
):
    """Strictly causal within-sequence gamma-lobe episodic induction (O(1) BOS reset, 0 future leak)."""
    pid = tl.program_id(0)
    b = pid // 3
    order = pid % 3
    slot_mask = SLOTS - 1
    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)
    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    m_tag = tl.full((), 0x7FFFFFFF, tl.uint32)

    base_x = b.to(tl.int64) * T
    base_g = (b.to(tl.int64) * 3 + order) * SLOTS
    base_o = b.to(tl.int64) * T * 3 + order
    doc_gen = (base_gen + b * 256 + 1).to(tl.uint32)
    t_prev1 = tl.full((), 0, tl.uint32)
    t_prev2 = tl.full((), 0, tl.uint32)
    doc_pos = 0
    have_prev_key = 0
    prev_slot = 0
    prev_tag = 0

    for t in range(T):
        tok_i = tl.load(x_ptr + base_x + t)
        tok = tok_i.to(tl.uint32)
        if tok_i == bos_id:
            doc_gen = doc_gen + 1
            doc_pos = 0
            have_prev_key = 0
            t_prev1 = tok
            t_prev2 = tl.full((), 0, tl.uint32)
        else:
            if have_prev_key != 0:
                p_off = base_g + prev_slot
                old_tg = tl.load(g_tag_ptr + p_off)
                old_tk = tl.load(g_tok_ptr + p_off)
                old_cn = tl.load(g_cnt_ptr + p_off)
                if old_tg == prev_tag and old_tk == tok_i:
                    tl.store(g_cnt_ptr + p_off, old_cn + 1)
                else:
                    tl.store(g_tag_ptr + p_off, prev_tag)
                    tl.store(g_tok_ptr + p_off, tok_i)
                    tl.store(g_cnt_ptr + p_off, 1)
                tl.store(g_pos_ptr + p_off, doc_pos - 1)

        valid_k = (order == 2) or (order == 1 and doc_pos >= 1) or (order == 0 and doc_pos >= 2)
        if valid_k:
            if order == 0:
                h = (tok * p1) ^ (t_prev1 * p2) ^ (t_prev2 * p3)
            elif order == 1:
                h = (tok * p1) ^ (t_prev1 * p2)
            else:
                h = tok * p1
            h = (h ^ (h >> 16)) * c1; h = (h ^ (h >> 13)) * c2; h = h ^ (h >> 16)
            slot = (h & slot_mask).to(tl.int32)
            tag = ((h ^ (doc_gen * p3)) & m_tag).to(tl.int32)
            if tag == 0:
                tag = 1
            s_off = base_g + slot
            if tl.load(g_tag_ptr + s_off) == tag:
                rec_tok = tl.load(g_tok_ptr + s_off)
                rec_cnt = tl.load(g_cnt_ptr + s_off)
                rec_pos = tl.load(g_pos_ptr + s_off)
                age = tl.maximum(doc_pos - rec_pos, 1).to(tl.float32)
                s_val = tl.log(1.0 + rec_cnt.to(tl.float32)) * tl.exp(-age * 0.002)
            else:
                rec_tok = 0
                s_val = 0.0
            have_prev_key = 1
            prev_slot = slot
            prev_tag = tag
        else:
            rec_tok = 0
            s_val = 0.0
            have_prev_key = 0

        tl.store(out_tok_ptr + base_o + t * 3, rec_tok)
        tl.store(out_str_ptr + base_o + t * 3, s_val.to(tl.bfloat16))
        t_prev2 = t_prev1
        t_prev1 = tok
        doc_pos = doc_pos + 1


@triton.jit
def _bouton_lookup_kernel(
    x_ptr, bt_tag_ptr, bt_tot_ptr, bt_tok_ptr, bt_cnt_ptr, out_tok_ptr, out_val_ptr,
    B, T, mask_tg, mask_fg, off_fg,
):
    """Tag-verified Space-Saving Bouton lookup (2^22 Trigram + 2^22 4-gram, bounded EB prob)."""
    tok_id = tl.program_id(0)
    if tok_id >= B * T:
        return
    t = tok_id % T
    base = (tok_id // T) * T
    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)
    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    p4 = tl.full((), 1597334677, tl.uint32)
    m31 = tl.full((), 0x7FFFFFFF, tl.uint32)

    t0 = tl.load(x_ptr + tok_id).to(tl.uint32)
    t1 = tl.load(x_ptr + base + tl.maximum(t - 1, 0), mask=(t >= 1), other=0).to(tl.uint32)
    t2 = tl.load(x_ptr + base + tl.maximum(t - 2, 0), mask=(t >= 2), other=0).to(tl.uint32)
    t3 = tl.load(x_ptr + base + tl.maximum(t - 3, 0), mask=(t >= 3), other=0).to(tl.uint32)

    ht = (t0 * p1) ^ (t1 * p2) ^ (t2 * p3)
    ht = (ht ^ (ht >> 16)) * c1; ht = (ht ^ (ht >> 13)) * c2; ht = ht ^ (ht >> 16)
    tag_t = ((ht ^ (t0 * p4)) & m31).to(tl.int32)
    if tag_t == 0:
        tag_t = 1
    row_t = (ht & mask_tg).to(tl.int64)

    hf = ht ^ (t3 * p4)
    hf = (hf ^ (hf >> 16)) * c1; hf = (hf ^ (hf >> 13)) * c2; hf = hf ^ (hf >> 16)
    tag_f = ((hf ^ (t3 * p1)) & m31).to(tl.int32)
    if tag_f == 0:
        tag_f = 1
    row_f = (hf & mask_fg).to(tl.int64) + off_fg

    out_b = tok_id.to(tl.int64) * 8
    hit_t = (t >= 2) and (tl.load(bt_tag_ptr + row_t) == tag_t)
    tot_t = tl.load(bt_tot_ptr + row_t).to(tl.float32) if hit_t else 0.0
    for si in tl.static_range(4):
        if hit_t and tot_t >= 5.0:
            tk = tl.load(bt_tok_ptr + row_t * 4 + si).to(tl.int32)
            cn = tl.load(bt_cnt_ptr + row_t * 4 + si).to(tl.float32)
            val = (cn / (tot_t + 8.0)) if (tk >= 0 and cn >= 2.0) else 0.0
            tk_o = tk if tk >= 0 else 0
        else:
            tk_o = 0; val = 0.0
        tl.store(out_tok_ptr + out_b + si, tk_o)
        tl.store(out_val_ptr + out_b + si, val.to(tl.bfloat16))

    hit_f = (t >= 3) and (tl.load(bt_tag_ptr + row_f) == tag_f)
    tot_f = tl.load(bt_tot_ptr + row_f).to(tl.float32) if hit_f else 0.0
    for si in tl.static_range(4):
        if hit_f and tot_f >= 5.0:
            tk = tl.load(bt_tok_ptr + row_f * 4 + si).to(tl.int32)
            cn = tl.load(bt_cnt_ptr + row_f * 4 + si).to(tl.float32)
            val = (cn / (tot_f + 8.0)) if (tk >= 0 and cn >= 2.0) else 0.0
            tk_o = tk if tk >= 0 else 0
        else:
            tk_o = 0; val = 0.0
        tl.store(out_tok_ptr + out_b + 4 + si, tk_o)
        tl.store(out_val_ptr + out_b + 4 + si, val.to(tl.bfloat16))


@triton.jit
def _bouton_update_kernel(
    x_ptr, y_ptr, bt_tag_ptr, bt_tot_ptr, bt_tok_ptr, bt_cnt_ptr,
    B, T, mask_tg, mask_fg, off_fg,
):
    tok_id = tl.program_id(0)
    if tok_id >= B * T:
        return
    t = tok_id % T
    base = (tok_id // T) * T
    tgt = tl.load(y_ptr + tok_id).to(tl.int32)
    if tgt < 0:
        return
    c1 = tl.full((), 0x85EBCA6B, tl.uint32)
    c2 = tl.full((), 0xC2B2AE35, tl.uint32)
    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    p4 = tl.full((), 1597334677, tl.uint32)
    m31 = tl.full((), 0x7FFFFFFF, tl.uint32)

    t0 = tl.load(x_ptr + tok_id).to(tl.uint32)
    t1 = tl.load(x_ptr + base + tl.maximum(t - 1, 0), mask=(t >= 1), other=0).to(tl.uint32)
    t2 = tl.load(x_ptr + base + tl.maximum(t - 2, 0), mask=(t >= 2), other=0).to(tl.uint32)
    t3 = tl.load(x_ptr + base + tl.maximum(t - 3, 0), mask=(t >= 3), other=0).to(tl.uint32)

    ht = (t0 * p1) ^ (t1 * p2) ^ (t2 * p3)
    ht = (ht ^ (ht >> 16)) * c1; ht = (ht ^ (ht >> 13)) * c2; ht = ht ^ (ht >> 16)
    tag_t = ((ht ^ (t0 * p4)) & m31).to(tl.int32)
    if tag_t == 0:
        tag_t = 1
    row_t = (ht & mask_tg).to(tl.int64)

    hf = ht ^ (t3 * p4)
    hf = (hf ^ (hf >> 16)) * c1; hf = (hf ^ (hf >> 13)) * c2; hf = hf ^ (hf >> 16)
    tag_f = ((hf ^ (t3 * p1)) & m31).to(tl.int32)
    if tag_f == 0:
        tag_f = 1
    row_f = (hf & mask_fg).to(tl.int64) + off_fg

    for lvl in tl.static_range(2):
        ok = (t >= 2) if lvl == 0 else (t >= 3)
        if ok:
            row = row_t if lvl == 0 else row_f
            tag = tag_t if lvl == 0 else tag_f
            old_tag = tl.load(bt_tag_ptr + row)
            if old_tag == 0:
                tl.store(bt_tag_ptr + row, tag)
                tl.store(bt_tot_ptr + row, 1)
                tl.store(bt_tok_ptr + row * 4 + 0, tgt.to(tl.int16))
                tl.store(bt_cnt_ptr + row * 4 + 0, 1)
            elif old_tag == tag:
                tl.atomic_add(bt_tot_ptr + row, 1)
                found = 0; empty_s = -1; min_s = 0; min_c = 2147483647
                for si in tl.static_range(4):
                    tk = tl.load(bt_tok_ptr + row * 4 + si).to(tl.int32)
                    cn = tl.load(bt_cnt_ptr + row * 4 + si)
                    if tk == tgt and found == 0:
                        tl.atomic_add(bt_cnt_ptr + row * 4 + si, 1)
                        found = 1
                    if tk < 0 and empty_s < 0:
                        empty_s = si
                    if cn < min_c:
                        min_c = cn; min_s = si
                if found == 0:
                    s_use = empty_s if empty_s >= 0 else min_s
                    tl.store(bt_tok_ptr + row * 4 + s_use, tgt.to(tl.int16))
                    tl.store(bt_cnt_ptr + row * 4 + s_use, 1 if empty_s >= 0 else (min_c + 1))


@triton.jit
def _multi_tau_membrane_kernel(x_ptr, bos_mask_ptr, decays_ptr, out_ptr, T, H, BLOCK_H: tl.constexpr):
    """Zero-init per-sequence O(1)-state multi-tau membrane scan with BOS reset: grid=(B, cdiv(H, BLOCK_H))."""
    b = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = offs_h < H
    d = tl.load(decays_ptr + offs_h, mask=m, other=0.0)
    one_m_d = 1.0 - d
    s = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = b.to(tl.int64) * T * H + offs_h
    bb = b.to(tl.int64) * T
    for t in range(T):
        if tl.load(bos_mask_ptr + bb + t) > 0:
            s = tl.zeros((BLOCK_H,), dtype=tl.float32)
        off = base + t.to(tl.int64) * H
        x = tl.load(x_ptr + off, mask=m, other=0.0)
        s = d * s + one_m_d * x
        tl.store(out_ptr + off, s, mask=m)


@triton.jit
def _bpe_deltanet_fwd_kernel(
    q_ptr, k_ptr, v_ptr, bos_mask_ptr, r_out_ptr, T, NH, DH: tl.constexpr, BETA: tl.constexpr, GAM: tl.constexpr,
):
    """8-Head Hebbian DeltaNet CA3 over BPE tokens (O(1) 4KB/head in SRAM, BOS reset!)."""
    b = tl.program_id(0)
    nh = tl.program_id(1)
    offs = tl.arange(0, DH)
    S = tl.zeros((DH, DH), dtype=tl.float32)
    st = NH * DH
    bq = b.to(tl.int64) * T * st + nh * DH
    bb = b.to(tl.int64) * T
    for t in range(T):
        if tl.load(bos_mask_ptr + bb + t) > 0:
            S = tl.zeros((DH, DH), dtype=tl.float32)
        off = bq + t.to(tl.int64) * st
        q = tl.load(q_ptr + off + offs)
        tl.store(r_out_ptr + off + offs, tl.sum(S * q[:, None], axis=0))
        k = tl.load(k_ptr + off + offs)
        v = tl.load(v_ptr + off + offs)
        S = GAM * S + BETA * (k[:, None] * (v - tl.sum(S * k[:, None], axis=0))[None, :])


@triton.jit
def _bpe_deltanet_eq_kernel(
    k_ptr, v_ptr, er_ptr, bos_mask_ptr, eq_out_ptr, T, NH, DH: tl.constexpr, BETA: tl.constexpr, GAM: tl.constexpr,
):
    """Exact local spatial query error e_q[t] = S_{t-1} @ e_r[t] (zero BPTT!)."""
    b = tl.program_id(0)
    nh = tl.program_id(1)
    offs = tl.arange(0, DH)
    S = tl.zeros((DH, DH), dtype=tl.float32)
    st = NH * DH
    bq = b.to(tl.int64) * T * st + nh * DH
    bb = b.to(tl.int64) * T
    for t in range(T):
        if tl.load(bos_mask_ptr + bb + t) > 0:
            S = tl.zeros((DH, DH), dtype=tl.float32)
        off = bq + t.to(tl.int64) * st
        er = tl.load(er_ptr + off + offs)
        tl.store(eq_out_ptr + off + offs, tl.sum(S * er[None, :], axis=1))
        k = tl.load(k_ptr + off + offs)
        v = tl.load(v_ptr + off + offs)
        S = GAM * S + BETA * (k[:, None] * (v - tl.sum(S * k[:, None], axis=0))[None, :])


@torch.compile(dynamic=False)
def _fused_ln_fwd(x: torch.Tensor):
    xf = x.float()
    xc = xf - xf.mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (xc * inv).bfloat16(), inv


@torch.compile(dynamic=False)
def _fused_write_gate(h_n_bf: torch.Tensor, wwg_bf: torch.Tensor, bwg: torch.Tensor):
    z_w = (h_n_bf @ wwg_bf).float() + bwg
    s_w = torch.sigmoid(z_w)
    return (h_n_bf.float() * s_w).contiguous(), s_w.bfloat16()


@torch.compile(dynamic=False)
def _fused_conv4_swiglu_fwd(
    h: torch.Tensor, h_mem_pre: torch.Tensor, cdw: torch.Tensor,
    wg_bf: torch.Tensor, bg: torch.Tensor, wv_bf: torch.Tensor, bv: torch.Tensor, rscale: float,
):
    B, T, H = h_mem_pre.shape
    z4 = torch.zeros((B, 4, H), dtype=h_mem_pre.dtype, device=h_mem_pre.device)
    fh = torch.cat([z4, h_mem_pre], dim=1)
    h_in = (
        cdw[0] * fh[:, 4 : 4 + T]
        + cdw[1] * fh[:, 3 : 3 + T]
        + cdw[2] * fh[:, 2 : 2 + T]
        + cdw[3] * fh[:, 0:T]
    ).reshape(B * T, H)
    hb = h_in.bfloat16()
    zg = (hb @ wg_bf).float() + bg
    zv = (hb @ wv_bf).float() + bv
    h_next = h + rscale * (F.silu(zg) * zv)
    return h_next, hb, zg.bfloat16(), zv.bfloat16()


@torch.compile(dynamic=False)
def _fused_layer_kp_bwd(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor, s_w_bf: torch.Tensor,
    h_mem_pre_bf: torch.Tensor, hb: torch.Tensor, zg_bf: torch.Tensor, zv_bf: torch.Tensor,
    Bg_bf: torch.Tensor, Bv_bf: torch.Tensor, Bwg_bf: torch.Tensor, cdw: torch.Tensor, rscale: float,
):
    zg = zg_bf.float(); zv = zv_bf.float()
    sg = torch.sigmoid(zg); ag = zg * sg
    e_br = e_h * rscale
    eg = e_br * zv * (sg * (1.0 + zg * (1.0 - sg)))
    ev = e_br * ag
    egb = eg.bfloat16(); evb = ev.bfloat16()
    g_wg = (hb.T @ egb).float()
    g_wv = (hb.T @ evb).float()
    g_bg = eg.sum(dim=0)
    g_bv = ev.sum(dim=0)
    e_mem = (egb @ Bg_bf).float() + (evb @ Bv_bf).float()

    B, T, H = h_mem_pre_bf.shape
    em3 = e_mem.view(B, T, H)
    hm_f = h_mem_pre_bf.float()
    z4 = torch.zeros((B, 4, H), dtype=torch.float32, device=hm_f.device)
    fh = torch.cat([z4, hm_f], dim=1)
    g_cdw = torch.stack([
        (em3 * fh[:, 4 : 4 + T]).sum((0, 1)),
        (em3 * fh[:, 3 : 3 + T]).sum((0, 1)),
        (em3 * fh[:, 2 : 2 + T]).sum((0, 1)),
        (em3 * fh[:, 0:T]).sum((0, 1)),
    ])
    e_mem_c = (em3 * cdw[0]).reshape(B * T, H)

    h_n = h_n_bf.float(); s_w = s_w_bf.float()
    e_zw = e_mem_c * h_n * s_w * (1.0 - s_w)
    e_zw_bf = e_zw.bfloat16()
    g_wwg = (h_n_bf.T @ e_zw_bf).float()
    g_bwg = e_zw.sum(dim=0)
    e_hn = e_mem_c * s_w + (e_zw_bf @ Bwg_bf).float()
    e_ln = (e_hn - e_hn.mean(dim=-1, keepdim=True) - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_s
    return e_h + e_ln, g_wg, g_wv, g_bg, g_bv, g_cdw, g_wwg, g_bwg


@torch.compile(dynamic=False)
def _fused_head_chunk_learn(
    hj_bf: torch.Tensor, wout_bf: torch.Tensor, bout: torch.Tensor, Bout_bf: torch.Tensor,
    cand_tok_i64: torch.Tensor, cand_val: torch.Tensor, ts: torch.Tensor,
):
    lg = (hj_bf @ wout_bf).float() + bout
    lg = lg.scatter_add(1, cand_tok_i64, cand_val)
    t_lg = torch.tanh(lg * (1.0 / 15.0))
    lg_cap = 15.0 * t_lg
    log_p = F.log_softmax(lg_cap, dim=-1)
    probs = torch.exp(log_p)

    valid_m = ts >= 0
    ts_safe = ts.clamp_min(0)
    nll = -log_p.gather(1, ts_safe.unsqueeze(1)).squeeze(1)
    loss_sum = torch.where(valid_m, nll, torch.zeros_like(nll)).sum()
    valid_cnt = valid_m.sum()

    # delta_pre = (one_hot(y) - probs) * valid_m * (1 - t_lg^2)
    one_hot_sub = torch.where(valid_m, torch.ones_like(nll), torch.zeros_like(nll)).unsqueeze(1)
    delta = -probs
    delta.scatter_add_(1, ts_safe.unsqueeze(1), one_hot_sub)
    delta = delta * (valid_m.float().unsqueeze(1) * (1.0 - t_lg * t_lg))

    dp_sp = delta.gather(1, cand_tok_i64)
    dp_bf = delta.bfloat16()
    g_wout = (hj_bf.T @ dp_bf).float()
    g_bout = delta.sum(dim=0)
    e_joint = (dp_bf @ Bout_bf).float()
    return loss_sum, valid_cnt, dp_sp, g_wout, g_bout, e_joint


@torch.compile(dynamic=False)
def _fused_head_chunk_eval(
    hj_bf: torch.Tensor, wout_bf: torch.Tensor, bout: torch.Tensor,
    cand_tok_i64: torch.Tensor, cand_val: torch.Tensor, ts: torch.Tensor,
):
    lg = (hj_bf @ wout_bf).float() + bout
    lg = lg.scatter_add(1, cand_tok_i64, cand_val)
    lg_cap = 15.0 * torch.tanh(lg * (1.0 / 15.0))
    log_p = F.log_softmax(lg_cap, dim=-1)
    valid_m = ts >= 0
    ts_safe = ts.clamp_min(0)
    nll = -log_p.gather(1, ts_safe.unsqueeze(1)).squeeze(1)
    return torch.where(valid_m, nll, torch.zeros_like(nll))


_PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.2857536577556551, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


@torch.compile(dynamic=True)
def _local_polar_express(G: torch.Tensor) -> torch.Tensor:
    """5-step Polar Express spectral whitening strictly local to ONE synaptic matrix (zero weight transport!)."""
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() * 1.02 + 1e-6)
    for a, b, c in _PE_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.float()


@torch.compile(dynamic=False)
def _fused_ln_err(e: torch.Tensor, y_bf: torch.Tensor, inv: torch.Tensor):
    y = y_bf.float()
    return (e - e.mean(dim=-1, keepdim=True) - y * (e * y).mean(dim=-1, keepdim=True)) * inv


class LockFreeSparseMBBank:
    """Zero-sync compact-slot Triton Leaky-Floor Adagrad sparse MBON bank (ZERO autograd!)."""

    def __init__(self, n_kc: int, dim: int, device: torch.device):
        self.n_kc = n_kc
        self.dim = dim
        self.W = torch.zeros(n_kc, dim, dtype=torch.float32, device=device)
        self.v = torch.zeros(n_kc, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(n_kc, dtype=torch.int32, device=device)
        self.ucnt = torch.zeros(n_kc, dtype=torch.int32, device=device)
        self.last_step = torch.zeros(n_kc, dtype=torch.int32, device=device)
        self.slot_map = torch.zeros(n_kc, dtype=torch.int32, device=device)
        self.step = 0
        self._stage = None

    def lookup(self, idx: torch.Tensor, sgn: torch.Tensor) -> torch.Tensor:
        B, T, K = idx.shape
        out = torch.empty((B * T, self.dim), dtype=torch.bfloat16, device=self.W.device)
        _mbon_gather_kernel[(B * T,)](self.W, idx.reshape(B * T, K).contiguous(), sgn.reshape(B * T, K).contiguous(), out, B * T, K=K, D=self.dim, num_warps=2)
        return out.view(B, T, self.dim)

    def update(self, idx: torch.Tensor, sgn: torch.Tensor, grad_out: torch.Tensor, lr: float, wd: float):
        B, T, K = idx.shape
        N_pairs = B * T * K
        if self._stage is None or self._stage[1].numel() < N_pairs:
            dev = self.W.device
            self._stage = (
                torch.zeros(1, dtype=torch.int32, device=dev),
                torch.empty(N_pairs, dtype=torch.int32, device=dev),
                torch.empty(N_pairs, dtype=torch.int32, device=dev),
                torch.empty((N_pairs, self.dim), dtype=torch.float32, device=dev),
            )
        n_act, act_rows, slot_cnt, g_acc = self._stage
        n_act.zero_()
        self.step += 1
        idx_f = idx.reshape(-1).contiguous()
        sgn_f = sgn.reshape(-1).contiguous()
        g_c = grad_out.reshape(B * T, self.dim).to(torch.bfloat16).contiguous()
        _mbon_bwd_claim_slots[(N_pairs,)](idx_f, self.last_step, self.slot_map, act_rows, slot_cnt, g_acc, n_act, N_pairs, self.step, D=self.dim, num_warps=2)
        _mbon_bwd_accum_grads[(N_pairs,)](idx_f, sgn_f, g_c, self.slot_map, slot_cnt, g_acc, N_pairs, K=K, D=self.dim, num_warps=2)
        _mbon_bwd_apply_rmsprop[(N_pairs,)](self.W, self.v, self.cnt, self.ucnt, act_rows, slot_cnt, g_acc, n_act, lr, wd, BETA2=MB_V_DECAY, C0=MB_TRUST_C0, D=self.dim, num_warps=2)


# ---------------------------------------------------------------------------
# 2. FlyBrainLM v3.5-BPE Model (100% Zero-Backprop, Zero-KV-Cache, O(1) State)
# ---------------------------------------------------------------------------

class FlyBrainLMv35BPE(nn.Module):
    """Pure Zero-Backprop, Zero-KV-Cache Synthetic Brain compatible with frozen prepare.evaluate_bpb."""

    _DECAYS_IN = (0.50, 0.82, 0.95, 0.99)
    _DECAYS_H = (0.0, 0.5, 0.82, 0.94, 0.985, 0.996)

    def __init__(self, vocab_size: int, bos_id: int, device: torch.device, *,
                 H: int = 768, L: int = 6, emb_dim: int = 256, max_batch: int = 16, seed: int = 42):
        super().__init__()
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = L
        self.D = emb_dim
        self.rscale = 1.0 / math.sqrt(float(L))
        self.NH = 8
        self.DH = 32
        self.dn_layers = (2, 4) if L <= 6 else (2, 5)

        g = torch.Generator(device=device).manual_seed(seed)

        # 1. Surface BPE Claws (7.34M KCs) + Cortical-Fed Competitive Oja Product-Key Semantic MB (65k KCs)
        self.bg_size = 1 << 20
        self.tg_size = 1 << 22
        self.sk_size = 1 << 20
        self.mb_claw = LockFreeSparseMBBank(2 * self.bg_size + self.tg_size + self.sk_size, MB_DIM, device)

        self.pk_sub = 256
        self.pk_m = 4
        self.pk_k = 4
        self.mb_pk = LockFreeSparseMBBank(self.pk_sub * self.pk_sub, MB_DIM, device)
        self.pk_proj1 = F.normalize(torch.randn(H, 64, generator=g, device=device), dim=0)
        self.pk_proj2 = F.normalize(torch.randn(H, 64, generator=g, device=device), dim=0)
        self.pk_c1 = F.normalize(torch.randn(self.pk_sub, 64, generator=g, device=device), dim=-1)
        self.pk_c2 = F.normalize(torch.randn(self.pk_sub, 64, generator=g, device=device), dim=-1)
        self.pk_homeo1 = torch.zeros(self.pk_sub, device=device)
        self.pk_homeo2 = torch.zeros(self.pk_sub, device=device)

        # 2. Tag-Verified Full-Rank-8192 Sparse Bouton Head (8.39M buckets) + Strictly Causal Gamma-Lobe
        self.bt_tg_size = 1 << 22
        self.bt_fg_size = 1 << 22
        bt_tot_rows = self.bt_tg_size + self.bt_fg_size
        self.bt_tag = torch.zeros(bt_tot_rows, dtype=torch.int32, device=device)
        self.bt_tot = torch.zeros(bt_tot_rows, dtype=torch.int32, device=device)
        self.bt_tok = torch.full((bt_tot_rows, 4), -1, dtype=torch.int16, device=device)
        self.bt_cnt = torch.zeros((bt_tot_rows, 4), dtype=torch.int32, device=device)

        self.gamma_slots = 2048
        self.g_tag = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
        self.g_tok = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
        self.g_pos = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
        self.g_cnt = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
        self.gamma_gen = 0

        # 3. Pre-LN Selective-Write Multi-Tau e-prop + Conv4 + Dual DeltaNet + Kolen-Pollack Cortex
        self.n_lags = 4
        self.in_dim = (self.n_lags + len(self._DECAYS_IN)) * emb_dim + MB_DIM  # 8*emb_dim + 64
        self.wte = torch.randn(vocab_size, emb_dim, generator=g, device=device) * (1.0 / math.sqrt(emb_dim))
        self.decays_in_t = torch.tensor(self._DECAYS_IN, dtype=torch.float32, device=device)
        dg = H // len(self._DECAYS_H); rem = H - dg * len(self._DECAYS_H)
        self.decays_h_t = torch.cat([torch.full((dg + (rem if i == 0 else 0),), d, device=device) for i, d in enumerate(self._DECAYS_H)])

        def init_pair(din, dout, sm=1.0):
            return (
                torch.randn(din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        self.win, self.Bin = init_pair(self.in_dim, H)
        self.bin = torch.zeros(H, device=device)
        self.wg, self.Bg, self.wv, self.Bv, self.bg, self.bv = [], [], [], [], [], []
        self.wwg, self.Bwg, self.bwg, self.cdw = [], [], [], []
        for _ in range(L):
            wg, bg_m = init_pair(H, H); wv, bv_m = init_pair(H, H)
            self.wg.append(wg); self.Bg.append(bg_m)
            self.wv.append(wv); self.Bv.append(bv_m)
            self.bg.append(torch.zeros(H, device=device))
            self.bv.append(torch.zeros(H, device=device))
            ww, bw = init_pair(H, H, sm=0.1)
            self.wwg.append(ww); self.Bwg.append(bw)
            self.bwg.append(torch.full((H,), 1.5, device=device))
            cw = torch.zeros(4, H, device=device); cw[0] = 1.0
            self.cdw.append(cw)

        self.dn_p = {}
        nh_d = self.NH * self.DH
        for dl in self.dn_layers:
            Wq, Bq = init_pair(H, nh_d, sm=0.5)
            Wval = torch.randn(H, nh_d, generator=g, device=device) * (0.5 / math.sqrt(H))
            Wr, Br = init_pair(nh_d, H, sm=0.1)
            self.dn_p[dl] = dict(Wq=Wq, Bq=Bq, Wval=Wval, Wr=Wr, Br=Br)

        # Readout projections for Cortex + Claw MBON + PK MBON + Sparse Bouton/Gamma scalar gate
        self.w_claw_out, self.B_claw_out = init_pair(MB_DIM, H, sm=0.25)
        self.w_pk_out, self.B_pk_out = init_pair(MB_DIM, H, sm=0.25)
        self.wout, self.Bout = init_pair(H, vocab_size, sm=0.04)
        self.bout = torch.zeros(vocab_size, device=device)
        self.sp_gate_w = torch.zeros(H, 5, device=device)
        self.sp_gate_b = torch.full((5,), 0.25, device=device)  # softplus(0.25) ~ 0.83

        # Developmental spontaneous-activity wave alignment (ZERO weight transport!)
        with torch.no_grad():
            pairs = (
                [(self.win, self.Bin), (self.wout, self.Bout), (self.w_claw_out, self.B_claw_out), (self.w_pk_out, self.B_pk_out)]
                + [(self.wg[i], self.Bg[i]) for i in range(L)]
                + [(self.wv[i], self.Bv[i]) for i in range(L)]
                + [(self.wwg[i], self.Bwg[i]) for i in range(L)]
            )
            for dl in self.dn_layers:
                pairs += [(self.dn_p[dl]["Wq"], self.dn_p[dl]["Bq"]), (self.dn_p[dl]["Wr"], self.dn_p[dl]["Br"])]
            for _ in range(400):
                for W, Bm in pairs:
                    z = torch.randn(256, W.shape[0], generator=g, device=device)
                    y = (z.bfloat16() @ W.bfloat16()).float()
                    Bm.mul_(0.95).add_((y.T @ z) / 256.0, alpha=0.05)

        self.kp_params = {
            "win": self.win, "Bin": self.Bin, "bin": self.bin,
            "wout": self.wout, "Bout": self.Bout, "bout": self.bout,
            "w_claw_out": self.w_claw_out, "B_claw_out": self.B_claw_out,
            "w_pk_out": self.w_pk_out, "B_pk_out": self.B_pk_out,
            "sp_gate_w": self.sp_gate_w, "sp_gate_b": self.sp_gate_b,
            "wte": self.wte,
        }
        for li in range(L):
            self.kp_params.update({
                f"wg{li}": self.wg[li], f"Bg{li}": self.Bg[li],
                f"wv{li}": self.wv[li], f"Bv{li}": self.Bv[li],
                f"bg{li}": self.bg[li], f"bv{li}": self.bv[li],
                f"wwg{li}": self.wwg[li], f"Bwg{li}": self.Bwg[li], f"bwg{li}": self.bwg[li],
                f"cdw{li}": self.cdw[li],
            })
        for dl in self.dn_layers:
            self.kp_params.update({
                f"Wq{dl}": self.dn_p[dl]["Wq"], f"Bq{dl}": self.dn_p[dl]["Bq"],
                f"Wr{dl}": self.dn_p[dl]["Wr"], f"Br{dl}": self.dn_p[dl]["Br"],
            })
        self.m_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.step_i = 0

    def param_summary(self):
        fwd_p = (
            self.wte.numel() + self.win.numel() + self.wout.numel()
            + self.w_claw_out.numel() + self.w_pk_out.numel()
            + sum(self.wg[i].numel() + self.wv[i].numel() + self.wwg[i].numel() for i in range(self.L))
            + sum(self.dn_p[dl]["Wq"].numel() + self.dn_p[dl]["Wval"].numel() + self.dn_p[dl]["Wr"].numel() for dl in self.dn_layers)
        )
        mb_syn = self.mb_claw.W.numel() + self.mb_pk.W.numel()
        return fwd_p, mb_syn

    @torch.no_grad()
    def _encode_claws(self, idx: torch.Tensor):
        B, T = idx.shape
        k_idx = torch.empty((B, T, 4), dtype=torch.int32, device=idx.device)
        k_sgn = torch.empty((B, T, 4), dtype=torch.bfloat16, device=idx.device)
        _claw_hash_kernel[(triton.cdiv(B * T, 256),)](
            idx, k_idx, k_sgn, B, T,
            self.bg_size - 1, self.tg_size - 1, self.sk_size - 1,
            self.bg_size, 2 * self.bg_size, 2 * self.bg_size + self.tg_size, BLOCK=256,
        )
        return k_idx, k_sgn

    @torch.no_grad()
    def _encode_pk(self, h_mid: torch.Tensor, learn: bool):
        B, T, H = h_mid.shape
        N = B * T
        S, m, k = self.pk_sub, self.pk_m, self.pk_k
        hm = h_mid.reshape(N, H)
        q1 = F.normalize((hm.bfloat16() @ self.pk_proj1.bfloat16()).float(), dim=-1)
        q2 = F.normalize((hm.bfloat16() @ self.pk_proj2.bfloat16()).float(), dim=-1)
        s1 = q1 @ self.pk_c1.T
        s2 = q2 @ self.pk_c2.T
        _, i1 = torch.topk(s1 + self.pk_homeo1, m, dim=-1)
        _, i2 = torch.topk(s2 + self.pk_homeo2, m, dim=-1)
        v1 = torch.gather(s1, -1, i1); v2 = torch.gather(s2, -1, i2)
        topv, topp = torch.topk((v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(N, m * m), k, dim=-1)
        k1 = torch.gather(i1, -1, topp // m); k2 = torch.gather(i2, -1, topp % m)
        pk_idx = (k1 * S + k2).to(torch.int32).view(B, T, k)
        pk_w = F.softmax(topv * 8.0, dim=-1).to(torch.bfloat16).view(B, T, k)

        if learn:
            w1, w2 = i1[:, 0], i2[:, 0]
            acc1 = torch.zeros_like(self.pk_c1); acc2 = torch.zeros_like(self.pk_c2)
            acc1.index_add_(0, w1, q1); acc2.index_add_(0, w2, q2)
            c1_n = torch.bincount(w1, minlength=S).float(); c2_n = torch.bincount(w2, minlength=S).float()
            a1, a2 = c1_n > 0, c2_n > 0
            if a1.any():
                self.pk_c1[a1] = F.normalize(self.pk_c1[a1] + 0.015 * (acc1[a1] / c1_n[a1].unsqueeze(1) - self.pk_c1[a1]), dim=-1)
            if a2.any():
                self.pk_c2[a2] = F.normalize(self.pk_c2[a2] + 0.015 * (acc2[a2] / c2_n[a2].unsqueeze(1) - self.pk_c2[a2]), dim=-1)
            tr = float(k) / float(S)
            h1 = torch.bincount(k1.reshape(-1), minlength=S).float() / float(N)
            h2 = torch.bincount(k2.reshape(-1), minlength=S).float() / float(N)
            self.pk_homeo1.add_(torch.sign(tr - h1), alpha=0.008).clamp_(-1.5, 1.5)
            self.pk_homeo2.add_(torch.sign(tr - h2), alpha=0.008).clamp_(-1.5, 1.5)
        return pk_idx, pk_w

    @torch.no_grad()
    def forward_and_learn(self, idx: torch.Tensor, targets: torch.Tensor, *,
                          learn: bool = True, mb_lr: float = MB_LR, accum_div: float = 1.0,
                          reduction: str = "mean") -> torch.Tensor:
        """Pure zero-autograd forward pass + optional local Kolen-Pollack & MB/Bouton plasticity."""
        B, T = idx.shape
        N = B * T
        H, V, D = self.H, self.V, self.D
        NH, DH = self.NH, self.DH
        idx_i32 = idx.to(torch.int32).contiguous()
        bos_mask = (idx_i32 == self.bos_id).to(torch.int32).contiguous()

        # 1. Surface BPE Claws + Strictly Causal Gamma-Lobe + Tag-Verified Bouton Lookup
        claw_idx, claw_sgn = self._encode_claws(idx_i32)
        mbon_claw = self.mb_claw.lookup(claw_idx, claw_sgn)  # [B, T, 64] bf16

        gam_tok = torch.empty((B, T, 3), dtype=torch.int32, device=self.dev)
        gam_str = torch.empty((B, T, 3), dtype=torch.bfloat16, device=self.dev)
        base_gen = self.gamma_gen
        self.gamma_gen += B * 256 + 16
        _causal_gamma_kernel[(B * 3,)](
            idx_i32, self.g_tag, self.g_tok, self.g_pos, self.g_cnt,
            gam_tok, gam_str, B, T, self.bos_id, base_gen, SLOTS=self.gamma_slots, num_warps=1,
        )

        bt_tok = torch.empty((B, T, 8), dtype=torch.int32, device=self.dev)
        bt_val = torch.empty((B, T, 8), dtype=torch.bfloat16, device=self.dev)
        _bouton_lookup_kernel[(N,)](
            idx_i32, self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
            bt_tok, bt_val, B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
        )

        # 2. Input Embeddings + 4 BPE Lags + 4 Multi-Tau Causal Traces + Claw MBON
        e0 = self.wte[idx]  # [B, T, D]
        z3 = torch.zeros((B, 3, D), device=self.dev)
        ef = torch.cat([z3, e0], dim=1)
        e1, e2, e3 = ef[:, 2 : 2 + T], ef[:, 1 : 1 + T], ef[:, 0:T]
        M_in = self.decays_in_t.numel()
        e0_rep = e0.unsqueeze(2).expand(B, T, M_in, D).reshape(B, T, M_in * D).contiguous()
        d_rep = self.decays_in_t.unsqueeze(1).expand(M_in, D).reshape(M_in * D).contiguous()
        tr_in = torch.empty_like(e0_rep)
        _multi_tau_membrane_kernel[(B, triton.cdiv(M_in * D, 128))](
            e0_rep, bos_mask, d_rep, tr_in, T, M_in * D, BLOCK_H=128, num_warps=4
        )

        x_in_bf = torch.cat([e0, e1, e2, e3, tr_in, mbon_claw.float()], dim=-1).reshape(N, self.in_dim).bfloat16()
        del e0, z3, ef, e1, e2, e3, e0_rep, tr_in
        h = (x_in_bf @ self.win.bfloat16()).float() + self.bin

        # 3. Pre-LN 6L-768d Selective-Write Multi-Tau e-prop + Conv4 + Dual DeltaNet CA3
        caches = []
        dn_caches = {}
        pk_idx = pk_w = mbon_pk = None
        rscale = self.rscale

        for li in range(self.L):
            h_n_bf, inv_s = _fused_ln_fwd(h)
            if li == 2:
                pk_idx, pk_w = self._encode_pk(h_n_bf.view(B, T, H), learn=learn)
                mbon_pk = self.mb_pk.lookup(pk_idx, pk_w)

            if li in self.dn_p:
                dp = self.dn_p[li]
                hm3 = h_n_bf.view(B, T, H)
                hm_prev = torch.cat([torch.zeros((B, 1, H), dtype=torch.bfloat16, device=self.dev), hm3[:, :-1, :]], dim=1)
                wq_bf = dp["Wq"].bfloat16()
                q_raw = (hm3 @ wq_bf).float().view(B, T, NH, DH)
                q_n = F.normalize(q_raw, dim=-1)
                k_n = F.normalize((hm_prev @ wq_bf).float().view(B, T, NH, DH), dim=-1)
                v_t = (hm3 @ dp["Wval"].bfloat16()).float().view(B, T, NH, DH)
                r_out = torch.empty_like(q_n)
                _bpe_deltanet_fwd_kernel[(B, NH)](
                    q_n.contiguous(), k_n.contiguous(), v_t.contiguous(), bos_mask, r_out, T, NH, DH=DH, BETA=0.45, GAM=0.96, num_warps=4
                )
                rf_bf = r_out.reshape(N, NH * DH).bfloat16()
                if learn:
                    dn_caches[li] = (
                        h_n_bf,
                        q_raw.reshape(N, NH, DH).bfloat16(),
                        q_n.bfloat16(),
                        k_n.contiguous(),
                        v_t.contiguous(),
                        rf_bf,
                    )
                h = h + rscale * (rf_bf @ dp["Wr"].bfloat16()).float()
                h_n_bf, inv_s = _fused_ln_fwd(h)

            h_src, s_w_bf = _fused_write_gate(h_n_bf, self.wwg[li].bfloat16(), self.bwg[li])
            h_mem_pre = torch.empty((B, T, H), device=self.dev)
            _multi_tau_membrane_kernel[(B, triton.cdiv(H, 128))](
                h_src.view(B, T, H), bos_mask, self.decays_h_t, h_mem_pre, T, H, BLOCK_H=128, num_warps=4
            )
            h, hb, zg_bf, zv_bf = _fused_conv4_swiglu_fwd(
                h, h_mem_pre, self.cdw[li],
                self.wg[li].bfloat16(), self.bg[li], self.wv[li].bfloat16(), self.bv[li], rscale,
            )
            if learn:
                caches.append((h_n_bf, inv_s, s_w_bf, h_mem_pre.bfloat16(), hb, zg_bf, zv_bf))
            del h_src, h_mem_pre

        h_ctx_top_bf, inv_top = _fused_ln_fwd(h)
        # Combine Cortical Top + Claw MBON + PK MBON into joint readout representation
        mc_f = mbon_claw.reshape(N, MB_DIM)
        mp_f = mbon_pk.reshape(N, MB_DIM)
        h_joint_bf = (
            h_ctx_top_bf.float()
            + (mc_f @ self.w_claw_out.bfloat16()).float()
            + (mp_f @ self.w_pk_out.bfloat16()).float()
        ).bfloat16()

        # 4. Sparse Full-Rank-8192 Bouton + Causal Gamma Logit Preparation (11 slots)
        z_sp = (h_ctx_top_bf @ self.sp_gate_w.bfloat16()).float() + self.sp_gate_b  # [N, 5]
        g_sp = F.softplus(z_sp)  # [N, 5]: bt_tg, bt_fg, gam_tg, gam_bg, gam_ug
        bt_vf = bt_val.reshape(N, 8).float()
        if learn:
            bt_vf = bt_vf * (torch.rand((N, 1), device=self.dev) > 0.20).float()
        gam_sf = gam_str.reshape(N, 3).float()
        cand_tok_i64 = torch.cat([bt_tok.reshape(N, 8), gam_tok.reshape(N, 3)], dim=-1).long()  # [N, 11]
        cand_raw = torch.cat([bt_vf, gam_sf], dim=-1)  # [N, 11]
        cand_val = torch.cat([
            bt_vf[:, 0:4] * g_sp[:, 0:1],
            bt_vf[:, 4:8] * g_sp[:, 1:2],
            gam_sf * g_sp[:, 2:5],
        ], dim=-1)  # [N, 11]

        # 5. Compiled Chunked 8192-Way Softcap + LogSoftmax-CE + Local Broadcast Dopamine!
        sub_sz = 8192
        t_flat = targets.reshape(N)
        losses_flat = torch.empty(N, dtype=torch.float32, device=self.dev) if reduction == "none" else None
        tot_loss_t = torch.zeros((), dtype=torch.float32, device=self.dev)
        tot_valid_t = torch.zeros((), dtype=torch.int64, device=self.dev)

        e_joint_all = torch.empty((N, H), dtype=torch.float32, device=self.dev) if learn else None
        g_wout_acc = torch.zeros_like(self.wout) if learn else None
        g_bout_acc = torch.zeros_like(self.bout) if learn else None
        dp_sparse_all = torch.empty((N, 11), dtype=torch.float32, device=self.dev) if learn else None

        wout_bf = self.wout.bfloat16()
        Bout_bf = self.Bout.bfloat16()

        for s0 in range(0, N, sub_sz):
            s1 = min(s0 + sub_sz, N)
            if learn:
                ls_s, vc_s, dp_sp, g_wo, g_bo, e_j = _fused_head_chunk_learn(
                    h_joint_bf[s0:s1], wout_bf, self.bout, Bout_bf,
                    cand_tok_i64[s0:s1], cand_val[s0:s1], t_flat[s0:s1],
                )
                tot_loss_t.add_(ls_s)
                tot_valid_t.add_(vc_s)
                dp_sparse_all[s0:s1] = dp_sp
                g_wout_acc.add_(g_wo)
                g_bout_acc.add_(g_bo)
                e_joint_all[s0:s1] = e_j
            else:
                nll_c = _fused_head_chunk_eval(
                    h_joint_bf[s0:s1], wout_bf, self.bout,
                    cand_tok_i64[s0:s1], cand_val[s0:s1], t_flat[s0:s1],
                )
                if reduction == "none":
                    losses_flat[s0:s1] = nll_c
                else:
                    tot_loss_t.add_(nll_c.sum())
                    tot_valid_t.add_((t_flat[s0:s1] >= 0).sum())

        # 6. Strictly Local Zero-Backprop Plasticity Updates!
        if learn:
            inv_N = 1.0 / float(N)  # exact when all targets >= 0 (ClimbMix packed docs); zero GPU-CPU sync!
            inv_acc = 1.0 / accum_div

            # (a) Update Tag-Verified Bouton online (100% zero backprop, 0.04ms)
            _bouton_update_kernel[(N,)](
                idx_i32, targets.to(torch.int32).contiguous(),
                self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
            )

            # (b) Local 3-Factor Sparse Bouton+Gamma Gate update (exact dot product!)
            d_cand = dp_sparse_all * cand_raw  # [N, 11]
            d_gsp = torch.stack([
                d_cand[:, 0:4].sum(dim=-1),
                d_cand[:, 4:8].sum(dim=-1),
                d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
            ], dim=-1) * torch.sigmoid(z_sp)  # [N, 5]
            self.g_acc["sp_gate_w"].add_((h_ctx_top_bf.T @ d_gsp.bfloat16()).float(), alpha=inv_N * inv_acc)
            self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=inv_N * inv_acc)

            # (c) Output layer + reciprocal Bout + Claw/PK MBON readout + Lock-Free Sparse MB Updates!
            self.g_acc["wout"].add_(g_wout_acc, alpha=inv_N * inv_acc)
            self.g_acc["Bout"].add_(g_wout_acc.T, alpha=inv_N * inv_acc)
            self.g_acc["bout"].add_(g_bout_acc, alpha=inv_N * inv_acc)

            ej_bf = e_joint_all.bfloat16()
            g_wco = (mc_f.T @ ej_bf).float()
            g_wpo = (mp_f.T @ ej_bf).float()
            self.g_acc["w_claw_out"].add_(g_wco, alpha=inv_N * inv_acc)
            self.g_acc["B_claw_out"].add_(g_wco.T, alpha=inv_N * inv_acc)
            self.g_acc["w_pk_out"].add_(g_wpo, alpha=inv_N * inv_acc)
            self.g_acc["B_pk_out"].add_(g_wpo.T, alpha=inv_N * inv_acc)

            e_mbon_claw = (ej_bf @ self.B_claw_out.bfloat16()).float()
            e_mbon_pk = (ej_bf @ self.B_pk_out.bfloat16()).float()
            self.mb_claw.update(claw_idx, claw_sgn, -e_mbon_claw * inv_N, mb_lr, MB_WD)
            self.mb_pk.update(pk_idx, pk_w, -e_mbon_pk * inv_N, mb_lr, MB_WD)

            # (d) Compiled Strictly Local Pre-LN 6L Kolen-Pollack + Conv4 + DeltaNet Cortex Updates!
            e_h = _fused_ln_err(e_joint_all, h_ctx_top_bf, inv_top)
            for li in range(self.L - 1, -1, -1):
                h_n_bf, inv_s, s_w_bf, h_mem_pre_bf, hb, zg_bf, zv_bf = caches.pop()
                e_h, g_wg, g_wv, g_bg, g_bv, g_cdw, g_wwg, g_bwg = _fused_layer_kp_bwd(
                    e_h, h_n_bf, inv_s, s_w_bf, h_mem_pre_bf, hb, zg_bf, zv_bf,
                    self.Bg[li].bfloat16(), self.Bv[li].bfloat16(), self.Bwg[li].bfloat16(),
                    self.cdw[li], rscale,
                )
                sc = inv_N * inv_acc
                self.g_acc[f"wg{li}"].add_(g_wg, alpha=sc)
                self.g_acc[f"Bg{li}"].add_(g_wg.T, alpha=sc)
                self.g_acc[f"bg{li}"].add_(g_bg, alpha=sc)
                self.g_acc[f"wv{li}"].add_(g_wv, alpha=sc)
                self.g_acc[f"Bv{li}"].add_(g_wv.T, alpha=sc)
                self.g_acc[f"bv{li}"].add_(g_bv, alpha=sc)
                self.g_acc[f"cdw{li}"].add_(g_cdw, alpha=sc)
                self.g_acc[f"wwg{li}"].add_(g_wwg, alpha=sc)
                self.g_acc[f"Bwg{li}"].add_(g_wwg.T, alpha=sc)
                self.g_acc[f"bwg{li}"].add_(g_bwg, alpha=sc)

                if li in dn_caches:
                    dp = self.dn_p[li]
                    hm_bf, q_raw_bf, q_n_bf, k_n, v_t, rf_bf = dn_caches.pop(li)
                    e_dn = e_h * rscale
                    g_wr = (rf_bf.T @ e_dn.bfloat16()).float()
                    e_r = (e_dn.bfloat16() @ dp["Br"].bfloat16()).float().view(B, T, NH, DH).contiguous()
                    eq_out = torch.empty_like(e_r)
                    _bpe_deltanet_eq_kernel[(B, NH)](k_n, v_t, e_r, bos_mask, eq_out, T, NH, DH=DH, BETA=0.45, GAM=0.96, num_warps=4)
                    eq_f = eq_out.view(N, NH, DH); qn_f = q_n_bf.float().view(N, NH, DH)
                    q_inv = torch.rsqrt(q_raw_bf.float().square().sum(-1, keepdim=True) + 1e-6)
                    e_q = ((eq_f - qn_f * (eq_f * qn_f).sum(-1, keepdim=True)) * q_inv).view(N, NH * DH)
                    g_wq = (hm_bf.T @ e_q.bfloat16()).float()
                    self.g_acc[f"Wr{li}"].add_(g_wr, alpha=sc)
                    self.g_acc[f"Br{li}"].add_(g_wr.T, alpha=sc)
                    self.g_acc[f"Wq{li}"].add_(g_wq, alpha=sc)
                    self.g_acc[f"Bq{li}"].add_(g_wq.T, alpha=sc)
                    e_h = e_h + (e_q.bfloat16() @ dp["Bq"].bfloat16()).float()

            g_win = (x_in_bf.T @ e_h.bfloat16()).float()
            e_xin = (e_h.bfloat16() @ self.Bin.bfloat16()).float()
            sc = inv_N * inv_acc
            self.g_acc["win"].add_(g_win, alpha=sc)
            self.g_acc["Bin"].add_(g_win.T, alpha=sc)
            self.g_acc["bin"].add_(e_h.sum(dim=0), alpha=sc)

            # Sum lag0 + multi-tau instantaneous e-prop into ONE index_add_ + lags 1..3!
            g_e0 = e_xin[:, :D].clone()
            for mi, dm in enumerate(self._DECAYS_IN):
                g_e0.add_(e_xin[:, (4 + mi) * D : (5 + mi) * D], alpha=1.0 - dm)
            self.g_acc["wte"].index_add_(0, idx.reshape(-1), g_e0 * sc)
            z_idx = torch.zeros((B, 3), dtype=torch.long, device=self.dev)
            idx_f = torch.cat([z_idx, idx], dim=1)
            for lag in (1, 2, 3):
                self.g_acc["wte"].index_add_(
                    0, idx_f[:, 3 - lag : 3 - lag + T].reshape(-1), e_xin[:, lag * D : (lag + 1) * D] * sc
                )

        if reduction == "none":
            return losses_flat.view(B, T)
        return tot_loss_t / tot_valid_t.clamp_min(1).float()

    @torch.no_grad()
    def step_local_optimizer(self, lr: float, emb_lr: float, wd: float, *, use_muon: bool = True, muon_lr: float = 0.035):
        """Apply accumulated local Kolen-Pollack eligibility traces (Adam or Local Polar-Express KP-Muon, ZERO autograd!)."""
        self.step_i += 1
        bc1 = 1.0 - 0.9 ** self.step_i
        bc2 = 1.0 - 0.99 ** self.step_i
        muon_beta = min(0.95, 0.85 + 0.10 * min(self.step_i / 150.0, 1.0))
        for k, p in self.kp_params.items():
            g = self.g_acc[k]
            m = self.m_st[k]
            is_muon_mat = (
                use_muon
                and p.ndim == 2
                and k not in ("wte", "wout", "Bout", "sp_gate_w", "cdw0", "cdw1", "cdw2", "cdw3", "cdw4", "cdw5", "cdw6", "cdw7")
                and not k.startswith("cdw")
            )
            if is_muon_mat:
                # Strictly local Polar-Express spectral whitening on ONE synaptic matrix (zero weight transport!).
                # Note: PolarExpress(M^T) == PolarExpress(M)^T, preserving exact Kolen-Pollack alignment!
                m.mul_(muon_beta).add_(g, alpha=1.0 - muon_beta)
                g_nes = g * (1.0 - muon_beta) + m * muon_beta
                u = _local_polar_express(g_nes)
                # Aspect-ratio scaling matching rectangular Muon (preserving transpose symmetry for W & B pairs!)
                scale = math.sqrt(max(p.shape[0], p.shape[1]) / float(min(p.shape[0], p.shape[1])))
                # Wait: for KP pair (W: din x dout, B: dout x din), max/min is identical so W & B stay perfectly reciprocal!
                p.mul_(1.0 - muon_lr * wd)
                p.add_(u, alpha=muon_lr * scale * 0.5)
            else:
                v = self.v_st[k]
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.99).addcmul_(g, g, value=0.01)
                cur_lr = emb_lr if k == "wte" else (lr * 4.0 if k.startswith("sp_gate") else (lr * 2.5 if k.startswith("cdw") else lr))
                cur_wd = 0.0 if (k in ("wte", "bout", "bin", "sp_gate_b") or k.startswith(("bg", "bv", "bwg", "cdw"))) else wd
                if cur_wd > 0.0:
                    p.mul_(1.0 - cur_lr * cur_wd)
                p.add_((m / bc1) / (torch.sqrt(v / bc2) + 1e-8), alpha=cur_lr)
            g.zero_()

    @torch.no_grad()
    def forward(self, idx, targets=None, reduction="mean"):
        """Exact frozen prepare.evaluate_bpb interface (zero plasticity during eval!)."""
        assert targets is not None
        return self.forward_and_learn(idx, targets, learn=False, reduction=reduction)


# ---------------------------------------------------------------------------
# 3. Official 300-Second karpathy/autoresearch Training Loop (ZERO BACKPROP!)
# ---------------------------------------------------------------------------

def main():
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))  # 32,768 tok/step (2 x 16,384)
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "8"))       # 8 x 2048 = 16,384 tok/microbatch
    H_DIM = int(os.environ.get("FB_H", "768"))
    L_LAYERS = int(os.environ.get("FB_L", "6"))
    EMB_DIM = int(os.environ.get("FB_EMB", "256"))
    KP_LR = float(os.environ.get("FB_LR", "8.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "6.0e-2"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.055"))
    USE_MUON = os.environ.get("FB_MUON", "1") != "0"
    KP_WD = float(os.environ.get("FB_WD", "0.10"))
    WARMDOWN_RATIO = 0.45
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", str(TIME_BUDGET)))

    t_start = time.time()
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    bos_id = tokenizer.get_bos_token_id()
    opt_tag = f"KP-Muon(lr={MUON_LR})" if USE_MUON else f"KP-Adam(lr={KP_LR})"
    print(f"Vocab size: {vocab_size:,} | BOS={bos_id} | 100% ZERO-BACKPROP FlyBrainLM v3.5-BPE (H={H_DIM}, L={L_LAYERS}, D={EMB_DIM}, {opt_tag})")

    model = FlyBrainLMv35BPE(vocab_size, bos_id, device, H=H_DIM, L=L_LAYERS, emb_dim=EMB_DIM, max_batch=DEVICE_BATCH_SIZE, seed=42)
    fwd_p, mb_syn = model.param_summary()
    print(f"Forward cortical params: {fwd_p/1e6:.2f}M | Sparse MB synapses: {mb_syn/1e6:.1f}M | Bouton buckets: 8.39M")

    tokens_per_mb = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_mb
    print(f"Time budget: {BUDGET_SEC:.0f}s | Batch: {TOTAL_BATCH_SIZE:,} ({grad_accum_steps} x {tokens_per_mb:,})")

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    copy_stream = torch.cuda.Stream(device=device)
    _ring_x = torch.empty((grad_accum_steps + 1, DEVICE_BATCH_SIZE, MAX_SEQ_LEN), dtype=torch.long, device=device)
    _ring_y = torch.empty((grad_accum_steps + 1, DEVICE_BATCH_SIZE, MAX_SEQ_LEN), dtype=torch.long, device=device)
    _ring_slot = 0

    def next_batch_safe():
        nonlocal _ring_slot
        slot = _ring_slot
        _ring_slot = (_ring_slot + 1) % (grad_accum_steps + 1)
        with torch.cuda.stream(copy_stream):
            bx, by, ep = next(train_loader)
            _ring_x[slot].copy_(bx)
            _ring_y[slot].copy_(by)
        copy_stream.synchronize()
        torch.cuda.current_stream().wait_stream(copy_stream)
        return _ring_x[slot], _ring_y[slot], ep

    x, y, epoch = next_batch_safe()

    t_start_training = time.time()
    smooth_loss = 0.0
    total_training_time = 0.0
    step = 0
    smoke_steps = int(os.environ.get("FB_SMOKE_STEPS", "0"))

    while True:
        torch.cuda.synchronize()
        t0 = time.time()
        progress = min(total_training_time / BUDGET_SEC, 1.0)
        lrm = 1.0 if progress < (1.0 - WARMDOWN_RATIO) else max((1.0 - progress) / WARMDOWN_RATIO, 0.02)

        step_loss = 0.0
        for _ in range(grad_accum_steps):
            loss_t = model.forward_and_learn(
                x, y, learn=True, mb_lr=MB_LR * lrm, accum_div=float(grad_accum_steps), reduction="mean"
            )
            step_loss += float(loss_t.item()) / grad_accum_steps
            x, y, epoch = next_batch_safe()

        model.step_local_optimizer(
            lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.25),
            use_muon=USE_MUON, muon_lr=MUON_LR * lrm,
        )

        torch.cuda.synchronize()
        dt = time.time() - t0
        if step > 5:
            total_training_time += dt

        ema_beta = 0.9
        smooth_loss = ema_beta * smooth_loss + (1.0 - ema_beta) * step_loss
        deb_loss = smooth_loss / (1.0 - ema_beta ** (step + 1))
        tok_s = int(TOTAL_BATCH_SIZE / max(dt, 1e-6))
        rem = max(0.0, BUDGET_SEC - total_training_time)
        line = (
            f"step {step:05d} ({100*progress:.1f}%) | loss: {deb_loss:.6f} | lrm: {lrm:.2f} | "
            f"dt: {dt*1000:.0f}ms | tok/sec: {tok_s:,} | epoch: {epoch} | remaining: {rem:.0f}s"
        )
        if step % 100 == 0 or step <= 5:
            print(f"\r{line}    ", flush=True)
        else:
            print(f"\r{line}    ", end="", flush=True)

        if step == 0:
            gc.collect(); gc.freeze(); gc.disable()
        step += 1
        if smoke_steps > 0 and step >= smoke_steps:
            break
        if step > 5 and total_training_time >= BUDGET_SEC:
            break

    print()
    co = float(F.cosine_similarity(model.Bout.flatten(), model.wout.T.flatten(), dim=0))
    ct = float(F.cosine_similarity(model.Bg[-1].flatten(), model.wg[-1].T.flatten(), dim=0))
    c0 = float(F.cosine_similarity(model.Bg[0].flatten(), model.wg[0].T.flatten(), dim=0))
    print(f"Kolen-Pollack reciprocal alignment (ZERO weight transport): Bout={co:.4f}, Bg_top={ct:.4f}, Bg0={c0:.4f}")

    model.eval()
    fast_val = os.environ.get("FB_FAST_VAL", "0") == "1"
    if smoke_steps > 0:
        # Strict causality check + MB/Bouton health check
        xc = x[:1].clone(); yc = y[:1].clone()
        l1 = model.forward(xc, yc, reduction="none")
        xc2 = xc.clone(); xc2[0, 500:] = (xc2[0, 500:] + 137) % vocab_size
        l2 = model.forward(xc2, yc, reduction="none")
        max_leak = float((l1[0, :500] - l2[0, :500]).abs().max().item())
        print(
            f"Diagnostics: strict_causality_max_diff={max_leak:.2e} | "
            f"mb_claw_norm={float(model.mb_claw.W.norm()):.2f} | mb_pk_norm={float(model.mb_pk.W.norm()):.2f} | "
            f"sp_gate_b={[round(float(v), 3) for v in F.softplus(model.sp_gate_b)]}"
        )
        val_bpb = float("nan")
    elif fast_val:
        val_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "val")
        from prepare import get_token_bytes
        tb = get_token_bytes(device=device)
        tot_nats = 0.0; tot_bytes = 0
        for _ in range(16):
            vx, vy, _ = next(val_loader)
            with autocast_ctx:
                ls = model.forward(vx, vy, reduction="none").view(-1)
            nb = tb[vy.view(-1)]
            m = nb > 0
            tot_nats += float((ls * m).sum().item())
            tot_bytes += int(nb.sum().item())
        val_bpb = tot_nats / (math.log(2.0) * tot_bytes)
    else:
        with autocast_ctx:
            val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE)

    t_end = time.time()
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {fwd_p / 1e6:.1f}")


if __name__ == "__main__":
    main()
