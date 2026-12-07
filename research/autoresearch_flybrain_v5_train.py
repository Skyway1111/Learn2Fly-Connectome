"""FlyBrainLM v5.0-BPE: Zero-Backprop Narrow-Asymmetric Cortex + Fused Vocab Head + Semantic MB Injection.

100% `torch.no_grad()` (zero `loss.backward()`, zero autograd, zero weight transport,
`O(1)` constant working memory per token, bit-exact strict causality) on frozen
`karpathy/autoresearch` (`ClimbMix-400B`, `V=8192`, `TIME_BUDGET=300s`, `20.97M` val tokens):

  1. Narrow Asymmetric Cortex (`H=512`, 8x64 heads, asymmetric ReLU^2 MLPs `[1024, 2048, 2048, 2048, 2048]`):
     Cuts dense cortical projections to 62% and vocab GEMMs to 67% (+39% fully-plastic tok/sec)
     while giving upper cortical MLPs *wider* semantic capacity than v4.5 (`2048` vs `1536`).
  2. SRAM-Fused Triton 8,192-Way Vocab Head Row Kernel (`_fused_vocab_head_learn_kernel`):
     Fuses duplicate sparse candidate accumulation + softcap `15*tanh(z/15)` + FP32 LSE + target NLL
     + BF16 `delta = (onehot - p)(1 - tanh^2(z/15))` + exact FP32 `g_bout` in a single DRAM pass.
  3. Upper-Cortex Semantic MB Injection (`L0 -> L1`) + 64-Channel Context-Gated Readout:
     Queries 147k Oja PK semantic MB right after `L0`, injects `m_pk @ W_pk_in` before `L1`
     (with independent reciprocal `B_pk_in`), gates top MB readouts via `2*sigmoid(h_top @ G)`,
     and combines readout + injection/input credit into a single sparse MB update per bank.
  4. Packed Q/K/V GEMMs + Cached BF16 Weights (with strictly independent Q/K/V Polar Express
     orthogonalizations and independent `B_qkv` feedback matrices — zero weight transport).
  5. Learned Scalar `x0` Input Skip (`h_l += a_l * x0`) giving plastic `wte` an exact local
     credit path across consolidated `L0/L1` sensory layers, plus overlapped async data loading.
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import math
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "autoresearch"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb, get_token_bytes


# ---------------------------------------------------------------------------
# 1. Fused Triton Kernels (Claws, Lock-Free MB, Bouton, Gamma, Flash-WM, Vocab Head)
# ---------------------------------------------------------------------------

MB_DIM = 64
MB_LR = 0.25
MB_WD = 0.01
MB_V_DECAY = 0.995
MB_TRUST_C0 = 2.0


@triton.jit
def _claw_hash_k4_kernel(
    x_ptr, idx_ptr, sgn_ptr, B, T,
    mask_bg, mask_tg, mask_sk, off_bg2, off_tg1, off_sk1,
    BLOCK: tl.constexpr,
):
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
def _flash_theta_wm_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, DOC_ptr, SLOPES_ptr, OUT_ptr, LSE_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Zero-autograd SRAM-fused O(1) sliding-window Theta-WM forward (ALiBi + BOS isolation, 0 DRAM alpha)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    nh = pid_bh % NH

    slope = tl.load(SLOPES_ptr + nh)
    scale = 1.0 / tl.sqrt(tl.full((), DH, tl.float32))
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)

    base_qkv = pid_bh.to(tl.int64) * T * DH
    base_doc = b.to(tl.int64) * T
    base_lse = pid_bh.to(tl.int64) * T

    q = tl.load(Q_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :])
    doc_q = tl.load(DOC_ptr + base_doc + offs_m)

    m_i = tl.full((BM,), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, DH), dtype=tl.float32)

    start_blk = tl.maximum(0, (pid_m * BM - W + 1) // BN)
    end_blk = pid_m + 1

    for nb in range(start_blk, end_blk):
        offs_n = nb * BN + tl.arange(0, BN)
        k = tl.load(K_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :])
        v = tl.load(V_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :])
        doc_k = tl.load(DOC_ptr + base_doc + offs_n)

        lag = offs_m[:, None] - offs_n[None, :]
        valid = (lag >= 0) & (lag < W) & (doc_q[:, None] == doc_k[None, :])
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale - slope * tl.maximum(lag, 0).to(tl.float32)
        qk = tl.where(valid, qk, -1e9)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(valid, tl.exp(qk - m_ij[:, None]), 0.0)
        alpha_corr = tl.exp(m_i - m_ij)
        l_i = l_i * alpha_corr + tl.sum(p, axis=1)
        acc = acc * alpha_corr[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m_i = m_ij

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
    tl.store(OUT_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :], out.to(tl.bfloat16))
    tl.store(LSE_ptr + base_lse + offs_m, lse)


@triton.jit
def _flash_theta_wm_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, ER_ptr, DOC_ptr, SLOPES_ptr, LSE_ptr, D_ptr, EQ_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Exact local spatial query credit e_q in SRAM (ZERO atomics, ZERO autograd!)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    nh = pid_bh % NH

    slope = tl.load(SLOPES_ptr + nh)
    scale = 1.0 / tl.sqrt(tl.full((), DH, tl.float32))
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)

    base_qkv = pid_bh.to(tl.int64) * T * DH
    base_doc = b.to(tl.int64) * T
    base_lse = pid_bh.to(tl.int64) * T

    q = tl.load(Q_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :])
    er = tl.load(ER_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :])
    doc_q = tl.load(DOC_ptr + base_doc + offs_m)
    lse = tl.load(LSE_ptr + base_lse + offs_m)
    di = tl.load(D_ptr + base_lse + offs_m)

    dq = tl.zeros((BM, DH), dtype=tl.float32)
    start_blk = tl.maximum(0, (pid_m * BM - W + 1) // BN)
    end_blk = pid_m + 1

    for nb in range(start_blk, end_blk):
        offs_n = nb * BN + tl.arange(0, BN)
        k = tl.load(K_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :])
        v = tl.load(V_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :])
        doc_k = tl.load(DOC_ptr + base_doc + offs_n)

        lag = offs_m[:, None] - offs_n[None, :]
        valid = (lag >= 0) & (lag < W) & (doc_q[:, None] == doc_k[None, :])
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale - slope * tl.maximum(lag, 0).to(tl.float32)
        p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
        dp = tl.dot(er, tl.trans(v)).to(tl.float32)
        ds = p * (dp - di[:, None]) * scale
        dq += tl.dot(ds.to(tl.bfloat16), k).to(tl.float32)

    tl.store(EQ_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :], dq)


@triton.jit
def _flash_theta_wm_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr, ER_ptr, DOC_ptr, SLOPES_ptr, LSE_ptr, D_ptr, EK_ptr, EV_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Exact forward-eligibility key/value credit e_k, e_v in SRAM (ZERO atomics, ZERO autograd!)."""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    nh = pid_bh % NH

    slope = tl.load(SLOPES_ptr + nh)
    scale = 1.0 / tl.sqrt(tl.full((), DH, tl.float32))
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, DH)

    base_qkv = pid_bh.to(tl.int64) * T * DH
    base_doc = b.to(tl.int64) * T
    base_lse = pid_bh.to(tl.int64) * T

    k = tl.load(K_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :])
    v = tl.load(V_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :])
    doc_k = tl.load(DOC_ptr + base_doc + offs_n)

    dk = tl.zeros((BN, DH), dtype=tl.float32)
    dv = tl.zeros((BN, DH), dtype=tl.float32)

    n_blks = T // BM
    end_blk = tl.minimum(n_blks, pid_n + (W // BM) + 1)

    for mb in range(pid_n, end_blk):
        offs_m = mb * BM + tl.arange(0, BM)
        q = tl.load(Q_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :])
        er = tl.load(ER_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :])
        doc_q = tl.load(DOC_ptr + base_doc + offs_m)
        lse = tl.load(LSE_ptr + base_lse + offs_m)
        di = tl.load(D_ptr + base_lse + offs_m)

        lag = offs_m[:, None] - offs_n[None, :]
        valid = (lag >= 0) & (lag < W) & (doc_q[:, None] == doc_k[None, :])
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale - slope * tl.maximum(lag, 0).to(tl.float32)
        p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), er).to(tl.float32)
        dp = tl.dot(er, tl.trans(v)).to(tl.float32)
        ds = p * (dp - di[:, None]) * scale
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q).to(tl.float32)

    tl.store(EK_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :], dk)
    tl.store(EV_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :], dv.to(tl.bfloat16))


@triton.jit
def _fused_vocab_head_learn_kernel(
    LG_ptr, BOUT_ptr, CAND_TOK_ptr, CAND_VAL_ptr, TS_ptr,
    DELTA_BF_ptr, NLL_ptr, GBOUT_PART_ptr,
    S, V: tl.constexpr, ROWS_PER_CTA: tl.constexpr, N_CAND: tl.constexpr,
):
    """Single-pass SRAM-fused 8192-way vocab head:
    Adds bout + duplicate-safe 11 sparse candidates -> 15*tanh(z/15) -> FP32 LSE/NLL ->
    BF16 delta = (onehot - p)(1 - tanh^2(z/15)) + exact FP32 partial g_bout (ZERO atomics!).
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, V)
    bout = tl.load(BOUT_ptr + offs)
    gb_acc = tl.zeros((V,), dtype=tl.float32)

    row0 = pid * ROWS_PER_CTA
    for r_off in range(ROWS_PER_CTA):
        row = row0 + r_off
        if row < S:
            base_v = row.to(tl.int64) * V
            z = tl.load(LG_ptr + base_v + offs).to(tl.float32) + bout

            base_c = row.to(tl.int64) * N_CAND
            for k in tl.static_range(N_CAND):
                cv = tl.load(CAND_VAL_ptr + base_c + k)
                if cv != 0.0:
                    ct = tl.load(CAND_TOK_ptr + base_c + k)
                    z = tl.where(offs == ct, z + cv, z)

            t_lg = tl.extra.cuda.libdevice.tanh(z * (1.0 / 15.0))
            lg_cap = 15.0 * t_lg

            m = tl.max(lg_cap, axis=0)
            ex = tl.exp(lg_cap - m)
            sm = tl.sum(ex, axis=0)
            lse = m + tl.log(sm)
            p = ex / sm

            ts = tl.load(TS_ptr + row).to(tl.int32)
            valid = ts >= 0
            tgt_lg = tl.sum(tl.where(offs == ts, lg_cap, 0.0), axis=0)
            nll = tl.where(valid, lse - tgt_lg, 0.0)
            tl.store(NLL_ptr + row, nll)

            is_tgt = (offs == ts) & valid
            delta = tl.where(valid, (tl.where(is_tgt, 1.0, 0.0) - p) * (1.0 - t_lg * t_lg), 0.0)
            tl.store(DELTA_BF_ptr + base_v + offs, delta.to(tl.bfloat16))
            gb_acc += delta

    tl.store(GBOUT_PART_ptr + pid.to(tl.int64) * V + offs, gb_acc)


@triton.jit
def _fused_vocab_head_eval_kernel(
    LG_ptr, BOUT_ptr, CAND_TOK_ptr, CAND_VAL_ptr, TS_ptr, NLL_ptr,
    S, V: tl.constexpr, ROWS_PER_CTA: tl.constexpr, N_CAND: tl.constexpr,
):
    """Single-pass SRAM-fused eval-only 8192-way vocab head (zero delta write!)."""
    pid = tl.program_id(0)
    offs = tl.arange(0, V)
    bout = tl.load(BOUT_ptr + offs)

    row0 = pid * ROWS_PER_CTA
    for r_off in range(ROWS_PER_CTA):
        row = row0 + r_off
        if row < S:
            base_v = row.to(tl.int64) * V
            z = tl.load(LG_ptr + base_v + offs).to(tl.float32) + bout

            base_c = row.to(tl.int64) * N_CAND
            for k in tl.static_range(N_CAND):
                cv = tl.load(CAND_VAL_ptr + base_c + k)
                if cv != 0.0:
                    ct = tl.load(CAND_TOK_ptr + base_c + k)
                    z = tl.where(offs == ct, z + cv, z)

            lg_cap = 15.0 * tl.extra.cuda.libdevice.tanh(z * (1.0 / 15.0))
            m = tl.max(lg_cap, axis=0)
            lse = m + tl.log(tl.sum(tl.exp(lg_cap - m), axis=0))
            ts = tl.load(TS_ptr + row).to(tl.int32)
            valid = ts >= 0
            tgt_lg = tl.sum(tl.where(offs == ts, lg_cap, 0.0), axis=0)
            tl.store(NLL_ptr + row, tl.where(valid, lse - tgt_lg, 0.0))


# ---------------------------------------------------------------------------
# 2. Compiled Zero-Autograd Primitives & Fast Batched KP-Muon
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False)
def _fused_ln_fwd(x: torch.Tensor):
    xf = x.float()
    xc = xf - xf.mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (xc * inv).bfloat16(), inv


@torch.compile(dynamic=False)
def _fused_ln_err(e: torch.Tensor, y_bf: torch.Tensor, inv: torch.Tensor):
    y = y_bf.float()
    return (e - e.mean(dim=-1, keepdim=True) - y * (e * y).mean(dim=-1, keepdim=True)) * inv


@torch.compile(dynamic=True)
def _fused_qkv_proj_sep(
    h_n_bf: torch.Tensor, Wq_bf: torch.Tensor, Wk_bf: torch.Tensor, Wv_bf: torch.Tensor,
    ve_add: torch.Tensor, has_ve: bool, B: int, T: int, NH: int, DH: int,
):
    q_raw = (h_n_bf @ Wq_bf).float().view(B, T, NH, DH).transpose(1, 2)
    k_raw = (h_n_bf @ Wk_bf).float().view(B, T, NH, DH).transpose(1, 2)
    v_lin = (h_n_bf @ Wv_bf).float()
    if has_ve:
        v_lin = v_lin + ve_add
    v_t = v_lin.bfloat16().view(B, T, NH, DH).transpose(1, 2).contiguous()
    q_inv = torch.rsqrt(q_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    k_inv = torch.rsqrt(k_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    q_n = (q_raw * q_inv).bfloat16().contiguous()
    k_n = (k_raw * k_inv).bfloat16().contiguous()
    return q_n, k_n, v_t, q_inv.bfloat16(), k_inv.bfloat16()


@torch.compile(dynamic=True)
def _fused_qkv_proj_packed(
    h_n_bf: torch.Tensor, Wqkv_bf: torch.Tensor,
    ve_add: torch.Tensor, has_ve: bool, B: int, T: int, NH: int, DH: int,
):
    H = NH * DH
    qkv = h_n_bf @ Wqkv_bf  # [N, 3H] bf16 — single Tensor Core GEMM!
    q_raw = qkv[:, :H].float().view(B, T, NH, DH).transpose(1, 2)
    k_raw = qkv[:, H:2 * H].float().view(B, T, NH, DH).transpose(1, 2)
    v_lin = qkv[:, 2 * H:].float()
    if has_ve:
        v_lin = v_lin + ve_add
    v_t = v_lin.bfloat16().view(B, T, NH, DH).transpose(1, 2).contiguous()
    q_inv = torch.rsqrt(q_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    k_inv = torch.rsqrt(k_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    q_n = (q_raw * q_inv).bfloat16().contiguous()
    k_n = (k_raw * k_inv).bfloat16().contiguous()
    return q_n, k_n, v_t, q_inv.bfloat16(), k_inv.bfloat16()


@torch.compile(dynamic=True)
def _fused_wm_post_bwd_sep(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor,
    q_n: torch.Tensor, k_n: torch.Tensor, q_inv_bf: torch.Tensor, k_inv_bf: torch.Tensor,
    eq_raw: torch.Tensor, ek_raw: torch.Tensor, ev_bf_4d: torch.Tensor,
    Bq_bf: torch.Tensor, Bk_bf: torch.Tensor, Bv_bf: torch.Tensor,
    need_e_prev: bool, N: int, H: int,
):
    qf = q_n.float(); kf = k_n.float()
    e_q_bf = ((eq_raw - qf * (eq_raw * qf).mean(dim=-1, keepdim=True)) * q_inv_bf.float()).transpose(1, 2).reshape(N, H).bfloat16()
    e_k_bf = ((ek_raw - kf * (ek_raw * kf).mean(dim=-1, keepdim=True)) * k_inv_bf.float()).transpose(1, 2).reshape(N, H).bfloat16()
    e_v_bf = ev_bf_4d.transpose(1, 2).reshape(N, H)
    g_wq = (h_n_bf.T @ e_q_bf).float()
    g_wk = (h_n_bf.T @ e_k_bf).float()
    g_wv = (h_n_bf.T @ e_v_bf).float()
    if not need_e_prev:
        return e_h, g_wq, g_wk, g_wv, e_v_bf
    e_hn = (e_q_bf @ Bq_bf).float() + (e_k_bf @ Bk_bf).float() + (e_v_bf @ Bv_bf).float()
    h_n = h_n_bf.float()
    e_ln = (e_hn - e_hn.mean(dim=-1, keepdim=True) - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_s
    return e_h + e_ln, g_wq, g_wk, g_wv, e_v_bf


@torch.compile(dynamic=True)
def _fused_wm_post_bwd_packed(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor,
    q_n: torch.Tensor, k_n: torch.Tensor, q_inv_bf: torch.Tensor, k_inv_bf: torch.Tensor,
    eq_raw: torch.Tensor, ek_raw: torch.Tensor, ev_bf_4d: torch.Tensor,
    Bqkv_bf: torch.Tensor, need_e_prev: bool, N: int, H: int,
):
    """Packed outer-product & independent-B feedback GEMMs (ZERO weight transport!)."""
    qf = q_n.float(); kf = k_n.float()
    e_q_bf = ((eq_raw - qf * (eq_raw * qf).mean(dim=-1, keepdim=True)) * q_inv_bf.float()).transpose(1, 2).reshape(N, H).bfloat16()
    e_k_bf = ((ek_raw - kf * (ek_raw * kf).mean(dim=-1, keepdim=True)) * k_inv_bf.float()).transpose(1, 2).reshape(N, H).bfloat16()
    e_v_bf = ev_bf_4d.transpose(1, 2).reshape(N, H)
    e_qkv_bf = torch.cat([e_q_bf, e_k_bf, e_v_bf], dim=1)  # [N, 3H]
    g_wqkv = (h_n_bf.T @ e_qkv_bf).float()                # [H, 3H] single GEMM!
    g_wq = g_wqkv[:, :H].contiguous()
    g_wk = g_wqkv[:, H:2 * H].contiguous()
    g_wv = g_wqkv[:, 2 * H:].contiguous()
    if not need_e_prev:
        return e_h, g_wq, g_wk, g_wv, e_v_bf
    e_hn = (e_qkv_bf @ Bqkv_bf).float()                   # [N, H] single GEMM via independent B!
    h_n = h_n_bf.float()
    e_ln = (e_hn - e_hn.mean(dim=-1, keepdim=True) - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_s
    return e_h + e_ln, g_wq, g_wk, g_wv, e_v_bf


@torch.compile(dynamic=True)
def _fused_relu2_mlp_fwd(
    h: torch.Tensor, h_n_bf: torch.Tensor, wu_bf: torch.Tensor, bu: torch.Tensor, wd_bf: torch.Tensor, rscale: float,
):
    z = (h_n_bf @ wu_bf).float() + bu
    a = F.relu(z)
    a2_bf = (a * a).bfloat16()
    return h + rscale * (a2_bf @ wd_bf).float(), a.bfloat16(), a2_bf


@torch.compile(dynamic=True)
def _fused_relu2_mlp_bwd_full(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor, a_bf: torch.Tensor, a2_bf: torch.Tensor,
    Bu_bf: torch.Tensor, Bd_bf: torch.Tensor, rscale: float,
):
    e_br = e_h * rscale
    eb_bf = e_br.bfloat16()
    g_wd = (a2_bf.T @ eb_bf).float()
    e_a2 = (eb_bf @ Bd_bf).float()
    e_z = e_a2 * (2.0 * a_bf.float())
    ez_bf = e_z.bfloat16()
    g_wu = (h_n_bf.T @ ez_bf).float()
    g_bu = e_z.sum(dim=0)
    e_hn = (ez_bf @ Bu_bf).float()
    h_n = h_n_bf.float()
    e_ln = (e_hn - e_hn.mean(dim=-1, keepdim=True) - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_s
    return e_h + e_ln, g_wu, g_bu, g_wd


@torch.compile(dynamic=False)
def _fused_head_chunk_learn_ref(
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
    nll = torch.where(valid_m, -log_p.gather(1, ts_safe.unsqueeze(1)).squeeze(1), torch.zeros_like(ts, dtype=torch.float32))
    loss_sum = nll.sum()
    valid_cnt = valid_m.sum()

    one_hot_sub = torch.where(valid_m, torch.ones_like(nll), torch.zeros_like(nll)).unsqueeze(1)
    delta = -probs
    delta.scatter_add_(1, ts_safe.unsqueeze(1), one_hot_sub)
    delta = delta * (valid_m.float().unsqueeze(1) * (1.0 - t_lg * t_lg))

    dp_sp = delta.gather(1, cand_tok_i64)
    dp_bf = delta.bfloat16()
    g_wout = (hj_bf.T @ dp_bf).float()
    g_bout = delta.sum(dim=0)
    e_joint = (dp_bf @ Bout_bf).float()
    return loss_sum, valid_cnt, nll, dp_sp, g_wout, g_bout, e_joint


@torch.compile(dynamic=False)
def _fused_head_chunk_eval_ref(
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


_PE_COEFFS_4 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (2.8500000000000000, -2.050000000000000, 0.4400000000000000),
)


@torch.compile(dynamic=True)
def _local_polar_express_batched(G: torch.Tensor) -> torch.Tensor:
    X = G.bfloat16()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-1, -2)
    norm = X.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    X = X / (norm * 1.02 + 1e-6)
    for a, b, c in _PE_COEFFS_4:
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-1, -2)
    return X.float()


class LockFreeSparseMBBank:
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
        _mbon_gather_kernel[(B * T,)](
            self.W, idx.reshape(B * T, K).contiguous(), sgn.reshape(B * T, K).contiguous(),
            out, B * T, K=K, D=self.dim, num_warps=2,
        )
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
# 3. FlyBrainLM v5.0-BPE (Narrow Asymmetric Cortex + Fused Head + Semantic Injection)
# ---------------------------------------------------------------------------

class FlyBrainLMv5BPE(nn.Module):
    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device, *,
        H: int = 512, L: int = 5, mlp_widths=(1024, 2048, 2048, 2048, 2048),
        max_batch: int = 16, seed: int = 42, win_schedule=(128, 128, 256, 256, 512),
        cross_stdp: bool = True, fused_head: bool = True, pack_qkv: bool = True,
        pk_inject: bool = True, mb_gate: bool = True, claw_in_credit: bool = True,
        x0_skip: bool = False, gam_emb: bool = True, head_chunk: int = 8192,
    ):
        super().__init__()
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = L
        self.mlp_widths = tuple(int(m) for m in mlp_widths)
        assert len(self.mlp_widths) == L
        self.rscale = 1.0 / math.sqrt(float(L))
        self.WM_NH = H // 64
        self.WM_DH = 64
        self.cross_stdp = cross_stdp
        self.fused_head = fused_head
        self.pack_qkv = pack_qkv
        self.pk_inject = pk_inject
        self.mb_gate = mb_gate
        self.claw_in_credit = claw_in_credit
        self.x0_skip = x0_skip
        self.gam_emb = gam_emb
        self.head_chunk = head_chunk
        self.pk_layer = 1 if (pk_inject or gam_emb) else 2

        g = torch.Generator(device=device).manual_seed(seed)

        # 1. Lean High-Speed Mushroom Body: K=4 BPE Claws (7.34M) + 147k Competitive Oja PK = 479.2M synapses
        self.bg_size = 1 << 20
        self.tg_size = 1 << 22
        self.sk_size = 1 << 20
        self.mb_claw = LockFreeSparseMBBank(2 * self.bg_size + self.tg_size + self.sk_size, MB_DIM, device)

        self.pk_sub = 384
        self.pk_m = 4
        self.pk_k = 4
        self.mb_pk = LockFreeSparseMBBank(self.pk_sub * self.pk_sub, MB_DIM, device)
        self.pk_proj1 = F.normalize(torch.randn(H, 64, generator=g, device=device), dim=0)
        self.pk_proj2 = F.normalize(torch.randn(H, 64, generator=g, device=device), dim=0)
        self.pk_c1 = F.normalize(torch.randn(self.pk_sub, 64, generator=g, device=device), dim=-1)
        self.pk_c2 = F.normalize(torch.randn(self.pk_sub, 64, generator=g, device=device), dim=-1)
        self.pk_homeo1 = torch.zeros(self.pk_sub, device=device)
        self.pk_homeo2 = torch.zeros(self.pk_sub, device=device)

        # 2. Tag-Verified Full-Rank-8192 Bouton (8.39M buckets) + Strictly Causal O(1) Gamma-Lobe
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

        # 3. Cortical Stack with Independent Reciprocal Matrices (ZERO weight transport!)
        def init_pair(din, dout, sm=1.0):
            return (
                torch.randn(din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        self.wte = torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(H))
        self.win, self.Bin = init_pair(MB_DIM, H, sm=0.25)
        self.bin = torch.zeros(H, device=device)

        if self.pk_inject:
            self.w_pk_in, self.B_pk_in = init_pair(MB_DIM, H, sm=0.10)
        if self.gam_emb:
            self.w_gam_emb = torch.zeros(H, 2, device=device)
            self.b_gam_emb = torch.full((2,), -2.0, device=device)  # start gentle (~0.12) and grow!

        if self.x0_skip:
            self.x0_lambdas = torch.full((L,), 0.05, dtype=torch.float32, device=device)
            self.x0_lambdas[0] = 0.0

        self.alibi_slopes = torch.tensor(
            [2.0 ** (-8.0 * (i + 1) / self.WM_NH) for i in range(self.WM_NH)], dtype=torch.float32, device=device
        )
        self.ve_layers = (0, 2, L - 1) if L >= 5 else (0, L - 1)
        self.wm_p, self.ve_p = {}, {}
        self.wu, self.Bu, self.bu, self.wd_ff, self.Bd_ff = [], [], [], [], []

        for li in range(L):
            Wq, Bq = init_pair(H, H, sm=0.8)
            Wk, Bk = init_pair(H, H, sm=0.8)
            Wv, Bv = init_pair(H, H, sm=0.8)
            Wo, Bo = init_pair(H, H, sm=0.35)
            w_l = win_schedule[li] if li < len(win_schedule) else win_schedule[-1]
            self.wm_p[li] = dict(Wq=Wq, Bq=Bq, Wk=Wk, Bk=Bk, Wv=Wv, Bv=Bv, Wo=Wo, Bo=Bo, W=w_l)
            if li in self.ve_layers:
                self.ve_p[li] = dict(
                    ve=torch.randn(vocab_size, H, generator=g, device=device) * (0.1 / math.sqrt(H)),
                    wg=torch.zeros(32, self.WM_NH, device=device),
                )
            M_l = self.mlp_widths[li]
            wu, bu_m = init_pair(H, M_l)
            wd_m, bd_m = init_pair(M_l, H, sm=0.5)
            self.wu.append(wu); self.Bu.append(bu_m); self.bu.append(torch.zeros(M_l, device=device))
            self.wd_ff.append(wd_m); self.Bd_ff.append(bd_m)

        self.w_claw_out, self.B_claw_out = init_pair(MB_DIM, H, sm=0.25)
        self.w_pk_out, self.B_pk_out = init_pair(MB_DIM, H, sm=0.25)
        if self.mb_gate:
            # Neutral init: 2*sigmoid(0) == 1.0, exact KP alignment from step 1 with zero WT!
            self.w_claw_gate = torch.zeros(H, MB_DIM, device=device)
            self.B_claw_gate = torch.zeros(MB_DIM, H, device=device)
            self.w_pk_gate = torch.zeros(H, MB_DIM, device=device)
            self.B_pk_gate = torch.zeros(MB_DIM, H, device=device)

        self.wout, self.Bout = init_pair(H, vocab_size, sm=0.04)
        self.bout = torch.zeros(vocab_size, device=device)
        self.sp_gate_w = torch.zeros(H, 5, device=device)
        self.sp_gate_b = torch.full((5,), 0.25, device=device)

        # Developmental spontaneous-activity wave alignment (ZERO weight transport!)
        with torch.no_grad():
            pairs = (
                [(self.win, self.Bin), (self.wout, self.Bout), (self.w_claw_out, self.B_claw_out), (self.w_pk_out, self.B_pk_out)]
                + ([(self.w_pk_in, self.B_pk_in)] if self.pk_inject else [])
                + [(self.wu[i], self.Bu[i]) for i in range(L)]
                + [(self.wd_ff[i], self.Bd_ff[i]) for i in range(L)]
            )
            for li in range(L):
                wp = self.wm_p[li]
                pairs += [(wp["Wq"], wp["Bq"]), (wp["Wk"], wp["Bk"]), (wp["Wv"], wp["Bv"]), (wp["Wo"], wp["Bo"])]
            for _ in range(400):
                for W, Bm in pairs:
                    z = torch.randn(256, W.shape[0], generator=g, device=device)
                    y = (z.bfloat16() @ W.bfloat16()).float()
                    Bm.mul_(0.95).add_((y.T @ z) / 256.0, alpha=0.05)

        # Parameter registry tagged with layer index (-1 = always plastic head/MB, 0..L-1 = cortical layer)
        self.kp_params = {}
        self.param_layer = {}

        def reg(name, tensor, layer_id):
            self.kp_params[name] = tensor
            self.param_layer[name] = layer_id

        reg("wte", self.wte, -1); reg("win", self.win, 0); reg("Bin", self.Bin, 0); reg("bin", self.bin, 0)
        if self.pk_inject:
            reg("w_pk_in", self.w_pk_in, 1); reg("B_pk_in", self.B_pk_in, 1)
        if self.gam_emb:
            reg("w_gam_emb", self.w_gam_emb, 1); reg("b_gam_emb", self.b_gam_emb, 1)
        if self.x0_skip:
            reg("x0_lambdas", self.x0_lambdas, -1)
        reg("wout", self.wout, -1); reg("Bout", self.Bout, -1); reg("bout", self.bout, -1)
        reg("w_claw_out", self.w_claw_out, -1); reg("B_claw_out", self.B_claw_out, -1)
        reg("w_pk_out", self.w_pk_out, -1); reg("B_pk_out", self.B_pk_out, -1)
        if self.mb_gate:
            reg("w_claw_gate", self.w_claw_gate, -1); reg("B_claw_gate", self.B_claw_gate, -1)
            reg("w_pk_gate", self.w_pk_gate, -1); reg("B_pk_gate", self.B_pk_gate, -1)
        reg("sp_gate_w", self.sp_gate_w, -1); reg("sp_gate_b", self.sp_gate_b, -1)
        for li in range(L):
            wp = self.wm_p[li]
            reg(f"wmWq{li}", wp["Wq"], li); reg(f"wmBq{li}", wp["Bq"], li)
            reg(f"wmWk{li}", wp["Wk"], li); reg(f"wmBk{li}", wp["Bk"], li)
            reg(f"wmWv{li}", wp["Wv"], li); reg(f"wmBv{li}", wp["Bv"], li)
            reg(f"wmWo{li}", wp["Wo"], li); reg(f"wmBo{li}", wp["Bo"], li)
            reg(f"wu{li}", self.wu[li], li); reg(f"Bu{li}", self.Bu[li], li); reg(f"bu{li}", self.bu[li], li)
            reg(f"wd{li}", self.wd_ff[li], li); reg(f"Bd{li}", self.Bd_ff[li], li)
            if li in self.ve_p:
                reg(f"ve{li}", self.ve_p[li]["ve"], li); reg(f"veg{li}", self.ve_p[li]["wg"], li)

        self.m_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.step_i = 0

        # Reusable fused-head scratch buffers & per-step cached BF16 weight views
        self._head_scratch = None
        self._bf = {}
        self.refresh_bf16_cache(active_start_layer=0, force_all=True)

    @torch.no_grad()
    def refresh_bf16_cache(self, active_start_layer: int = 0, force_all: bool = False):
        """Cache BF16 weight projections once per step (consolidated layers NEVER re-cast!)."""
        bf = self._bf
        if force_all or active_start_layer == 0:
            bf["win"] = self.win.bfloat16()
            bf["Bin"] = self.Bin.bfloat16()
        if self.pk_inject and (force_all or active_start_layer <= 1):
            bf["w_pk_in"] = self.w_pk_in.bfloat16()
            bf["B_pk_in"] = self.B_pk_in.bfloat16()
        if self.gam_emb and (force_all or active_start_layer <= 1):
            bf["w_gam_emb"] = self.w_gam_emb.bfloat16()
        bf["w_claw_out"] = self.w_claw_out.bfloat16()
        bf["B_claw_out"] = self.B_claw_out.bfloat16()
        bf["w_pk_out"] = self.w_pk_out.bfloat16()
        bf["B_pk_out"] = self.B_pk_out.bfloat16()
        if self.mb_gate:
            bf["w_claw_gate"] = self.w_claw_gate.bfloat16()
            bf["B_claw_gate"] = self.B_claw_gate.bfloat16()
            bf["w_pk_gate"] = self.w_pk_gate.bfloat16()
            bf["B_pk_gate"] = self.B_pk_gate.bfloat16()
        bf["wout"] = self.wout.bfloat16()
        bf["Bout"] = self.Bout.bfloat16()
        bf["sp_gate_w"] = self.sp_gate_w.bfloat16()
        if force_all:
            bf["pk_proj1"] = self.pk_proj1.bfloat16()
            bf["pk_proj2"] = self.pk_proj2.bfloat16()
        start_l = 0 if force_all else active_start_layer
        for li in range(start_l, self.L):
            wp = self.wm_p[li]
            if self.pack_qkv:
                bf[f"Wqkv{li}"] = torch.cat([wp["Wq"], wp["Wk"], wp["Wv"]], dim=1).bfloat16().contiguous()
                bf[f"Bqkv{li}"] = torch.cat([wp["Bq"], wp["Bk"], wp["Bv"]], dim=0).bfloat16().contiguous()
            else:
                bf[f"Wq{li}"] = wp["Wq"].bfloat16()
                bf[f"Wk{li}"] = wp["Wk"].bfloat16()
                bf[f"Wv{li}"] = wp["Wv"].bfloat16()
                bf[f"Bq{li}"] = wp["Bq"].bfloat16()
                bf[f"Bk{li}"] = wp["Bk"].bfloat16()
                bf[f"Bv{li}"] = wp["Bv"].bfloat16()
            bf[f"Wo{li}"] = wp["Wo"].bfloat16()
            bf[f"Bo{li}"] = wp["Bo"].bfloat16()
            bf[f"wu{li}"] = self.wu[li].bfloat16()
            bf[f"Bu{li}"] = self.Bu[li].bfloat16()
            bf[f"wd{li}"] = self.wd_ff[li].bfloat16()
            bf[f"Bd{li}"] = self.Bd_ff[li].bfloat16()
            if li in self.ve_p:
                bf[f"veg{li}"] = self.ve_p[li]["wg"].bfloat16()

    def param_summary(self):
        fwd_p = sum(v.numel() for k, v in self.kp_params.items() if not (k.startswith(("B", "b")) or k.startswith("wmB"))) + self.bout.numel()
        mb_syn = self.mb_claw.W.numel() + self.mb_pk.W.numel()
        return fwd_p, mb_syn

    @torch.no_grad()
    def _encode_claws(self, idx: torch.Tensor):
        B, T = idx.shape
        k_idx = torch.empty((B, T, 4), dtype=torch.int32, device=idx.device)
        k_sgn = torch.empty((B, T, 4), dtype=torch.bfloat16, device=idx.device)
        _claw_hash_k4_kernel[(triton.cdiv(B * T, 256),)](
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
        q1 = F.normalize((hm @ self._bf["pk_proj1"]).float(), dim=-1)
        q2 = F.normalize((hm @ self._bf["pk_proj2"]).float(), dim=-1)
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
            a1 = (c1_n > 0).unsqueeze(1); a2 = (c2_n > 0).unsqueeze(1)
            upd1 = F.normalize(self.pk_c1 + 0.015 * (acc1 / c1_n.clamp_min(1.0).unsqueeze(1) - self.pk_c1), dim=-1)
            upd2 = F.normalize(self.pk_c2 + 0.015 * (acc2 / c2_n.clamp_min(1.0).unsqueeze(1) - self.pk_c2), dim=-1)
            self.pk_c1.copy_(torch.where(a1, upd1, self.pk_c1))
            self.pk_c2.copy_(torch.where(a2, upd2, self.pk_c2))
            tr = float(k) / float(S)
            h1 = torch.bincount(k1.reshape(-1), minlength=S).float() / float(N)
            h2 = torch.bincount(k2.reshape(-1), minlength=S).float() / float(N)
            self.pk_homeo1.add_(torch.sign(tr - h1), alpha=0.008).clamp_(-1.5, 1.5)
            self.pk_homeo2.add_(torch.sign(tr - h2), alpha=0.008).clamp_(-1.5, 1.5)
        return pk_idx, pk_w

    def _run_fused_head_learn(
        self, hj_bf: torch.Tensor, wout_bf: torch.Tensor, Bout_bf: torch.Tensor,
        cand_tok_i32: torch.Tensor, cand_tok_i64: torch.Tensor, cand_val: torch.Tensor,
        ts: torch.Tensor, need_ctx_bwd: bool,
    ):
        S = hj_bf.shape[0]
        V = self.V
        rows_per_cta = 16
        n_ctas = triton.cdiv(S, rows_per_cta)
        if self._head_scratch is None or self._head_scratch[0].shape[0] < S:
            self._head_scratch = (
                torch.empty((S, V), dtype=torch.bfloat16, device=self.dev),
                torch.empty((S,), dtype=torch.float32, device=self.dev),
                torch.empty((n_ctas, V), dtype=torch.float32, device=self.dev),
            )
        delta_bf = self._head_scratch[0][:S]
        nll_s = self._head_scratch[1][:S]
        gb_part = self._head_scratch[2][:n_ctas]

        lg_bf = hj_bf @ wout_bf  # [S, V] bf16 Tensor Core GEMM
        _fused_vocab_head_learn_kernel[(n_ctas,)](
            lg_bf, self.bout, cand_tok_i32, cand_val, ts,
            delta_bf, nll_s, gb_part,
            S, V=V, ROWS_PER_CTA=rows_per_cta, N_CAND=11, num_warps=8,
        )
        loss_sum = nll_s.sum()
        valid_cnt = (ts >= 0).sum()
        e_joint = (delta_bf @ Bout_bf).float()
        if need_ctx_bwd:
            dp_sp = delta_bf.gather(1, cand_tok_i64).float()
            g_wout = (hj_bf.T @ delta_bf).float()
            g_bout = gb_part.sum(dim=0)
        else:
            dp_sp = g_wout = g_bout = None
        return loss_sum, valid_cnt, nll_s, dp_sp, g_wout, g_bout, e_joint

    def _run_fused_head_eval(
        self, hj_bf: torch.Tensor, wout_bf: torch.Tensor,
        cand_tok_i32: torch.Tensor, cand_val: torch.Tensor, ts: torch.Tensor,
    ):
        S = hj_bf.shape[0]
        V = self.V
        rows_per_cta = 16
        n_ctas = triton.cdiv(S, rows_per_cta)
        nll_s = torch.empty((S,), dtype=torch.float32, device=self.dev)
        lg_bf = hj_bf @ wout_bf
        _fused_vocab_head_eval_kernel[(n_ctas,)](
            lg_bf, self.bout, cand_tok_i32, cand_val, ts, nll_s,
            S, V=V, ROWS_PER_CTA=rows_per_cta, N_CAND=11, num_warps=8,
        )
        return nll_s

    @torch.no_grad()
    def forward_and_learn(
        self, idx: torch.Tensor, targets: torch.Tensor, *,
        learn: bool = True, mb_lr: float = MB_LR, accum_div: float = 1.0,
        active_start_layer: int = 0, update_mb_only: bool = False,
        use_gamma: bool = True, reduction: str = "mean",
    ) -> torch.Tensor:
        """Pure zero-autograd forward + Maturation-Aware Local Plasticity."""
        B, T = idx.shape
        N = B * T
        H, V = self.H, self.V
        bf = self._bf
        idx_i32 = idx.to(torch.int32).contiguous()
        bos_mask = (idx_i32 == self.bos_id).to(torch.int32).contiguous()
        doc_id = bos_mask.cumsum(dim=1).to(torch.int32).contiguous()
        wm_grid = (T // 64, B * self.WM_NH)

        # 1. Surface BPE Claws + Causal Gamma-Lobe + Tag-Verified Bouton
        claw_idx, claw_sgn = self._encode_claws(idx_i32)
        mbon_claw = self.mb_claw.lookup(claw_idx, claw_sgn)

        gam_tok = torch.zeros((B, T, 3), dtype=torch.int32, device=self.dev)
        gam_str = torch.zeros((B, T, 3), dtype=torch.bfloat16, device=self.dev)
        if use_gamma:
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

        # 2. Sensory Input
        x_in_bf = mbon_claw.reshape(N, MB_DIM)
        h = self.wte[idx].reshape(N, H) + (x_in_bf @ bf["win"]).float() + self.bin
        x0 = h if self.x0_skip else None

        # 3. Cortical Stack (only caches layers >= active_start_layer!)
        wm_caches = {}
        mlp_caches = {}
        pk_idx = pk_w = mbon_pk = None
        gam_emb_cache = None
        rscale = self.rscale
        need_ctx_bwd = learn and (not update_mb_only)

        for li in range(self.L):
            if self.x0_skip and li >= 1:
                h = h + self.x0_lambdas[li] * x0

            if li == self.pk_layer:
                h_pk_n_bf, _ = _fused_ln_fwd(h)
                pk_idx, pk_w = self._encode_pk(h_pk_n_bf.view(B, T, H), learn=learn)
                mbon_pk = self.mb_pk.lookup(pk_idx, pk_w)
                if self.pk_inject:
                    h = h + (mbon_pk.reshape(N, MB_DIM) @ bf["w_pk_in"]).float()
                if self.gam_emb:
                    g_emb = torch.sigmoid((h_pk_n_bf @ bf["w_gam_emb"]).float() + self.b_gam_emb)
                    gs0 = gam_str.reshape(N, 3)[:, 0:1].float()
                    gs1 = gam_str.reshape(N, 3)[:, 1:2].float()
                    ge0 = self.wte[gam_tok.reshape(N, 3)[:, 0].long()] * gs0
                    ge1 = self.wte[gam_tok.reshape(N, 3)[:, 1].long()] * gs1
                    h = h + ge0 * g_emb[:, 0:1] + ge1 * g_emb[:, 1:2]
                    if need_ctx_bwd and active_start_layer <= li:
                        gam_emb_cache = (h_pk_n_bf, g_emb, ge0.bfloat16(), ge1.bfloat16())

            h_n_bf, inv_s = _fused_ln_fwd(h)
            wp = self.wm_p[li]
            if li in self.ve_p:
                vp = self.ve_p[li]
                ve_raw = vp["ve"][idx].reshape(N, self.WM_NH, self.WM_DH)
                ve_g = 2.0 * torch.sigmoid((h_n_bf[:, :32] @ bf[f"veg{li}"]).float())
                ve_add = (ve_raw * ve_g.unsqueeze(-1)).reshape(N, H)
                has_ve = True
            else:
                ve_raw = ve_g = None
                ve_add = h
                has_ve = False

            if self.pack_qkv:
                q_n, k_n, v_t, q_inv_bf, k_inv_bf = _fused_qkv_proj_packed(
                    h_n_bf, bf[f"Wqkv{li}"], ve_add, has_ve, B, T, self.WM_NH, self.WM_DH,
                )
            else:
                q_n, k_n, v_t, q_inv_bf, k_inv_bf = _fused_qkv_proj_sep(
                    h_n_bf, bf[f"Wq{li}"], bf[f"Wk{li}"], bf[f"Wv{li}"],
                    ve_add, has_ve, B, T, self.WM_NH, self.WM_DH,
                )
            r_4d = torch.empty_like(v_t)
            lse = torch.empty((B, self.WM_NH, T), dtype=torch.float32, device=self.dev)
            _flash_theta_wm_fwd_kernel[wm_grid](
                q_n, k_n, v_t, doc_id, self.alibi_slopes, r_4d, lse,
                T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
            )
            r_bf = r_4d.transpose(1, 2).reshape(N, H)
            h = h + rscale * (r_bf @ bf[f"Wo{li}"]).float()
            if need_ctx_bwd and li >= active_start_layer:
                wm_caches[li] = (
                    h_n_bf, inv_s, r_4d, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, lse,
                    ve_raw.bfloat16() if has_ve else None, ve_g.bfloat16() if has_ve else None,
                )
            else:
                del r_4d, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, lse

            h_n_bf, inv_s = _fused_ln_fwd(h)
            h, a_bf, a2_bf = _fused_relu2_mlp_fwd(
                h, h_n_bf, bf[f"wu{li}"], self.bu[li], bf[f"wd{li}"], rscale
            )
            if need_ctx_bwd and li >= active_start_layer:
                mlp_caches[li] = (h_n_bf, inv_s, a_bf, a2_bf)
            else:
                del a_bf, a2_bf

        h_ctx_top_bf, inv_top = _fused_ln_fwd(h)
        mc_f = mbon_claw.reshape(N, MB_DIM)
        mp_f = mbon_pk.reshape(N, MB_DIM)
        if self.mb_gate:
            g_claw = 2.0 * torch.sigmoid((h_ctx_top_bf @ bf["w_claw_gate"]).float())
            g_pk = 2.0 * torch.sigmoid((h_ctx_top_bf @ bf["w_pk_gate"]).float())
            mc_use = (g_claw * mc_f.float()).bfloat16()
            mp_use = (g_pk * mp_f.float()).bfloat16()
        else:
            g_claw = g_pk = None
            mc_use = mc_f
            mp_use = mp_f

        h_joint_bf = (
            h_ctx_top_bf.float()
            + (mc_use @ bf["w_claw_out"]).float()
            + (mp_use @ bf["w_pk_out"]).float()
        ).bfloat16()

        # 4. Sparse Bouton + Causal Gamma Logits
        z_sp = (h_ctx_top_bf @ bf["sp_gate_w"]).float() + self.sp_gate_b
        g_sp = F.softplus(z_sp)
        bt_vf = bt_val.reshape(N, 8).float()
        if learn and not update_mb_only:
            bt_vf = bt_vf * (torch.rand((N, 1), device=self.dev) > 0.20).float()
        gam_sf = gam_str.reshape(N, 3).float()
        cand_tok_i32 = torch.cat([bt_tok.reshape(N, 8), gam_tok.reshape(N, 3)], dim=-1).contiguous()
        cand_tok_i64 = cand_tok_i32.long()
        cand_raw = torch.cat([bt_vf, gam_sf], dim=-1)
        cand_val = torch.cat(
            [bt_vf[:, 0:4] * g_sp[:, 0:1], bt_vf[:, 4:8] * g_sp[:, 1:2], gam_sf * g_sp[:, 2:5]], dim=-1
        ).contiguous()

        # 5. Chunked 8192-Way Vocab Head (SRAM-Fused Triton Row Kernel or Reference)
        sub_sz = self.head_chunk
        t_flat = targets.reshape(N).contiguous()
        losses_flat = torch.empty(N, dtype=torch.float32, device=self.dev) if reduction == "none" else None
        tot_loss_t = torch.zeros((), dtype=torch.float32, device=self.dev)
        tot_valid_t = torch.zeros((), dtype=torch.int64, device=self.dev)

        e_joint_all = torch.empty((N, H), dtype=torch.float32, device=self.dev) if learn else None
        g_wout_acc = torch.zeros_like(self.wout) if need_ctx_bwd else None
        g_bout_acc = torch.zeros_like(self.bout) if need_ctx_bwd else None
        dp_sparse_all = torch.empty((N, 11), dtype=torch.float32, device=self.dev) if need_ctx_bwd else None

        wout_bf = bf["wout"]
        Bout_bf = bf["Bout"]

        for s0 in range(0, N, sub_sz):
            s1 = min(s0 + sub_sz, N)
            if learn:
                if self.fused_head:
                    ls_s, vc_s, nll_s, dp_sp, g_wo, g_bo, e_j = self._run_fused_head_learn(
                        h_joint_bf[s0:s1], wout_bf, Bout_bf,
                        cand_tok_i32[s0:s1], cand_tok_i64[s0:s1], cand_val[s0:s1], t_flat[s0:s1], need_ctx_bwd,
                    )
                else:
                    ls_s, vc_s, nll_s, dp_sp, g_wo, g_bo, e_j = _fused_head_chunk_learn_ref(
                        h_joint_bf[s0:s1], wout_bf, self.bout, Bout_bf,
                        cand_tok_i64[s0:s1], cand_val[s0:s1], t_flat[s0:s1],
                    )
                tot_loss_t.add_(ls_s); tot_valid_t.add_(vc_s)
                e_joint_all[s0:s1] = e_j
                if need_ctx_bwd:
                    dp_sparse_all[s0:s1] = dp_sp
                    g_wout_acc.add_(g_wo); g_bout_acc.add_(g_bo)
                if reduction == "none":
                    losses_flat[s0:s1] = nll_s
            else:
                if self.fused_head:
                    nll_c = self._run_fused_head_eval(
                        h_joint_bf[s0:s1], wout_bf, cand_tok_i32[s0:s1], cand_val[s0:s1], t_flat[s0:s1],
                    )
                else:
                    nll_c = _fused_head_chunk_eval_ref(
                        h_joint_bf[s0:s1], wout_bf, self.bout, cand_tok_i64[s0:s1], cand_val[s0:s1], t_flat[s0:s1],
                    )
                if reduction == "none":
                    losses_flat[s0:s1] = nll_c
                else:
                    tot_loss_t.add_(nll_c.sum())
                    tot_valid_t.add_((t_flat[s0:s1] >= 0).sum())

        # 6. Strictly Local Plasticity (Fast MB/Bouton ALWAYS; Cortex Gated by Maturation!)
        if learn:
            inv_N = 1.0 / float(N)
            sc = inv_N / accum_div

            _bouton_update_kernel[(N,)](
                idx_i32, targets.to(torch.int32).contiguous(),
                self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
            )

            ej_bf = e_joint_all.bfloat16()
            e_mc_raw = (ej_bf @ bf["B_claw_out"]).float()
            e_mp_raw = (ej_bf @ bf["B_pk_out"]).float()
            if self.mb_gate:
                e_mbon_claw = e_mc_raw * g_claw
                e_mbon_pk = e_mp_raw * g_pk
            else:
                e_mbon_claw = e_mc_raw
                e_mbon_pk = e_mp_raw

            if need_ctx_bwd:
                d_cand = dp_sparse_all * cand_raw
                d_gsp = torch.stack([
                    d_cand[:, 0:4].sum(dim=-1), d_cand[:, 4:8].sum(dim=-1), d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
                ], dim=-1) * torch.sigmoid(z_sp)
                self.g_acc["sp_gate_w"].add_((h_ctx_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)
                self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)

                self.g_acc["wout"].add_(g_wout_acc, alpha=sc)
                self.g_acc["Bout"].add_(g_wout_acc.T, alpha=sc)
                self.g_acc["bout"].add_(g_bout_acc, alpha=sc)

                g_wco = (mc_use.T @ ej_bf).float(); g_wpo = (mp_use.T @ ej_bf).float()
                self.g_acc["w_claw_out"].add_(g_wco, alpha=sc); self.g_acc["B_claw_out"].add_(g_wco.T, alpha=sc)
                self.g_acc["w_pk_out"].add_(g_wpo, alpha=sc); self.g_acc["B_pk_out"].add_(g_wpo.T, alpha=sc)

                e_top_in = e_joint_all
                if self.mb_gate:
                    d_z_cg = ((e_mc_raw * mc_f.float()) * (g_claw * (1.0 - 0.5 * g_claw))).bfloat16()
                    d_z_pg = ((e_mp_raw * mp_f.float()) * (g_pk * (1.0 - 0.5 * g_pk))).bfloat16()
                    g_wcg = (h_ctx_top_bf.T @ d_z_cg).float()
                    g_wpg = (h_ctx_top_bf.T @ d_z_pg).float()
                    self.g_acc["w_claw_gate"].add_(g_wcg, alpha=sc); self.g_acc["B_claw_gate"].add_(g_wcg.T, alpha=sc)
                    self.g_acc["w_pk_gate"].add_(g_wpg, alpha=sc); self.g_acc["B_pk_gate"].add_(g_wpg.T, alpha=sc)
                    e_top_in = e_top_in + (d_z_cg @ bf["B_claw_gate"]).float() + (d_z_pg @ bf["B_pk_gate"]).float()

                e_h = _fused_ln_err(e_top_in, h_ctx_top_bf, inv_top)
                e_x0_acc = torch.zeros_like(e_h) if self.x0_skip else None

                for li in range(self.L - 1, active_start_layer - 1, -1):
                    h_n_bf, inv_s, a_bf, a2_bf = mlp_caches.pop(li)
                    e_h, g_wu, g_bu, g_wd = _fused_relu2_mlp_bwd_full(
                        e_h, h_n_bf, inv_s, a_bf, a2_bf,
                        bf[f"Bu{li}"], bf[f"Bd{li}"], rscale,
                    )
                    self.g_acc[f"wu{li}"].add_(g_wu, alpha=sc); self.g_acc[f"Bu{li}"].add_(g_wu.T, alpha=sc)
                    self.g_acc[f"bu{li}"].add_(g_bu, alpha=sc)
                    self.g_acc[f"wd{li}"].add_(g_wd, alpha=sc); self.g_acc[f"Bd{li}"].add_(g_wd.T, alpha=sc)

                    wp = self.wm_p[li]
                    hm_bf, inv_wm, r_4d, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, lse, ve_raw_bf, ve_g_bf = wm_caches.pop(li)
                    need_prev = (li > active_start_layer) or (active_start_layer == 0) or self.x0_skip or (self.pk_inject and li == 1)

                    e_dn_bf = (e_h * rscale).bfloat16()
                    g_wo = (r_bf.T @ e_dn_bf).float()
                    e_r_4d = (e_dn_bf @ bf[f"Bo{li}"]).view(B, T, self.WM_NH, self.WM_DH).transpose(1, 2).contiguous()
                    D_wm = (e_r_4d.float() * r_4d.float()).sum(dim=-1).contiguous()
                    eq_raw = torch.empty((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                    _flash_theta_wm_bwd_dq_kernel[wm_grid](
                        q_n, k_n, v_t, e_r_4d, doc_id, self.alibi_slopes, lse, D_wm, eq_raw,
                        T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
                    )
                    if self.cross_stdp:
                        ek_raw = torch.empty((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                        ev_4d = torch.empty_like(v_t)
                        _flash_theta_wm_bwd_dkv_kernel[wm_grid](
                            q_n, k_n, v_t, e_r_4d, doc_id, self.alibi_slopes, lse, D_wm, ek_raw, ev_4d,
                            T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
                        )
                    else:
                        # Strict zero-BPTT diagonal-only credit (no future-to-past temporal sweep)
                        ek_raw = torch.zeros((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                        ev_4d = torch.zeros_like(v_t)

                    if self.pack_qkv:
                        e_h, g_wq, g_wk, g_wv, e_v_bf = _fused_wm_post_bwd_packed(
                            e_h, hm_bf, inv_wm, q_n, k_n, q_inv_bf, k_inv_bf, eq_raw, ek_raw, ev_4d,
                            bf[f"Bqkv{li}"], need_prev, N, H,
                        )
                    else:
                        e_h, g_wq, g_wk, g_wv, e_v_bf = _fused_wm_post_bwd_sep(
                            e_h, hm_bf, inv_wm, q_n, k_n, q_inv_bf, k_inv_bf, eq_raw, ek_raw, ev_4d,
                            bf[f"Bq{li}"], bf[f"Bk{li}"], bf[f"Bv{li}"], need_prev, N, H,
                        )
                    self.g_acc[f"wmWo{li}"].add_(g_wo, alpha=sc); self.g_acc[f"wmBo{li}"].add_(g_wo.T, alpha=sc)
                    self.g_acc[f"wmWq{li}"].add_(g_wq, alpha=sc); self.g_acc[f"wmBq{li}"].add_(g_wq.T, alpha=sc)
                    self.g_acc[f"wmWk{li}"].add_(g_wk, alpha=sc); self.g_acc[f"wmBk{li}"].add_(g_wk.T, alpha=sc)
                    self.g_acc[f"wmWv{li}"].add_(g_wv, alpha=sc); self.g_acc[f"wmBv{li}"].add_(g_wv.T, alpha=sc)
                    if ve_raw_bf is not None:
                        ev3 = e_v_bf.float().view(N, self.WM_NH, self.WM_DH)
                        vg = ve_g_bf.float(); sg = vg * 0.5
                        self.g_acc[f"ve{li}"].index_add_(0, idx.reshape(-1), (ev3 * vg.unsqueeze(-1)).reshape(N, H) * sc)
                        d_zg = (ev3 * ve_raw_bf.float()).sum(dim=-1) * (vg * (1.0 - sg))
                        self.g_acc[f"veg{li}"].add_((hm_bf[:, :32].T @ d_zg.bfloat16()).float(), alpha=sc)

                    # Semantic MB & top-down gamma-emb injection credit right before L1 (exact local KP credit!)
                    if li == self.pk_layer:
                        if self.pk_inject:
                            eh_bf = e_h.bfloat16()
                            g_wpi = (mp_f.T @ eh_bf).float()
                            self.g_acc["w_pk_in"].add_(g_wpi, alpha=sc)
                            self.g_acc["B_pk_in"].add_(g_wpi.T, alpha=sc)
                            e_mbon_pk = e_mbon_pk + (eh_bf @ bf["B_pk_in"]).float()
                        if gam_emb_cache is not None:
                            h_pk_n_bf, g_emb, ge0_bf, ge1_bf = gam_emb_cache
                            d_g0 = (e_h * ge0_bf.float()).sum(dim=-1) * (g_emb[:, 0] * (1.0 - g_emb[:, 0]))
                            d_g1 = (e_h * ge1_bf.float()).sum(dim=-1) * (g_emb[:, 1] * (1.0 - g_emb[:, 1]))
                            d_zg = torch.stack([d_g0, d_g1], dim=-1)
                            self.g_acc["w_gam_emb"].add_((h_pk_n_bf.T @ d_zg.bfloat16()).float(), alpha=sc)
                            self.g_acc["b_gam_emb"].add_(d_zg.sum(dim=0), alpha=sc)

                    # Exact scalar x0 skip credit (ZERO weight transport, ZERO CPU sync!)
                    if self.x0_skip and li >= 1:
                        self.g_acc["x0_lambdas"][li].add_((e_h * x0).sum() * sc)
                        e_x0_acc.add_(e_h * self.x0_lambdas[li])

                e_in = (e_h + e_x0_acc) if self.x0_skip else e_h
                if active_start_layer == 0:
                    e_in_bf = e_in.bfloat16()
                    g_win = (x_in_bf.T @ e_in_bf).float()
                    self.g_acc["win"].add_(g_win, alpha=sc)
                    self.g_acc["Bin"].add_(g_win.T, alpha=sc)
                    self.g_acc["bin"].add_(e_in.sum(dim=0), alpha=sc)
                    if self.claw_in_credit:
                        e_mbon_claw = e_mbon_claw + (e_in_bf @ bf["Bin"]).float()
                # Always keep vocabulary (wte) plastic even after sensory L0/L1 consolidate!
                self.g_acc["wte"].index_add_(0, idx.reshape(-1), e_in * sc)

            # Single combined sparse update per MB bank (combines readout + injection/input credit!)
            self.mb_claw.update(claw_idx, claw_sgn, -e_mbon_claw * inv_N, mb_lr, MB_WD)
            self.mb_pk.update(pk_idx, pk_w, -e_mbon_pk * inv_N, mb_lr, MB_WD)

        if reduction == "none":
            return losses_flat.view(B, T)
        return tot_loss_t / tot_valid_t.clamp_min(1).float()

    @torch.no_grad()
    def step_local_optimizer(self, lr: float, emb_lr: float, wd: float, *, muon_lr: float = 0.050, active_start_layer: int = 0):
        """Fast Batched 4-Step KP-Muon + `_foreach` Adam (skips consolidated sensory layers!)."""
        self.step_i += 1
        bc1 = 1.0 - 0.9 ** self.step_i
        bc2 = 1.0 - 0.99 ** self.step_i
        muon_beta = min(0.95, 0.85 + 0.10 * min(self.step_i / 150.0, 1.0))

        muon_groups = {}
        muon_m_all, muon_g_all = [], []
        adam_p, adam_g, adam_m, adam_v, adam_lr, adam_wd = [], [], [], [], [], []

        for k, p in self.kp_params.items():
            lid = self.param_layer[k]
            if lid >= 0 and lid < active_start_layer:
                continue
            g = self.g_acc[k]
            m = self.m_st[k]
            is_muon = (
                p.ndim == 2
                and k not in ("wte", "wout", "Bout", "sp_gate_w", "w_claw_gate", "B_claw_gate", "w_pk_gate", "B_pk_gate", "w_gam_emb")
                and not k.startswith("ve")
            )
            if is_muon:
                muon_m_all.append(m); muon_g_all.append(g)
                muon_groups.setdefault(tuple(p.shape), []).append((k, p, m, g))
            else:
                adam_p.append(p); adam_g.append(g); adam_m.append(m); adam_v.append(self.v_st[k])
                if k == "wte" or (k.startswith("ve") and not k.startswith("veg")):
                    adam_lr.append(emb_lr); adam_wd.append(0.0)
                elif k.startswith(("sp_gate", "veg", "w_claw_gate", "B_claw_gate", "w_pk_gate", "B_pk_gate", "w_gam_emb", "b_gam_emb")):
                    adam_lr.append(lr * 4.0); adam_wd.append(0.0)
                elif k == "x0_lambdas":
                    adam_lr.append(lr * 2.0); adam_wd.append(0.0)
                else:
                    adam_lr.append(lr); adam_wd.append(0.0 if p.ndim == 1 else wd)

        if adam_p:
            torch._foreach_mul_(adam_m, 0.9)
            torch._foreach_add_(adam_m, adam_g, alpha=0.1)
            torch._foreach_mul_(adam_v, 0.99)
            torch._foreach_addcmul_(adam_v, adam_g, adam_g, value=0.01)
            denom = torch._foreach_sqrt(torch._foreach_div(adam_v, bc2))
            torch._foreach_add_(denom, 1e-8)
            step_dirs = torch._foreach_div(torch._foreach_div(adam_m, bc1), denom)
            for p, sd, cl, cw in zip(adam_p, step_dirs, adam_lr, adam_wd):
                if cw > 0.0:
                    p.mul_(1.0 - cl * cw)
                p.add_(sd, alpha=cl)
            torch._foreach_zero_(adam_g)

        # Vectorized _foreach + Batched 4-step Polar Express KP-Muon (strictly independent per matrix!)
        if muon_m_all:
            torch._foreach_mul_(muon_m_all, muon_beta)
            torch._foreach_add_(muon_m_all, muon_g_all, alpha=1.0 - muon_beta)
            decay = 1.0 - muon_lr * wd
            for shape, items in muon_groups.items():
                ms = [it[2] for it in items]
                gs = [it[3] for it in items]
                ps = [it[1] for it in items]
                stacked = torch.stack(gs, dim=0) * (1.0 - muon_beta) + torch.stack(ms, dim=0) * muon_beta
                u_batch = _local_polar_express_batched(stacked)
                scale = math.sqrt(max(shape[0], shape[1]) / float(min(shape[0], shape[1])))
                alpha = muon_lr * scale * 0.5
                torch._foreach_mul_(ps, decay)
                torch._foreach_add_(ps, list(u_batch.unbind(0)), alpha=alpha)
            torch._foreach_zero_(muon_g_all)

        if self.x0_skip:
            self.x0_lambdas.clamp_(-0.5, 0.5)
            self.x0_lambdas[0] = 0.0

        self.refresh_bf16_cache(active_start_layer=active_start_layer, force_all=False)

    @torch.no_grad()
    def forward(self, idx, targets=None, reduction="mean"):
        assert targets is not None
        return self.forward_and_learn(idx, targets, learn=False, reduction=reduction)


# ---------------------------------------------------------------------------
# 4. 1-Shot "New Game Tutorial" Schema-Transfer Benchmark (Zero Backprop!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_tutorial_schema_benchmark(model: FlyBrainLMv5BPE, tokenizer: Tokenizer, device: torch.device):
    bos = tokenizer.get_bos_token_id()
    distractor_text = (
        " The autumn weather across the northern valley remained calm for several weeks while travelers "
        "repaired wooden bridges, sorted grain harvests, and mapped small coastal villages along the river. "
        "Local historians documented trade routes, pottery designs, and seasonal calendars passed down through "
        "generations of merchants and builders who preferred quiet routines over distant adventures. "
    ) * 10

    games = [
        ("Starforge", "Voidstep", "Aether", "Frostblade", "Crystal Golem", "Skybridge", "Kael"),
        ("Ironveil", "Blinkdash", "Ember", "Voltspike", "Magma Warden", "Sunspire", "Orin"),
        ("Deepmire", "Mistwalk", "Ichor", "Galebow", "Swamp Hydra", "Moonvault", "Talia"),
        ("Ashcrest", "Riftleap", "Cinder", "Starlance", "Obsidian Drake", "Cloudgate", "Bram"),
        ("Duskhold", "Shadewarp", "Umbra", "Solaraxe", "Bone Titan", "Stormkeep", "Lyra"),
        ("Crystalis", "Prismshift", "Lumen", "Thornwhip", "Quartz Spider", "Dawnarch", "Dorian"),
        ("Wildreach", "Vinehook", "Sap", "Flintspear", "Briar Beast", "Rootspire", "Sera"),
        ("Frostpeak", "Glacierhop", "Rime", "Pyrestaff", "Yeti Monarch", "Icebridge", "Torin"),
        ("Sandspire", "Duneblink", "Mirage", "Tideblade", "Scarab Lord", "Oasisgate", "Nadia"),
        ("Clockwork", "Gearshift", "Steam", "Arcwrench", "Brass Sentinel", "Vaultcore", "Gideon"),
    ]

    def enc(text):
        return tokenizer.encode(text)

    def eval_query_nll(full_tokens, query_start, use_gamma=True):
        L_raw = len(full_tokens) - 1
        L_pad = ((L_raw + 63) // 64) * 64
        x_t = torch.full((1, L_pad), bos, dtype=torch.long, device=device)
        y_t = torch.full((1, L_pad), -1, dtype=torch.long, device=device)
        x_t[0, :L_raw] = torch.tensor(full_tokens[:-1], dtype=torch.long, device=device)
        y_t[0, :L_raw] = torch.tensor(full_tokens[1:], dtype=torch.long, device=device)
        losses = model.forward_and_learn(x_t, y_t, learn=False, use_gamma=use_gamma, reduction="none")[0]
        return float(losses[query_start:L_raw].mean().item())

    def adapt_mb_oneshot(tut_tokens, repeats=3):
        L_raw = len(tut_tokens) - 1
        L_pad = ((L_raw + 63) // 64) * 64
        x_t = torch.full((1, L_pad), bos, dtype=torch.long, device=device)
        y_t = torch.full((1, L_pad), -1, dtype=torch.long, device=device)
        x_t[0, :L_raw] = torch.tensor(tut_tokens[:-1], dtype=torch.long, device=device)
        y_t[0, :L_raw] = torch.tensor(tut_tokens[1:], dtype=torch.long, device=device)
        for _ in range(repeats):
            model.forward_and_learn(x_t, y_t, learn=True, update_mb_only=True, mb_lr=0.80, reduction="mean")

    zs_nll, wm_only_nll, brain_1shot_nll, cross_sess_nll = [], [], [], []
    t_episodic_ms, t_mb_ms = [], []

    for gname, move, res, weap, boss, zone, npc in games:
        tutorial = (
            f"Tutorial for {gname}: Pressing Z triggers {move} using {res}. "
            f"Defeat the {boss} with {weap}. Speak to Elder {npc} to unlock {zone}."
        )
        query = (
            f" In {gname}, pressing Z triggers {move} using {res}. "
            f"To defeat the {boss} use {weap}, and speak to Elder {npc} to unlock {zone}."
        )
        tok_tut = [bos] + enc(tutorial)
        tok_dist = enc(distractor_text)
        tok_q = enc(query)

        zs_seq = [bos] + tok_dist + tok_q
        zs_nll.append(eval_query_nll(zs_seq, 1 + len(tok_dist), use_gamma=True))

        full_seq = tok_tut + tok_dist + tok_q
        q_start = len(tok_tut) + len(tok_dist)
        wm_only_nll.append(eval_query_nll(full_seq, q_start, use_gamma=False))

        torch.cuda.synchronize(); t0 = time.perf_counter()
        nll_1s = eval_query_nll(full_seq, q_start, use_gamma=True)
        torch.cuda.synchronize(); t_episodic_ms.append((time.perf_counter() - t0) * 1000.0)
        brain_1shot_nll.append(nll_1s)

        torch.cuda.synchronize(); t0 = time.perf_counter()
        adapt_mb_oneshot(tok_tut, repeats=3)
        torch.cuda.synchronize(); t_mb_ms.append((time.perf_counter() - t0) * 1000.0)
        cross_sess_nll.append(eval_query_nll([bos] + tok_q, 1, use_gamma=True))

    m_zs = sum(zs_nll) / len(zs_nll)
    m_wm = sum(wm_only_nll) / len(wm_only_nll)
    m_1s = sum(brain_1shot_nll) / len(brain_1shot_nll)
    m_cs = sum(cross_sess_nll) / len(cross_sess_nll)
    m_ems = sum(t_episodic_ms) / len(t_episodic_ms)
    m_bms = sum(t_mb_ms) / len(t_mb_ms)
    print("\n=== 1-Shot 'New Game Tutorial' Schema-Transfer Benchmark (10 unseen games, ~550-tok gap, 0-BP) ===")
    print(f"  1. Zero-shot (no tutorial):                      mean NLL = {m_zs:.4f} (PPL {math.exp(m_zs):6.1f})")
    print(f"  2. 1-Shot Tutorial (W=512 WM only, -gamma):      mean NLL = {m_wm:.4f} (PPL {math.exp(m_wm):6.1f})")
    print(f"  3. 1-Shot Same-Session (Full Brain +gamma):      mean NLL = {m_1s:.4f} (PPL {math.exp(m_1s):6.1f}) | {m_1s - m_zs:+.4f} nats | {m_ems:.2f} ms")
    print(f"  4. 1-Shot Cross-Session (<|bos|> wipe, MB-only): mean NLL = {m_cs:.4f} (PPL {math.exp(m_cs):6.1f}) | {m_cs - m_zs:+.4f} nats | {m_bms:.2f} ms adapt")
    return {
        "zero_shot_nll": round(m_zs, 4), "wm_only_nll": round(m_wm, 4),
        "same_session_1shot_nll": round(m_1s, 4), "cross_session_mb_nll": round(m_cs, 4),
        "episodic_ms": round(m_ems, 2), "mb_adapt_ms": round(m_bms, 2),
    }


# ---------------------------------------------------------------------------
# 5. Official 300-Second karpathy/autoresearch Training Loop (ZERO BACKPROP!)
# ---------------------------------------------------------------------------

def main():
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "16"))
    H_DIM = int(os.environ.get("FB_H", "512"))
    L_LAYERS = int(os.environ.get("FB_L", "5"))
    MLP_STR = os.environ.get("FB_MLPS", "1024,1024,1024,1024,1024")
    MLP_WIDTHS = tuple(int(x) for x in MLP_STR.split(","))
    KP_LR = float(os.environ.get("FB_LR", "8.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "0.12"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.050"))
    KP_WD = float(os.environ.get("FB_WD", "0.10"))
    WARMDOWN_RATIO = float(os.environ.get("FB_WARMDOWN", "0.52"))
    FINAL_LR_FRAC = float(os.environ.get("FB_FINAL_LR_FRAC", "0.005"))
    CRIT1 = float(os.environ.get("FB_CRIT1", "0.60"))
    CRIT2 = float(os.environ.get("FB_CRIT2", "0.82"))
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", str(TIME_BUDGET)))
    SEED = int(os.environ.get("FB_SEED", "42"))

    CRIT_PERIOD = os.environ.get("FB_CRIT_PERIOD", "1") == "1"
    CROSS_STDP = os.environ.get("FB_STDP", "1") == "1"
    FUSED_HEAD = os.environ.get("FB_FUSED_HEAD", "1") == "1"
    PACK_QKV = os.environ.get("FB_PACK_QKV", "1") == "1"
    PK_INJECT = os.environ.get("FB_PK_INJECT", "1") == "1"
    MB_GATE = os.environ.get("FB_MB_GATE", "0") == "1"
    CLAW_IN_CRED = os.environ.get("FB_CLAW_IN_CRED", "1") == "1"
    X0_SKIP = os.environ.get("FB_X0_SKIP", "0") == "1"
    GAM_EMB = os.environ.get("FB_GAM_EMB", "0") == "1"
    ASYNC_LOADER = os.environ.get("FB_ASYNC_LOADER", "1") == "1"
    HEAD_CHUNK = int(os.environ.get("FB_HEAD_CHUNK", "8192"))
    RUN_TUTORIAL = os.environ.get("FB_TUTORIAL_BENCH", "1") == "1"
    WIN_STR = os.environ.get("FB_WINS", "128,128,256,256,512")
    WIN_SCHED = tuple(int(w) for w in WIN_STR.split(","))

    t_start = time.time()
    torch._dynamo.config.cache_size_limit = 64
    torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    bos_id = tokenizer.get_bos_token_id()
    print(
        f"Vocab: {vocab_size:,} | BOS={bos_id} | 100% ZERO-BP FlyBrainLM v5.0-BPE "
        f"(H={H_DIM}, L={L_LAYERS}, MLPs={MLP_WIDTHS}, W={WIN_SCHED}, "
        f"fhead={int(FUSED_HEAD)}, pqkv={int(PACK_QKV)}, pkinj={int(PK_INJECT)}, "
        f"mbgate={int(MB_GATE)}, gamemb={int(GAM_EMB)}, x0={int(X0_SKIP)}, async={int(ASYNC_LOADER)}, crit={int(CRIT_PERIOD)}, seed={SEED})"
    )

    model = FlyBrainLMv5BPE(
        vocab_size, bos_id, device, H=H_DIM, L=L_LAYERS, mlp_widths=MLP_WIDTHS,
        max_batch=max(DEVICE_BATCH_SIZE, 16), seed=SEED, win_schedule=WIN_SCHED,
        cross_stdp=CROSS_STDP, fused_head=FUSED_HEAD, pack_qkv=PACK_QKV,
        pk_inject=PK_INJECT, mb_gate=MB_GATE, claw_in_credit=CLAW_IN_CRED,
        x0_skip=X0_SKIP, gam_emb=GAM_EMB, head_chunk=HEAD_CHUNK,
    )
    fwd_p, mb_syn = model.param_summary()
    print(f"Forward cortical params: {fwd_p/1e6:.2f}M | Sparse MB synapses: {mb_syn/1e6:.1f}M | Bouton buckets: 8.39M")

    tokens_per_mb = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_mb
    assert grad_accum_steps >= 1
    print(f"Time budget: {BUDGET_SEC:.0f}s | Batch: {TOTAL_BATCH_SIZE:,} ({grad_accum_steps} x {tokens_per_mb:,})")

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    copy_stream = torch.cuda.Stream(device=device)
    ring_sz = grad_accum_steps + 2
    _ring_x = torch.empty((ring_sz, DEVICE_BATCH_SIZE, MAX_SEQ_LEN), dtype=torch.long, device=device)
    _ring_y = torch.empty((ring_sz, DEVICE_BATCH_SIZE, MAX_SEQ_LEN), dtype=torch.long, device=device)
    _ring_slot = 0
    _copy_ev = torch.cuda.Event()
    _copy_ev.record(copy_stream)

    def prefetch_next_batch():
        """Overlap CPU dataloader + H2D copy safely (never overwrites prepare.py's reused pinned buffer!)."""
        nonlocal _ring_slot
        slot = _ring_slot
        _ring_slot = (_ring_slot + 1) % ring_sz
        # Wait only for the previous H2D copy of prepare.py's reused CPU buffer to finish!
        _copy_ev.synchronize()
        with torch.cuda.stream(copy_stream):
            bx, by, ep = next(train_loader)
            _ring_x[slot].copy_(bx, non_blocking=True)
            _ring_y[slot].copy_(by, non_blocking=True)
            _copy_ev.record(copy_stream)
        if not ASYNC_LOADER:
            _copy_ev.synchronize()
        return _ring_x[slot], _ring_y[slot], ep

    x, y, epoch = prefetch_next_batch()
    smooth_loss = 0.0
    total_training_time = 0.0
    step = 0
    smoke_steps = int(os.environ.get("FB_SMOKE_STEPS", "0"))
    phase_dts = {0: [], 1: [], 2: []}

    while True:
        torch.cuda.synchronize()
        t0 = time.time()
        progress = min(total_training_time / BUDGET_SEC, 1.0)
        lrm = 1.0 if progress < (1.0 - WARMDOWN_RATIO) else max((1.0 - progress) / WARMDOWN_RATIO, FINAL_LR_FRAC)

        active_start = 0
        if CRIT_PERIOD:
            if progress >= CRIT2:
                active_start = 2
            elif progress >= CRIT1:
                active_start = 1

        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        if grad_accum_steps == 1:
            torch.cuda.current_stream().wait_event(_copy_ev)
            loss_t = model.forward_and_learn(
                x, y, learn=True, mb_lr=MB_LR * lrm, accum_div=1.0,
                active_start_layer=active_start, reduction="mean",
            )
            step_loss_t = loss_t
            model.step_local_optimizer(
                lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.25),
                muon_lr=MUON_LR * lrm, active_start_layer=active_start,
            )
            # While GPU executes forward_and_learn + optimizer, CPU prepares & copies NEXT batch!
            x, y, epoch = prefetch_next_batch()
        else:
            for _ in range(grad_accum_steps):
                torch.cuda.current_stream().wait_event(_copy_ev)
                loss_t = model.forward_and_learn(
                    x, y, learn=True, mb_lr=MB_LR * lrm, accum_div=float(grad_accum_steps),
                    active_start_layer=active_start, reduction="mean",
                )
                step_loss_t = step_loss_t + loss_t / float(grad_accum_steps)
                x, y, epoch = prefetch_next_batch()
            model.step_local_optimizer(
                lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.25),
                muon_lr=MUON_LR * lrm, active_start_layer=active_start,
            )

        torch.cuda.synchronize()
        dt = time.time() - t0
        step_loss = float(step_loss_t.item())
        if step > 5:
            total_training_time += dt
            phase_dts[active_start].append(dt * 1000.0)

        ema_beta = 0.9
        smooth_loss = ema_beta * smooth_loss + (1.0 - ema_beta) * step_loss
        deb_loss = smooth_loss / (1.0 - ema_beta ** (step + 1))
        tok_s = int(TOTAL_BATCH_SIZE / max(dt, 1e-6))
        rem = max(0.0, BUDGET_SEC - total_training_time)
        line = (
            f"step {step:05d} ({100*progress:.1f}%) | loss: {deb_loss:.6f} | lrm: {lrm:.2f} | "
            f"actL:{active_start}..{L_LAYERS-1} | dt: {dt*1000:.1f}ms | tok/sec: {tok_s:,} | epoch: {epoch} | rem: {rem:.0f}s"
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
    ct = float(F.cosine_similarity(model.Bu[-1].flatten(), model.wu[-1].T.flatten(), dim=0))
    c0 = float(F.cosine_similarity(model.Bu[0].flatten(), model.wu[0].T.flatten(), dim=0))
    extra_c = ""
    if model.pk_inject:
        cpki = float(F.cosine_similarity(model.B_pk_in.flatten(), model.w_pk_in.T.flatten(), dim=0))
        extra_c += f", B_pk_in={cpki:.4f}"
    if model.x0_skip:
        extra_c += f", x0_l={[round(float(v), 3) for v in model.x0_lambdas.tolist()]}"
    print(f"Kolen-Pollack reciprocal alignment (ZERO weight transport): Bout={co:.4f}, B_top={ct:.4f}, B_0={c0:.4f}{extra_c}")

    for ph, dts in phase_dts.items():
        if dts:
            sd = sorted(dts)
            med = sd[len(sd) // 2]
            print(f"  Phase actL={ph}..{L_LAYERS-1}: n={len(sd)} steps | median_dt={med:.2f}ms | {int(TOTAL_BATCH_SIZE / (med / 1000.0)):,} tok/s")

    model.eval()
    fast_val = os.environ.get("FB_FAST_VAL", "0") == "1"
    if smoke_steps > 0:
        xc = x[:1].clone(); yc = y[:1].clone()
        l1 = model.forward(xc, yc, reduction="none")
        xc2 = xc.clone(); xc2[0, 500:] = (xc2[0, 500:] + 137) % vocab_size
        l2 = model.forward(xc2, yc, reduction="none")
        max_leak = float((l1[0, :500] - l2[0, :500]).abs().max().item())
        print(f"Diagnostics: strict_causality_max_diff={max_leak:.2e}")
        val_bpb = float("nan")
    elif fast_val:
        val_loader = make_dataloader(tokenizer, min(DEVICE_BATCH_SIZE, 8), MAX_SEQ_LEN, "val")
        tb = get_token_bytes(device=device)
        tot_nats = 0.0; tot_bytes = 0
        for _ in range(16):
            vx, vy, _ = next(val_loader)
            with autocast_ctx:
                ls = model.forward(vx, vy, reduction="none").view(-1)
            nb = tb[vy.view(-1)]
            m = nb > 0
            tot_nats += float((ls * m).sum().item())
            tot_bytes += int(nb[m].sum().item())
        val_bpb = tot_nats / (math.log(2.0) * tot_bytes)
    else:
        with autocast_ctx:
            val_bpb = evaluate_bpb(model, tokenizer, min(DEVICE_BATCH_SIZE, 8))

    if RUN_TUTORIAL and smoke_steps == 0:
        run_tutorial_schema_benchmark(model, tokenizer, device)

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {time.time() - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {fwd_p / 1e6:.1f}")


if __name__ == "__main__":
    main()
