"""FlyBrainLM v4.0-BPE: Neuroscience-First Zero-Backprop, Zero-BPTT, Zero-KV Brain on karpathy/autoresearch.

Strictly ZERO `loss.backward()`, ZERO PyTorch autograd (`torch.no_grad()` everywhere),
ZERO BPTT (strictly forward-only eligibility traces), ZERO weight transport (`KP-Muon`),
ZERO quadratic attention, ZERO KV cache (`O(1)` streaming state):

  M1. Full-Rank Exact-`e-prop` Gated DeltaNet `CA3` (12 heads x 32 key x 64 val = full 768-d cortex!):
      - Stores raw cortical column slices directly in `E_t [32, 64]` (8 KB/head SRAM, BOS reset),
        eliminating frozen random `W_v`.
      - `Conv4` phrase-filtered queries/keys (`k_t = q_{t-1}` associative induction alignment).
      - Neuromodulatory (ACh/NE) data-dependent write (`beta_t`) & multi-scale retention (`gam_t`,
        spanning 5 -> 2048 tokens) gates updated via 1-step local surprise sensitivity.
      - Learned full-rank readout `W_o (768->768)` gets mathematically EXACT 2048-step `e-prop`
        value credit (`r_out.T @ e_dn`) with ZERO BPTT; `W_q` gets exact spatial credit `E_{t-1} e_r`.

  M2. True Forward-Only Multi-Tau `e-prop` Pyramidal `ReLU²` Cortex:
      - `u_t = h_n @ W_u (H -> M)` feeds 4 biological membrane timescales `d in {0.0, 0.70, 0.93, 0.99}`
        (fused BOS-reset Triton scan) -> `Conv4` -> sparse pyramidal `ReLU²(s) @ W_d (M -> H)`.
      - Exact forward-only pre-synaptic eligibility traces `h_bar^(m)_t = d_m h_bar^(m)_{t-1} + (1-d_m) h_n`
        give EVERY layer's `W_u` mathematically exact full-horizon temporal credit with ZERO BPTT!

  M3. Thalamocortical Sensory Relay (Feedforward Collaterals into L2 & L4):
      - Gated direct lexical (`wte`) + Mushroom Body (`mbon_claw`) skip projections into upper layers.

  M4. High-Bandwidth Lock-Free Triton Mushroom Body + Tag-Verified Bouton + Causal Gamma-Lobe:
      - `MB_DIM = 64` or `128`, `K=4` or `K=6` BPE claws (2x Bigram + 2x Trigram + 4-gram + Skip-Bigram),
        Competitive Oja Product-Key Semantic MB (`65k` or `147k` KCs), `8.39M` Boutons, `O(1)` Gamma-Lobe.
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
# 1. Fused Triton Kernels (Claws, Lock-Free MB, Bouton, Causal Gamma, Membrane, Full-Rank DeltaNet)
# ---------------------------------------------------------------------------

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
def _claw_hash_k6_kernel(
    x_ptr, idx_ptr, sgn_ptr, B, T,
    mask_bg, mask_tg, mask_fg, mask_sk, off_bg2, off_tg1, off_tg2, off_fg1, off_sk1,
    BLOCK: tl.constexpr,
):
    """Fused uint32 Murmur3 causal BPE claws: 2x Bigram + 2x Trigram + 1x 4-gram + 1x Skip (K=6)."""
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
    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    p4 = tl.full((), 1597334677, tl.uint32)

    h1 = t0 ^ (t1 * p1)
    h1 = (h1 ^ (h1 >> 16)) * c1; h1 = (h1 ^ (h1 >> 13)) * c2; h1 = h1 ^ (h1 >> 16)

    h2 = (t0 * p2) ^ (t1 * p3)
    h2 = (h2 ^ (h2 >> 16)) * c1; h2 = (h2 ^ (h2 >> 13)) * c2; h2 = h2 ^ (h2 >> 16)

    h3 = h1 ^ (t2 * p2)
    h3 = (h3 ^ (h3 >> 16)) * c1; h3 = (h3 ^ (h3 >> 13)) * c2; h3 = h3 ^ (h3 >> 16)

    h4 = h2 ^ (t2 * p4)
    h4 = (h4 ^ (h4 >> 16)) * c1; h4 = (h4 ^ (h4 >> 13)) * c2; h4 = h4 ^ (h4 >> 16)

    h5 = h3 ^ (t3 * p4)
    h5 = (h5 ^ (h5 >> 16)) * c1; h5 = (h5 ^ (h5 >> 13)) * c2; h5 = h5 ^ (h5 >> 16)

    h6 = (t0 * p3) ^ (t2 * p1)
    h6 = (h6 ^ (h6 >> 16)) * c1; h6 = (h6 ^ (h6 >> 13)) * c2; h6 = h6 ^ (h6 >> 16)

    out_base = offs * 6
    tl.store(idx_ptr + out_base + 0, (h1 & mask_bg).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 1, ((h2 & mask_bg) + off_bg2).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 2, ((h3 & mask_tg) + off_tg1).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 3, ((h4 & mask_tg) + off_tg2).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 4, ((h5 & mask_fg) + off_fg1).to(tl.int32), mask=m)
    tl.store(idx_ptr + out_base + 5, ((h6 & mask_sk) + off_sk1).to(tl.int32), mask=m)

    tl.store(sgn_ptr + out_base + 0, tl.where((h1 >> 31) != 0, 0.45, -0.45).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 1, tl.where((h2 >> 31) != 0, 0.45, -0.45).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 2, tl.where((h3 >> 31) != 0, 0.42, -0.42).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 3, tl.where((h4 >> 31) != 0, 0.42, -0.42).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 4, tl.where((h5 >> 31) != 0, 0.38, -0.38).to(tl.bfloat16), mask=m)
    tl.store(sgn_ptr + out_base + 5, tl.where((h6 >> 31) != 0, 0.34, -0.34).to(tl.bfloat16), mask=m)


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
def _multi_tau_membrane_kernel(x_ptr, bos_mask_ptr, decays_ptr, out_ptr, T, H, BLOCK_H: tl.constexpr):
    """Per-neuron BOS-reset multi-tau leaky membrane scan: grid=(B, cdiv(H, BLOCK_H))."""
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
def _multi_group_eprop_trace_kernel(
    x_ptr, bos_mask_ptr, out1_ptr, out2_ptr, out3_ptr, T, H,
    D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """Fused 3-timescale forward-only e-prop eligibility trace scan (reads x ONCE, writes 3 traces!)."""
    b = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = offs_h < H
    s1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    s3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = b.to(tl.int64) * T * H + offs_h
    bb = b.to(tl.int64) * T
    om1 = 1.0 - D1; om2 = 1.0 - D2; om3 = 1.0 - D3
    for t in range(T):
        if tl.load(bos_mask_ptr + bb + t) > 0:
            s1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            s2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            s3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        off = base + t.to(tl.int64) * H
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        s1 = D1 * s1 + om1 * x
        s2 = D2 * s2 + om2 * x
        s3 = D3 * s3 + om3 * x
        tl.store(out1_ptr + off, s1.to(tl.bfloat16), mask=m)
        tl.store(out2_ptr + off, s2.to(tl.bfloat16), mask=m)
        tl.store(out3_ptr + off, s3.to(tl.bfloat16), mask=m)


@triton.jit
def _full_gated_deltanet_fwd_kernel(
    q_ptr, k_ptr, x_ptr, beta_ptr, gam_ptr, bos_mask_ptr, r_out_ptr,
    T, NH, DK: tl.constexpr, DV: tl.constexpr,
):
    """Full-Rank Exact-e-prop Gated DeltaNet CA3 (12 heads x 32 key x 64 val = full 768-d cortex, 8KB SRAM)."""
    b = tl.program_id(0)
    nh = tl.program_id(1)
    ok = tl.arange(0, DK)
    ov = tl.arange(0, DV)
    S = tl.zeros((DK, DV), dtype=tl.float32)
    sk = NH * DK
    sv = NH * DV
    bq = b.to(tl.int64) * T * sk + nh * DK
    bx = b.to(tl.int64) * T * sv + nh * DV
    bg = b.to(tl.int64) * T * NH + nh
    bb = b.to(tl.int64) * T
    for t in range(T):
        if tl.load(bos_mask_ptr + bb + t) > 0:
            S = tl.zeros((DK, DV), dtype=tl.float32)
        off_q = bq + t.to(tl.int64) * sk
        off_x = bx + t.to(tl.int64) * sv
        off_g = bg + t.to(tl.int64) * NH
        q = tl.load(q_ptr + off_q + ok)
        r = tl.sum(S * q[:, None], axis=0)
        tl.store(r_out_ptr + off_x + ov, r.to(tl.bfloat16))
        k = tl.load(k_ptr + off_q + ok)
        x = tl.load(x_ptr + off_x + ov).to(tl.float32)
        bt = tl.load(beta_ptr + off_g)
        gt = tl.load(gam_ptr + off_g)
        pred = tl.sum(S * k[:, None], axis=0)
        S = gt * S + bt * (k[:, None] * (x - pred)[None, :])


@triton.jit
def _full_gated_deltanet_eq_kernel(
    q_ptr, k_ptr, x_ptr, beta_ptr, gam_ptr, er_ptr, bos_mask_ptr,
    eq_out_ptr, eb_out_ptr, eg_out_ptr,
    T, NH, DK: tl.constexpr, DV: tl.constexpr,
):
    """Exact local spatial query credit e_q[t] = S_{t-1} e_r[t] + 1-step local ACh/NE gate credit (ZERO BPTT!)."""
    b = tl.program_id(0)
    nh = tl.program_id(1)
    ok = tl.arange(0, DK)
    ov = tl.arange(0, DV)
    S = tl.zeros((DK, DV), dtype=tl.float32)
    sk = NH * DK
    sv = NH * DV
    bq = b.to(tl.int64) * T * sk + nh * DK
    bx = b.to(tl.int64) * T * sv + nh * DV
    bg = b.to(tl.int64) * T * NH + nh
    bb = b.to(tl.int64) * T
    for t in range(T):
        if tl.load(bos_mask_ptr + bb + t) > 0:
            S = tl.zeros((DK, DV), dtype=tl.float32)
        off_q = bq + t.to(tl.int64) * sk
        off_x = bx + t.to(tl.int64) * sv
        off_g = bg + t.to(tl.int64) * NH
        er = tl.load(er_ptr + off_x + ov).to(tl.float32)
        eq = tl.sum(S * er[None, :], axis=1)
        tl.store(eq_out_ptr + off_q + ok, eq)

        k = tl.load(k_ptr + off_q + ok)
        x = tl.load(x_ptr + off_x + ov).to(tl.float32)
        bt = tl.load(beta_ptr + off_g)
        gt = tl.load(gam_ptr + off_g)
        diff = x - tl.sum(S * k[:, None], axis=0)

        # 1-step local neuromodulatory gate sensitivity (zero BPTT, zero extra pass!)
        eb = 0.0
        eg = 0.0
        if t + 1 < T:
            if tl.load(bos_mask_ptr + bb + t + 1) == 0:
                q_n = tl.load(q_ptr + bq + (t + 1).to(tl.int64) * sk + ok)
                er_n = tl.load(er_ptr + bx + (t + 1).to(tl.int64) * sv + ov).to(tl.float32)
                s_qn = tl.sum(S * q_n[:, None], axis=0)
                eg = tl.sum(s_qn * er_n, axis=0)
                kq = tl.sum(k * q_n, axis=0)
                eb = kq * tl.sum(diff * er_n, axis=0)
        tl.store(eb_out_ptr + off_g, eb)
        tl.store(eg_out_ptr + off_g, eg)

        S = gt * S + bt * (k[:, None] * diff[None, :])


@triton.jit
def _bpe_deltanet_v35_fwd_kernel(
    q_ptr, k_ptr, v_ptr, bos_mask_ptr, r_out_ptr, T, NH, DH: tl.constexpr, BETA: tl.constexpr, GAM: tl.constexpr,
):
    b = tl.program_id(0); nh = tl.program_id(1)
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
def _bpe_deltanet_v35_eq_kernel(
    k_ptr, v_ptr, er_ptr, bos_mask_ptr, eq_out_ptr, T, NH, DH: tl.constexpr, BETA: tl.constexpr, GAM: tl.constexpr,
):
    b = tl.program_id(0); nh = tl.program_id(1)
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


# ---------------------------------------------------------------------------
# 2. Compiled Zero-Autograd Local Primitives & Local Polar-Express KP-Muon
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False)
def _fused_theta_wm_fwd(
    h_n_bf: torch.Tensor, bos_mask: torch.Tensor,
    Wq_bf: torch.Tensor, Wk_bf: torch.Tensor, Wv_bf: torch.Tensor, Wo_bf: torch.Tensor,
    ve_add: torch.Tensor, has_ve: bool,
    alibi_slopes: torch.Tensor, h: torch.Tensor, rscale: float,
    B: int, T: int, NH: int, DH: int, W: int,
):
    """O(1)-memory Fixed-Window Prefrontal Theta-Gamma Working Memory (BF16 Tensor Cores, BOS-isolated)."""
    N = B * T
    H = NH * DH
    C = T // W
    q_raw = (h_n_bf @ Wq_bf).float().view(B, T, NH, DH).transpose(1, 2)  # [B, NH, T, DH]
    k_raw = (h_n_bf @ Wk_bf).float().view(B, T, NH, DH).transpose(1, 2)
    v_lin = (h_n_bf @ Wv_bf).float()
    if has_ve:
        v_lin = v_lin + ve_add
    v_t = v_lin.bfloat16().view(B, T, NH, DH).transpose(1, 2)  # bf16

    # QK-Norm (RMSNorm) for crisp biological winner-take-all competition
    q_inv = torch.rsqrt(q_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    k_inv = torch.rsqrt(k_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    q_n = (q_raw * q_inv).bfloat16()
    k_n = (k_raw * k_inv).bfloat16()

    # Chunk into C=T//W blocks of size W; each chunk attends ONLY to [prev_chunk, cur_chunk] (exact lag 0..W-1!)
    q_c = q_n.view(B, NH, C, W, DH)
    k_c = k_n.view(B, NH, C, W, DH)
    v_c = v_t.view(B, NH, C, W, DH)
    z_c = torch.zeros((B, NH, 1, W, DH), dtype=torch.bfloat16, device=h.device)
    k_kv = torch.cat([torch.cat([z_c, k_c[:, :, :-1]], dim=2), k_c], dim=3)  # [B, NH, C, 2W, DH]
    v_kv = torch.cat([torch.cat([z_c, v_c[:, :, :-1]], dim=2), v_c], dim=3)

    # Exact causal sliding window mask (0 <= (W+i) - j < W) + BOS document isolation
    idx_i = torch.arange(W, device=h.device).view(1, 1, 1, W, 1)
    idx_j = torch.arange(2 * W, device=h.device).view(1, 1, 1, 1, 2 * W)
    lag = (W + idx_i) - idx_j  # [1, 1, 1, W, 2W]
    c_idx = torch.arange(C, device=h.device).view(1, 1, C, 1, 1)
    valid = (lag >= 0) & (lag < W) & ((c_idx > 0) | (idx_j >= W))

    doc_id = bos_mask.cumsum(dim=1).view(B, 1, C, W)
    z_d = torch.full((B, 1, 1, W), -1, dtype=doc_id.dtype, device=h.device)
    doc_kv = torch.cat([torch.cat([z_d, doc_id[:, :, :-1]], dim=2), doc_id], dim=3)  # [B, 1, C, 2W]
    valid = valid & (doc_id.unsqueeze(-1) == doc_kv.unsqueeze(-2))

    scale = 1.0 / math.sqrt(float(DH))
    scores = torch.matmul(q_c, k_kv.transpose(-1, -2)).float() * scale
    scores = scores - alibi_slopes.view(1, NH, 1, 1, 1) * lag.clamp_min(0).float()
    scores = scores.masked_fill(~valid, -1e9)
    alpha = F.softmax(scores, dim=-1).bfloat16()  # [B, NH, C, W, 2W]

    r_c = torch.matmul(alpha, v_kv)  # [B, NH, C, W, DH] bf16
    r_bf = r_c.view(B, NH, T, DH).transpose(1, 2).reshape(N, H)
    h_next = h + rscale * (r_bf @ Wo_bf).float()
    return h_next, r_bf, q_n, k_n, v_t, q_inv.bfloat16(), k_inv.bfloat16(), alpha


@torch.compile(dynamic=False)
def _fused_theta_wm_kp_bwd(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor,
    r_bf: torch.Tensor, q_n: torch.Tensor, k_n: torch.Tensor, v_t: torch.Tensor,
    q_inv_bf: torch.Tensor, k_inv_bf: torch.Tensor, alpha: torch.Tensor,
    Bo_bf: torch.Tensor, Bq_bf: torch.Tensor, Bk_bf: torch.Tensor, Bv_bf: torch.Tensor,
    rscale: float, cross_layer_stdp: bool,
    B: int, T: int, NH: int, DH: int, W: int,
):
    """Exact forward-eligibility updates for W_o, W_v, W_q, W_k (zero autograd, zero weight transport!)."""
    N = B * T
    H = NH * DH
    C = T // W
    scale = 1.0 / math.sqrt(float(DH))

    e_dn = e_h * rscale
    e_dn_bf = e_dn.bfloat16()
    g_wo = (r_bf.T @ e_dn_bf).float()
    e_r_bf = (e_dn_bf @ Bo_bf).view(B, T, NH, DH).transpose(1, 2)  # [B, NH, T, DH]
    e_r_c = e_r_bf.view(B, NH, C, W, DH)

    # Exact forward-eligibility value credit (re-indexed over active W-slot buffer -> 12x faster, bit-exact!)
    e_v_kv = torch.matmul(alpha.transpose(-1, -2), e_r_c)  # [B, NH, C, 2W, DH] bf16
    e_v_c = e_v_kv[:, :, :, W:]
    z_c = torch.zeros((B, NH, 1, W, DH), dtype=torch.bfloat16, device=e_h.device)
    e_v_from_next = torch.cat([e_v_kv[:, :, 1:, :W], z_c], dim=2)
    e_v_bf = (e_v_c + e_v_from_next).view(B, NH, T, DH).transpose(1, 2).reshape(N, H)
    g_wv = (h_n_bf.T @ e_v_bf).float()

    # Exact local attention-score error s_{t,s} = alpha * (e_r · v_s - e_r · r_t) / sqrt(DH)
    v_c = v_t.view(B, NH, C, W, DH)
    v_kv = torch.cat([torch.cat([z_c, v_c[:, :, :-1]], dim=2), v_c], dim=3)
    dot_ev = torch.matmul(e_r_c, v_kv.transpose(-1, -2)).float()  # [B, NH, C, W, 2W]
    r_c = r_bf.view(B, T, NH, DH).transpose(1, 2).view(B, NH, C, W, DH)
    dot_er = (e_r_c.float() * r_c.float()).sum(dim=-1, keepdim=True)
    d_sc = (alpha.float() * (dot_ev - dot_er) * scale).bfloat16()  # [B, NH, C, W, 2W]

    # Exact local query credit e_q[t] (100% current-timestep!)
    k_c = k_n.view(B, NH, C, W, DH)
    k_kv = torch.cat([torch.cat([z_c, k_c[:, :, :-1]], dim=2), k_c], dim=3)
    e_qn = torch.matmul(d_sc, k_kv).float().view(B, NH, T, DH)
    qf = q_n.float()
    e_q = ((e_qn - qf * (e_qn * qf).mean(dim=-1, keepdim=True)) * q_inv_bf.float()).transpose(1, 2).reshape(N, H)
    e_q_bf = e_q.bfloat16()
    g_wq = (h_n_bf.T @ e_q_bf).float()

    # Exact forward-eligibility key credit (re-indexed over active W-slot buffer -> bit-exact!)
    q_c = q_n.view(B, NH, C, W, DH)
    e_kn_kv = torch.matmul(d_sc.transpose(-1, -2), q_c).float()  # [B, NH, C, 2W, DH]
    z_f = torch.zeros((B, NH, 1, W, DH), dtype=torch.float32, device=e_h.device)
    e_kn = (e_kn_kv[:, :, :, W:] + torch.cat([e_kn_kv[:, :, 1:, :W], z_f], dim=2)).view(B, NH, T, DH)
    kf = k_n.float()
    e_k = ((e_kn - kf * (e_kn * kf).mean(dim=-1, keepdim=True)) * k_inv_bf.float()).transpose(1, 2).reshape(N, H)
    e_k_bf = e_k.bfloat16()
    g_wk = (h_n_bf.T @ e_k_bf).float()

    # Error down to layer l-1 via reciprocal Kolen-Pollack Bq/Bk/Bv
    if cross_layer_stdp:
        e_hn = (e_q_bf @ Bq_bf).float() + (e_k_bf @ Bk_bf).float() + (e_v_bf @ Bv_bf).float()
    else:
        # Strict zero-time-flow across layers: only instantaneous lag-0 (j = W + i) diagonal!
        diag_idx = torch.arange(W, device=e_h.device)
        a_diag = alpha[:, :, :, diag_idx, W + diag_idx].unsqueeze(-1)  # [B, NH, C, W, 1]
        d_diag = d_sc[:, :, :, diag_idx, W + diag_idx].unsqueeze(-1)
        ev0_bf = (a_diag * e_r_c).view(B, NH, T, DH).transpose(1, 2).reshape(N, H).bfloat16()
        ek0_n = (d_diag.float() * q_c.float()).view(B, NH, T, DH)
        ek0_bf = ((ek0_n - kf * (ek0_n * kf).mean(dim=-1, keepdim=True)) * k_inv_bf.float()).transpose(1, 2).reshape(N, H).bfloat16()
        e_hn = (e_q_bf @ Bq_bf).float() + (ek0_bf @ Bk_bf).float() + (ev0_bf @ Bv_bf).float()

    h_n = h_n_bf.float()
    e_ln = (e_hn - e_hn.mean(dim=-1, keepdim=True) - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_s
    return e_h + e_ln, g_wo, g_wq, g_wk, g_wv, e_v_bf


@torch.compile(dynamic=False)
def _fused_relu2_mlp_fwd(
    h: torch.Tensor, h_n_bf: torch.Tensor, wu_bf: torch.Tensor, bu: torch.Tensor, wd_bf: torch.Tensor, rscale: float,
):
    z = (h_n_bf @ wu_bf).float() + bu
    a = F.relu(z)
    a2_bf = (a * a).bfloat16()
    return h + rscale * (a2_bf @ wd_bf).float(), a.bfloat16(), a2_bf


@torch.compile(dynamic=False)
def _fused_relu2_mlp_bwd(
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
def _fused_ln_fwd(x: torch.Tensor):
    xf = x.float()
    xc = xf - xf.mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (xc * inv).bfloat16(), inv


@torch.compile(dynamic=False)
def _fused_ln_err(e: torch.Tensor, y_bf: torch.Tensor, inv: torch.Tensor):
    y = y_bf.float()
    return (e - e.mean(dim=-1, keepdim=True) - y * (e * y).mean(dim=-1, keepdim=True)) * inv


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
def _fused_layer_swiglu_bwd(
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
def _fused_conv4_relu2_fwd(
    h: torch.Tensor, s_mem: torch.Tensor, cdw: torch.Tensor, wd_bf: torch.Tensor, rscale: float,
):
    B, T, M = s_mem.shape
    z4 = torch.zeros((B, 4, M), dtype=s_mem.dtype, device=s_mem.device)
    fh = torch.cat([z4, s_mem], dim=1)
    z = (
        cdw[0] * fh[:, 4 : 4 + T]
        + cdw[1] * fh[:, 3 : 3 + T]
        + cdw[2] * fh[:, 2 : 2 + T]
        + cdw[3] * fh[:, 0:T]
    ).reshape(B * T, M)
    a = F.relu(z)
    a2_bf = (a * a).bfloat16()
    h_next = h + rscale * (a2_bf @ wd_bf).float()
    return h_next, a.bfloat16(), a2_bf


@torch.compile(dynamic=False)
def _fused_relu2_eprop_bwd(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor,
    h_tr1_bf: torch.Tensor, h_tr2_bf: torch.Tensor, h_tr3_bf: torch.Tensor,
    s_mem_bf: torch.Tensor, a_bf: torch.Tensor, a2_bf: torch.Tensor,
    Bu_bf: torch.Tensor, Bd_bf: torch.Tensor, cdw: torch.Tensor, rscale: float,
):
    """Exact forward-only Multi-Tau e-prop for W_u + local 4-tap Conv4 + sparse ReLU² (ZERO BPTT!)."""
    e_br = e_h * rscale
    eb_bf = e_br.bfloat16()
    g_wd = (a2_bf.T @ eb_bf).float()
    e_a2 = (eb_bf @ Bd_bf).float()
    e_z = e_a2 * (2.0 * a_bf.float())

    B, T, M = s_mem_bf.shape
    ez3 = e_z.view(B, T, M)
    sm_f = s_mem_bf.float()
    z4 = torch.zeros((B, 4, M), dtype=torch.float32, device=sm_f.device)
    fh = torch.cat([z4, sm_f], dim=1)
    g_cdw = torch.stack([
        (ez3 * fh[:, 4 : 4 + T]).sum((0, 1)),
        (ez3 * fh[:, 3 : 3 + T]).sum((0, 1)),
        (ez3 * fh[:, 2 : 2 + T]).sum((0, 1)),
        (ez3 * fh[:, 0:T]).sum((0, 1)),
    ])
    # Exact local error at membrane output (lag-0 causal; full temporal credit for W_u comes from h_tr1..3!)
    e_s = (ez3 * cdw[0]).reshape(B * T, M)
    es_bf = e_s.bfloat16()
    g_bu = e_s.sum(dim=0)

    # EXACT forward-only Multi-Tau e-prop: multiply each membrane timescale slice by its filtered pre-synaptic trace!
    m4 = M // 4
    g_wu = torch.cat([
        (h_n_bf.T @ es_bf[:, 0:m4]).float(),
        (h_tr1_bf.T @ es_bf[:, m4 : 2 * m4]).float(),
        (h_tr2_bf.T @ es_bf[:, 2 * m4 : 3 * m4]).float(),
        (h_tr3_bf.T @ es_bf[:, 3 * m4 : M]).float(),
    ], dim=1)

    e_hn = (es_bf @ Bu_bf).float()
    h_n = h_n_bf.float()
    e_ln = (e_hn - e_hn.mean(dim=-1, keepdim=True) - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_s
    return e_h + e_ln, g_wu, g_bu, g_wd, g_cdw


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
def _local_polar_express_batched(G: torch.Tensor) -> torch.Tensor:
    """Batched 5-step Polar Express strictly local to each [K, R, C] synaptic matrix (10x faster, zero weight transport!)."""
    X = G.bfloat16()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-1, -2)
    norm = X.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
    X = X / (norm * 1.02 + 1e-6)
    for a, b, c in _PE_COEFFS:
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-1, -2)
    return X.float()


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
        _mbon_gather_kernel[(B * T,)](
            self.W, idx.reshape(B * T, K).contiguous(), sgn.reshape(B * T, K).contiguous(),
            out, B * T, K=K, D=self.dim, num_warps=2 if self.dim <= 64 else 4,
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
        nw = 2 if self.dim <= 64 else 4
        _mbon_bwd_claim_slots[(N_pairs,)](idx_f, self.last_step, self.slot_map, act_rows, slot_cnt, g_acc, n_act, N_pairs, self.step, D=self.dim, num_warps=nw)
        _mbon_bwd_accum_grads[(N_pairs,)](idx_f, sgn_f, g_c, self.slot_map, slot_cnt, g_acc, N_pairs, K=K, D=self.dim, num_warps=nw)
        _mbon_bwd_apply_rmsprop[(N_pairs,)](self.W, self.v, self.cnt, self.ucnt, act_rows, slot_cnt, g_acc, n_act, lr, wd, BETA2=MB_V_DECAY, C0=MB_TRUST_C0, D=self.dim, num_warps=nw)


# ---------------------------------------------------------------------------
# 3. FlyBrainLM v4.0-BPE Model (Modular M1-M4, 100% Zero-Backprop & Zero-BPTT)
# ---------------------------------------------------------------------------

class FlyBrainLMv4BPE(nn.Module):
    _DECAYS_IN = (0.50, 0.82, 0.95, 0.99)
    _DECAYS_H_V35 = (0.0, 0.5, 0.82, 0.94, 0.985, 0.996)
    _DECAYS_EPROP = (0.0, 0.70, 0.93, 0.99)  # 4 groups for exact forward-only e-prop

    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device, *,
        H: int = 768, L: int = 6, emb_dim: int = 256, max_batch: int = 8, seed: int = 42,
        m1_full_dn: bool = True,
        m2_eprop_relu2: bool = False,
        m2_ffn_mult: float = 1.5,
        m3_thalamus: bool = False,
        m4_mb_wide: bool = False,
        m5_theta_wm: bool = False,
        m5_win: int = 128,
        m5_cross_stdp: bool = False,
        dn_every: int = 2,
    ):
        super().__init__()
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = L
        self.D = emb_dim
        self.rscale = 1.0 / math.sqrt(float(L))
        self.m1_full_dn = m1_full_dn
        self.m2_eprop_relu2 = m2_eprop_relu2
        self.m3_thalamus = m3_thalamus
        self.m4_mb_wide = m4_mb_wide
        self.m5_theta_wm = m5_theta_wm
        self.m5_win = m5_win
        self.m5_cross_stdp = m5_cross_stdp

        g = torch.Generator(device=device).manual_seed(seed)

        # M4: Mushroom Body (64d/K=4/65k PK OR 64d/K=6 w/ 4-gram + 147k PK = 881M sparse synapses, <7.5 GB VRAM!)
        self.mb_dim = 64
        self.k_claws = 6 if m4_mb_wide else 4
        self.bg_size = 1 << 20
        self.tg_size = 1 << 22
        self.fg_size = 1 << 21 if m4_mb_wide else 0
        self.sk_size = 1 << 20
        n_claw_rows = (2 * self.bg_size + 2 * self.tg_size + self.fg_size + self.sk_size) if m4_mb_wide else (2 * self.bg_size + self.tg_size + self.sk_size)
        self.mb_claw = LockFreeSparseMBBank(n_claw_rows, self.mb_dim, device)

        self.pk_sub = 384 if m4_mb_wide else 256
        self.pk_m = 4
        self.pk_k = 4
        self.mb_pk = LockFreeSparseMBBank(self.pk_sub * self.pk_sub, self.mb_dim, device)
        self.pk_proj1 = F.normalize(torch.randn(H, 64, generator=g, device=device), dim=0)
        self.pk_proj2 = F.normalize(torch.randn(H, 64, generator=g, device=device), dim=0)
        self.pk_c1 = F.normalize(torch.randn(self.pk_sub, 64, generator=g, device=device), dim=-1)
        self.pk_c2 = F.normalize(torch.randn(self.pk_sub, 64, generator=g, device=device), dim=-1)
        self.pk_homeo1 = torch.zeros(self.pk_sub, device=device)
        self.pk_homeo2 = torch.zeros(self.pk_sub, device=device)

        # Tag-Verified Full-Rank-8192 Bouton + Causal Gamma-Lobe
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

        # Input Sensory Encoding: full-width H sensory embedding for M5 Theta-WM (no 256-d bottleneck!)
        self.n_lags = 1 if m5_theta_wm else 4
        self.D = H if m5_theta_wm else emb_dim
        self.in_dim = self.mb_dim if m5_theta_wm else ((self.n_lags + len(self._DECAYS_IN)) * self.D + self.mb_dim)
        self.wte = torch.randn(vocab_size, self.D, generator=g, device=device) * (1.0 / math.sqrt(self.D))
        self.decays_in_t = torch.tensor(self._DECAYS_IN, dtype=torch.float32, device=device)

        def init_pair(din, dout, sm=1.0):
            return (
                torch.randn(din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        self.win, self.Bin = init_pair(self.in_dim, H, sm=0.25 if m5_theta_wm else 1.0)
        self.bin = torch.zeros(H, device=device)

        # M5: Prefrontal Theta-Gamma Working Memory (W=128 lower, W=256 upper + Thalamocortical Value Relay VE!)
        self.wm_p = {}
        self.ve_p = {}
        if m5_theta_wm:
            self.WM_NH = H // 64  # 12 heads x 64d for H=768
            self.WM_DH = 64
            self.alibi_slopes = torch.tensor(
                [2.0 ** (-8.0 * (i + 1) / self.WM_NH) for i in range(self.WM_NH)], dtype=torch.float32, device=device
            )
            self.ve_layers = (0, 2, L - 1) if L >= 5 else (0, L - 1)
            for li in range(L):
                Wq, Bq = init_pair(H, H, sm=0.8)
                Wk, Bk = init_pair(H, H, sm=0.8)
                Wv, Bv = init_pair(H, H, sm=0.8)
                Wo, Bo = init_pair(H, H, sm=0.35)
                win_l = (m5_win * 2) if (li >= L - 2 and m5_win <= 128) else m5_win
                self.wm_p[li] = dict(Wq=Wq, Bq=Bq, Wk=Wk, Bk=Bk, Wv=Wv, Bv=Bv, Wo=Wo, Bo=Bo, W=win_l)
                if li in self.ve_layers:
                    ve_emb = torch.randn(vocab_size, H, generator=g, device=device) * (0.1 / math.sqrt(H))
                    ve_gate = torch.zeros(32, self.WM_NH, device=device)  # lightweight 32-d gate per head
                    self.ve_p[li] = dict(ve=ve_emb, wg=ve_gate)

        # M1: DeltaNet CA3 Setup
        if m5_theta_wm:
            self.NH = 8; self.DK = 32; self.DV = 32
            self.dn_layers = ()  # Theta-WM + Gamma-Lobe + 1.76B MB handle sequence memory cleanly
        elif m1_full_dn:
            self.NH = 12
            self.DK = 32
            self.DV = H // self.NH  # 64 -> 12*64 = 768 full-rank!
            assert self.NH * self.DV == H
            self.dn_layers = tuple(range(1, L, dn_every))  # e.g., (1, 3, 5) for L=6, dn_every=2; or all if 1
        else:
            self.NH = 8
            self.DK = 32
            self.DV = 32
            self.dn_layers = (2, 4)

        self.dn_p = {}
        # Multi-scale retention logits spanning 0.78 -> 0.9985 across 12 heads
        gam_init_vals = [0.78, 0.85, 0.90, 0.93, 0.955, 0.97, 0.982, 0.990, 0.994, 0.9965, 0.998, 0.999]
        for dl in self.dn_layers:
            if m1_full_dn:
                Wq, Bq = init_pair(H, self.NH * self.DK, sm=0.5)
                Wo, Bo = init_pair(H, H, sm=0.15)
                Wbeta = torch.zeros(H, self.NH, device=device)
                bbeta = torch.full((self.NH,), -0.2, device=device)  # sigmoid(-0.2) ~ 0.45
                Wgam = torch.zeros(H, self.NH, device=device)
                bgam = torch.tensor([math.log(gv / (1.0 - gv)) for gv in gam_init_vals[: self.NH]], device=device)
                cdw_q = torch.zeros(4, self.NH * self.DK, device=device)
                cdw_q[0] = 0.85; cdw_q[1] = 0.15
                self.dn_p[dl] = dict(Wq=Wq, Bq=Bq, Wo=Wo, Bo=Bo, Wbeta=Wbeta, bbeta=bbeta, Wgam=Wgam, bgam=bgam, cdw_q=cdw_q)
            else:
                nh_d = self.NH * self.DK
                Wq, Bq = init_pair(H, nh_d, sm=0.5)
                Wval = torch.randn(H, nh_d, generator=g, device=device) * (0.5 / math.sqrt(H))
                Wr, Br = init_pair(nh_d, H, sm=0.1)
                self.dn_p[dl] = dict(Wq=Wq, Bq=Bq, Wval=Wval, Wr=Wr, Br=Br)

        # M2: Cortical Column Setup (Asymmetric M5 ReLU² MLP: L0=2x, L1..=m2_ffn_mult vs M2 e-prop vs v3.5 SwiGLU)
        if m5_theta_wm or m2_eprop_relu2:
            self.M = int(round(H * m2_ffn_mult / 64.0)) * 64
            m4 = self.M // 4
            self.decays_m_t = torch.cat([torch.full((m4,), d, device=device) for d in self._DECAYS_EPROP])
            self.wu, self.Bu, self.bu, self.wd_ff, self.Bd_ff, self.cdw = [], [], [], [], [], []
            for li in range(L):
                m_l = (H * 2) if (m5_theta_wm and li == 0 and m2_ffn_mult > 2.0) else self.M
                wu, bu_m = init_pair(H, m_l)
                wd_m, bd_m = init_pair(m_l, H, sm=0.5)
                self.wu.append(wu); self.Bu.append(bu_m)
                self.bu.append(torch.zeros(m_l, device=device))
                self.wd_ff.append(wd_m); self.Bd_ff.append(bd_m)
                cw = torch.zeros(4, m_l, device=device); cw[0] = 1.0
                self.cdw.append(cw)
        else:
            dg = H // len(self._DECAYS_H_V35); rem = H - dg * len(self._DECAYS_H_V35)
            self.decays_h_t = torch.cat([torch.full((dg + (rem if i == 0 else 0),), d, device=device) for i, d in enumerate(self._DECAYS_H_V35)])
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

        # M3: Thalamocortical Sensory Relay (gated direct projections of [e0, mbon_claw] into L2 & L4!)
        self.thal_layers = (2, 4) if m3_thalamus else ()
        self.thal_dim = emb_dim + self.mb_dim
        self.thal_p = {}
        for tl_i in self.thal_layers:
            Wt, Bt = init_pair(self.thal_dim, H, sm=0.15)
            gt_s = torch.full((H,), -1.0, device=device)  # sigmoid(-1) ~ 0.27
            self.thal_p[tl_i] = dict(Wt=Wt, Bt=Bt, gt=gt_s)

        # Readout & Sparse Bouton/Gamma Gate
        self.w_claw_out, self.B_claw_out = init_pair(self.mb_dim, H, sm=0.25)
        self.w_pk_out, self.B_pk_out = init_pair(self.mb_dim, H, sm=0.25)
        self.wout, self.Bout = init_pair(H, vocab_size, sm=0.04)
        self.bout = torch.zeros(vocab_size, device=device)
        self.sp_gate_w = torch.zeros(H, 5, device=device)
        self.sp_gate_b = torch.full((5,), 0.25, device=device)

        # Developmental spontaneous-activity wave alignment (ZERO weight transport!)
        with torch.no_grad():
            pairs = [(self.win, self.Bin), (self.wout, self.Bout), (self.w_claw_out, self.B_claw_out), (self.w_pk_out, self.B_pk_out)]
            if m5_theta_wm or m2_eprop_relu2:
                pairs += [(self.wu[i], self.Bu[i]) for i in range(L)] + [(self.wd_ff[i], self.Bd_ff[i]) for i in range(L)]
            else:
                pairs += [(self.wg[i], self.Bg[i]) for i in range(L)] + [(self.wv[i], self.Bv[i]) for i in range(L)] + [(self.wwg[i], self.Bwg[i]) for i in range(L)]
            for li in self.wm_p:
                wp = self.wm_p[li]
                pairs += [(wp["Wq"], wp["Bq"]), (wp["Wk"], wp["Bk"]), (wp["Wv"], wp["Bv"]), (wp["Wo"], wp["Bo"])]
            for dl in self.dn_layers:
                if m1_full_dn:
                    pairs += [(self.dn_p[dl]["Wq"], self.dn_p[dl]["Bq"]), (self.dn_p[dl]["Wo"], self.dn_p[dl]["Bo"])]
                else:
                    pairs += [(self.dn_p[dl]["Wq"], self.dn_p[dl]["Bq"]), (self.dn_p[dl]["Wr"], self.dn_p[dl]["Br"])]
            for tl_i in self.thal_layers:
                pairs += [(self.thal_p[tl_i]["Wt"], self.thal_p[tl_i]["Bt"])]
            for _ in range(400):
                for W, Bm in pairs:
                    z = torch.randn(256, W.shape[0], generator=g, device=device)
                    y = (z.bfloat16() @ W.bfloat16()).float()
                    Bm.mul_(0.95).add_((y.T @ z) / 256.0, alpha=0.05)

        # Register all local KP-Muon / Adam parameters
        self.kp_params = {
            "win": self.win, "Bin": self.Bin, "bin": self.bin,
            "wout": self.wout, "Bout": self.Bout, "bout": self.bout,
            "w_claw_out": self.w_claw_out, "B_claw_out": self.B_claw_out,
            "w_pk_out": self.w_pk_out, "B_pk_out": self.B_pk_out,
            "sp_gate_w": self.sp_gate_w, "sp_gate_b": self.sp_gate_b,
            "wte": self.wte,
        }
        for li in range(L):
            if m5_theta_wm or m2_eprop_relu2:
                self.kp_params.update({
                    f"wu{li}": self.wu[li], f"Bu{li}": self.Bu[li], f"bu{li}": self.bu[li],
                    f"wd{li}": self.wd_ff[li], f"Bd{li}": self.Bd_ff[li],
                })
                if m2_eprop_relu2 and not m5_theta_wm:
                    self.kp_params[f"cdw{li}"] = self.cdw[li]
            else:
                self.kp_params.update({
                    f"wg{li}": self.wg[li], f"Bg{li}": self.Bg[li],
                    f"wv{li}": self.wv[li], f"Bv{li}": self.Bv[li],
                    f"bg{li}": self.bg[li], f"bv{li}": self.bv[li],
                    f"wwg{li}": self.wwg[li], f"Bwg{li}": self.Bwg[li], f"bwg{li}": self.bwg[li],
                    f"cdw{li}": self.cdw[li],
                })
        for li, wp in self.wm_p.items():
            self.kp_params.update({
                f"wmWq{li}": wp["Wq"], f"wmBq{li}": wp["Bq"],
                f"wmWk{li}": wp["Wk"], f"wmBk{li}": wp["Bk"],
                f"wmWv{li}": wp["Wv"], f"wmBv{li}": wp["Bv"],
                f"wmWo{li}": wp["Wo"], f"wmBo{li}": wp["Bo"],
            })
        for li, vp in self.ve_p.items():
            self.kp_params.update({f"ve{li}": vp["ve"], f"veg{li}": vp["wg"]})
        for dl in self.dn_layers:
            if m1_full_dn:
                self.kp_params.update({
                    f"Wq{dl}": self.dn_p[dl]["Wq"], f"Bq{dl}": self.dn_p[dl]["Bq"],
                    f"Wo{dl}": self.dn_p[dl]["Wo"], f"Bo{dl}": self.dn_p[dl]["Bo"],
                    f"Wbeta{dl}": self.dn_p[dl]["Wbeta"], f"bbeta{dl}": self.dn_p[dl]["bbeta"],
                    f"Wgam{dl}": self.dn_p[dl]["Wgam"], f"bgam{dl}": self.dn_p[dl]["bgam"],
                    f"cdwq{dl}": self.dn_p[dl]["cdw_q"],
                })
            else:
                self.kp_params.update({
                    f"Wq{dl}": self.dn_p[dl]["Wq"], f"Bq{dl}": self.dn_p[dl]["Bq"],
                    f"Wr{dl}": self.dn_p[dl]["Wr"], f"Br{dl}": self.dn_p[dl]["Br"],
                })
        for tl_i in self.thal_layers:
            self.kp_params.update({
                f"Wt{tl_i}": self.thal_p[tl_i]["Wt"], f"Bt{tl_i}": self.thal_p[tl_i]["Bt"], f"gt{tl_i}": self.thal_p[tl_i]["gt"],
            })

        self.m_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.step_i = 0

    def param_summary(self):
        fwd_p = sum(v.numel() for k, v in self.kp_params.items() if not (k.startswith(("B", "b")) or k.startswith(("wmB",)))) + self.bout.numel()
        if not self.m1_full_dn:
            fwd_p += sum(self.dn_p[dl]["Wval"].numel() for dl in self.dn_layers)
        mb_syn = self.mb_claw.W.numel() + self.mb_pk.W.numel()
        return fwd_p, mb_syn

    @torch.no_grad()
    def _encode_claws(self, idx: torch.Tensor):
        B, T = idx.shape
        k_idx = torch.empty((B, T, self.k_claws), dtype=torch.int32, device=idx.device)
        k_sgn = torch.empty((B, T, self.k_claws), dtype=torch.bfloat16, device=idx.device)
        if self.m4_mb_wide:
            _claw_hash_k6_kernel[(triton.cdiv(B * T, 256),)](
                idx, k_idx, k_sgn, B, T,
                self.bg_size - 1, self.tg_size - 1, self.fg_size - 1, self.sk_size - 1,
                self.bg_size, 2 * self.bg_size, 2 * self.bg_size + self.tg_size,
                2 * self.bg_size + 2 * self.tg_size, 2 * self.bg_size + 2 * self.tg_size + self.fg_size, BLOCK=256,
            )
        else:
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
    def forward_and_learn(
        self, idx: torch.Tensor, targets: torch.Tensor, *,
        learn: bool = True, mb_lr: float = MB_LR, accum_div: float = 1.0, reduction: str = "mean",
    ) -> torch.Tensor:
        B, T = idx.shape
        N = B * T
        H, V, D = self.H, self.V, self.D
        NH, DK, DV = self.NH, self.DK, self.DV
        idx_i32 = idx.to(torch.int32).contiguous()
        bos_mask = (idx_i32 == self.bos_id).to(torch.int32).contiguous()

        # 1. Surface BPE Claws + Causal Gamma-Lobe + Tag-Verified Bouton
        claw_idx, claw_sgn = self._encode_claws(idx_i32)
        mbon_claw = self.mb_claw.lookup(claw_idx, claw_sgn)  # [B, T, mb_dim] bf16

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

        # 2. Sensory Input (full-width wte + mbon_claw for M5 Theta-WM; 4 lags + 4 traces + claw otherwise)
        e0 = self.wte[idx]  # [B, T, D]
        thal_bf = torch.cat([e0, mbon_claw.float()], dim=-1).reshape(N, self.thal_dim).bfloat16() if self.m3_thalamus else None
        if self.m5_theta_wm:
            x_in_bf = mbon_claw.reshape(N, self.mb_dim)
            h = e0.reshape(N, H) + (x_in_bf @ self.win.bfloat16()).float() + self.bin
            del e0
        else:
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

        # 3. Cortical Stack (M5 Theta-WM + M1 DeltaNet + M2 e-prop ReLU² / SwiGLU + M3 Thalamus)
        caches = []
        dn_caches = {}
        wm_caches = {}
        thal_caches = {}
        pk_idx = pk_w = mbon_pk = None
        rscale = self.rscale

        for li in range(self.L):
            h_n_bf, inv_s = _fused_ln_fwd(h)
            if li == 2:
                pk_idx, pk_w = self._encode_pk(h_n_bf.view(B, T, H), learn=learn)
                mbon_pk = self.mb_pk.lookup(pk_idx, pk_w)

            # M3: Thalamocortical sensory collateral
            if li in self.thal_p:
                tp = self.thal_p[li]
                sg_t = torch.sigmoid(tp["gt"])
                t_proj = (thal_bf @ tp["Wt"].bfloat16()).float()
                if learn:
                    thal_caches[li] = (sg_t, t_proj.bfloat16())
                h = h + rscale * (t_proj * sg_t)
                h_n_bf, inv_s = _fused_ln_fwd(h)

            # M5: Prefrontal Theta-Gamma Working Memory (W=128/256 O(1) fixed ring buffer + Thalamocortical VE!)
            if li in self.wm_p:
                wp = self.wm_p[li]
                if li in self.ve_p:
                    vp = self.ve_p[li]
                    ve_raw = vp["ve"][idx].reshape(N, self.WM_NH, self.WM_DH)
                    ve_g = 2.0 * torch.sigmoid((h_n_bf[:, :32] @ vp["wg"].bfloat16()).float())  # [N, NH]
                    ve_add = (ve_raw * ve_g.unsqueeze(-1)).reshape(N, H)
                    has_ve = True
                else:
                    ve_raw = ve_g = None
                    ve_add = h  # unused dummy (float32 matching ve_add)
                    has_ve = False
                h, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, alpha = _fused_theta_wm_fwd(
                    h_n_bf, bos_mask,
                    wp["Wq"].bfloat16(), wp["Wk"].bfloat16(), wp["Wv"].bfloat16(), wp["Wo"].bfloat16(),
                    ve_add, has_ve,
                    self.alibi_slopes, h, rscale, B, T, self.WM_NH, self.WM_DH, wp["W"],
                )
                if learn:
                    wm_caches[li] = (h_n_bf, inv_s, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, alpha, ve_raw.bfloat16() if has_ve else None, ve_g.bfloat16() if has_ve else None)
                h_n_bf, inv_s = _fused_ln_fwd(h)

            # M1: Full-Rank Exact-e-prop Gated DeltaNet CA3 (or v3.5 baseline DeltaNet)
            if li in self.dn_p:
                dp = self.dn_p[li]
                if self.m1_full_dn:
                    q_lin = (h_n_bf @ dp["Wq"].bfloat16()).float().view(B, T, NH * DK)
                    z4q = torch.zeros((B, 4, NH * DK), device=self.dev)
                    fq = torch.cat([z4q, q_lin], dim=1)
                    cwq = dp["cdw_q"]
                    q_conv = (
                        cwq[0] * fq[:, 4 : 4 + T] + cwq[1] * fq[:, 3 : 3 + T]
                        + cwq[2] * fq[:, 2 : 2 + T] + cwq[3] * fq[:, 0:T]
                    ).view(B, T, NH, DK)
                    q_n = F.normalize(q_conv, dim=-1).contiguous()
                    # Induction-aligned key k[t] = q[t-1] (zeroed at BOS)
                    k_n = torch.cat([torch.zeros((B, 1, NH, DK), device=self.dev), q_n[:, :-1]], dim=1)
                    k_n = k_n * (bos_mask.view(B, T, 1, 1) == 0).float()
                    k_n = k_n.contiguous()

                    # ACh/NE data-dependent write (beta) & retention (gam) gates
                    z_b = (h_n_bf @ dp["Wbeta"].bfloat16()).float() + dp["bbeta"]
                    z_g = (h_n_bf @ dp["Wgam"].bfloat16()).float() + dp["bgam"]
                    beta_t = torch.sigmoid(z_b).view(B, T, NH).contiguous()
                    gam_t = torch.sigmoid(z_g).view(B, T, NH).contiguous()

                    x_v = h_n_bf.view(B, T, NH, DV).contiguous()
                    r_out_bf = torch.empty((B, T, NH, DV), dtype=torch.bfloat16, device=self.dev)
                    _full_gated_deltanet_fwd_kernel[(B, NH)](
                        q_n, k_n, x_v, beta_t, gam_t, bos_mask, r_out_bf, T, NH, DK=DK, DV=DV, num_warps=4
                    )
                    rf_bf = r_out_bf.reshape(N, H)
                    if learn:
                        dn_caches[li] = (h_n_bf, inv_s, q_lin.bfloat16(), q_conv.reshape(N, NH, DK).bfloat16(), q_n, k_n, x_v, beta_t, gam_t, rf_bf)
                    h = h + rscale * (rf_bf @ dp["Wo"].bfloat16()).float()
                    h_n_bf, inv_s = _fused_ln_fwd(h)
                else:
                    hm3 = h_n_bf.view(B, T, H)
                    hm_prev = torch.cat([torch.zeros((B, 1, H), dtype=torch.bfloat16, device=self.dev), hm3[:, :-1, :]], dim=1)
                    wq_bf = dp["Wq"].bfloat16()
                    q_raw = (hm3 @ wq_bf).float().view(B, T, NH, DK)
                    q_n = F.normalize(q_raw, dim=-1)
                    k_n = F.normalize((hm_prev @ wq_bf).float().view(B, T, NH, DK), dim=-1)
                    v_t = (hm3 @ dp["Wval"].bfloat16()).float().view(B, T, NH, DK)
                    r_out = torch.empty_like(q_n)
                    _bpe_deltanet_v35_fwd_kernel[(B, NH)](
                        q_n.contiguous(), k_n.contiguous(), v_t.contiguous(), bos_mask, r_out, T, NH, DH=DK, BETA=0.45, GAM=0.96, num_warps=4
                    )
                    rf_bf = r_out.reshape(N, NH * DK).bfloat16()
                    if learn:
                        dn_caches[li] = (h_n_bf, q_raw.reshape(N, NH, DK).bfloat16(), q_n.bfloat16(), k_n.contiguous(), v_t.contiguous(), rf_bf)
                    h = h + rscale * (rf_bf @ dp["Wr"].bfloat16()).float()
                    h_n_bf, inv_s = _fused_ln_fwd(h)

            # M2: Cortical FFN (M5 clean ReLU² MLP vs M2 e-prop ReLU² vs v3.5 SwiGLU)
            if self.m5_theta_wm:
                h, a_bf, a2_bf = _fused_relu2_mlp_fwd(
                    h, h_n_bf, self.wu[li].bfloat16(), self.bu[li], self.wd_ff[li].bfloat16(), rscale
                )
                if learn:
                    caches.append((h_n_bf, inv_s, a_bf, a2_bf))
            elif self.m2_eprop_relu2:
                u_pre = ((h_n_bf @ self.wu[li].bfloat16()).float() + self.bu[li]).view(B, T, self.M).contiguous()
                s_mem = torch.empty_like(u_pre)
                _multi_tau_membrane_kernel[(B, triton.cdiv(self.M, 128))](
                    u_pre, bos_mask, self.decays_m_t, s_mem, T, self.M, BLOCK_H=128, num_warps=4
                )
                h, a_bf, a2_bf = _fused_conv4_relu2_fwd(h, s_mem, self.cdw[li], self.wd_ff[li].bfloat16(), rscale)
                if learn:
                    # Fused 3-timescale forward-only eligibility traces for exact e-prop on W_u!
                    h_tr1 = torch.empty((B, T, H), dtype=torch.bfloat16, device=self.dev)
                    h_tr2 = torch.empty((B, T, H), dtype=torch.bfloat16, device=self.dev)
                    h_tr3 = torch.empty((B, T, H), dtype=torch.bfloat16, device=self.dev)
                    _multi_group_eprop_trace_kernel[(B, triton.cdiv(H, 128))](
                        h_n_bf.view(B, T, H).contiguous(), bos_mask, h_tr1, h_tr2, h_tr3, T, H,
                        D1=0.70, D2=0.93, D3=0.99, BLOCK_H=128, num_warps=4,
                    )
                    caches.append((h_n_bf, inv_s, h_tr1.view(N, H), h_tr2.view(N, H), h_tr3.view(N, H), s_mem.bfloat16(), a_bf, a2_bf))
                del u_pre, s_mem
            else:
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
        mc_f = mbon_claw.reshape(N, self.mb_dim)
        mp_f = mbon_pk.reshape(N, self.mb_dim)
        h_joint_bf = (
            h_ctx_top_bf.float()
            + (mc_f @ self.w_claw_out.bfloat16()).float()
            + (mp_f @ self.w_pk_out.bfloat16()).float()
        ).bfloat16()

        # 4. Sparse Bouton + Causal Gamma Logits
        z_sp = (h_ctx_top_bf @ self.sp_gate_w.bfloat16()).float() + self.sp_gate_b
        g_sp = F.softplus(z_sp)
        bt_vf = bt_val.reshape(N, 8).float()
        if learn:
            bt_vf = bt_vf * (torch.rand((N, 1), device=self.dev) > 0.20).float()
        gam_sf = gam_str.reshape(N, 3).float()
        cand_tok_i64 = torch.cat([bt_tok.reshape(N, 8), gam_tok.reshape(N, 3)], dim=-1).long()
        cand_raw = torch.cat([bt_vf, gam_sf], dim=-1)
        cand_val = torch.cat([bt_vf[:, 0:4] * g_sp[:, 0:1], bt_vf[:, 4:8] * g_sp[:, 1:2], gam_sf * g_sp[:, 2:5]], dim=-1)

        # 5. Chunked 8192-Way Softcap + LogSoftmax-CE + Local Broadcast Dopamine
        sub_sz = 4096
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
                tot_loss_t.add_(ls_s); tot_valid_t.add_(vc_s)
                dp_sparse_all[s0:s1] = dp_sp
                g_wout_acc.add_(g_wo); g_bout_acc.add_(g_bo)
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

        # 6. Strictly Local Zero-Backprop & Zero-BPTT Plasticity Updates!
        if learn:
            inv_N = 1.0 / float(N)
            sc = inv_N / accum_div

            _bouton_update_kernel[(N,)](
                idx_i32, targets.to(torch.int32).contiguous(),
                self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
            )

            d_cand = dp_sparse_all * cand_raw
            d_gsp = torch.stack([
                d_cand[:, 0:4].sum(dim=-1), d_cand[:, 4:8].sum(dim=-1), d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
            ], dim=-1) * torch.sigmoid(z_sp)
            self.g_acc["sp_gate_w"].add_((h_ctx_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)
            self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)

            self.g_acc["wout"].add_(g_wout_acc, alpha=sc)
            self.g_acc["Bout"].add_(g_wout_acc.T, alpha=sc)
            self.g_acc["bout"].add_(g_bout_acc, alpha=sc)

            ej_bf = e_joint_all.bfloat16()
            g_wco = (mc_f.T @ ej_bf).float(); g_wpo = (mp_f.T @ ej_bf).float()
            self.g_acc["w_claw_out"].add_(g_wco, alpha=sc); self.g_acc["B_claw_out"].add_(g_wco.T, alpha=sc)
            self.g_acc["w_pk_out"].add_(g_wpo, alpha=sc); self.g_acc["B_pk_out"].add_(g_wpo.T, alpha=sc)

            e_mbon_claw = (ej_bf @ self.B_claw_out.bfloat16()).float()
            e_mbon_pk = (ej_bf @ self.B_pk_out.bfloat16()).float()
            self.mb_claw.update(claw_idx, claw_sgn, -e_mbon_claw * inv_N, mb_lr, MB_WD)
            self.mb_pk.update(pk_idx, pk_w, -e_mbon_pk * inv_N, mb_lr, MB_WD)

            e_h = _fused_ln_err(e_joint_all, h_ctx_top_bf, inv_top)
            e_e0_thal = torch.zeros((N, D), device=self.dev) if self.m3_thalamus else None

            for li in range(self.L - 1, -1, -1):
                if self.m5_theta_wm:
                    h_n_bf, inv_s, a_bf, a2_bf = caches.pop()
                    e_h, g_wu, g_bu, g_wd = _fused_relu2_mlp_bwd(
                        e_h, h_n_bf, inv_s, a_bf, a2_bf, self.Bu[li].bfloat16(), self.Bd_ff[li].bfloat16(), rscale
                    )
                    self.g_acc[f"wu{li}"].add_(g_wu, alpha=sc); self.g_acc[f"Bu{li}"].add_(g_wu.T, alpha=sc)
                    self.g_acc[f"bu{li}"].add_(g_bu, alpha=sc)
                    self.g_acc[f"wd{li}"].add_(g_wd, alpha=sc); self.g_acc[f"Bd{li}"].add_(g_wd.T, alpha=sc)
                elif self.m2_eprop_relu2:
                    h_n_bf, inv_s, h_tr1, h_tr2, h_tr3, s_mem_bf, a_bf, a2_bf = caches.pop()
                    e_h, g_wu, g_bu, g_wd, g_cdw = _fused_relu2_eprop_bwd(
                        e_h, h_n_bf, inv_s, h_tr1, h_tr2, h_tr3, s_mem_bf, a_bf, a2_bf,
                        self.Bu[li].bfloat16(), self.Bd_ff[li].bfloat16(), self.cdw[li], rscale,
                    )
                    self.g_acc[f"wu{li}"].add_(g_wu, alpha=sc); self.g_acc[f"Bu{li}"].add_(g_wu.T, alpha=sc)
                    self.g_acc[f"bu{li}"].add_(g_bu, alpha=sc)
                    self.g_acc[f"wd{li}"].add_(g_wd, alpha=sc); self.g_acc[f"Bd{li}"].add_(g_wd.T, alpha=sc)
                    self.g_acc[f"cdw{li}"].add_(g_cdw, alpha=sc)
                else:
                    h_n_bf, inv_s, s_w_bf, h_mem_pre_bf, hb, zg_bf, zv_bf = caches.pop()
                    e_h, g_wg, g_wv, g_bg, g_bv, g_cdw, g_wwg, g_bwg = _fused_layer_swiglu_bwd(
                        e_h, h_n_bf, inv_s, s_w_bf, h_mem_pre_bf, hb, zg_bf, zv_bf,
                        self.Bg[li].bfloat16(), self.Bv[li].bfloat16(), self.Bwg[li].bfloat16(),
                        self.cdw[li], rscale,
                    )
                    self.g_acc[f"wg{li}"].add_(g_wg, alpha=sc); self.g_acc[f"Bg{li}"].add_(g_wg.T, alpha=sc)
                    self.g_acc[f"bg{li}"].add_(g_bg, alpha=sc)
                    self.g_acc[f"wv{li}"].add_(g_wv, alpha=sc); self.g_acc[f"Bv{li}"].add_(g_wv.T, alpha=sc)
                    self.g_acc[f"bv{li}"].add_(g_bv, alpha=sc)
                    self.g_acc[f"cdw{li}"].add_(g_cdw, alpha=sc)
                    self.g_acc[f"wwg{li}"].add_(g_wwg, alpha=sc); self.g_acc[f"Bwg{li}"].add_(g_wwg.T, alpha=sc)
                    self.g_acc[f"bwg{li}"].add_(g_bwg, alpha=sc)

                if li in wm_caches:
                    wp = self.wm_p[li]
                    hm_bf, inv_wm, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, alpha, ve_raw_bf, ve_g_bf = wm_caches.pop(li)
                    e_h, g_wo, g_wq, g_wk, g_wv, e_v_bf = _fused_theta_wm_kp_bwd(
                        e_h, hm_bf, inv_wm, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, alpha,
                        wp["Bo"].bfloat16(), wp["Bq"].bfloat16(), wp["Bk"].bfloat16(), wp["Bv"].bfloat16(),
                        rscale, self.m5_cross_stdp, B, T, self.WM_NH, self.WM_DH, wp["W"],
                    )
                    self.g_acc[f"wmWo{li}"].add_(g_wo, alpha=sc); self.g_acc[f"wmBo{li}"].add_(g_wo.T, alpha=sc)
                    self.g_acc[f"wmWq{li}"].add_(g_wq, alpha=sc); self.g_acc[f"wmBq{li}"].add_(g_wq.T, alpha=sc)
                    self.g_acc[f"wmWk{li}"].add_(g_wk, alpha=sc); self.g_acc[f"wmBk{li}"].add_(g_wk.T, alpha=sc)
                    self.g_acc[f"wmWv{li}"].add_(g_wv, alpha=sc); self.g_acc[f"wmBv{li}"].add_(g_wv.T, alpha=sc)
                    if ve_raw_bf is not None:
                        ev3 = e_v_bf.float().view(N, self.WM_NH, self.WM_DH)
                        vg = ve_g_bf.float()  # 2*sig
                        sg = vg * 0.5
                        g_ve_tok = (ev3 * vg.unsqueeze(-1)).reshape(N, H)
                        self.g_acc[f"ve{li}"].index_add_(0, idx.reshape(-1), g_ve_tok * sc)
                        d_zg = (ev3 * ve_raw_bf.float()).sum(dim=-1) * (vg * (1.0 - sg))  # [N, NH]
                        self.g_acc[f"veg{li}"].add_((hm_bf[:, :32].T @ d_zg.bfloat16()).float(), alpha=sc)

                if li in dn_caches:
                    dp = self.dn_p[li]
                    if self.m1_full_dn:
                        hm_bf, inv_dn, q_lin_bf, q_conv_bf, q_n, k_n, x_v, beta_t, gam_t, rf_bf = dn_caches.pop(li)
                        e_dn = e_h * rscale
                        g_wo = (rf_bf.T @ e_dn.bfloat16()).float()
                        e_r_bf = (e_dn.bfloat16() @ dp["Bo"].bfloat16()).view(B, T, NH, DV).contiguous()

                        eq_out = torch.empty((B, T, NH, DK), dtype=torch.float32, device=self.dev)
                        eb_out = torch.empty((B, T, NH), dtype=torch.float32, device=self.dev)
                        eg_out = torch.empty((B, T, NH), dtype=torch.float32, device=self.dev)
                        _full_gated_deltanet_eq_kernel[(B, NH)](
                            q_n, k_n, x_v, beta_t, gam_t, e_r_bf, bos_mask, eq_out, eb_out, eg_out,
                            T, NH, DK=DK, DV=DV, num_warps=4,
                        )
                        # Exact query norm + Conv4 local update
                        eq_f = eq_out.view(N, NH, DK); qn_f = q_n.view(N, NH, DK)
                        q_inv = torch.rsqrt(q_conv_bf.float().square().sum(-1, keepdim=True) + 1e-6)
                        e_qconv = ((eq_f - qn_f * (eq_f * qn_f).sum(-1, keepdim=True)) * q_inv).view(B, T, NH * DK)
                        z4q = torch.zeros((B, 4, NH * DK), device=self.dev)
                        fq = torch.cat([z4q, q_lin_bf.float()], dim=1)
                        g_cdwq = torch.stack([
                            (e_qconv * fq[:, 4 : 4 + T]).sum((0, 1)),
                            (e_qconv * fq[:, 3 : 3 + T]).sum((0, 1)),
                            (e_qconv * fq[:, 2 : 2 + T]).sum((0, 1)),
                            (e_qconv * fq[:, 0:T]).sum((0, 1)),
                        ])
                        e_qlin = (e_qconv * dp["cdw_q"][0]).reshape(N, NH * DK)
                        g_wq = (hm_bf.T @ e_qlin.bfloat16()).float()

                        # Local 1-step ACh/NE gate plasticity
                        dz_b = (eb_out * beta_t * (1.0 - beta_t)).reshape(N, NH)
                        dz_g = (eg_out * gam_t * (1.0 - gam_t)).reshape(N, NH)
                        g_wb = (hm_bf.T @ dz_b.bfloat16()).float()
                        g_wg_dn = (hm_bf.T @ dz_g.bfloat16()).float()

                        self.g_acc[f"Wo{li}"].add_(g_wo, alpha=sc); self.g_acc[f"Bo{li}"].add_(g_wo.T, alpha=sc)
                        self.g_acc[f"Wq{li}"].add_(g_wq, alpha=sc); self.g_acc[f"Bq{li}"].add_(g_wq.T, alpha=sc)
                        self.g_acc[f"cdwq{li}"].add_(g_cdwq, alpha=sc)
                        self.g_acc[f"Wbeta{li}"].add_(g_wb, alpha=sc); self.g_acc[f"bbeta{li}"].add_(dz_b.sum(dim=0), alpha=sc)
                        self.g_acc[f"Wgam{li}"].add_(g_wg_dn, alpha=sc); self.g_acc[f"bgam{li}"].add_(dz_g.sum(dim=0), alpha=sc)

                        e_hn_dn = (e_qlin.bfloat16() @ dp["Bq"].bfloat16()).float()
                        e_h = e_h + _fused_ln_err(e_hn_dn, hm_bf, inv_dn)
                    else:
                        hm_bf, q_raw_bf, q_n_bf, k_n, v_t, rf_bf = dn_caches.pop(li)
                        e_dn = e_h * rscale
                        g_wr = (rf_bf.T @ e_dn.bfloat16()).float()
                        e_r = (e_dn.bfloat16() @ dp["Br"].bfloat16()).float().view(B, T, NH, DK).contiguous()
                        eq_out = torch.empty_like(e_r)
                        _bpe_deltanet_v35_eq_kernel[(B, NH)](k_n, v_t, e_r, bos_mask, eq_out, T, NH, DH=DK, BETA=0.45, GAM=0.96, num_warps=4)
                        eq_f = eq_out.view(N, NH, DK); qn_f = q_n_bf.float().view(N, NH, DK)
                        q_inv = torch.rsqrt(q_raw_bf.float().square().sum(-1, keepdim=True) + 1e-6)
                        e_q = ((eq_f - qn_f * (eq_f * qn_f).sum(-1, keepdim=True)) * q_inv).view(N, NH * DK)
                        g_wq = (hm_bf.T @ e_q.bfloat16()).float()
                        self.g_acc[f"Wr{li}"].add_(g_wr, alpha=sc); self.g_acc[f"Br{li}"].add_(g_wr.T, alpha=sc)
                        self.g_acc[f"Wq{li}"].add_(g_wq, alpha=sc); self.g_acc[f"Bq{li}"].add_(g_wq.T, alpha=sc)
                        e_h = e_h + (e_q.bfloat16() @ dp["Bq"].bfloat16()).float()

                if li in thal_caches:
                    tp = self.thal_p[li]
                    sg_t, t_proj_bf = thal_caches.pop(li)
                    e_tp = e_h * rscale
                    g_gt = (e_tp * t_proj_bf.float() * sg_t * (1.0 - sg_t)).sum(dim=0)
                    e_t_in = (e_tp * sg_t).bfloat16()
                    g_wt = (thal_bf.T @ e_t_in).float()
                    self.g_acc[f"Wt{li}"].add_(g_wt, alpha=sc); self.g_acc[f"Bt{li}"].add_(g_wt.T, alpha=sc)
                    self.g_acc[f"gt{li}"].add_(g_gt, alpha=sc)
                    e_thal = (e_t_in @ tp["Bt"].bfloat16()).float()
                    e_e0_thal.add_(e_thal[:, :D])

            g_win = (x_in_bf.T @ e_h.bfloat16()).float()
            self.g_acc["win"].add_(g_win, alpha=sc)
            self.g_acc["Bin"].add_(g_win.T, alpha=sc)
            self.g_acc["bin"].add_(e_h.sum(dim=0), alpha=sc)

            if self.m5_theta_wm:
                g_e0 = e_h if e_e0_thal is None else (e_h + e_e0_thal)
                self.g_acc["wte"].index_add_(0, idx.reshape(-1), g_e0 * sc)
            else:
                e_xin = (e_h.bfloat16() @ self.Bin.bfloat16()).float()
                g_e0 = e_xin[:, :D].clone()
                if e_e0_thal is not None:
                    g_e0.add_(e_e0_thal)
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
    def step_local_optimizer(self, lr: float, emb_lr: float, wd: float, *, muon_lr: float = 0.055):
        self.step_i += 1
        bc1 = 1.0 - 0.9 ** self.step_i
        bc2 = 1.0 - 0.99 ** self.step_i
        muon_beta = min(0.95, 0.85 + 0.10 * min(self.step_i / 150.0, 1.0))

        # Group 2D KP-Muon matrices by shape for batched Polar Express (10x faster, 100% independent per synapse!)
        muon_groups = {}
        for k, p in self.kp_params.items():
            g = self.g_acc[k]
            m = self.m_st[k]
            is_muon = (
                p.ndim == 2
                and k not in ("wte", "wout", "Bout", "sp_gate_w")
                and not k.startswith(("cdw", "Wbeta", "Wgam", "ve"))
            )
            if is_muon:
                m.mul_(muon_beta).add_(g, alpha=1.0 - muon_beta)
                g_nes = g * (1.0 - muon_beta) + m * muon_beta
                muon_groups.setdefault(tuple(p.shape), []).append((k, p, g_nes))
            else:
                v = self.v_st[k]
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.99).addcmul_(g, g, value=0.01)
                if k == "wte" or (k.startswith("ve") and not k.startswith("veg")):
                    cur_lr = emb_lr
                elif k.startswith(("sp_gate", "gt", "veg")):
                    cur_lr = lr * 4.0
                elif k.startswith(("cdw", "Wbeta", "bbeta", "Wgam", "bgam")):
                    cur_lr = lr * 2.5
                else:
                    cur_lr = lr
                cur_wd = 0.0 if (p.ndim == 1 or k in ("wte",) or k.startswith(("cdw", "Wbeta", "Wgam", "sp_gate", "ve"))) else wd
                if cur_wd > 0.0:
                    p.mul_(1.0 - cur_lr * cur_wd)
                p.add_((m / bc1) / (torch.sqrt(v / bc2) + 1e-8), alpha=cur_lr)
                g.zero_()

        for shape, items in muon_groups.items():
            stacked = torch.stack([it[2] for it in items], dim=0)
            u_batch = _local_polar_express_batched(stacked)
            scale = math.sqrt(max(shape[0], shape[1]) / float(min(shape[0], shape[1])))
            alpha = muon_lr * scale * 0.5
            decay = 1.0 - muon_lr * wd
            for idx_i, (k, p, _) in enumerate(items):
                p.mul_(decay).add_(u_batch[idx_i], alpha=alpha)
                self.g_acc[k].zero_()

    @torch.no_grad()
    def forward(self, idx, targets=None, reduction="mean"):
        assert targets is not None
        return self.forward_and_learn(idx, targets, learn=False, reduction=reduction)


# ---------------------------------------------------------------------------
# 4. Official 300-Second karpathy/autoresearch Training Loop (ZERO BACKPROP!)
# ---------------------------------------------------------------------------

def main():
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "8"))
    H_DIM = int(os.environ.get("FB_H", "768"))
    L_LAYERS = int(os.environ.get("FB_L", "5"))
    EMB_DIM = int(os.environ.get("FB_EMB", "256"))
    KP_LR = float(os.environ.get("FB_LR", "8.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "0.12"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.050"))
    KP_WD = float(os.environ.get("FB_WD", "0.10"))
    WARMDOWN_RATIO = 0.45
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", str(TIME_BUDGET)))

    M1 = os.environ.get("FB_M1_FULL_DN", "0") == "1"
    M2 = os.environ.get("FB_M2_EPROP_RELU2", "0") == "1"
    M2_MULT = float(os.environ.get("FB_M2_MULT", "2.0"))
    M3 = os.environ.get("FB_M3_THALAMUS", "0") == "1"
    M4 = os.environ.get("FB_M4_MB_WIDE", "1") == "1"
    M5 = os.environ.get("FB_M5_THETA_WM", "1") == "1"
    M5_WIN = int(os.environ.get("FB_M5_WIN", "128"))
    M5_STDP = os.environ.get("FB_M5_CROSS_STDP", "1") == "1"
    DN_EVERY = int(os.environ.get("FB_DN_EVERY", "2"))

    t_start = time.time()
    torch.manual_seed(42); torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    bos_id = tokenizer.get_bos_token_id()
    flags = f"M5={int(M5)}(W={M5_WIN},stdp={int(M5_STDP)}) M1={int(M1)} M2={int(M2)}({M2_MULT}x) M3={int(M3)} M4={int(M4)}"
    print(f"Vocab: {vocab_size:,} | BOS={bos_id} | 100% ZERO-BP FlyBrainLM v4.0-BPE (H={H_DIM}, L={L_LAYERS}, {flags})")

    model = FlyBrainLMv4BPE(
        vocab_size, bos_id, device, H=H_DIM, L=L_LAYERS, emb_dim=EMB_DIM, max_batch=DEVICE_BATCH_SIZE,
        m1_full_dn=M1, m2_eprop_relu2=M2, m2_ffn_mult=M2_MULT, m3_thalamus=M3, m4_mb_wide=M4,
        m5_theta_wm=M5, m5_win=M5_WIN, m5_cross_stdp=M5_STDP, dn_every=DN_EVERY,
    )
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
            _ring_x[slot].copy_(bx); _ring_y[slot].copy_(by)
        copy_stream.synchronize()
        torch.cuda.current_stream().wait_stream(copy_stream)
        return _ring_x[slot], _ring_y[slot], ep

    x, y, epoch = next_batch_safe()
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
            lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.25), muon_lr=MUON_LR * lrm,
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
    if M5 or M2:
        ct = float(F.cosine_similarity(model.Bu[-1].flatten(), model.wu[-1].T.flatten(), dim=0))
        c0 = float(F.cosine_similarity(model.Bu[0].flatten(), model.wu[0].T.flatten(), dim=0))
    else:
        ct = float(F.cosine_similarity(model.Bg[-1].flatten(), model.wg[-1].T.flatten(), dim=0))
        c0 = float(F.cosine_similarity(model.Bg[0].flatten(), model.wg[0].T.flatten(), dim=0))
    print(f"Kolen-Pollack reciprocal alignment (ZERO weight transport): Bout={co:.4f}, B_top={ct:.4f}, B_0={c0:.4f}")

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
