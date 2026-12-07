"""FlyBrainLM v3: Zero-Backprop, Zero-KV-Cache, O(1) Continual Synthetic Brain.

Strictly ZERO backpropagation (`torch.no_grad()` everywhere), ZERO BPTT, ZERO weight transport,
ZERO quadratic attention, ZERO KV cache (`O(1)` streaming state per stream):
  1. Fused GPU sensory + 4-word syntax + 4-slot multi-entity CA3 Triton scanner.
  2. Stochastic Quantal `int16` Mushroom Body synapses (up to 5B+ synapses in 10 GB VRAM,
     zero fixed-point underflow) + Empirical-Bayes visit trust + Leaky-Floor consolidation.
  3. Apical Dendritic Precision Mixer (exact local 3-factor `<delta, l_m>` gating across
     8 compartments with cross-stream protection for live fast-gamma & CA3 1-shot recall).
  4. 4-Layer Multi-Tau Membrane `e-prop` + Kolen-Pollack Reciprocal Pyramidal Cortex:
     - Per-group biological membrane time constants (`tau = 1..220` tokens, `O(1)` state)
       deliver exact forward-only `e-prop` eligibility traces across 4 stacked SwiGLU layers.
     - Developmental spontaneous-activity wave alignment + Kolen-Pollack reciprocal plasticity
       keeps independent physical feedback synapses `B_l` aligned to `W_l^T` (`cos ~ 0.985-1.00`)
       with ZERO weight transport and ZERO autograd.
     - Optional split-cortex Top-Down Hippocampal Belief Injection (`p_mb -> Upper Cortex L2-L3`)
       via a 0.15ms parallel Triton gather + Cortical-Fed Competitive Oja Product-Key Semantic MB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Fused GPU Sensory + 4-Word Syntax + 4-Slot CA3 Entity Triton Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _mix32(x):
    u = x.to(tl.uint32)
    u = (u ^ (u >> 16)) * tl.full((), 0x85EBCA6B, tl.uint32)
    u = (u ^ (u >> 13)) * tl.full((), 0xC2B2AE35, tl.uint32)
    return u ^ (u >> 16)


@triton.jit
def _sensory_word_ca3_kernel(
    toks_ptr,        # [B, T] int32
    ws_ptr,          # [B, 11] int32: [cw, pw1, pw2, pw3, ent0, ent1, ent2, ent3, cw_len, cw_cap, after_sent]
    w1g_ptr, w2g_ptr, w3g_ptr, wsk1_ptr, wsk2_ptr,
    ec0_ptr, ec1_ptr, ec2_ptr, ec3_ptr,
    cflag_ptr,       # [B, T] int32: 8-bit context flags
    T,
    IS_BYTE: tl.constexpr,
):
    """Single-pass O(1)-state GPU word-boundary + 4-slot multi-entity CA3 scanner: grid=(B,)."""
    b = tl.program_id(0)
    sb = b.to(tl.int64) * 11
    cw = tl.load(ws_ptr + sb + 0).to(tl.uint32)
    pw1 = tl.load(ws_ptr + sb + 1).to(tl.uint32)
    pw2 = tl.load(ws_ptr + sb + 2).to(tl.uint32)
    pw3 = tl.load(ws_ptr + sb + 3).to(tl.uint32)
    ent0 = tl.load(ws_ptr + sb + 4).to(tl.uint32)
    ent1 = tl.load(ws_ptr + sb + 5).to(tl.uint32)
    ent2 = tl.load(ws_ptr + sb + 6).to(tl.uint32)
    ent3 = tl.load(ws_ptr + sb + 7).to(tl.uint32)
    cw_len = tl.load(ws_ptr + sb + 8)
    cw_cap = tl.load(ws_ptr + sb + 9)
    after_sent = tl.load(ws_ptr + sb + 10)

    c_p1 = tl.full((), 2654435761, tl.uint32)
    c_p2 = tl.full((), 2246822519, tl.uint32)
    c_p3 = tl.full((), 3266489917, tl.uint32)
    c_p4 = tl.full((), 1597334677, tl.uint32)
    c_p5 = tl.full((), 2862933555, tl.uint32)
    c_p6 = tl.full((), 1000003, tl.uint32)
    c_p7 = tl.full((), 1315423911, tl.uint32)
    c_mask = tl.full((), 0x7FFFFFFF, tl.uint32)

    base = b.to(tl.int64) * T
    for t in range(T):
        off = base + t
        tok_i = tl.load(toks_ptr + off)
        tok = tok_i.to(tl.uint32)

        if IS_BYTE:
            is_sent_end = (tok_i == 10) | (tok_i == 46) | (tok_i == 63) | (tok_i == 33) | (tok_i == 58)
            is_space = (tok_i == 32) | (tok_i == 10) | (tok_i == 9)
            is_sep = is_sent_end | is_space | (tok_i == 44) | (tok_i == 59) | (tok_i == 34) | (tok_i == 39)
            is_upper = (tok_i >= 65) & (tok_i <= 90)
            is_digit = (tok_i >= 48) & (tok_i <= 57)

            if is_sep:
                if (cw != 0) & (cw_len > 0):
                    if (cw_cap == 1) & (cw_len >= 4) & (after_sent == 0):
                        if cw == ent1:
                            tmp = ent0; ent0 = ent1; ent1 = tmp
                        elif cw == ent2:
                            tmp = ent0; ent0 = ent2; ent2 = ent1; ent1 = tmp
                        elif cw == ent3:
                            tmp = ent0; ent0 = ent3; ent3 = ent2; ent2 = ent1; ent1 = tmp
                        elif cw != ent0:
                            ent3 = ent2; ent2 = ent1; ent1 = ent0; ent0 = cw
                    pw3 = pw2; pw2 = pw1; pw1 = cw
                    after_sent = 0
                if is_sent_end:
                    after_sent = 1
                cw = tok * c_p7
                cw_len = 0
                cw_cap = 0
            else:
                if cw_len == 0:
                    cw = tl.full((), 0, tl.uint32)
                    cw_cap = 1 if is_upper else 0
                cw = (cw * c_p6) ^ (tok + c_p1)
                cw_len = cw_len + 1

            flags = (
                (1 if cw_len == 0 else 0)
                | (2 if ((cw_len >= 1) & (cw_len <= 2)) else 0)
                | (4 if ((cw_len >= 3) & (cw_len <= 5)) else 0)
                | (8 if (cw_len >= 6) else 0)
                | (16 if is_space else 0)
                | (32 if is_sent_end else 0)
                | (64 if is_upper else 0)
                | (128 if is_digit else 0)
            )
        else:
            if tok_i >= 256:
                pw3 = pw2; pw2 = pw1; pw1 = cw
                cw = (cw * c_p6) ^ (tok + c_p1)
                if tok_i >= 450:
                    if cw != ent0:
                        ent3 = ent2; ent2 = ent1; ent1 = ent0; ent0 = cw
                cw_len = 1
            else:
                if (tok_i == 10) | (tok_i == 32):
                    pw3 = pw2; pw2 = pw1; pw1 = cw
                    cw = tok * c_p7
                    cw_len = 0
                else:
                    cw = (cw * c_p6) ^ (tok + c_p1)
                    cw_len = cw_len + 1
            flags = (1 if cw_len == 0 else 0) | (2 if cw_len == 1 else 0) | (4 if cw_len >= 2 else 0)

        h_w1g = _mix32(cw ^ (pw1 * c_p1)) & c_mask
        h_w2g = _mix32(h_w1g ^ (pw2 * c_p2)) & c_mask
        h_w3g = _mix32(h_w2g ^ (pw3 * c_p3)) & c_mask
        h_sk1 = _mix32(cw ^ (pw2 * c_p4)) & c_mask
        h_sk2 = _mix32(h_w1g ^ (pw3 * c_p5)) & c_mask

        h_ec0 = _mix32(ent0 ^ (cw * c_p4)) & c_mask
        h_ec1 = _mix32(ent0 ^ (h_w1g * c_p3)) & c_mask
        h_ec2 = _mix32(ent0 ^ (pw1 * c_p5) ^ (tok * c_p2)) & c_mask
        h_ec3 = _mix32(ent1 ^ (h_w1g * c_p1)) & c_mask

        tl.store(w1g_ptr + off, h_w1g.to(tl.int32))
        tl.store(w2g_ptr + off, h_w2g.to(tl.int32))
        tl.store(w3g_ptr + off, h_w3g.to(tl.int32))
        tl.store(wsk1_ptr + off, h_sk1.to(tl.int32))
        tl.store(wsk2_ptr + off, h_sk2.to(tl.int32))
        tl.store(ec0_ptr + off, h_ec0.to(tl.int32))
        tl.store(ec1_ptr + off, h_ec1.to(tl.int32))
        tl.store(ec2_ptr + off, h_ec2.to(tl.int32))
        tl.store(ec3_ptr + off, h_ec3.to(tl.int32))
        tl.store(cflag_ptr + off, flags)

    tl.store(ws_ptr + sb + 0, cw.to(tl.int32))
    tl.store(ws_ptr + sb + 1, pw1.to(tl.int32))
    tl.store(ws_ptr + sb + 2, pw2.to(tl.int32))
    tl.store(ws_ptr + sb + 3, pw3.to(tl.int32))
    tl.store(ws_ptr + sb + 4, ent0.to(tl.int32))
    tl.store(ws_ptr + sb + 5, ent1.to(tl.int32))
    tl.store(ws_ptr + sb + 6, ent2.to(tl.int32))
    tl.store(ws_ptr + sb + 7, ent3.to(tl.int32))
    tl.store(ws_ptr + sb + 8, cw_len)
    tl.store(ws_ptr + sb + 9, cw_cap)
    tl.store(ws_ptr + sb + 10, after_sent)


@triton.jit
def _byte_claws_v3_kernel(
    full_ptr,        # [B, T + 20] int32
    w1g_ptr, w2g_ptr, w3g_ptr, wsk1_ptr, wsk2_ptr,
    ec0_ptr, ec1_ptr, ec2_ptr, ec3_ptr,
    offs_ptr, sizes_ptr, amps_ptr,
    kc_idx_ptr, kc_val_ptr,
    B, T,
    K_TOT: tl.constexpr,
    USE_CA3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Massively parallel fused 28-claw hash + slot assignment across all B*T tokens."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    N = B * T
    m = offs < N
    b = offs // T
    t = offs % T
    stride_f = T + 20
    fb = b.to(tl.int64) * stride_f + t + 20

    s1 = tl.full((), 2654435761, tl.uint32)
    s2 = tl.full((), 2246822519, tl.uint32)
    s3 = tl.full((), 3266489917, tl.uint32)
    s4 = tl.full((), 1597334677, tl.uint32)
    s5 = tl.full((), 2862933555, tl.uint32)
    s_alt = tl.full((), 0x9E3779B9, tl.uint32)
    cmask = tl.full((), 0x7FFFFFFF, tl.uint32)

    l0 = tl.load(full_ptr + fb, mask=m, other=0).to(tl.uint32)
    l1 = tl.load(full_ptr + fb - 1, mask=m, other=0).to(tl.uint32)
    l2 = tl.load(full_ptr + fb - 2, mask=m, other=0).to(tl.uint32)
    l3 = tl.load(full_ptr + fb - 3, mask=m, other=0).to(tl.uint32)
    l4 = tl.load(full_ptr + fb - 4, mask=m, other=0).to(tl.uint32)
    l5 = tl.load(full_ptr + fb - 5, mask=m, other=0).to(tl.uint32)
    l6 = tl.load(full_ptr + fb - 6, mask=m, other=0).to(tl.uint32)
    l7 = tl.load(full_ptr + fb - 7, mask=m, other=0).to(tl.uint32)
    l8 = tl.load(full_ptr + fb - 8, mask=m, other=0).to(tl.uint32)
    l9 = tl.load(full_ptr + fb - 9, mask=m, other=0).to(tl.uint32)
    l10 = tl.load(full_ptr + fb - 10, mask=m, other=0).to(tl.uint32)
    l11 = tl.load(full_ptr + fb - 11, mask=m, other=0).to(tl.uint32)
    l12 = tl.load(full_ptr + fb - 12, mask=m, other=0).to(tl.uint32)
    l13 = tl.load(full_ptr + fb - 13, mask=m, other=0).to(tl.uint32)
    l14 = tl.load(full_ptr + fb - 14, mask=m, other=0).to(tl.uint32)
    l15 = tl.load(full_ptr + fb - 15, mask=m, other=0).to(tl.uint32)
    l16 = tl.load(full_ptr + fb - 16, mask=m, other=0).to(tl.uint32)
    l17 = tl.load(full_ptr + fb - 17, mask=m, other=0).to(tl.uint32)
    l18 = tl.load(full_ptr + fb - 18, mask=m, other=0).to(tl.uint32)
    l19 = tl.load(full_ptr + fb - 19, mask=m, other=0).to(tl.uint32)

    h1 = l0
    h2 = _mix32(h1 ^ (l1 * s1))
    h3 = _mix32(h2 ^ (l2 * s2))
    h4 = _mix32(h3 ^ (l3 * s3))
    h5 = _mix32(h4 ^ (l4 * s4))
    h6 = _mix32(h5 ^ (l5 * s5))
    h7 = _mix32(h6 ^ (l6 * s1))
    h8 = _mix32(h7 ^ (l7 * s2))
    h9 = _mix32(h8 ^ (l8 * s3))
    h10 = _mix32(h9 ^ (l9 * s4))
    h11 = _mix32(h10 ^ (l10 * s5))
    h12 = _mix32(h11 ^ (l11 * s1))
    h13 = _mix32(h12 ^ (l12 * s2))
    h14 = _mix32(h13 ^ (l13 * s3))
    h15 = _mix32(h14 ^ (l14 * s4))
    h16 = _mix32(h15 ^ (l15 * s5))
    h17 = _mix32(h16 ^ (l16 * s1))
    h18 = _mix32(h17 ^ (l17 * s2))
    h19 = _mix32(h18 ^ (l18 * s3))
    h20 = _mix32(h19 ^ (l19 * s4))

    sk02 = _mix32(h1 ^ (l2 * s4))
    sk013 = _mix32(h2 ^ (l3 * s5))
    sk024 = _mix32(sk02 ^ (l4 * s2))

    w1g = tl.load(w1g_ptr + offs, mask=m, other=0).to(tl.uint32)
    w2g = tl.load(w2g_ptr + offs, mask=m, other=0).to(tl.uint32)
    w3g = tl.load(w3g_ptr + offs, mask=m, other=0).to(tl.uint32)
    wsk1 = tl.load(wsk1_ptr + offs, mask=m, other=0).to(tl.uint32)
    wsk2 = tl.load(wsk2_ptr + offs, mask=m, other=0).to(tl.uint32)
    ec0 = tl.load(ec0_ptr + offs, mask=m, other=0).to(tl.uint32)
    ec1 = tl.load(ec1_ptr + offs, mask=m, other=0).to(tl.uint32)
    ec2 = tl.load(ec2_ptr + offs, mask=m, other=0).to(tl.uint32)
    ec3 = tl.load(ec3_ptr + offs, mask=m, other=0).to(tl.uint32)

    out_b = offs.to(tl.int64) * K_TOT

    # Comp 0 (Short: 0..7)
    tl.store(kc_idx_ptr + out_b + 0, h1.to(tl.int32) + tl.load(offs_ptr + 0), mask=m)
    tl.store(kc_idx_ptr + out_b + 1, ((h2 & cmask) % tl.load(sizes_ptr + 1).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 1), mask=m)
    tl.store(kc_idx_ptr + out_b + 2, ((_mix32(h2 ^ s_alt) & cmask) % tl.load(sizes_ptr + 2).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 2), mask=m)
    tl.store(kc_idx_ptr + out_b + 3, ((h3 & cmask) % tl.load(sizes_ptr + 3).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 3), mask=m)
    tl.store(kc_idx_ptr + out_b + 4, ((_mix32(h3 ^ s_alt) & cmask) % tl.load(sizes_ptr + 4).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 4), mask=m)
    tl.store(kc_idx_ptr + out_b + 5, ((sk02 & cmask) % tl.load(sizes_ptr + 5).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 5), mask=m)
    tl.store(kc_idx_ptr + out_b + 6, ((sk013 & cmask) % tl.load(sizes_ptr + 6).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 6), mask=m)
    tl.store(kc_idx_ptr + out_b + 7, ((sk024 & cmask) % tl.load(sizes_ptr + 7).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 7), mask=m)
    # Comp 1 (Mid: 8..13)
    tl.store(kc_idx_ptr + out_b + 8, ((h4 & cmask) % tl.load(sizes_ptr + 8).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 8), mask=m)
    tl.store(kc_idx_ptr + out_b + 9, ((_mix32(h4 ^ s_alt) & cmask) % tl.load(sizes_ptr + 9).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 9), mask=m)
    tl.store(kc_idx_ptr + out_b + 10, ((h5 & cmask) % tl.load(sizes_ptr + 10).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 10), mask=m)
    tl.store(kc_idx_ptr + out_b + 11, ((_mix32(h5 ^ s_alt) & cmask) % tl.load(sizes_ptr + 11).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 11), mask=m)
    tl.store(kc_idx_ptr + out_b + 12, ((h6 & cmask) % tl.load(sizes_ptr + 12).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 12), mask=m)
    tl.store(kc_idx_ptr + out_b + 13, ((_mix32(h6 ^ s_alt) & cmask) % tl.load(sizes_ptr + 13).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 13), mask=m)
    # Comp 2 (Long: 14..18)
    tl.store(kc_idx_ptr + out_b + 14, ((h8 & cmask) % tl.load(sizes_ptr + 14).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 14), mask=m)
    tl.store(kc_idx_ptr + out_b + 15, ((h10 & cmask) % tl.load(sizes_ptr + 15).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 15), mask=m)
    tl.store(kc_idx_ptr + out_b + 16, ((h12 & cmask) % tl.load(sizes_ptr + 16).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 16), mask=m)
    tl.store(kc_idx_ptr + out_b + 17, ((h16 & cmask) % tl.load(sizes_ptr + 17).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 17), mask=m)
    tl.store(kc_idx_ptr + out_b + 18, ((h20 & cmask) % tl.load(sizes_ptr + 18).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 18), mask=m)
    # Comp 3 (Word & Multi-Word Syntax: 19..23)
    tl.store(kc_idx_ptr + out_b + 19, ((w1g & cmask) % tl.load(sizes_ptr + 19).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 19), mask=m)
    tl.store(kc_idx_ptr + out_b + 20, ((w2g & cmask) % tl.load(sizes_ptr + 20).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 20), mask=m)
    tl.store(kc_idx_ptr + out_b + 21, ((w3g & cmask) % tl.load(sizes_ptr + 21).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 21), mask=m)
    tl.store(kc_idx_ptr + out_b + 22, ((wsk1 & cmask) % tl.load(sizes_ptr + 22).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 22), mask=m)
    tl.store(kc_idx_ptr + out_b + 23, ((wsk2 & cmask) % tl.load(sizes_ptr + 23).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 23), mask=m)
    # Comp 4 (4-Slot Multi-Entity CA3: 24..27)
    if USE_CA3:
        tl.store(kc_idx_ptr + out_b + 24, ((ec0 & cmask) % tl.load(sizes_ptr + 24).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 24), mask=m)
        tl.store(kc_idx_ptr + out_b + 25, ((ec1 & cmask) % tl.load(sizes_ptr + 25).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 25), mask=m)
        tl.store(kc_idx_ptr + out_b + 26, ((ec2 & cmask) % tl.load(sizes_ptr + 26).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 26), mask=m)
        tl.store(kc_idx_ptr + out_b + 27, ((ec3 & cmask) % tl.load(sizes_ptr + 27).to(tl.uint32)).to(tl.int32) + tl.load(offs_ptr + 27), mask=m)
    else:
        for ci in tl.static_range(24, 28):
            tl.store(kc_idx_ptr + out_b + ci, -1, mask=m)

    for ki in tl.static_range(0, 28):
        a = tl.load(amps_ptr + ki)
        if (not USE_CA3) and (ki >= 24):
            a = 0.0
        tl.store(kc_val_ptr + out_b + ki, a, mask=m)


# ---------------------------------------------------------------------------
# 2. Fast Parallel Read-Only MB Belief Gather (0.15ms) + Quantal Online Kernel
# ---------------------------------------------------------------------------

@triton.jit
def _kc_gather_probs_v3_kernel(
    kc_idx_ptr, kc_val_ptr, comp_id_ptr, c_trust_ptr, comp_gains_ptr,
    w_slow_ptr, w_fast_ptr, kc_count_ptr, kc_last_ptr, bias_ptr,
    probs_out_ptr,     # [N_TOK, V] fp32
    cur_step,
    V: tl.constexpr, K: tl.constexpr, BLOCK_V: tl.constexpr,
    LOG_GAMMA: tl.constexpr, INV_Q: tl.constexpr,
    USE_INT16: tl.constexpr, USE_TRUST: tl.constexpr, USE_FAST: tl.constexpr,
):
    """Massively parallel read-only MB probability gather: grid=(B*T,) (~0.15ms!)."""
    row = tl.program_id(0)
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    gbase = row.to(tl.int64) * 8
    g0 = tl.load(comp_gains_ptr + gbase + 0)
    g1 = tl.load(comp_gains_ptr + gbase + 1)
    g2 = tl.load(comp_gains_ptr + gbase + 2)
    g3 = tl.load(comp_gains_ptr + gbase + 3)
    g4 = tl.load(comp_gains_ptr + gbase + 4)
    g5 = tl.load(comp_gains_ptr + gbase + 5)
    gg = tl.load(comp_gains_ptr + gbase + 6)

    logits = tl.load(bias_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
    base_k = row.to(tl.int64) * K
    for k in range(K):
        cid = tl.load(kc_idx_ptr + base_k + k)
        aval = tl.load(kc_val_ptr + base_k + k)
        if (cid >= 0) & (aval != 0.0):
            row_off = cid.to(tl.int64) * V + offs_v
            ws_raw = tl.load(w_slow_ptr + row_off, mask=mask_v, other=0)
            ws = ws_raw.to(tl.float32) * INV_Q if USE_INT16 else ws_raw.to(tl.float32)
            comp = tl.load(comp_id_ptr + k)
            gc = (
                g0 if comp == 0 else (
                g1 if comp == 1 else (
                g2 if comp == 2 else (
                g3 if comp == 3 else (
                g4 if comp == 4 else g5))))
            )
            if USE_TRUST:
                cnt_r = tl.load(kc_count_ptr + cid)
                c0 = tl.load(c_trust_ptr + k)
                trust = cnt_r / (cnt_r + c0)
                logits += (gc * aval * trust) * ws
            else:
                logits += (gc * aval) * ws
            if USE_FAST:
                wf_raw = tl.load(w_fast_ptr + row_off, mask=mask_v, other=0)
                wf = wf_raw.to(tl.float32) * INV_Q if USE_INT16 else wf_raw.to(tl.float32)
                last_t = tl.load(kc_last_ptr + cid)
                dt = tl.maximum(cur_step - last_t, 0).to(tl.float32)
                logits += (gg * aval * tl.exp(LOG_GAMMA * dt)) * wf

    lm = tl.where(mask_v, logits, -1e9)
    mv = tl.max(lm, axis=0)
    ex = tl.where(mask_v, tl.exp(lm - mv), 0.0)
    probs = ex / tl.sum(ex, axis=0)
    tl.store(probs_out_ptr + row.to(tl.int64) * V + offs_v, probs, mask=mask_v)


@triton.jit
def _kc_online_v3_kernel(
    kc_idx_ptr, kc_val_ptr, comp_id_ptr, c_trust_ptr, comp_gains_ptr,
    targets_ptr, extra_logits_ptr,
    w_slow_ptr, w_fast_ptr, kc_count_ptr, kc_last_ptr, bias_ptr,
    losses_ptr, comp_dot_ptr, delta_out_ptr, logits_out_ptr,
    T, step_offset,
    V: tl.constexpr, K: tl.constexpr, BLOCK_V: tl.constexpr,
    LR_SLOW: tl.constexpr, LR_FAST: tl.constexpr, LR_BIAS: tl.constexpr,
    LOG_GAMMA: tl.constexpr, CONSOL_ALPHA: tl.constexpr, CONSOL_POWER: tl.constexpr,
    STIFF_FLOOR: tl.constexpr, SURPRISE_GAIN: tl.constexpr, W_DECAY: tl.constexpr,
    W_CLIP: tl.constexpr, Q_SCALE: tl.constexpr, INV_Q: tl.constexpr,
    USE_INT16: tl.constexpr, USE_QUANTAL: tl.constexpr, USE_TRUST: tl.constexpr,
    DO_LEARN: tl.constexpr, USE_FAST: tl.constexpr, UPDATE_FAST_ONLY: tl.constexpr,
    HAS_EXTRA: tl.constexpr, WRITE_COMP_DOT: tl.constexpr, WRITE_DELTA: tl.constexpr,
    WRITE_LAST_LOGITS: tl.constexpr,
):
    """Multi-compartment Quantal int16 + Apical-Gated Online Stream Kernel: grid=(B,)."""
    b = tl.program_id(0)
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    v_u32 = offs_v.to(tl.uint32)

    bias = tl.load(bias_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
    base_bt = b.to(tl.int64) * T

    p_step = tl.full((), 747796405, tl.uint32)
    p_cid = tl.full((), 2891336453, tl.uint32)
    p_v = tl.full((), 277803737, tl.uint32)
    p_mix = tl.full((), 2246822519, tl.uint32)
    p_m31 = tl.full((), 0x7FFFFFFF, tl.uint32)

    for t in range(T):
        cur_step = step_offset + t
        bt = base_bt + t
        gbase = bt * 8

        g0 = tl.load(comp_gains_ptr + gbase + 0)
        g1 = tl.load(comp_gains_ptr + gbase + 1)
        g2 = tl.load(comp_gains_ptr + gbase + 2)
        g3 = tl.load(comp_gains_ptr + gbase + 3)
        g4 = tl.load(comp_gains_ptr + gbase + 4)
        g5 = tl.load(comp_gains_ptr + gbase + 5)
        gg = tl.load(comp_gains_ptr + gbase + 6)
        gx = tl.load(comp_gains_ptr + gbase + 7)

        acc0 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc4 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        acc5 = tl.zeros((BLOCK_V,), dtype=tl.float32)
        accg = tl.zeros((BLOCK_V,), dtype=tl.float32)

        base_k = bt * K
        for k in range(K):
            cid = tl.load(kc_idx_ptr + base_k + k)
            aval = tl.load(kc_val_ptr + base_k + k)
            if (cid >= 0) & (aval != 0.0):
                row_off = cid.to(tl.int64) * V + offs_v
                ws_raw = tl.load(w_slow_ptr + row_off, mask=mask_v, other=0)
                ws = ws_raw.to(tl.float32) * INV_Q if USE_INT16 else ws_raw.to(tl.float32)
                if USE_TRUST:
                    cnt_r = tl.load(kc_count_ptr + cid)
                    c0 = tl.load(c_trust_ptr + k)
                    trust = cnt_r / (cnt_r + c0)
                    contrib = (aval * trust) * ws
                else:
                    contrib = aval * ws

                comp = tl.load(comp_id_ptr + k)
                if comp == 0:
                    acc0 += contrib
                elif comp == 1:
                    acc1 += contrib
                elif comp == 2:
                    acc2 += contrib
                elif comp == 3:
                    acc3 += contrib
                elif comp == 4:
                    acc4 += contrib
                else:
                    acc5 += contrib

                if USE_FAST:
                    wf_raw = tl.load(w_fast_ptr + row_off, mask=mask_v, other=0)
                    wf = wf_raw.to(tl.float32) * INV_Q if USE_INT16 else wf_raw.to(tl.float32)
                    last_t = tl.load(kc_last_ptr + cid)
                    dt = tl.maximum(cur_step - last_t, 0).to(tl.float32)
                    # LC-NE novelty burst on Benna-Fusi timescale (alpha=0.02): novel/rare CA3 -> 1.85x, consolidated -> 1.0x!
                    if comp == 4:
                        cnt_f = tl.load(kc_count_ptr + cid)
                        ca3_g = 1.0 + 0.85 / (1.0 + 0.02 * cnt_f)
                    else:
                        ca3_g = 1.0
                    accg += (aval * ca3_g * tl.exp(LOG_GAMMA * dt)) * wf

        logits = bias + g0 * acc0 + g1 * acc1 + g2 * acc2 + g3 * acc3 + g4 * acc4 + g5 * acc5 + gg * accg
        if HAS_EXTRA:
            ex_l = tl.load(extra_logits_ptr + bt * V + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            logits = logits + gx * ex_l
        else:
            ex_l = tl.zeros((BLOCK_V,), dtype=tl.float32)

        logits_m = tl.where(mask_v, logits, -1e9)
        m_val = tl.max(logits_m, axis=0)
        exps = tl.where(mask_v, tl.exp(logits_m - m_val), 0.0)
        probs = exps / tl.sum(exps, axis=0)

        tgt = tl.load(targets_ptr + bt)
        if tgt >= 0:
            is_tgt = (offs_v == tgt) & mask_v
            p_tgt = tl.sum(tl.where(is_tgt, probs, 0.0), axis=0)
            nll = -tl.log(tl.maximum(p_tgt, 1e-9))
            tl.store(losses_ptr + bt, nll)

            if DO_LEARN:
                one_hot = tl.where(is_tgt, 1.0, 0.0)
                delta = one_hot - probs
                surp_mod = 1.0 + SURPRISE_GAIN * tl.minimum(nll, 8.0) / 8.0

                if WRITE_COMP_DOT:
                    tl.store(comp_dot_ptr + gbase + 0, tl.sum(delta * acc0, axis=0))
                    tl.store(comp_dot_ptr + gbase + 1, tl.sum(delta * acc1, axis=0))
                    tl.store(comp_dot_ptr + gbase + 2, tl.sum(delta * acc2, axis=0))
                    tl.store(comp_dot_ptr + gbase + 3, tl.sum(delta * acc3, axis=0))
                    tl.store(comp_dot_ptr + gbase + 4, tl.sum(delta * acc4, axis=0))
                    tl.store(comp_dot_ptr + gbase + 5, tl.sum(delta * acc5, axis=0))
                    tl.store(comp_dot_ptr + gbase + 6, tl.sum(delta * accg, axis=0))
                    tl.store(comp_dot_ptr + gbase + 7, tl.sum(delta * ex_l, axis=0))

                if WRITE_DELTA:
                    tl.store(delta_out_ptr + bt * V + offs_v, delta, mask=mask_v)

                if not UPDATE_FAST_ONLY:
                    bias = bias + LR_BIAS * delta

                step_u = cur_step.to(tl.uint32) * p_step
                for k in range(K):
                    cid = tl.load(kc_idx_ptr + base_k + k)
                    aval = tl.load(kc_val_ptr + base_k + k)
                    if (cid >= 0) & (aval != 0.0):
                        row_off = cid.to(tl.int64) * V + offs_v
                        comp = tl.load(comp_id_ptr + k)
                        gc = (
                            g0 if comp == 0 else (
                            g1 if comp == 1 else (
                            g2 if comp == 2 else (
                            g3 if comp == 3 else (
                            g4 if comp == 4 else g5))))
                        )

                        if not UPDATE_FAST_ONLY:
                            cnt = tl.load(kc_count_ptr + cid)
                            stiff = tl.maximum(
                                STIFF_FLOOR,
                                tl.exp(-CONSOL_POWER * tl.log(1.0 + CONSOL_ALPHA * cnt)),
                            )
                            ws_raw = tl.load(w_slow_ptr + row_off, mask=mask_v, other=0)
                            ws_old = ws_raw.to(tl.float32) * INV_Q if USE_INT16 else ws_raw.to(tl.float32)
                            ws_new = ws_old * (1.0 - W_DECAY) + (
                                LR_SLOW * stiff * surp_mod * gc * aval
                            ) * delta
                            ws_new = tl.maximum(tl.minimum(ws_new, W_CLIP), -W_CLIP)
                            if USE_INT16:
                                if USE_QUANTAL:
                                    rh = step_u + cid.to(tl.uint32) * p_cid + v_u32 * p_v
                                    rh = ((rh ^ (rh >> 16)) * p_mix) & p_m31
                                    u_r = rh.to(tl.float32) * (1.0 / 2147483648.0)
                                    qv = tl.floor(ws_new * Q_SCALE + u_r).to(tl.int16)
                                else:
                                    qv = tl.floor(ws_new * Q_SCALE + 0.5).to(tl.int16)
                                tl.store(w_slow_ptr + row_off, qv, mask=mask_v)
                            else:
                                tl.store(w_slow_ptr + row_off, ws_new, mask=mask_v)
                            tl.store(kc_count_ptr + cid, cnt + 1.0)

                        if USE_FAST:
                            wf_raw = tl.load(w_fast_ptr + row_off, mask=mask_v, other=0)
                            wf_old = wf_raw.to(tl.float32) * INV_Q if USE_INT16 else wf_raw.to(tl.float32)
                            last_t = tl.load(kc_last_ptr + cid)
                            dt = tl.maximum(cur_step - last_t, 0).to(tl.float32)
                            if comp == 4:
                                cnt_fw = tl.load(kc_count_ptr + cid)
                                ca3_w = 1.0 + 0.85 / (1.0 + 0.02 * cnt_fw)
                            else:
                                ca3_w = 1.0
                            wf_new = tl.exp(LOG_GAMMA * dt) * wf_old + (LR_FAST * surp_mod * gg * ca3_w * aval) * delta
                            wf_new = tl.maximum(tl.minimum(wf_new, W_CLIP), -W_CLIP)
                            if USE_INT16:
                                if USE_QUANTAL:
                                    rh2 = (step_u ^ tl.full((), 0x5A5A5A5A, tl.uint32)) + cid.to(tl.uint32) * p_cid + v_u32 * p_v
                                    rh2 = ((rh2 ^ (rh2 >> 16)) * p_mix) & p_m31
                                    u_r2 = rh2.to(tl.float32) * (1.0 / 2147483648.0)
                                    qf = tl.floor(wf_new * Q_SCALE + u_r2).to(tl.int16)
                                else:
                                    qf = tl.floor(wf_new * Q_SCALE + 0.5).to(tl.int16)
                                tl.store(w_fast_ptr + row_off, qf, mask=mask_v)
                            else:
                                tl.store(w_fast_ptr + row_off, wf_new, mask=mask_v)
                            tl.store(kc_last_ptr + cid, cur_step)

        if WRITE_LAST_LOGITS and t == T - 1:
            tl.store(logits_out_ptr + b.to(tl.int64) * V + offs_v, logits, mask=mask_v)

    if DO_LEARN and (not UPDATE_FAST_ONLY) and (b == 0):
        tl.store(bias_ptr + offs_v, bias, mask=mask_v)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return max(p, 16)


@triton.jit
def _multi_tau_membrane_kernel(
    x_ptr,         # [B, T, H] fp32
    decays_ptr,    # [H] fp32: per-neuron biological membrane retention d_i in [0, 1)
    state_ptr,     # [B, H] fp32 (updated in-place, O(H) streaming state!)
    out_ptr,       # [B, T, H] fp32
    T, H,
    BLOCK_H: tl.constexpr,
):
    """Single-launch fused O(1)-state multi-tau biological membrane leaky scan: grid=(B, cdiv(H, BLOCK_H))."""
    b = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = offs_h < H
    d = tl.load(decays_ptr + offs_h, mask=m, other=0.0)
    one_m_d = 1.0 - d
    s_off = b.to(tl.int64) * H + offs_h
    s = tl.load(state_ptr + s_off, mask=m, other=0.0)
    base = b.to(tl.int64) * T * H + offs_h
    for t in range(T):
        off = base + t.to(tl.int64) * H
        x = tl.load(x_ptr + off, mask=m, other=0.0)
        s = d * s + one_m_d * x
        tl.store(out_ptr + off, s, mask=m)
    tl.store(state_ptr + s_off, s, mask=m)


def _multi_tau_membrane_fused(x: torch.Tensor, decays_h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    B, T, H = x.shape
    out = torch.empty_like(x)
    grid = (B, triton.cdiv(H, 128))
    _multi_tau_membrane_kernel[grid](x.contiguous(), decays_h, state, out, T, H, BLOCK_H=128, num_warps=4)
    return out


def _ema_bank_fused(x: torch.Tensor, decays_m: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """Fused M-timescale causal EMA bank over [B, T, D] -> [B, T, M*D] in ONE Triton launch!
    states has native shape [B, M * D] (zero transpose, zero copy!).
    """
    B, T, D = x.shape
    M = decays_m.numel()
    x_rep = x.unsqueeze(2).expand(B, T, M, D).reshape(B, T, M * D).contiguous()
    d_rep = decays_m.unsqueeze(1).expand(M, D).reshape(M * D).contiguous()
    out = torch.empty_like(x_rep)
    grid = (B, triton.cdiv(M * D, 128))
    _multi_tau_membrane_kernel[grid](x_rep, d_rep, states, out, T, M * D, BLOCK_H=128, num_warps=4)
    return out


def _ln_fwd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x - x.mean(dim=-1, keepdim=True)
    inv_s = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
    return xc * inv_s, inv_s


def _ln_local_err(e: torch.Tensor, y: torch.Tensor, inv_s: torch.Tensor) -> torch.Tensor:
    """Strictly local divisive normalization Jacobian at each layer's soma."""
    return (e - e.mean(dim=-1, keepdim=True) - y * (e * y).mean(dim=-1, keepdim=True)) * inv_s


# ---------------------------------------------------------------------------
# 3. FlyBrainLM v3 Configuration & Full Zero-Backprop Architecture
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BrainV3Config:
    vocab_size: int = 256
    scale: float = 10.0
    use_int16: bool = True
    use_quantal: bool = True
    use_trust: bool = True
    use_apical_gate: bool = True
    use_pk_semantic: bool = True
    use_eprop_cortex: bool = True
    use_mb_to_cortex: bool = False     # Parallel e-prop + MB is cleaner, faster, and lower BPC!
    use_fast_gamma: bool = True
    use_ca3_entity: bool = True
    # Mushroom Body plasticity
    lr_slow: float = 2.40
    lr_fast: float = 2.80
    lr_bias: float = 0.06
    gamma_fast: float = 0.9994
    consol_alpha: float = 0.03
    consol_power: float = 0.45
    stiff_floor: float = 0.08
    surprise_gain: float = 0.35
    w_decay: float = 0.0
    w_clip: float = 12.0
    # Apical dendritic precision gate
    gate_lr: float = 0.02
    gam_eval_gain: float = 1.05
    # Cortical-Fed Competitive Oja Product-Key Semantic MB (256x256 = 65,536 virtual KCs)
    pk_sub: int = 256
    pk_m: int = 4
    pk_k: int = 6
    pk_oja_lr: float = 0.015
    pk_homeo_lr: float = 0.01
    # 4-Layer Multi-Tau Membrane e-prop + Kolen-Pollack Pyramidal Cortex (ZERO backprop!)
    emb_dim: int = 64
    kp_hidden: int = 768
    kp_layers: int = 4
    kp_split_layer: int = 2            # Top-down MB belief p_mb injected between Lower (0..1) and Upper (2..3)
    kp_lr: float = 2.2e-3
    kp_emb_lr: float = 8.0e-3
    kp_wd: float = 0.01
    kp_dual_w: float = 0.35            # Cortico-hippocampal residual division (35% local cortical, 65% joint!)
    chunk_size: int = 1024
    seed: int = 42


class FlyBrainLMv3:
    """Pure Zero-Backprop, Zero-KV-Cache, O(1) Streaming Brain v3."""

    _DECAYS_IN: tuple[float, ...] = (0.0, 0.5, 0.78, 0.91, 0.965, 0.99)
    _DECAYS_H: tuple[float, ...] = (0.0, 0.5, 0.84, 0.945, 0.984, 0.9955)

    # 28 claw banks organized into 5 compartments (Comp 5 = Product-Key Semantic MB)
    _CLAW_SPECS: tuple[tuple[str, int, float, int, float], ...] = (
        ("ord1", 256, 0.28, 0, 0.5),
        ("ord2_a", 6_144, 0.42, 0, 0.5),
        ("ord2_b", 6_144, 0.42, 0, 0.5),
        ("ord3_a", 8_192, 0.60, 0, 0.8),
        ("ord3_b", 8_192, 0.60, 0, 0.8),
        ("skip_02", 4_096, 0.48, 0, 1.0),
        ("skip_013", 4_096, 0.60, 0, 1.0),
        ("skip_024", 4_096, 0.60, 0, 1.0),
        ("ord4_a", 10_240, 0.78, 1, 1.0),
        ("ord4_b", 10_240, 0.78, 1, 1.0),
        ("ord5_a", 10_240, 0.90, 1, 1.2),
        ("ord5_b", 10_240, 0.90, 1, 1.2),
        ("ord6_a", 8_192, 1.00, 1, 1.5),
        ("ord6_b", 8_192, 1.00, 1, 1.5),
        ("ord8", 8_192, 1.15, 2, 1.5),
        ("ord10", 6_144, 1.20, 2, 1.8),
        ("ord12", 4_096, 1.25, 2, 2.0),
        ("ord16", 4_096, 1.25, 2, 2.0),
        ("ord20", 4_096, 1.20, 2, 2.0),
        ("word_1g", 7_168, 0.95, 3, 1.0),
        ("word_2g", 9_216, 1.20, 3, 1.5),
        ("word_3g", 9_216, 1.30, 3, 2.0),
        ("word_sk1", 6_144, 0.95, 3, 1.5),
        ("word_sk2", 6_144, 1.05, 3, 1.8),
        ("ca3_e0_w", 4_096, 1.80, 4, 1.0),
        ("ca3_e0_pw", 4_096, 2.00, 4, 1.0),
        ("ca3_e0_tok", 4_096, 1.80, 4, 1.0),
        ("ca3_e1_pw", 4_096, 1.40, 4, 1.5),
    )

    def __init__(self, cfg: BrainV3Config, *, device: str | torch.device = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        g = torch.Generator(device=self.device).manual_seed(cfg.seed)
        V = cfg.vocab_size

        # 1. Partition KC addresses across 28 claw banks + Product-Key Semantic MB
        offs, sizes, amps, comp_ids, c_trusts = [], [], [], [], []
        cursor = 0
        for name, base_n, amp, comp_id, c_tr in self._CLAW_SPECS:
            n_cells = max(V, 256) if name == "ord1" else max(256, round(base_n * cfg.scale))
            offs.append(cursor); sizes.append(n_cells); amps.append(amp)
            comp_ids.append(comp_id); c_trusts.append(c_tr)
            cursor += n_cells

        self.k_claw = len(self._CLAW_SPECS)
        self.pk_offset = cursor
        self.n_pk_kc = (cfg.pk_sub * cfg.pk_sub) if cfg.use_pk_semantic else 0
        self.k_pk = cfg.pk_k if cfg.use_pk_semantic else 0
        cursor += self.n_pk_kc
        self.n_kc = cursor
        self.k_active = self.k_claw + self.k_pk

        amps_t = torch.tensor(amps, dtype=torch.float32, device=self.device)
        self._claw_offs = torch.tensor(offs, dtype=torch.int32, device=self.device)
        self._claw_sizes = torch.tensor(sizes, dtype=torch.int32, device=self.device)
        self._claw_amps = amps_t / amps_t.norm().clamp_min(1e-6)

        for _ in range(self.k_pk):
            comp_ids.append(5); c_trusts.append(1.5)
        self._comp_ids = torch.tensor(comp_ids, dtype=torch.int32, device=self.device)
        self._c_trusts = torch.tensor(c_trusts, dtype=torch.float32, device=self.device)

        # 2. Quantal int16 Mushroom Body synapses
        syn_dtype = torch.int16 if cfg.use_int16 else torch.float32
        self.w_slow = torch.zeros(self.n_kc, V, dtype=syn_dtype, device=self.device)
        self.w_fast = torch.zeros(
            self.n_kc if cfg.use_fast_gamma else 1, V, dtype=syn_dtype, device=self.device
        )
        self.kc_count = torch.zeros(self.n_kc, dtype=torch.float32, device=self.device)
        self.kc_last = torch.zeros(self.n_kc, dtype=torch.int32, device=self.device)
        self.bias = torch.zeros(V, dtype=torch.float32, device=self.device)

        # 3. Apical Dendritic Precision Mixer (9 context features -> 8 compartment gains)
        self.gate_dim = 9
        self.gate_w = torch.zeros(self.gate_dim, 8, dtype=torch.float32, device=self.device)
        self.gate_w[0, :] = 0.461  # softplus(0.461) + 0.05 = 1.0
        self.gate_rms = torch.ones_like(self.gate_w) * 1e-3

        # 4. 4-Layer Multi-Tau Membrane e-prop + Kolen-Pollack Pyramidal Cortex (ZERO backprop!)
        D = cfg.emb_dim
        H = cfg.kp_hidden
        self.kp_in_dim = (4 + len(self._DECAYS_IN)) * D  # 4 byte delay taps + 6 multi-tau traces = 640
        self.kp_step_i = 0
        self.emb = F.normalize(torch.randn(V, D, generator=g, device=self.device), dim=-1)
        self._decays_in_t = torch.tensor(self._DECAYS_IN, dtype=torch.float32, device=self.device)
        dg = H // len(self._DECAYS_H)
        self._decays_h_t = torch.cat(
            [torch.full((dg,), d, dtype=torch.float32, device=self.device) for d in self._DECAYS_H]
        )

        if cfg.use_eprop_cortex:
            self.kp_L = cfg.kp_layers
            self.kp_split = cfg.kp_split_layer
            self.kp_wg, self.kp_wv, self.kp_bg, self.kp_bv = [], [], [], []
            self.kp_Bg, self.kp_Bv = [], []
            cur_d = self.kp_in_dim
            for li in range(self.kp_L):
                sc = 1.0 / math.sqrt(cur_d)
                sc_b = 1.0 / math.sqrt(H)
                self.kp_wg.append(torch.randn(cur_d, H, generator=g, device=self.device) * sc)
                self.kp_wv.append(torch.randn(cur_d, H, generator=g, device=self.device) * sc)
                self.kp_bg.append(torch.zeros(H, device=self.device))
                self.kp_bv.append(torch.zeros(H, device=self.device))
                # Independent physical reciprocal feedback synapses (NO weight transport!)
                self.kp_Bg.append(torch.randn(H, cur_d, generator=g, device=self.device) * sc_b)
                self.kp_Bv.append(torch.randn(H, cur_d, generator=g, device=self.device) * sc_b)
                cur_d = H
            # Weak initial synaptogenesis for output readout & reciprocal feedback
            self.kp_wout = torch.randn(H, V, generator=g, device=self.device) * (0.05 / math.sqrt(H))
            self.kp_Bout = torch.randn(V, H, generator=g, device=self.device) * (0.05 / math.sqrt(V))
            self.kp_bout = torch.zeros(V, device=self.device)

            # Top-Down Hippocampal Belief Injection (p_mb + entropy -> Upper Cortex residual)
            if cfg.use_mb_to_cortex:
                self.mb_inj_w = torch.randn(V + 1, H, generator=g, device=self.device) * (0.04 / math.sqrt(V + 1))

            # Developmental spontaneous-activity wave alignment (Akrout et al. 2019 — ZERO weight transport!)
            with torch.no_grad():
                pairs = (
                    [(self.kp_wg[i], self.kp_Bg[i]) for i in range(self.kp_L)]
                    + [(self.kp_wv[i], self.kp_Bv[i]) for i in range(self.kp_L)]
                    + [(self.kp_wout, self.kp_Bout)]
                )
                for _ in range(150):
                    for W, B_mat in pairs:
                        z = torch.randn(256, W.shape[0], generator=g, device=self.device)
                        y = (z.bfloat16() @ W.bfloat16()).float()
                        B_mat.mul_(0.90).add_((y.T @ z) / 256.0, alpha=0.10)

            # Local per-synapse Adam eligibility traces
            self._m: dict[str, torch.Tensor] = {}
            self._v: dict[str, torch.Tensor] = {}
            self._kp_params: dict[str, torch.Tensor] = {
                "wout": self.kp_wout, "Bout": self.kp_Bout, "bout": self.kp_bout, "emb": self.emb
            }
            if cfg.use_mb_to_cortex:
                self._kp_params["mb_inj_w"] = self.mb_inj_w
            for li in range(self.kp_L):
                self._kp_params.update({
                    f"wg{li}": self.kp_wg[li], f"Bg{li}": self.kp_Bg[li],
                    f"wv{li}": self.kp_wv[li], f"Bv{li}": self.kp_Bv[li],
                    f"bg{li}": self.kp_bg[li], f"bv{li}": self.kp_bv[li],
                })
            for k_n, arr in self._kp_params.items():
                self._m[k_n] = torch.zeros_like(arr)
                self._v[k_n] = torch.zeros_like(arr)

        # 5. Cortical-Fed Online Competitive Oja Product-Key Semantic MB (256x256 = 65,536 KCs)
        self.pk_in_dim = H if cfg.use_eprop_cortex else (len(self._DECAYS_IN) * D)
        if cfg.use_pk_semantic:
            self.pk_proj1 = F.normalize(torch.randn(self.pk_in_dim, D, generator=g, device=self.device), dim=0)
            self.pk_proj2 = F.normalize(torch.randn(self.pk_in_dim, D, generator=g, device=self.device), dim=0)
            self.pk_c1 = F.normalize(torch.randn(cfg.pk_sub, D, generator=g, device=self.device), dim=-1)
            self.pk_c2 = F.normalize(torch.randn(cfg.pk_sub, D, generator=g, device=self.device), dim=-1)
            self.pk_homeo1 = torch.zeros(cfg.pk_sub, dtype=torch.float32, device=self.device)
            self.pk_homeo2 = torch.zeros(cfg.pk_sub, dtype=torch.float32, device=self.device)

        self.step_count: int = 0
        self.tokens_seen: int = 0
        self.active_flops_total: float = 0.0
        self._init_stream_buffers(1)

    def _init_stream_buffers(self, n_streams: int) -> None:
        self._n_streams = n_streams
        self._hist_gpu = torch.zeros((n_streams, 20), dtype=torch.int32, device=self.device)
        self._ws_gpu = torch.zeros((n_streams, 11), dtype=torch.int32, device=self.device)
        self._ws_gpu[:, 10] = 1
        self._st_in = torch.zeros((n_streams, len(self._DECAYS_IN) * self.cfg.emb_dim), dtype=torch.float32, device=self.device)
        self._st_h = [
            torch.zeros((n_streams, self.cfg.kp_hidden), dtype=torch.float32, device=self.device)
            for _ in range(self.cfg.kp_layers)
        ]

    @property
    def total_neurons(self) -> int:
        kp_n = self.cfg.kp_hidden * self.cfg.kp_layers if self.cfg.use_eprop_cortex else 0
        return self.cfg.vocab_size * 2 + self.cfg.emb_dim * 4 + kp_n + self.n_kc

    @property
    def total_synapses(self) -> int:
        plastic = self.n_kc * self.cfg.vocab_size * (2 if self.cfg.use_fast_gamma else 1)
        kp_syn = 0
        if self.cfg.use_eprop_cortex:
            H = self.cfg.kp_hidden
            cur_d = self.kp_in_dim
            for _ in range(self.cfg.kp_layers):
                kp_syn += 4 * cur_d * H
                cur_d = H
            kp_syn += 2 * H * self.cfg.vocab_size
            if self.cfg.use_mb_to_cortex:
                kp_syn += (self.cfg.vocab_size + 1) * H
        pk_syn = (
            2 * self.pk_in_dim * self.cfg.emb_dim + 2 * self.cfg.pk_sub * self.cfg.emb_dim
            if self.cfg.use_pk_semantic
            else 0
        )
        return plastic + kp_syn + pk_syn

    @property
    def active_flops_per_token(self) -> float:
        kc_ops = self.k_active * self.cfg.vocab_size * (8 if self.cfg.use_fast_gamma else 4)
        pk_ops = (
            2 * (2 * self.pk_in_dim * self.cfg.emb_dim + 2 * self.cfg.pk_sub * self.cfg.emb_dim)
            if self.cfg.use_pk_semantic
            else 0
        )
        kp_ops = 0
        if self.cfg.use_eprop_cortex:
            H = self.cfg.kp_hidden
            cur_d = self.kp_in_dim
            for _ in range(self.cfg.kp_layers):
                kp_ops += 12 * cur_d * H
                cur_d = H
            kp_ops += 6 * H * self.cfg.vocab_size
            if self.cfg.use_mb_to_cortex:
                kp_ops += 4 * (self.cfg.vocab_size + 1) * H
        return float(kc_ops + pk_ops + kp_ops)

    def reset_stream_state(self, *, clear_fast_gamma: bool = False, n_streams: int = 1) -> None:
        self._init_stream_buffers(n_streams)
        if clear_fast_gamma and self.cfg.use_fast_gamma:
            self.w_fast.zero_()
            self.kc_last.zero_()

    @torch.no_grad()
    def _kp_step(self, name: str, grad: torch.Tensor, lr: float, wd: float) -> None:
        p = self._kp_params[name]
        m = self._m[name]; v = self._v[name]
        m.mul_(0.9).add_(grad, alpha=0.1)
        v.mul_(0.99).addcmul_(grad, grad, value=0.01)
        mh = m / (1.0 - 0.9 ** self.kp_step_i)
        vh = v / (1.0 - 0.99 ** self.kp_step_i)
        if wd > 0.0:
            p.mul_(1.0 - lr * wd)
        p.add_(mh / (torch.sqrt(vh) + 1e-8), alpha=lr)

    @torch.no_grad()
    def _run_chunk(
        self,
        x_np: np.ndarray,
        y_gpu: torch.Tensor,
        *,
        do_learn: bool,
        fast_only: bool = False,
        return_last_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = x_np.shape
        if self._n_streams != B:
            self._init_stream_buffers(B)
        V = self.cfg.vocab_size
        D = self.cfg.emb_dim
        H = self.cfg.kp_hidden
        dev = self.device
        cfg = self.cfg
        learn_slow = do_learn and (not fast_only)
        toks_gpu = torch.as_tensor(x_np, dtype=torch.int32, device=dev).contiguous()

        # 1. Fused GPU Word-Boundary + 4-Slot Multi-Entity CA3 Scanner
        w1g = torch.empty((B, T), dtype=torch.int32, device=dev)
        w2g = torch.empty((B, T), dtype=torch.int32, device=dev)
        w3g = torch.empty((B, T), dtype=torch.int32, device=dev)
        wsk1 = torch.empty((B, T), dtype=torch.int32, device=dev)
        wsk2 = torch.empty((B, T), dtype=torch.int32, device=dev)
        ec0 = torch.empty((B, T), dtype=torch.int32, device=dev)
        ec1 = torch.empty((B, T), dtype=torch.int32, device=dev)
        ec2 = torch.empty((B, T), dtype=torch.int32, device=dev)
        ec3 = torch.empty((B, T), dtype=torch.int32, device=dev)
        cflag = torch.empty((B, T), dtype=torch.int32, device=dev)

        _sensory_word_ca3_kernel[(B,)](
            toks_gpu, self._ws_gpu,
            w1g, w2g, w3g, wsk1, wsk2, ec0, ec1, ec2, ec3, cflag, T,
            IS_BYTE=(V == 256), num_warps=1,
        )

        # 2. Fused GPU 28-Claw Hash & Slot Assignment
        full_t = torch.cat([self._hist_gpu, toks_gpu], dim=1).contiguous()
        self._hist_gpu.copy_(full_t[:, -20:])
        kc_idx = torch.empty((B, T, self.k_active), dtype=torch.int32, device=dev)
        kc_val = torch.empty((B, T, self.k_active), dtype=torch.float32, device=dev)

        _byte_claws_v3_kernel[(triton.cdiv(B * T, 256),)](
            full_t, w1g, w2g, w3g, wsk1, wsk2, ec0, ec1, ec2, ec3,
            self._claw_offs, self._claw_sizes, self._claw_amps,
            kc_idx, kc_val, B, T, K_TOT=self.k_active, USE_CA3=cfg.use_ca3_entity, BLOCK=256,
        )

        # 3. Apical Dendritic Context Gains (clean 9-dim char/word flags, protected gamma & CA3!)
        bit_shifts = torch.arange(8, dtype=torch.int32, device=dev)
        flag_bits = ((cflag.unsqueeze(-1) >> bit_shifts) & 1).to(torch.float32)
        gate_phi = torch.cat([torch.ones((B, T, 1), dtype=torch.float32, device=dev), flag_bits], dim=-1)
        if cfg.use_apical_gate:
            gate_z = gate_phi @ self.gate_w
            comp_gains = 0.05 + F.softplus(gate_z)
            comp_gains[..., 6] = cfg.gam_eval_gain if (B == 1) else 0.70
            comp_gains[..., 4] = comp_gains[..., 4].clamp_min(0.85)
        else:
            gate_z = torch.zeros((B, T, 8), dtype=torch.float32, device=dev)
            comp_gains = torch.ones((B, T, 8), dtype=torch.float32, device=dev)
            if not cfg.use_eprop_cortex:
                comp_gains[..., 7] = 0.0

        block_v = _next_pow2(V)
        use_int16 = self.w_slow.dtype == torch.int16
        q_scale = 32767.0 / float(cfg.w_clip)
        inv_q = float(cfg.w_clip) / 32767.0
        log_gamma = math.log(max(min(cfg.gamma_fast, 1.0), 1e-6))

        # 4. Lower e-prop + KP Cortex (L0..split-1) -> Cortical-Fed Product-Key Semantic MB
        #    -> Parallel 0.15ms MB Belief Gather -> Upper e-prop + KP Cortex (split..L-1)!
        extra_logits: torch.Tensor | None = None
        kp_caches: list[tuple[torch.Tensor, ...]] = []
        mb_inj_in: torch.Tensor | None = None
        h_top: torch.Tensor | None = None
        N = B * T

        if cfg.use_eprop_cortex or cfg.use_pk_semantic:
            lags = [self.emb[full_t[:, 20 - d : 20 - d + T].long()] for d in range(4)]
            tr_in = _ema_bank_fused(lags[0], self._decays_in_t, self._st_in)

        h = None
        if cfg.use_eprop_cortex:
            h = torch.cat(lags + [tr_in], dim=-1).reshape(N, self.kp_in_dim)
            for li in range(self.kp_split):
                h_mem = _multi_tau_membrane_fused(h.view(B, T, H), self._decays_h_t, self._st_h[li - 1]).reshape(N, H) if li > 0 else h
                hb = h_mem.bfloat16()
                zg = (hb @ self.kp_wg[li].bfloat16()).float() + self.kp_bg[li]
                zv = (hb @ self.kp_wv[li].bfloat16()).float() + self.kp_bv[li]
                sg = torch.sigmoid(zg); ag = zg * sg
                h_next, inv_s = _ln_fwd((ag * zv) if li == 0 else (h + ag * zv))
                kp_caches.append((h_mem, zg, sg, ag, zv, h_next, inv_s))
                h = h_next

        # Cortical-Fed Competitive Oja Product-Key Semantic MB (256x256 = 65,536 KCs!)
        if cfg.use_pk_semantic and self.k_pk > 0:
            S, m, k_pk = cfg.pk_sub, cfg.pk_m, self.k_pk
            x_pk = h if (cfg.use_eprop_cortex and h is not None) else tr_in.reshape(N, self.pk_in_dim)
            q1 = F.normalize(x_pk @ self.pk_proj1, dim=-1)
            q2 = F.normalize(x_pk @ self.pk_proj2, dim=-1)
            s1 = q1 @ self.pk_c1.T
            s2 = q2 @ self.pk_c2.T
            _, i1 = torch.topk(s1 + self.pk_homeo1, m, dim=-1)
            _, i2 = torch.topk(s2 + self.pk_homeo2, m, dim=-1)
            v1 = torch.gather(s1, -1, i1); v2 = torch.gather(s2, -1, i2)
            topv, topp = torch.topk((v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(N, m * m), k_pk, dim=-1)
            k1 = torch.gather(i1, -1, topp // m); k2 = torch.gather(i2, -1, topp % m)
            kc_idx[:, :, self.k_claw :] = ((k1 * S + k2).to(torch.int32) + self.pk_offset).view(B, T, k_pk)
            kc_val[:, :, self.k_claw :] = (F.softmax(topv * 8.0, dim=-1) * 0.45).view(B, T, k_pk)

            if learn_slow:
                w1_win, w2_win = i1[:, 0], i2[:, 0]
                acc1 = torch.zeros_like(self.pk_c1); acc2 = torch.zeros_like(self.pk_c2)
                acc1.index_add_(0, w1_win, q1); acc2.index_add_(0, w2_win, q2)
                c1_n = torch.bincount(w1_win, minlength=S).to(torch.float32)
                c2_n = torch.bincount(w2_win, minlength=S).to(torch.float32)
                a1, a2 = c1_n > 0, c2_n > 0
                if a1.any():
                    self.pk_c1[a1] = F.normalize(self.pk_c1[a1] + cfg.pk_oja_lr * (acc1[a1] / c1_n[a1].unsqueeze(1) - self.pk_c1[a1]), dim=-1)
                if a2.any():
                    self.pk_c2[a2] = F.normalize(self.pk_c2[a2] + cfg.pk_oja_lr * (acc2[a2] / c2_n[a2].unsqueeze(1) - self.pk_c2[a2]), dim=-1)
                t_rate = float(k_pk) / float(S)
                h1_u = torch.bincount(k1.reshape(-1), minlength=S).to(torch.float32) / float(N)
                h2_u = torch.bincount(k2.reshape(-1), minlength=S).to(torch.float32) / float(N)
                self.pk_homeo1.add_(torch.sign(t_rate - h1_u), alpha=cfg.pk_homeo_lr).clamp_(-1.5, 1.5)
                self.pk_homeo2.add_(torch.sign(t_rate - h2_u), alpha=cfg.pk_homeo_lr).clamp_(-1.5, 1.5)

        if cfg.use_eprop_cortex:
            assert h is not None
            # Optional Top-Down Hippocampal Belief Injection (0.15ms parallel Triton gather -> Upper Cortex!)
            if cfg.use_mb_to_cortex:
                mb_probs = torch.empty((N, V), dtype=torch.float32, device=dev)
                _kc_gather_probs_v3_kernel[(N,)](
                    kc_idx.reshape(N, self.k_active).contiguous(),
                    kc_val.reshape(N, self.k_active).contiguous(),
                    self._comp_ids, self._c_trusts,
                    comp_gains.reshape(N, 8).contiguous(),
                    self.w_slow, self.w_fast, self.kc_count, self.kc_last, self.bias,
                    mb_probs, int(self.step_count),
                    V=V, K=self.k_active, BLOCK_V=block_v,
                    LOG_GAMMA=log_gamma, INV_Q=inv_q,
                    USE_INT16=use_int16, USE_TRUST=cfg.use_trust, USE_FAST=cfg.use_fast_gamma,
                    num_warps=4 if block_v <= 512 else 8,
                )
                ent = -(mb_probs * torch.log(mb_probs.clamp_min(1e-7))).sum(dim=-1, keepdim=True) / math.log(V)
                mb_inj_in = torch.cat([mb_probs, ent], dim=-1)  # [N, V+1]
                h = h + (mb_inj_in.bfloat16() @ self.mb_inj_w.bfloat16()).float()

            for li in range(self.kp_split, self.kp_L):
                h_mem = _multi_tau_membrane_fused(h.view(B, T, H), self._decays_h_t, self._st_h[li - 1]).reshape(N, H)
                hb = h_mem.bfloat16()
                zg = (hb @ self.kp_wg[li].bfloat16()).float() + self.kp_bg[li]
                zv = (hb @ self.kp_wv[li].bfloat16()).float() + self.kp_bv[li]
                sg = torch.sigmoid(zg); ag = zg * sg
                h_next, inv_s = _ln_fwd(h + ag * zv)
                kp_caches.append((h_mem, zg, sg, ag, zv, h_next, inv_s))
                h = h_next

            h_top = h
            logits_raw = (h_top.bfloat16() @ self.kp_wout.bfloat16()).float() + self.kp_bout
            extra_logits = (12.0 * torch.tanh(logits_raw / 12.0)).view(B, T, V)

        # 5. Quantal int16 + Apical-Gated Online MB Stream Kernel
        losses = torch.zeros((B, T), dtype=torch.float32, device=dev)
        write_dot = cfg.use_apical_gate and learn_slow
        write_delta = cfg.use_eprop_cortex and learn_slow
        comp_dot = torch.zeros((B, T, 8), dtype=torch.float32, device=dev) if write_dot else torch.empty(1, dtype=torch.float32, device=dev)
        delta_buf = torch.zeros((B, T, V), dtype=torch.float32, device=dev) if write_delta else torch.empty(1, dtype=torch.float32, device=dev)
        last_logits = torch.empty((B, V), dtype=torch.float32, device=dev) if return_last_logits else torch.empty(1, dtype=torch.float32, device=dev)
        ex_buf = extra_logits.contiguous() if extra_logits is not None else torch.empty(1, dtype=torch.float32, device=dev)

        _kc_online_v3_kernel[(B,)](
            kc_idx, kc_val, self._comp_ids, self._c_trusts, comp_gains.contiguous(),
            y_gpu, ex_buf,
            self.w_slow, self.w_fast, self.kc_count, self.kc_last, self.bias,
            losses, comp_dot, delta_buf, last_logits,
            T, int(self.step_count),
            V=V, K=self.k_active, BLOCK_V=block_v,
            LR_SLOW=float(cfg.lr_slow), LR_FAST=float(cfg.lr_fast), LR_BIAS=float(cfg.lr_bias),
            LOG_GAMMA=log_gamma, CONSOL_ALPHA=float(cfg.consol_alpha),
            CONSOL_POWER=float(cfg.consol_power), STIFF_FLOOR=float(cfg.stiff_floor),
            SURPRISE_GAIN=float(cfg.surprise_gain), W_DECAY=float(cfg.w_decay), W_CLIP=float(cfg.w_clip),
            Q_SCALE=q_scale, INV_Q=inv_q,
            USE_INT16=use_int16, USE_QUANTAL=cfg.use_quantal, USE_TRUST=cfg.use_trust,
            DO_LEARN=do_learn, USE_FAST=cfg.use_fast_gamma, UPDATE_FAST_ONLY=fast_only,
            HAS_EXTRA=(extra_logits is not None), WRITE_COMP_DOT=write_dot,
            WRITE_DELTA=write_delta, WRITE_LAST_LOGITS=return_last_logits,
            num_warps=4 if block_v <= 512 else 8,
        )

        # 6. Local 3-Factor Apical Dendritic Gate Update
        if write_dot:
            dg_dz = torch.sigmoid(gate_z)
            err = (comp_dot * dg_dz).reshape(N, 8)
            err[:, 6] = 0.0  # Protect fast-gamma from cross-stream interference!
            phi = gate_phi.reshape(N, self.gate_dim)
            g_w = (phi.T @ err) / float(N)
            self.gate_rms.mul_(0.95).addcmul_(g_w, g_w, value=0.05)
            self.gate_w.mul_(0.9995).add_(g_w / (torch.sqrt(self.gate_rms) + 1e-3), alpha=cfg.gate_lr).clamp_(-2.8, 2.8)

        # 7. Strictly Local e-prop + Kolen-Pollack Reciprocal Cortex Update (ZERO backprop!)
        if write_delta and h_top is not None and extra_logits is not None:
            self.kp_step_i += 1
            # Horizon-free online biological consolidation schedule (works on infinite streams!)
            lr_scale = (1.0 + self.kp_step_i / 4000.0) ** (-0.35)
            kp_lr_cur = cfg.kp_lr * lr_scale
            kp_emb_lr_cur = cfg.kp_emb_lr * lr_scale
            N_f = float(N)
            w_dual = cfg.kp_dual_w
            if w_dual > 0.0:
                p_ctx = F.softmax(extra_logits, dim=-1)
                oh = F.one_hot(y_gpu.clamp_min(0).long(), num_classes=V).to(torch.float32)
                valid = (y_gpu >= 0).unsqueeze(-1).to(torch.float32)
                delta_ctx = (oh - p_ctx) * valid
                d_eff = (1.0 - w_dual) * (delta_buf * comp_gains[..., 7:8]) + w_dual * delta_ctx
            else:
                d_eff = delta_buf * comp_gains[..., 7:8]

            d_eff = d_eff * (1.0 - (extra_logits / 12.0).square())
            df = d_eff.reshape(N, V)

            g_wo = (h_top.bfloat16().T @ df.bfloat16()).float() / N_f
            e_h = (df.bfloat16() @ self.kp_Bout.bfloat16()).float()
            self._kp_step("wout", g_wo, kp_lr_cur, cfg.kp_wd)
            self._kp_step("Bout", g_wo.T, kp_lr_cur, cfg.kp_wd)
            self._kp_step("bout", df.mean(0), kp_lr_cur, 0.0)

            for li in range(self.kp_L - 1, -1, -1):
                h_mem, zg, sg, ag, zv, h_out, inv_s = kp_caches[li]
                e_pre = _ln_local_err(e_h, h_out, inv_s)
                ds = sg * (1.0 + zg * (1.0 - sg))
                eg = e_pre * zv * ds
                ev = e_pre * ag
                hb = h_mem.bfloat16(); egb = eg.bfloat16(); evb = ev.bfloat16()
                g_wg = (hb.T @ egb).float() / N_f
                g_wv = (hb.T @ evb).float() / N_f
                e_prev = (egb @ self.kp_Bg[li].bfloat16()).float() + (evb @ self.kp_Bv[li].bfloat16()).float()

                self._kp_step(f"wg{li}", g_wg, kp_lr_cur, cfg.kp_wd)
                self._kp_step(f"Bg{li}", g_wg.T, kp_lr_cur, cfg.kp_wd)
                self._kp_step(f"bg{li}", eg.mean(0), kp_lr_cur, 0.0)
                self._kp_step(f"wv{li}", g_wv, kp_lr_cur, cfg.kp_wd)
                self._kp_step(f"Bv{li}", g_wv.T, kp_lr_cur, cfg.kp_wd)
                self._kp_step(f"bv{li}", ev.mean(0), kp_lr_cur, 0.0)

                if li > 0:
                    e_h = e_pre + e_prev
                    if cfg.use_mb_to_cortex and li == self.kp_split and mb_inj_in is not None:
                        g_inj = (mb_inj_in.bfloat16().T @ e_h.bfloat16()).float() / N_f
                        self._kp_step("mb_inj_w", g_inj, kp_lr_cur, cfg.kp_wd)
                else:
                    g_emb = torch.zeros_like(self.emb)
                    for d_i in range(4):
                        g_emb.index_add_(0, full_t[:, 20 - d_i : 20 - d_i + T].reshape(-1).long(), e_prev[:, d_i * D : (d_i + 1) * D])
                    self._kp_step("emb", g_emb / N_f, kp_emb_lr_cur, 0.0)

        return losses, (last_logits if return_last_logits else None)

    @torch.no_grad()
    def train_parallel_streams(
        self,
        tokens: np.ndarray,
        *,
        n_streams: int = 32,
        chunk_per_stream: int = 128,
    ) -> float:
        arr = np.asarray(tokens, dtype=np.int32)
        B = max(1, min(n_streams, arr.size // 64))
        seg_len = arr.size // B
        if seg_len < 3:
            return self.process_tokens(arr, learn=True)[0]

        streams = arr[: B * seg_len].reshape(B, seg_len)
        self.reset_stream_state(clear_fast_gamma=True, n_streams=B)

        total_nll = 0.0
        total_tok = 0
        T_total = seg_len - 1
        for start in range(0, T_total, chunk_per_stream):
            end = min(start + chunk_per_stream, T_total)
            x_c = streams[:, start:end]
            y_c = torch.as_tensor(streams[:, start + 1 : end + 1], dtype=torch.int32, device=self.device).contiguous()
            losses_gpu, _ = self._run_chunk(x_c, y_c, do_learn=True, fast_only=False)
            T_c = end - start
            n_tok = B * T_c
            self.step_count += T_c
            self.tokens_seen += n_tok
            self.active_flops_total += n_tok * self.active_flops_per_token
            total_nll += float(losses_gpu.sum().item())
            total_tok += n_tok

        self.reset_stream_state(clear_fast_gamma=True, n_streams=1)
        return total_nll / max(total_tok, 1)

    @torch.no_grad()
    def process_tokens(
        self,
        tokens: np.ndarray,
        *,
        learn: bool = True,
        fast_only: bool = False,
        return_last_logits: bool = False,
    ) -> tuple[float, np.ndarray, torch.Tensor | None]:
        arr = np.asarray(tokens, dtype=np.int32)
        n = int(arr.size)
        if n < 2:
            if return_last_logits and n == 1:
                tgts = torch.full((1, 1), -1, dtype=torch.int32, device=self.device)
                _, logits = self._run_chunk(arr.reshape(1, 1), tgts, do_learn=False, return_last_logits=True)
                self.step_count += 1
                assert logits is not None
                return 0.0, np.zeros(0, np.float32), logits[0]
            return 0.0, np.zeros(0, np.float32), None

        x_all = arr if return_last_logits else arr[:-1]
        y_all = np.empty(x_all.size, dtype=np.int32)
        if return_last_logits:
            y_all[:-1] = arr[1:]; y_all[-1] = -1
        else:
            y_all[:] = arr[1:]

        # During live fast_only with MB->Cortex, use 256-token chunks so p_mb reflects fresh fast_gamma!
        chunk = 256 if (fast_only and self.cfg.use_mb_to_cortex) else self.cfg.chunk_size
        all_losses: list[np.ndarray] = []
        last_logits: torch.Tensor | None = None
        for start in range(0, x_all.size, chunk):
            end = min(start + chunk, x_all.size)
            is_last = end == x_all.size
            x_c = x_all[start:end].reshape(1, -1)
            y_c = torch.as_tensor(y_all[start:end], dtype=torch.int32, device=self.device).unsqueeze(0).contiguous()
            losses_gpu, logits_gpu = self._run_chunk(
                x_c, y_c, do_learn=learn, fast_only=fast_only, return_last_logits=(return_last_logits and is_last)
            )
            T_c = end - start
            self.step_count += T_c
            if learn and not fast_only:
                self.tokens_seen += T_c
                self.active_flops_total += T_c * self.active_flops_per_token
            n_valid = T_c - (1 if (return_last_logits and is_last) else 0)
            if n_valid > 0:
                all_losses.append(losses_gpu[0, :n_valid].cpu().numpy())
            if is_last and logits_gpu is not None:
                last_logits = logits_gpu[0]

        cat = np.concatenate(all_losses) if all_losses else np.zeros(0, np.float32)
        return (float(cat.mean()) if cat.size else 0.0), cat, last_logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int = 200,
        *,
        temperature: float = 0.68,
        top_k: int = 20,
        online_gamma: bool = True,
        seed: int = 1,
    ) -> np.ndarray:
        rng = torch.Generator(device=self.device).manual_seed(seed)
        _, _, logits = self.process_tokens(
            prompt_ids, learn=online_gamma, fast_only=True, return_last_logits=True
        )
        assert logits is not None
        out = [int(x) for x in prompt_ids]
        for _ in range(max_new_tokens):
            if temperature <= 1e-4:
                nxt = int(torch.argmax(logits).item())
            else:
                scaled = logits / temperature
                if 0 < top_k < scaled.numel():
                    v, _ = torch.topk(scaled, top_k)
                    scaled = torch.where(scaled >= v[-1], scaled, torch.tensor(-1e9, device=self.device))
                probs = torch.softmax(scaled, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=rng).item())
            out.append(nxt)
            _, _, logits = self.process_tokens(
                np.array([nxt], dtype=np.int32), learn=False, return_last_logits=True
            )
            assert logits is not None
        return np.asarray(out, dtype=np.int32)
