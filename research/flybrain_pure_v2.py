"""FlyBrainLM-Pure v2: 100% Real Zero-Backprop Language Model on ClimbMix-400B.

IRONCLAD ZERO-BACKPROP INVARIANTS (auditable in 60 seconds):
  1. ZERO loss.backward(), ZERO PyTorch autograd (@torch.no_grad() everywhere).
  2. ZERO backward sweep across layers (no top-down L_{k} -> L_{k-1} chain rule!).
  3. ZERO weight transport & ZERO B = W^T (no Weight Mirroring, no Kolen-Pollack;
     every feedback matrix B_root / R_u is 100% FROZEN from step 0 to infinity,
     verified by bit-exact checksum drift == 0.0 and cos(B, W^T) diagnostics).
  4. ZERO attention / sequence-mixer backprop (no dQ, dK, dV, P^T @ dO, or BPTT;
     sequence mixing is strictly forward-only semantic RoPE+ALiBi + Shift-1/2
     induction + causal lags + multi-tau EMA).
  5. Direct 1-Hop Local 3-Factor Dopamine Associative Memory (ZERO B matrices!):
     - Collision-free dense Lag 0..3 synapses (268M synapses, Benna-Fusi 1-hop delta rule)
     - 6-Bank Tag-Verified Plastic Bouton Mushroom Body (2g, 3g, 4g, 5g, sk2g, cluster-3g)
     - Within-document O(1) Causal Gamma-Lobe + Document Unigram Adaptation Cache.

Modes (FB_MODE):
  - 'pure_1hop' : ZERO cortex, ZERO B matrices anywhere (100% 1-hop local dopamine plasticity)
  - 'dfa_randB' : + Parallel Broadcast-DFA cortex with FROZEN PURE RANDOM B_root & R_u
  - 'dfa_semB'  : + Parallel Broadcast-DFA cortex with FROZEN UNSUPERVISED-PPMI B_root & frozen random R_u
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import json
import math
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "autoresearch"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from prepare import MAX_SEQ_LEN, Tokenizer, make_dataloader, evaluate_bpb
from autoresearch_flybrain_v6_train import _fused_rms_fwd, _kp_normuon_batched
from autoresearch_flybrain_pure_train import (
    _flash_forward_mix_kernel,
    _build_forward_mix_qkv,
    _make_orthogonal,
)


# ---------------------------------------------------------------------------
# 1. Fused Multi-Bank Plastic Sparse Bouton + Causal Gamma Triton Kernels (ZERO B, Direct 1-Hop!)
# ---------------------------------------------------------------------------

@triton.jit
def _h32(x):
    u = x.to(tl.uint32)
    u = (u ^ (u >> 16)) * tl.full((), 0x85EBCA6B, tl.uint32)
    u = (u ^ (u >> 13)) * tl.full((), 0xC2B2AE35, tl.uint32)
    return u ^ (u >> 16)


@triton.jit
def _plastic_bouton_lookup_kernel(
    IDX_ptr, CLUST_ptr,
    BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
    OUT_TOK_ptr, OUT_EB_ptr, OUT_W_ptr, OUT_BID_ptr,
    B, T,
    M0, M1, M2, M3, M4, M5,
    OFF1, OFF2, OFF3, OFF4, OFF5,
):
    """Lookup 6 tag-verified sparse Bouton banks (2g, 3g, 4g, 5g, sk2g, clust-3g), 4 slots each = 24 cands."""
    pid = tl.program_id(0)
    b = pid // T
    t = pid % T
    base = b.to(tl.int64) * T

    t0 = tl.load(IDX_ptr + base + t).to(tl.uint32)
    t1 = tl.load(IDX_ptr + base + t - 1) if t >= 1 else 0
    t2 = tl.load(IDX_ptr + base + t - 2) if t >= 2 else 0
    t3 = tl.load(IDX_ptr + base + t - 3) if t >= 3 else 0
    t4 = tl.load(IDX_ptr + base + t - 4) if t >= 4 else 0
    t1 = t1.to(tl.uint32); t2 = t2.to(tl.uint32); t3 = t3.to(tl.uint32); t4 = t4.to(tl.uint32)

    c0 = tl.load(CLUST_ptr + t0).to(tl.uint32)
    c1 = tl.load(CLUST_ptr + t1).to(tl.uint32) if t >= 1 else tl.full((), 0, tl.uint32)
    c2 = tl.load(CLUST_ptr + t2).to(tl.uint32) if t >= 2 else tl.full((), 0, tl.uint32)

    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    p4 = tl.full((), 1597334677, tl.uint32)
    p5 = tl.full((), 0x9E3779B9, tl.uint32)

    # 6 context hashes & tags
    h_2g = _h32(t0 ^ (t1 * p1))
    tag_2g = _h32(t0 * p2 ^ t1 * p3 ^ p5)
    h_3g = _h32(h_2g ^ (t2 * p2))
    tag_3g = _h32(tag_2g ^ t2 * p4)
    h_4g = _h32(h_3g ^ (t3 * p3))
    tag_4g = _h32(tag_3g ^ t3 * p1)
    h_5g = _h32(h_4g ^ (t4 * p4))
    tag_5g = _h32(tag_4g ^ t4 * p2)
    h_sk = _h32(t0 ^ (t2 * p3) ^ p5)
    tag_sk = _h32(t0 * p4 ^ t2 * p1 ^ p2)
    h_cl = _h32(t0 ^ (c1 * p1) ^ (c2 * p2) ^ p3)
    tag_cl = _h32(t0 * p3 ^ c1 * p4 ^ c2 * p1)

    ob = pid.to(tl.int64) * 24
    ob_id = pid.to(tl.int64) * 6

    # Bank 0: 2-gram (t>=1)
    bid0 = (h_2g & M0.to(tl.uint32)).to(tl.int64)
    tl.store(OUT_BID_ptr + ob_id + 0, bid0.to(tl.int32))
    ok0 = (t >= 1) & (tl.load(BT_TAG_ptr + bid0) == tag_2g.to(tl.int32))
    tot0 = tl.load(BT_TOT_ptr + bid0).to(tl.float32)
    inv0 = 1.0 / (tot0 + 8.0)
    for s in tl.static_range(4):
        tok_s = tl.load(BT_TOK_ptr + bid0 * 4 + s).to(tl.int32)
        cnt_s = tl.load(BT_CNT_ptr + bid0 * 4 + s).to(tl.float32)
        w_s = tl.load(BT_W_ptr + bid0 * 4 + s)
        v = ok0 & (tok_s >= 0)
        tl.store(OUT_TOK_ptr + ob + s, tl.where(v, tok_s, -1))
        tl.store(OUT_EB_ptr + ob + s, tl.where(v, cnt_s * inv0, 0.0).to(tl.bfloat16))
        tl.store(OUT_W_ptr + ob + s, tl.where(v, w_s, 0.0).to(tl.bfloat16))

    # Bank 1: 3-gram (t>=2)
    bid1 = OFF1 + (h_3g & M1.to(tl.uint32)).to(tl.int64)
    tl.store(OUT_BID_ptr + ob_id + 1, bid1.to(tl.int32))
    ok1 = (t >= 2) & (tl.load(BT_TAG_ptr + bid1) == tag_3g.to(tl.int32))
    tot1 = tl.load(BT_TOT_ptr + bid1).to(tl.float32)
    inv1 = 1.0 / (tot1 + 6.0)
    for s in tl.static_range(4):
        tok_s = tl.load(BT_TOK_ptr + bid1 * 4 + s).to(tl.int32)
        cnt_s = tl.load(BT_CNT_ptr + bid1 * 4 + s).to(tl.float32)
        w_s = tl.load(BT_W_ptr + bid1 * 4 + s)
        v = ok1 & (tok_s >= 0)
        tl.store(OUT_TOK_ptr + ob + 4 + s, tl.where(v, tok_s, -1))
        tl.store(OUT_EB_ptr + ob + 4 + s, tl.where(v, cnt_s * inv1, 0.0).to(tl.bfloat16))
        tl.store(OUT_W_ptr + ob + 4 + s, tl.where(v, w_s, 0.0).to(tl.bfloat16))

    # Bank 2: 4-gram (t>=3)
    bid2 = OFF2 + (h_4g & M2.to(tl.uint32)).to(tl.int64)
    tl.store(OUT_BID_ptr + ob_id + 2, bid2.to(tl.int32))
    ok2 = (t >= 3) & (tl.load(BT_TAG_ptr + bid2) == tag_4g.to(tl.int32))
    tot2 = tl.load(BT_TOT_ptr + bid2).to(tl.float32)
    inv2 = 1.0 / (tot2 + 4.0)
    for s in tl.static_range(4):
        tok_s = tl.load(BT_TOK_ptr + bid2 * 4 + s).to(tl.int32)
        cnt_s = tl.load(BT_CNT_ptr + bid2 * 4 + s).to(tl.float32)
        w_s = tl.load(BT_W_ptr + bid2 * 4 + s)
        v = ok2 & (tok_s >= 0)
        tl.store(OUT_TOK_ptr + ob + 8 + s, tl.where(v, tok_s, -1))
        tl.store(OUT_EB_ptr + ob + 8 + s, tl.where(v, cnt_s * inv2, 0.0).to(tl.bfloat16))
        tl.store(OUT_W_ptr + ob + 8 + s, tl.where(v, w_s, 0.0).to(tl.bfloat16))

    # Bank 3: 5-gram (t>=4)
    bid3 = OFF3 + (h_5g & M3.to(tl.uint32)).to(tl.int64)
    tl.store(OUT_BID_ptr + ob_id + 3, bid3.to(tl.int32))
    ok3 = (t >= 4) & (tl.load(BT_TAG_ptr + bid3) == tag_5g.to(tl.int32))
    tot3 = tl.load(BT_TOT_ptr + bid3).to(tl.float32)
    inv3 = 1.0 / (tot3 + 3.0)
    for s in tl.static_range(4):
        tok_s = tl.load(BT_TOK_ptr + bid3 * 4 + s).to(tl.int32)
        cnt_s = tl.load(BT_CNT_ptr + bid3 * 4 + s).to(tl.float32)
        w_s = tl.load(BT_W_ptr + bid3 * 4 + s)
        v = ok3 & (tok_s >= 0)
        tl.store(OUT_TOK_ptr + ob + 12 + s, tl.where(v, tok_s, -1))
        tl.store(OUT_EB_ptr + ob + 12 + s, tl.where(v, cnt_s * inv3, 0.0).to(tl.bfloat16))
        tl.store(OUT_W_ptr + ob + 12 + s, tl.where(v, w_s, 0.0).to(tl.bfloat16))

    # Bank 4: Skip-bigram (t0, t2)
    bid4 = OFF4 + (h_sk & M4.to(tl.uint32)).to(tl.int64)
    tl.store(OUT_BID_ptr + ob_id + 4, bid4.to(tl.int32))
    ok4 = (t >= 2) & (tl.load(BT_TAG_ptr + bid4) == tag_sk.to(tl.int32))
    tot4 = tl.load(BT_TOT_ptr + bid4).to(tl.float32)
    inv4 = 1.0 / (tot4 + 8.0)
    for s in tl.static_range(4):
        tok_s = tl.load(BT_TOK_ptr + bid4 * 4 + s).to(tl.int32)
        cnt_s = tl.load(BT_CNT_ptr + bid4 * 4 + s).to(tl.float32)
        w_s = tl.load(BT_W_ptr + bid4 * 4 + s)
        v = ok4 & (tok_s >= 0)
        tl.store(OUT_TOK_ptr + ob + 16 + s, tl.where(v, tok_s, -1))
        tl.store(OUT_EB_ptr + ob + 16 + s, tl.where(v, cnt_s * inv4, 0.0).to(tl.bfloat16))
        tl.store(OUT_W_ptr + ob + 16 + s, tl.where(v, w_s, 0.0).to(tl.bfloat16))

    # Bank 5: Semantic-Cluster 3-gram (t0, c1, c2)
    bid5 = OFF5 + (h_cl & M5.to(tl.uint32)).to(tl.int64)
    tl.store(OUT_BID_ptr + ob_id + 5, bid5.to(tl.int32))
    ok5 = (t >= 2) & (tl.load(BT_TAG_ptr + bid5) == tag_cl.to(tl.int32))
    tot5 = tl.load(BT_TOT_ptr + bid5).to(tl.float32)
    inv5 = 1.0 / (tot5 + 8.0)
    for s in tl.static_range(4):
        tok_s = tl.load(BT_TOK_ptr + bid5 * 4 + s).to(tl.int32)
        cnt_s = tl.load(BT_CNT_ptr + bid5 * 4 + s).to(tl.float32)
        w_s = tl.load(BT_W_ptr + bid5 * 4 + s)
        v = ok5 & (tok_s >= 0)
        tl.store(OUT_TOK_ptr + ob + 20 + s, tl.where(v, tok_s, -1))
        tl.store(OUT_EB_ptr + ob + 20 + s, tl.where(v, cnt_s * inv5, 0.0).to(tl.bfloat16))
        tl.store(OUT_W_ptr + ob + 20 + s, tl.where(v, w_s, 0.0).to(tl.bfloat16))


@triton.jit
def _update_one_bouton_bank(
    bid, tag, tgt, dp0, dp1, dp2, dp3, lr_w,
    BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
):
    """Update counts (Space-Saving heavy hitters) AND direct 1-hop dopamine weights w_s."""
    cur_tag = tl.load(BT_TAG_ptr + bid)
    cur_tot = tl.load(BT_TOT_ptr + bid)
    if cur_tag != tag:
        if cur_tot <= 2:
            tl.store(BT_TAG_ptr + bid, tag)
            tl.store(BT_TOT_ptr + bid, 1)
            tl.store(BT_TOK_ptr + bid * 4 + 0, tgt.to(tl.int16))
            tl.store(BT_CNT_ptr + bid * 4 + 0, 1)
            tl.store(BT_W_ptr + bid * 4 + 0, 0.0)
            for s in tl.static_range(1, 4):
                tl.store(BT_TOK_ptr + bid * 4 + s, tl.full((), -1, tl.int16))
                tl.store(BT_CNT_ptr + bid * 4 + s, 0)
                tl.store(BT_W_ptr + bid * 4 + s, 0.0)
        else:
            tl.store(BT_TOT_ptr + bid, cur_tot - 1)
    else:
        tl.store(BT_TOT_ptr + bid, cur_tot + 1)
        # Update 1-hop dopamine weights on matched slots AND maintain top-4 counts
        found = 0
        min_s = 0
        min_c = 2147483647
        dps = (dp0, dp1, dp2, dp3)
        for s in tl.static_range(4):
            ts = tl.load(BT_TOK_ptr + bid * 4 + s).to(tl.int32)
            cs = tl.load(BT_CNT_ptr + bid * 4 + s)
            ws = tl.load(BT_W_ptr + bid * 4 + s)
            if ts >= 0:
                dp_s = dp0 if s == 0 else (dp1 if s == 1 else (dp2 if s == 2 else dp3))
                # Benna-Fusi count-stiffened 1-hop local dopamine plasticity
                step_lr = lr_w / tl.sqrt(1.0 + 0.05 * cs.to(tl.float32))
                ws_new = tl.minimum(tl.maximum(ws + step_lr * dp_s, -6.0), 6.0)
                tl.store(BT_W_ptr + bid * 4 + s, ws_new)
            if ts == tgt:
                tl.store(BT_CNT_ptr + bid * 4 + s, cs + 1)
                found = 1
            if cs < min_c:
                min_c = cs
                min_s = s
        if found == 0:
            if min_c <= 1:
                tl.store(BT_TOK_ptr + bid * 4 + min_s, tgt.to(tl.int16))
                tl.store(BT_CNT_ptr + bid * 4 + min_s, 1)
                tl.store(BT_W_ptr + bid * 4 + min_s, 0.0)
            else:
                tl.store(BT_CNT_ptr + bid * 4 + min_s, min_c - 1)


@triton.jit
def _plastic_bouton_update_kernel(
    IDX_ptr, CLUST_ptr, TGT_ptr, DP_ptr,
    BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
    B, T, lr_w,
    M0, M1, M2, M3, M4, M5,
    OFF1, OFF2, OFF3, OFF4, OFF5,
):
    pid = tl.program_id(0)
    tgt = tl.load(TGT_ptr + pid)
    if tgt < 0:
        return
    b = pid // T
    t = pid % T
    base = b.to(tl.int64) * T

    t0 = tl.load(IDX_ptr + base + t).to(tl.uint32)
    t1 = tl.load(IDX_ptr + base + t - 1) if t >= 1 else 0
    t2 = tl.load(IDX_ptr + base + t - 2) if t >= 2 else 0
    t3 = tl.load(IDX_ptr + base + t - 3) if t >= 3 else 0
    t4 = tl.load(IDX_ptr + base + t - 4) if t >= 4 else 0
    t1 = t1.to(tl.uint32); t2 = t2.to(tl.uint32); t3 = t3.to(tl.uint32); t4 = t4.to(tl.uint32)

    c1 = tl.load(CLUST_ptr + t1).to(tl.uint32) if t >= 1 else tl.full((), 0, tl.uint32)
    c2 = tl.load(CLUST_ptr + t2).to(tl.uint32) if t >= 2 else tl.full((), 0, tl.uint32)

    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    p4 = tl.full((), 1597334677, tl.uint32)
    p5 = tl.full((), 0x9E3779B9, tl.uint32)

    h_2g = _h32(t0 ^ (t1 * p1)); tag_2g = _h32(t0 * p2 ^ t1 * p3 ^ p5)
    h_3g = _h32(h_2g ^ (t2 * p2)); tag_3g = _h32(tag_2g ^ t2 * p4)
    h_4g = _h32(h_3g ^ (t3 * p3)); tag_4g = _h32(tag_3g ^ t3 * p1)
    h_5g = _h32(h_4g ^ (t4 * p4)); tag_5g = _h32(tag_4g ^ t4 * p2)
    h_sk = _h32(t0 ^ (t2 * p3) ^ p5); tag_sk = _h32(t0 * p4 ^ t2 * p1 ^ p2)
    h_cl = _h32(t0 ^ (c1 * p1) ^ (c2 * p2) ^ p3); tag_cl = _h32(t0 * p3 ^ c1 * p4 ^ c2 * p1)

    dpb = pid.to(tl.int64) * 28
    if t >= 1:
        bid0 = (h_2g & M0.to(tl.uint32)).to(tl.int64)
        _update_one_bouton_bank(
            bid0, tag_2g.to(tl.int32), tgt,
            tl.load(DP_ptr + dpb + 0), tl.load(DP_ptr + dpb + 1), tl.load(DP_ptr + dpb + 2), tl.load(DP_ptr + dpb + 3),
            lr_w, BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
        )
    if t >= 2:
        bid1 = OFF1 + (h_3g & M1.to(tl.uint32)).to(tl.int64)
        _update_one_bouton_bank(
            bid1, tag_3g.to(tl.int32), tgt,
            tl.load(DP_ptr + dpb + 4), tl.load(DP_ptr + dpb + 5), tl.load(DP_ptr + dpb + 6), tl.load(DP_ptr + dpb + 7),
            lr_w, BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
        )
        bid4 = OFF4 + (h_sk & M4.to(tl.uint32)).to(tl.int64)
        _update_one_bouton_bank(
            bid4, tag_sk.to(tl.int32), tgt,
            tl.load(DP_ptr + dpb + 16), tl.load(DP_ptr + dpb + 17), tl.load(DP_ptr + dpb + 18), tl.load(DP_ptr + dpb + 19),
            lr_w, BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
        )
        bid5 = OFF5 + (h_cl & M5.to(tl.uint32)).to(tl.int64)
        _update_one_bouton_bank(
            bid5, tag_cl.to(tl.int32), tgt,
            tl.load(DP_ptr + dpb + 20), tl.load(DP_ptr + dpb + 21), tl.load(DP_ptr + dpb + 22), tl.load(DP_ptr + dpb + 23),
            lr_w, BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
        )
    if t >= 3:
        bid2 = OFF2 + (h_4g & M2.to(tl.uint32)).to(tl.int64)
        _update_one_bouton_bank(
            bid2, tag_4g.to(tl.int32), tgt,
            tl.load(DP_ptr + dpb + 8), tl.load(DP_ptr + dpb + 9), tl.load(DP_ptr + dpb + 10), tl.load(DP_ptr + dpb + 11),
            lr_w, BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
        )
    if t >= 4:
        bid3 = OFF3 + (h_5g & M3.to(tl.uint32)).to(tl.int64)
        _update_one_bouton_bank(
            bid3, tag_5g.to(tl.int32), tgt,
            tl.load(DP_ptr + dpb + 12), tl.load(DP_ptr + dpb + 13), tl.load(DP_ptr + dpb + 14), tl.load(DP_ptr + dpb + 15),
            lr_w, BT_TAG_ptr, BT_TOT_ptr, BT_TOK_ptr, BT_CNT_ptr, BT_W_ptr,
        )


@triton.jit
def _causal_gamma_k4_kernel(
    IDX_ptr, G_TAG_ptr, G_TOK_ptr, G_POS_ptr, G_CNT_ptr,
    OUT_TOK_ptr, OUT_STR_ptr,
    B, T, BOS_ID, BASE_GEN, SLOTS: tl.constexpr,
):
    """O(1) strictly causal within-document associative cache: orders 1, 2, 3, 4 (grid = B*4)."""
    pid = tl.program_id(0)
    b = pid // 4
    order = pid % 4  # 0=1g, 1=2g, 2=3g, 3=4g

    p1 = tl.full((), 2654435761, tl.uint32)
    p2 = tl.full((), 2246822519, tl.uint32)
    p3 = tl.full((), 3266489917, tl.uint32)
    p4 = tl.full((), 1597334677, tl.uint32)
    mask = tl.full((), SLOTS - 1, tl.uint32)

    tab_base = (b * 4 + order).to(tl.int64) * SLOTS
    seq_base = b.to(tl.int64) * T
    out_base = b.to(tl.int64) * T * 4 + order

    gen = BASE_GEN + b * 256
    doc_pos = 0
    prev_t0 = tl.full((), 0, tl.uint32)
    prev_t1 = tl.full((), 0, tl.uint32)
    prev_t2 = tl.full((), 0, tl.uint32)
    prev_t3 = tl.full((), 0, tl.uint32)
    prev_key = tl.full((), 0, tl.uint32)
    prev_tag = tl.full((), 0, tl.int32)
    has_prev = 0

    for t in range(T):
        tok_i = tl.load(IDX_ptr + seq_base + t)
        tok = tok_i.to(tl.uint32)
        if tok_i == BOS_ID:
            gen = gen + 1
            doc_pos = 0
            has_prev = 0
        else:
            if has_prev == 1:
                slot_p = (prev_key & mask).to(tl.int64)
                off_p = tab_base + slot_p
                old_tag = tl.load(G_TAG_ptr + off_p)
                old_tok = tl.load(G_TOK_ptr + off_p)
                old_cnt = tl.load(G_CNT_ptr + off_p)
                new_cnt = (old_cnt + 1) if ((old_tag == prev_tag) & (old_tok == tok_i)) else 1
                tl.store(G_TAG_ptr + off_p, prev_tag)
                tl.store(G_TOK_ptr + off_p, tok_i)
                tl.store(G_POS_ptr + off_p, doc_pos)
                tl.store(G_CNT_ptr + off_p, new_cnt)

        # Build query key for current token
        ok_ord = doc_pos >= order
        if order == 0:
            hk = _h32(tok * p1)
            tg = (_h32(tok * p2 ^ gen.to(tl.uint32) * p3)).to(tl.int32)
        elif order == 1:
            hk = _h32(tok ^ prev_t0 * p1)
            tg = (_h32(tok * p2 ^ prev_t0 * p3 ^ gen.to(tl.uint32) * p4)).to(tl.int32)
        elif order == 2:
            hk = _h32(tok ^ prev_t0 * p1 ^ prev_t1 * p2)
            tg = (_h32(tok * p3 ^ prev_t0 * p4 ^ prev_t1 * p1 ^ gen.to(tl.uint32) * p2)).to(tl.int32)
        else:
            hk = _h32(tok ^ prev_t0 * p1 ^ prev_t1 * p2 ^ prev_t2 * p3)
            tg = (_h32(tok * p4 ^ prev_t0 * p1 ^ prev_t1 * p2 ^ prev_t2 * p3 ^ gen.to(tl.uint32) * p1)).to(tl.int32)

        out_off = out_base + t.to(tl.int64) * 4
        if ok_ord:
            slot_q = (hk & mask).to(tl.int64)
            off_q = tab_base + slot_q
            st_tag = tl.load(G_TAG_ptr + off_q)
            if st_tag == tg:
                st_tok = tl.load(G_TOK_ptr + off_q)
                st_pos = tl.load(G_POS_ptr + off_q)
                st_cnt = tl.load(G_CNT_ptr + off_q).to(tl.float32)
                dist = (doc_pos - st_pos).to(tl.float32)
                rec = tl.exp(-dist * 0.0015)
                strength = tl.log(1.0 + st_cnt) * rec + 0.5 * rec
                tl.store(OUT_TOK_ptr + out_off, st_tok)
                tl.store(OUT_STR_ptr + out_off, strength.to(tl.bfloat16))
            else:
                tl.store(OUT_TOK_ptr + out_off, -1)
                tl.store(OUT_STR_ptr + out_off, tl.full((), 0.0, tl.bfloat16))
            prev_key = hk
            prev_tag = tg
            has_prev = 1
        else:
            tl.store(OUT_TOK_ptr + out_off, -1)
            tl.store(OUT_STR_ptr + out_off, tl.full((), 0.0, tl.bfloat16))
            has_prev = 0

        prev_t3 = prev_t2; prev_t2 = prev_t1; prev_t1 = prev_t0; prev_t0 = tok
        doc_pos = doc_pos + 1


@triton.jit
def _fused_pure_vocab_head_learn_kernel(
    LOGITS_ptr, BIAS_ptr,
    CAND_TOK_ptr, CAND_VAL_ptr, TGT_ptr,
    OUT_DELTA_ptr, OUT_NLL_ptr, OUT_GB_ptr,
    N, V: tl.constexpr, ROWS_PER_CTA: tl.constexpr, N_CAND: tl.constexpr,
):
    """SRAM-fused 8192-way softcap + 28 sparse Bouton/Gamma candidates + exact 1-hop delta."""
    pid = tl.program_id(0)
    r0 = pid * ROWS_PER_CTA
    cols = tl.arange(0, V)
    bias = tl.load(BIAS_ptr + cols)
    gb_acc = tl.zeros((V,), dtype=tl.float32)

    for r in range(ROWS_PER_CTA):
        row = r0 + r
        if row < N:
            tgt = tl.load(TGT_ptr + row)
            row_off = row.to(tl.int64) * V
            x = tl.load(LOGITS_ptr + row_off + cols).to(tl.float32) + bias
            u = x * (1.0 / 15.0)
            eu = tl.exp(tl.minimum(tl.maximum(2.0 * u, -20.0), 20.0))
            t_u = (eu - 1.0) / (eu + 1.0)
            sc = 15.0 * t_u
            d_sc = 1.0 - t_u * t_u

            cb = row.to(tl.int64) * N_CAND
            for c in tl.static_range(N_CAND):
                ct = tl.load(CAND_TOK_ptr + cb + c)
                cv = tl.load(CAND_VAL_ptr + cb + c)
                sc = tl.where(cols == ct, sc + cv, sc)

            m = tl.max(sc, axis=0)
            ex = tl.exp(sc - m)
            inv_s = 1.0 / tl.maximum(tl.sum(ex, axis=0), 1e-12)
            p = ex * inv_s

            valid = tgt >= 0
            is_tgt = cols == tgt
            p_t = tl.sum(tl.where(is_tgt, p, 0.0), axis=0)
            nll = tl.where(valid, -tl.log(tl.maximum(p_t, 1e-12)), 0.0)
            tl.store(OUT_NLL_ptr + row, nll)

            delta_raw = tl.where(valid, tl.where(is_tgt, 1.0 - p, -p), 0.0)
            delta = delta_raw * d_sc
            tl.store(OUT_DELTA_ptr + row_off + cols, delta.to(tl.bfloat16))
            gb_acc += delta

    tl.store(OUT_GB_ptr + pid.to(tl.int64) * V + cols, gb_acc)


@triton.jit
def _fused_pure_vocab_head_eval_kernel(
    LOGITS_ptr, BIAS_ptr,
    CAND_TOK_ptr, CAND_VAL_ptr, TGT_ptr, OUT_NLL_ptr,
    N, V: tl.constexpr, ROWS_PER_CTA: tl.constexpr, N_CAND: tl.constexpr,
):
    pid = tl.program_id(0)
    r0 = pid * ROWS_PER_CTA
    cols = tl.arange(0, V)
    bias = tl.load(BIAS_ptr + cols)

    for r in range(ROWS_PER_CTA):
        row = r0 + r
        if row < N:
            tgt = tl.load(TGT_ptr + row)
            row_off = row.to(tl.int64) * V
            x = tl.load(LOGITS_ptr + row_off + cols).to(tl.float32) + bias
            u = x * (1.0 / 15.0)
            eu = tl.exp(tl.minimum(tl.maximum(2.0 * u, -20.0), 20.0))
            t_u = (eu - 1.0) / (eu + 1.0)
            sc = 15.0 * t_u

            cb = row.to(tl.int64) * N_CAND
            for c in tl.static_range(N_CAND):
                ct = tl.load(CAND_TOK_ptr + cb + c)
                cv = tl.load(CAND_VAL_ptr + cb + c)
                sc = tl.where(cols == ct, sc + cv, sc)

            m = tl.max(sc, axis=0)
            ex = tl.exp(sc - m)
            inv_s = 1.0 / tl.maximum(tl.sum(ex, axis=0), 1e-12)
            p = ex * inv_s
            valid = tgt >= 0
            p_t = tl.sum(tl.where(cols == tgt, p, 0.0), axis=0)
            nll = tl.where(valid, -tl.log(tl.maximum(p_t, 1e-12)), 0.0)
            tl.store(OUT_NLL_ptr + row, nll)


# ---------------------------------------------------------------------------
# 2. Unsupervised Local Co-Occurrence PPMI + SVD + Clusters (ZERO Backprop!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_unsupervised_sensory_map(tokenizer, vocab_size: int, H: int, device: torch.device, n_clusters: int = 256, n_batches: int = 32):
    """Strictly unsupervised Hebbian co-occurrence PPMI -> semantic embeddings & clusters (<1.5s, ZERO backprop!)."""
    t0 = time.time()
    dl = make_dataloader(tokenizer, 8, MAX_SEQ_LEN, "train")
    cooc = torch.zeros((vocab_size, vocab_size), dtype=torch.float32, device=device)
    cnt = torch.zeros((vocab_size,), dtype=torch.float32, device=device)
    ones_f = torch.ones((8 * (MAX_SEQ_LEN - 1),), dtype=torch.float32, device=device)
    ones_f2 = torch.ones((8 * (MAX_SEQ_LEN - 2),), dtype=torch.float32, device=device)
    for _ in range(n_batches):
        bx, _, _ = next(dl)
        x = bx.long()
        cnt.index_add_(0, x.reshape(-1), torch.ones(x.numel(), dtype=torch.float32, device=device))
        # Lag-1 and lag-2 forward/backward co-occurrence
        a1 = x[:, :-1].reshape(-1); b1 = x[:, 1:].reshape(-1)
        cooc.view(-1).index_add_(0, a1 * vocab_size + b1, ones_f)
        cooc.view(-1).index_add_(0, b1 * vocab_size + a1, ones_f)
        a2 = x[:, :-2].reshape(-1); b2 = x[:, 2:].reshape(-1)
        cooc.view(-1).index_add_(0, a2 * vocab_size + b2, ones_f2 * 0.5)
        cooc.view(-1).index_add_(0, b2 * vocab_size + a2, ones_f2 * 0.5)
    total = cooc.sum().clamp_min(1.0)
    p_i = (cooc.sum(dim=1, keepdim=True) + 1.0) / (total + vocab_size)
    p_j = (cooc.sum(dim=0, keepdim=True) + 1.0) / (total + vocab_size)
    pmi = torch.log(((cooc + 0.1) / total) / (p_i * p_j)).clamp_min(0.0)
    U, S, _ = torch.svd_lowrank(pmi, q=H, niter=3)
    emb = U * S.sqrt().unsqueeze(0)
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    # Fast unsupervised spherical k-means for 256 semantic/syntactic token clusters
    g = torch.Generator(device=device).manual_seed(123)
    # Seed centroids from top-frequency tokens + random
    top_idx = torch.topk(cnt, n_clusters).indices
    cent = emb[top_idx].clone()
    for _ in range(12):
        sim = emb @ cent.T
        cid = sim.argmax(dim=-1)
        new_c = torch.zeros_like(cent)
        new_c.index_add_(0, cid, emb)
        nrm = new_c.norm(dim=-1, keepdim=True)
        cent = torch.where(nrm > 1e-6, new_c / nrm.clamp_min(1e-6), cent)
    clusters = (emb @ cent.T).argmax(dim=-1).to(torch.int32).contiguous()
    del cooc, pmi
    torch.cuda.empty_cache()
    print(f"Unsupervised PPMI sensory map built in {time.time() - t0:.2f}s (V={vocab_size}, H={H}, C={n_clusters})", flush=True)
    return emb.contiguous(), clusters


# ---------------------------------------------------------------------------
# 3. FlyBrainLM-Pure v2 Model
# ---------------------------------------------------------------------------

class FlyBrainLMPureV2(nn.Module):
    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device,
        sem_emb: torch.Tensor, tok_clusters: torch.Tensor, *,
        mode: str = "dfa_semB",
        H: int = 512, L: int = 4, head_dim: int = 64, mlp_w: int = 2048,
        max_batch: int = 16, seed: int = 42, head_chunk: int = 4096,
        win_size: int = 512, n_dense_lags: int = 4,
    ):
        super().__init__()
        assert mode in ("pure_1hop", "dfa_randB", "dfa_semB")
        self.mode = mode
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = 0 if mode == "pure_1hop" else L
        self.mlp_w = mlp_w
        self.DH = head_dim
        self.NH = H // head_dim
        self.n_ind = max(2, self.NH // 2)
        self.head_chunk = head_chunk
        self.win_size = win_size
        self.n_dense_lags = n_dense_lags
        self.tok_clusters = tok_clusters

        g = torch.Generator(device=device).manual_seed(seed)

        # 1. Exact Collision-Free Dense Lag 0..3 Tables (1-hop Benna-Fusi delta plasticity, ZERO B!)
        # 4 * 8192 * 8192 * 2B (bf16) = 536 MB! Keep FP32 master or BF16 + stochastic/direct FP32?
        # 4 * 8192 * 8192 * 4B = 1.07 GB (fits effortlessly in 16GB RTX 5080!)
        self.W_lag = [torch.zeros((vocab_size, vocab_size), dtype=torch.float32, device=device) for _ in range(n_dense_lags)]
        self.lag_cnt = [torch.zeros((vocab_size,), dtype=torch.float32, device=device) for _ in range(n_dense_lags)]

        # 2. 6-Bank Tag-Verified Plastic Sparse Bouton Mushroom Body (ZERO B, Direct 1-Hop!)
        self.bt_sizes = [1 << 21, 1 << 22, 1 << 22, 1 << 22, 1 << 21, 1 << 21]  # 18.87M buckets * 4 = 75.5M sparse plastic synapses
        self.bt_masks = [s - 1 for s in self.bt_sizes]
        self.bt_offs = [0]
        for s in self.bt_sizes[:-1]:
            self.bt_offs.append(self.bt_offs[-1] + s)
        bt_tot = sum(self.bt_sizes)
        self.bt_tag = torch.zeros(bt_tot, dtype=torch.int32, device=device)
        self.bt_tot = torch.zeros(bt_tot, dtype=torch.int32, device=device)
        self.bt_tok = torch.full((bt_tot, 4), -1, dtype=torch.int16, device=device)
        self.bt_cnt = torch.zeros((bt_tot, 4), dtype=torch.int32, device=device)
        self.bt_w = torch.zeros((bt_tot, 4), dtype=torch.float32, device=device)

        # 3. Within-Document O(1) Causal Gamma-Lobe (orders 1..4)
        self.gamma_slots = 2048
        self.g_tag = torch.zeros((max_batch, 4, self.gamma_slots), dtype=torch.int32, device=device)
        self.g_tok = torch.zeros((max_batch, 4, self.gamma_slots), dtype=torch.int32, device=device)
        self.g_pos = torch.zeros((max_batch, 4, self.gamma_slots), dtype=torch.int32, device=device)
        self.g_cnt = torch.zeros((max_batch, 4, self.gamma_slots), dtype=torch.int32, device=device)
        self.gamma_gen = 0

        # Learnable global scalar gates for 6 Bouton EB + 6 Bouton Plastic W + 4 Gamma = 16 channels (direct 1-hop!)
        self.sp_gate_b = torch.tensor(
            [1.0, 1.5, 2.0, 2.0, 0.8, 0.8]   # 6 EB channels
            + [0.5, 0.7, 0.8, 0.8, 0.5, 0.5]  # 6 plastic-W channels
            + [0.5, 1.2, 1.8, 2.2],           # 4 causal gamma orders
            dtype=torch.float32, device=device,
        )
        self.sp_gate_w = torch.zeros(H, 16, dtype=torch.float32, device=device) if self.L > 0 else None
        self.bout = torch.zeros(vocab_size, dtype=torch.float32, device=device)

        # 4. Cortical Broadcast-DFA Stack (when mode != pure_1hop)
        self.layers = []
        self.frozen_tensors = {}
        self.params = {}
        self.use_muon = set()

        def reg(name: str, t: torch.Tensor, muon: bool = False):
            self.params[name] = t
            if muon:
                self.use_muon.add(name)

        reg("bout", self.bout, muon=False)
        reg("sp_gate_b", self.sp_gate_b, muon=False)

        if self.L > 0:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
            freqs = torch.outer(torch.arange(MAX_SEQ_LEN, dtype=torch.float32, device=device), inv_freq)
            self.rope_cos = freqs.cos().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()
            self.rope_sin = freqs.sin().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()

            n_sem = self.NH - self.n_ind
            sem_slopes = [0.30 / (4.0 ** i) for i in range(n_sem)]
            ind_slopes = [0.0005] * self.n_ind
            sem_scales = [1.2 / math.sqrt(head_dim)] * n_sem
            ind_scales = [2.4 / math.sqrt(head_dim)] * self.n_ind
            self.head_slopes = torch.tensor(sem_slopes + ind_slopes, dtype=torch.float32, device=device)
            self.head_scales = torch.tensor(sem_scales + ind_scales, dtype=torch.float32, device=device)

            # Initialize wte from unsupervised PPMI sensory map (zero backprop!)
            self.wte = (sem_emb * math.sqrt(H / float(H))).clone()
            # ZERO-INIT wout, Wo, wd so forward weights align cleanly & instantly to frozen B_root & R_u (Refinetti 2021)!
            self.wout = torch.zeros(H, vocab_size, dtype=torch.float32, device=device)

            # FROZEN B_root: either Pure Random Orthogonal OR Unsupervised PPMI Semantic (NEVER UPDATED!)
            if mode == "dfa_randB":
                self.B_root = _make_orthogonal(vocab_size, H, g, device, scale=1.0 / math.sqrt(vocab_size)).bfloat16()
            else:
                # Normalize columns of sem_emb so RMS matches orthogonal scale
                b_sem = sem_emb.clone()
                b_sem = b_sem / (b_sem.pow(2).mean().sqrt().clamp_min(1e-6)) * (1.0 / math.sqrt(H))
                self.B_root = b_sem.bfloat16().contiguous()
            self.frozen_tensors["B_root"] = self.B_root

            reg("wte", self.wte, muon=False)
            reg("wout", self.wout, muon=True)  # Fast NorMuon alignment of 1-hop readout to frozen B_root!
            reg("sp_gate_w", self.sp_gate_w, muon=False)

            for li in range(self.L):
                P_mix = _make_orthogonal(H, H, g, device, scale=1.0).bfloat16()
                Wo = torch.zeros(3 * H, H, dtype=torch.float32, device=device)
                wu = torch.randn(H, mlp_w, generator=g, device=device) * (1.0 / math.sqrt(H))
                wd = torch.zeros(mlp_w, H, dtype=torch.float32, device=device)
                # Each layer gets its own FROZEN RANDOM orthogonal R_u (NEVER UPDATED!)
                R_u = _make_orthogonal(H, mlp_w, g, device, scale=1.0 / math.sqrt(H)).bfloat16()
                self.frozen_tensors[f"P_mix{li}"] = P_mix
                self.frozen_tensors[f"R_u{li}"] = R_u
                w_l = 1024 if li >= self.L - 1 else win_size
                self.layers.append(dict(P_mix=P_mix, Wo=Wo, wu=wu, wd=wd, R_u=R_u, W=w_l))
                reg(f"l{li}_Wo", Wo, muon=True)
                reg(f"l{li}_wu", wu, muon=True)
                reg(f"l{li}_wd", wd, muon=True)
        else:
            self.wte = None
            self.wout = None
            self.B_root = None

        self.frozen_checksums = {k: float(t.float().sum().item()) for k, t in self.frozen_tensors.items()}
        self.m_st = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.nm_v = {k: torch.zeros((v.shape[0], 1), dtype=torch.float32, device=device) for k, v in self.params.items() if k in self.use_muon}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.params.items() if k not in self.use_muon}
        self.step_i = 0
        self._head_scratch = None
        self._bf = {}
        self.refresh_bf16_cache()

    def verify_frozen_invariants(self) -> float:
        return max((abs(float(t.float().sum().item()) - self.frozen_checksums[k]) for k, t in self.frozen_tensors.items()), default=0.0)

    @torch.no_grad()
    def alignment_metrics(self):
        def cos(a, b):
            if b.norm().item() < 1e-12:
                return 0.0
            return round(float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)), 4)
        out = {"frozen_B_drift": self.verify_frozen_invariants()}
        if self.L > 0:
            out["cos(B_root,woutT)"] = cos(self.B_root, self.wout.T)
            out["cos(R_u0,wd0T)"] = cos(self.layers[0]["R_u"], self.layers[0]["wd"].T)
            out["cos(R_u_top,wd_topT)"] = cos(self.layers[-1]["R_u"], self.layers[-1]["wd"].T)
        return out

    def param_summary(self):
        dense_c = sum(p.numel() for p in self.params.values())
        dense_lag = sum(w.numel() for w in self.W_lag)
        sparse_bt = self.bt_w.numel()
        return dense_c, dense_lag + sparse_bt

    @torch.no_grad()
    def refresh_bf16_cache(self):
        bf = self._bf
        if self.L > 0:
            bf["wout"] = self.wout.bfloat16()
            bf["sp_gate_w"] = self.sp_gate_w.bfloat16()
            for li, ly in enumerate(self.layers):
                bf[f"l{li}_Wo"] = ly["Wo"].bfloat16()
                bf[f"l{li}_wu"] = ly["wu"].bfloat16()
                bf[f"l{li}_wd"] = ly["wd"].bfloat16()

    def _layer_forward(self, li: int, h: torch.Tensor, doc_id: torch.Tensor, cos, sin, B: int, T: int):
        N, H = h.shape
        ly = self.layers[li]
        bf = self._bf
        h_n1_bf, _ = _fused_rms_fwd(h)
        q_all, k_all, v_all = _build_forward_mix_qkv(
            h_n1_bf, ly["P_mix"], doc_id, cos, sin, B, T, self.NH, self.DH, self.n_ind,
        )
        r_4d = torch.empty_like(v_all)
        _flash_forward_mix_kernel[(T // 64, B * self.NH)](
            q_all, k_all, v_all, doc_id, self.head_slopes, self.head_scales, r_4d,
            T, self.NH, W=ly["W"], DH=self.DH, BM=64, BN=64, num_warps=4, num_stages=2,
        )
        r_att = r_4d.transpose(1, 2).reshape(B, T, H)
        h_3d = h_n1_bf.view(B, T, H)
        same1 = (doc_id[:, 1:] == doc_id[:, :-1]).unsqueeze(-1)
        lag1 = torch.zeros_like(h_3d)
        lag1[:, 1:] = torch.where(same1, h_3d[:, :-1], 0)
        same2 = (doc_id[:, 2:] == doc_id[:, :-2]).unsqueeze(-1)
        lag2 = torch.zeros_like(h_3d)
        lag2[:, 2:] = torch.where(same2, h_3d[:, :-2], 0)
        mix_in_bf = torch.cat([r_att, lag1, lag2], dim=-1).reshape(N, 3 * H)
        h = h + (mix_in_bf @ bf[f"l{li}_Wo"]).float()

        h_n2_bf, _ = _fused_rms_fwd(h)
        z_u = (h_n2_bf @ bf[f"l{li}_wu"]).float()
        a = F.relu(z_u)
        a2_bf = (a * a).bfloat16()
        h = h + (a2_bf @ bf[f"l{li}_wd"]).float()
        return h, mix_in_bf, h_n2_bf, a.bfloat16(), a2_bf

    def _build_lag_indices(self, idx: torch.Tensor, doc_id: torch.Tensor):
        """Return lag 0..K-1 flat token indices and validity masks (BOS-isolated)."""
        B, T = idx.shape
        lags = []
        for k in range(self.n_dense_lags):
            if k == 0:
                lags.append((idx.reshape(-1), torch.ones((B * T,), dtype=torch.bool, device=self.dev)))
            else:
                x_k = torch.zeros_like(idx)
                m_k = torch.zeros((B, T), dtype=torch.bool, device=self.dev)
                x_k[:, k:] = idx[:, :-k]
                m_k[:, k:] = (doc_id[:, k:] == doc_id[:, :-k])
                lags.append((x_k.reshape(-1), m_k.reshape(-1)))
        return lags

    @torch.no_grad()
    def forward_and_learn(
        self, idx: torch.Tensor, targets: torch.Tensor, *,
        learn: bool = True, lag_lr: float = 0.85, bt_lr: float = 0.25,
        accum_div: float = 1.0, reduction: str = "mean",
    ) -> torch.Tensor:
        B, T = idx.shape
        N = B * T
        V = self.V
        bf = self._bf
        idx_i32 = idx.to(torch.int32).contiguous()
        doc_id = (idx_i32 == self.bos_id).to(torch.int32).cumsum(dim=1).contiguous()
        tgt_flat = targets.reshape(N).contiguous()
        inv_N = 1.0 / float(max(N, 1))
        sc = inv_N / accum_div
        lags = self._build_lag_indices(idx, doc_id)

        # 1. Sparse 6-Bank Plastic Bouton + 4-Order Causal Gamma Lookup
        bt_tok = torch.empty((N, 24), dtype=torch.int32, device=self.dev)
        bt_eb = torch.empty((N, 24), dtype=torch.bfloat16, device=self.dev)
        bt_w = torch.empty((N, 24), dtype=torch.bfloat16, device=self.dev)
        bt_bid = torch.empty((N, 6), dtype=torch.int32, device=self.dev)
        _plastic_bouton_lookup_kernel[(N,)](
            idx_i32, self.tok_clusters,
            self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt, self.bt_w,
            bt_tok, bt_eb, bt_w, bt_bid, B, T,
            self.bt_masks[0], self.bt_masks[1], self.bt_masks[2], self.bt_masks[3], self.bt_masks[4], self.bt_masks[5],
            self.bt_offs[1], self.bt_offs[2], self.bt_offs[3], self.bt_offs[4], self.bt_offs[5],
            num_warps=1,
        )

        gam_tok = torch.empty((B, T, 4), dtype=torch.int32, device=self.dev)
        gam_str = torch.empty((B, T, 4), dtype=torch.bfloat16, device=self.dev)
        base_gen = self.gamma_gen
        self.gamma_gen += B * 256 + 16
        _causal_gamma_k4_kernel[(B * 4,)](
            idx_i32, self.g_tag, self.g_tok, self.g_pos, self.g_cnt,
            gam_tok, gam_str, B, T, self.bos_id, base_gen, SLOTS=self.gamma_slots, num_warps=1,
        )

        cand_tok_i32 = torch.cat([bt_tok, gam_tok.view(N, 4)], dim=-1).contiguous()  # [N, 28]
        bt_eb_f = bt_eb.float()
        bt_w_f = bt_w.float()
        gam_f = gam_str.view(N, 4).float()

        # 2. Forward Cortical Stack (when L > 0)
        presyn = []
        h_top_bf = None
        if self.L > 0:
            cos = self.rope_cos[:, :, :T, :]
            sin = self.rope_sin[:, :, :T, :]
            x0_bf, _ = _fused_rms_fwd(self.wte[idx].reshape(N, self.H))
            h = x0_bf.float()
            for li in range(self.L):
                h, mix_in_bf, h_n2_bf, a_bf, a2_bf = self._layer_forward(li, h, doc_id, cos, sin, B, T)
                if learn:
                    presyn.append((mix_in_bf, h_n2_bf, a_bf, a2_bf))
            h_top_bf, _ = _fused_rms_fwd(h)
            z_sp = (h_top_bf @ bf["sp_gate_w"]).float() + self.sp_gate_b
        else:
            z_sp = self.sp_gate_b.unsqueeze(0).expand(N, 16)

        g_sp = F.softplus(z_sp)  # [N, 16]
        if learn:
            bt_keep = (torch.rand((N, 1), device=self.dev) > 0.15).float()
        else:
            bt_keep = 1.0

        # Combine EB + Plastic-W for each of 6 Bouton banks (4 slots each) + 4 Gamma orders -> [N, 28]
        bt_val_list = []
        for bi in range(6):
            eb_c = bt_eb_f[:, 4 * bi : 4 * bi + 4]
            w_c = bt_w_f[:, 4 * bi : 4 * bi + 4]
            g_eb = g_sp[:, bi : bi + 1] * bt_keep
            g_w = g_sp[:, 6 + bi : 6 + bi + 1] * bt_keep
            bt_val_list.append(eb_c * g_eb + w_c * g_w)
        gam_val = gam_f * g_sp[:, 12:16]
        cand_val = torch.cat(bt_val_list + [gam_val], dim=-1).contiguous()  # [N, 28]

        CS = self.head_chunk
        if not learn:
            losses_flat = torch.empty((N,), dtype=torch.float32, device=self.dev)
            for s0 in range(0, N, CS):
                s1 = min(s0 + CS, N)
                S = s1 - s0
                lg = torch.zeros((S, V), dtype=torch.float32, device=self.dev)
                for k, (xk, mk) in enumerate(lags):
                    lg.add_(self.W_lag[k][xk[s0:s1]] * mk[s0:s1].unsqueeze(-1))
                if self.L > 0:
                    lg.add_((h_top_bf[s0:s1] @ bf["wout"]).float())
                _fused_pure_vocab_head_eval_kernel[(triton.cdiv(S, 16),)](
                    lg.bfloat16(), self.bout, cand_tok_i32[s0:s1], cand_val[s0:s1], tgt_flat[s0:s1],
                    losses_flat[s0:s1], S, V=V, ROWS_PER_CTA=16, N_CAND=28, num_warps=8,
                )
            if reduction == "none":
                return losses_flat.view(B, T)
            valid = tgt_flat >= 0
            return losses_flat.sum() / valid.sum().clamp_min(1).float()

        # ---------------- TRAIN (100% REAL ZERO-BACKPROP!) ----------------
        rows_per_cta = 16
        n_ctas = triton.cdiv(CS, rows_per_cta)
        if self._head_scratch is None or self._head_scratch[0].shape[0] != CS:
            self._head_scratch = (
                torch.empty((CS, V), dtype=torch.bfloat16, device=self.dev),
                torch.empty((n_ctas, V), dtype=torch.float32, device=self.dev),
                torch.empty((CS,), dtype=torch.float32, device=self.dev),
            )
        delta_buf, gb_part_buf, nll_buf = self._head_scratch
        u_broad = torch.empty((N, self.H), dtype=torch.float32, device=self.dev) if self.L > 0 else None
        dp_sp_all = torch.empty((N, 28), dtype=torch.float32, device=self.dev)
        cand_tok_i64 = cand_tok_i32.clamp_min(0).long()
        tot_loss = torch.zeros((), dtype=torch.float32, device=self.dev)
        tot_valid = torch.zeros((), dtype=torch.int64, device=self.dev)
        g_wout_acc = torch.zeros((self.H, V), dtype=torch.float32, device=self.dev) if self.L > 0 else None
        g_bout_acc = torch.zeros((V,), dtype=torch.float32, device=self.dev)

        for s0 in range(0, N, CS):
            s1 = min(s0 + CS, N)
            S = s1 - s0
            nc = triton.cdiv(S, rows_per_cta)
            delta_bf = delta_buf[:S]
            gb_part = gb_part_buf[:nc]
            nll_s = nll_buf[:S]

            lg = torch.zeros((S, V), dtype=torch.float32, device=self.dev)
            for k, (xk, mk) in enumerate(lags):
                lg.add_(self.W_lag[k][xk[s0:s1]] * mk[s0:s1].unsqueeze(-1))
            if self.L > 0:
                hs = h_top_bf[s0:s1]
                lg.add_((hs @ bf["wout"]).float())

            _fused_pure_vocab_head_learn_kernel[(nc,)](
                lg.bfloat16(), self.bout, cand_tok_i32[s0:s1], cand_val[s0:s1], tgt_flat[s0:s1],
                delta_bf, nll_s, gb_part, S, V=V, ROWS_PER_CTA=rows_per_cta, N_CAND=28, num_warps=8,
            )
            valid = tgt_flat[s0:s1] >= 0
            tot_loss = tot_loss + nll_s.sum()
            tot_valid = tot_valid + valid.sum()
            g_bout_acc.add_(gb_part.sum(dim=0))
            dp_sp_all[s0:s1] = delta_bf.gather(1, cand_tok_i64[s0:s1]).float()

            # Direct 1-hop Benna-Fusi delta plasticity on Dense Lag 0..3 tables (ZERO B matrix, ZERO backprop!)
            d_f = delta_bf.float()
            for k, (xk, mk) in enumerate(lags):
                xks = xk[s0:s1]
                mks = mk[s0:s1]
                # Increment visit counts and scale step by Benna-Fusi stiffness 1/sqrt(1 + 0.02*cnt)
                self.lag_cnt[k].index_add_(0, xks, mks.float())
                row_lr = (lag_lr / (1.0 + 0.35 * k)) * torch.rsqrt(1.0 + 0.02 * self.lag_cnt[k][xks]) * mks.float()
                self.W_lag[k].index_add_(0, xks, d_f * row_lr.unsqueeze(-1))

            if self.L > 0:
                # 1-hop readout delta & SINGLE FROZEN broadcast dopamine u = delta @ B_root_FROZEN
                u_broad[s0:s1] = (delta_bf @ self.B_root).float()
                g_wout_acc.add_((hs.T @ delta_bf).float())

        self.g_acc["bout"].add_(g_bout_acc, alpha=sc)

        # Direct 1-hop gate updates for 16 Bouton/Gamma channels
        d_g_cols = []
        sig_z = torch.sigmoid(z_sp)
        for bi in range(6):
            d_eb = (dp_sp_all[:, 4 * bi : 4 * bi + 4] * bt_eb_f[:, 4 * bi : 4 * bi + 4]).sum(dim=-1) * bt_keep.squeeze(-1)
            d_g_cols.append(d_eb)
        for bi in range(6):
            d_w = (dp_sp_all[:, 4 * bi : 4 * bi + 4] * bt_w_f[:, 4 * bi : 4 * bi + 4]).sum(dim=-1) * bt_keep.squeeze(-1)
            d_g_cols.append(d_w)
        for gi in range(4):
            d_g_cols.append(dp_sp_all[:, 24 + gi] * gam_f[:, gi])
        d_gsp = torch.stack(d_g_cols, dim=-1) * sig_z  # [N, 16]
        self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)
        if self.L > 0:
            self.g_acc["sp_gate_w"].add_((h_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)

        # Direct 1-hop sparse Bouton count + weight plasticity (ZERO B!)
        # Scale dp by plastic gate so weight update matches forward contribution
        dp_bt = dp_sp_all.clone()
        for bi in range(6):
            dp_bt[:, 4 * bi : 4 * bi + 4] *= (g_sp[:, 6 + bi : 6 + bi + 1] * bt_keep)
        _plastic_bouton_update_kernel[(N,)](
            idx_i32, self.tok_clusters, tgt_flat.to(torch.int32), dp_bt.contiguous(),
            self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt, self.bt_w,
            B, T, bt_lr,
            self.bt_masks[0], self.bt_masks[1], self.bt_masks[2], self.bt_masks[3], self.bt_masks[4], self.bt_masks[5],
            self.bt_offs[1], self.bt_offs[2], self.bt_offs[3], self.bt_offs[4], self.bt_offs[5],
            num_warps=1,
        )

        # Parallel Broadcast-DFA Cortical Update (ZERO backward sweep, ZERO chain rule, FROZEN B_root & R_u!)
        if self.L > 0:
            self.g_acc["wout"].add_(g_wout_acc, alpha=sc)
            u_bf = u_broad.bfloat16()
            for li in range(self.L):
                mix_in_bf, h_n2_bf, a_bf, a2_bf = presyn[li]
                self.g_acc[f"l{li}_Wo"].add_((mix_in_bf.T @ u_bf).float(), alpha=sc)
                self.g_acc[f"l{li}_wd"].add_((a2_bf.T @ u_bf).float(), alpha=sc)
                e_u = ((u_bf @ self.layers[li]["R_u"]).float() * (2.0 * a_bf.float())).bfloat16()
                self.g_acc[f"l{li}_wu"].add_((h_n2_bf.T @ e_u).float(), alpha=sc)
            presyn.clear()
            self.g_acc["wte"].index_add_(0, idx.reshape(-1), u_broad * sc)

        return tot_loss / tot_valid.clamp_min(1).float()

    @torch.no_grad()
    def step_local_optimizer(self, lr: float, emb_lr: float, wd: float, muon_lr: float = 0.042):
        self.step_i += 1
        bc1 = 1.0 - 0.8 ** self.step_i
        bc2 = 1.0 - 0.95 ** self.step_i
        muon_beta = min(0.95, 0.85 + 0.10 * min(self.step_i / 200.0, 1.0))

        muon_groups = {}
        muon_m_all, muon_g_all = [], []
        adam_p, adam_g, adam_m, adam_v, adam_lr = [], [], [], [], []
        for k, p in self.params.items():
            g, m = self.g_acc[k], self.m_st[k]
            if k in self.use_muon:
                muon_m_all.append(m); muon_g_all.append(g)
                muon_groups.setdefault(tuple(p.shape), []).append((p, m, g, self.nm_v[k]))
            else:
                adam_p.append(p); adam_g.append(g); adam_m.append(m); adam_v.append(self.v_st[k])
                adam_lr.append(emb_lr if k == "wte" else (lr * 4.0 if k.startswith("sp_gate") else lr))

        if adam_p:
            torch._foreach_mul_(adam_m, 0.8); torch._foreach_add_(adam_m, adam_g, alpha=0.2)
            torch._foreach_mul_(adam_v, 0.95); torch._foreach_addcmul_(adam_v, adam_g, adam_g, value=0.05)
            denom = torch._foreach_sqrt(torch._foreach_div(adam_v, bc2))
            torch._foreach_add_(denom, 1e-10)
            step_dirs = torch._foreach_div(torch._foreach_div(adam_m, bc1), denom)
            for p, sd, cl in zip(adam_p, step_dirs, adam_lr):
                p.add_(sd, alpha=cl)
            torch._foreach_zero_(adam_g)

        if muon_m_all:
            torch._foreach_mul_(muon_m_all, muon_beta); torch._foreach_add_(muon_m_all, muon_g_all, alpha=1.0 - muon_beta)
            for shape, items in muon_groups.items():
                ps = [it[0] for it in items]; ms = [it[1] for it in items]
                gs = [it[2] for it in items]; vs = [it[3] for it in items]
                stacked = torch.stack(gs, dim=0) * (1.0 - muon_beta) + torch.stack(ms, dim=0) * muon_beta
                v_stack = torch.stack(vs, dim=0)
                u_batch = _kp_normuon_batched(stacked, v_stack, -1)
                for idx_i, v_i in enumerate(v_stack.unbind(0)):
                    vs[idx_i].copy_(v_i)
                scale = math.sqrt(max(1.0, shape[0] / float(shape[1])))
                p_stack = torch.stack(ps, dim=0)
                mask = (u_batch * p_stack) <= 0.0
                p_new = p_stack - (muon_lr * wd) * p_stack * mask + (muon_lr * scale) * u_batch
                for idx_i, p_u in enumerate(p_new.unbind(0)):
                    ps[idx_i].copy_(p_u)
            torch._foreach_zero_(muon_g_all)
        self.refresh_bf16_cache()

    @torch.no_grad()
    def forward(self, idx, targets=None, reduction="mean"):
        assert targets is not None
        return self.forward_and_learn(idx, targets, learn=False, reduction=reduction)


def main():
    MODE = os.environ.get("FB_MODE", "dfa_semB")
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "8"))
    H_DIM = int(os.environ.get("FB_H", "512"))
    L_LAYERS = int(os.environ.get("FB_L", "4"))
    MLP_W = int(os.environ.get("FB_MLP", "2048"))
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", "30"))
    SEED = int(os.environ.get("FB_SEED", "42"))
    LR = float(os.environ.get("FB_LR", "8.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "0.25"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.045"))
    LAG_LR = float(os.environ.get("FB_LAG_LR", "0.85"))
    BT_LR = float(os.environ.get("FB_BT_LR", "0.25"))
    WD = float(os.environ.get("FB_WD", "0.15"))

    torch._dynamo.config.cache_size_limit = 64
    torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    bos_id = tokenizer.get_bos_token_id()

    sem_emb, tok_clusters = build_unsupervised_sensory_map(tokenizer, vocab_size, H_DIM, device)

    model = FlyBrainLMPureV2(
        vocab_size, bos_id, device, sem_emb, tok_clusters,
        mode=MODE, H=H_DIM, L=L_LAYERS, mlp_w=MLP_W,
        max_batch=max(DEVICE_BATCH_SIZE, 16), seed=SEED,
    )
    dc, sp = model.param_summary()
    base_mb = torch.cuda.memory_allocated() / 1048576.0
    print(
        f"FlyBrainLM-Pure-v2 | mode={MODE} H={H_DIM} L={L_LAYERS} MLP={MLP_W} | "
        f"Cortical={dc/1e6:.2f}M 1HopSyn={sp/1e6:.1f}M | base_vram={base_mb:.0f}MB",
        flush=True,
    )
    print(f"Step 0 align: {json.dumps(model.alignment_metrics())}", flush=True)

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    grad_accum = max(1, TOTAL_BATCH_SIZE // (DEVICE_BATCH_SIZE * MAX_SEQ_LEN))
    total_training_time = 0.0
    step = 0

    while True:
        torch.cuda.synchronize()
        t0 = time.time()
        prog = min(total_training_time / max(BUDGET_SEC, 1.0), 1.0)
        lrm = 1.0 if prog < 0.55 else max((1.0 - prog) / 0.45, 0.005)
        step_loss = 0.0
        for _ in range(grad_accum):
            bx, by, _ = next(train_loader)
            lt = model.forward_and_learn(
                bx, by, learn=True, lag_lr=LAG_LR * lrm, bt_lr=BT_LR * lrm, accum_div=float(grad_accum),
            )
            step_loss += float(lt.item()) / grad_accum
        model.step_local_optimizer(lr=LR * lrm, emb_lr=EMB_LR * lrm, wd=WD * max(1.0 - prog, 0.0), muon_lr=MUON_LR * lrm)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if step > 5:
            total_training_time += dt
        step += 1
        if step in (25, 100, 300, 600) or step % 500 == 0:
            print(f"ALIGN step={step:04d} ({100*prog:4.1f}%) loss={step_loss:.4f} dt={dt*1000:.1f}ms {json.dumps(model.alignment_metrics())}", flush=True)
        if step > 5 and total_training_time >= BUDGET_SEC:
            break

    peak_mb = torch.cuda.max_memory_allocated() / 1048576.0
    assert model.verify_frozen_invariants() == 0.0, "Frozen feedback matrix changed!"
    model.eval()
    with autocast_ctx:
        val_bpb = evaluate_bpb(model, tokenizer, min(DEVICE_BATCH_SIZE, 8))
    print("---")
    print(f"mode:             {MODE}")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"peak_vram_mb:     {peak_mb:.1f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"final_align:      {json.dumps(model.alignment_metrics())}")


if __name__ == "__main__":
    main()
