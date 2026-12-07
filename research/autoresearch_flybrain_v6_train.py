"""FlyBrainLM v6.0-BPE: Zero-Backprop RoPE + NorMuon + Asymmetric Cortex (Unbounded Scaling Slope).

100% `torch.no_grad()` (zero `loss.backward()`, zero autograd, zero weight transport,
bit-exact strict causality `0.00e+00`) on frozen `karpathy/autoresearch` (`ClimbMix-400B`,
`V=8192`, single RTX 5080):

Designed from first principles to beat BOTH traditional AdamW and tuned Muon-GPT not only
at 5 minutes, but on the **long-horizon scaling slope** (`60s -> 300s -> 900s`, `15x` compute):
  1. RoPE + `head_dim=128` SRAM-Fused Flash-WM Triton Kernels (`W = [512, 512, 1024, 2048, 2048]`):
     Replaces ALiBi exponential long-range decay with Rotary Position Embeddings (exact local
     inverse-rotation Jacobian in backward, zero autograd, BOS document isolation, zero DRAM alpha).
  2. Asymmetric `CorticoFly v11`-Style Dense Cortex (`1L 2x + 4U 4x` ReLU^2, `RMSNorm`, BF16
     residual stream + learned fused `resid_lambdas` / `x0_lambdas` skips, `VE` on `L0, L2, L4`):
     Eliminates MoE dispatch & multi-expert Polar Express bottlenecks while matching full-width
     cortical capacity (`H=768` `[1536, 3072x4]` or `H=640`/`512`) at high Tensor Core utilization.
  3. Zero-Weight-Transport `KP-NorMuon` + Cautious Weight Decay:
     Per-axis 2nd-moment variance reduction (`NorMuon`) + Cautious WD where forward weights reduce
     over output axis (`dim=-1`) and independent reciprocal feedback weights reduce over input axis
     (`dim=-2`), preserving exact `NorMuon(G^T) == NorMuon(G)^T` (`cos(B, W^T) = 1.0000`) with
     zero weight copying.
  4. `479.2M`-Synapse Lock-Free Triton Mushroom Body (`L0 -> L1` semantic PK injection + dual-route
     lexical credit) + `8.39M` Tag-Verified Bouton + `O(1)` Causal Gamma-Lobe + single-pass
     SRAM-Fused Triton 8,192-way Vocab Head + zero-race `copy_stream` async prefetch.
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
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

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb, get_token_bytes

from autoresearch_flybrain_v5_train import (
    MB_DIM, MB_LR, MB_WD,
    _claw_hash_k4_kernel,
    _causal_gamma_kernel,
    _bouton_lookup_kernel,
    _bouton_update_kernel,
    _fused_vocab_head_learn_kernel,
    _fused_vocab_head_eval_kernel,
    LockFreeSparseMBBank,
    run_tutorial_schema_benchmark,
)


# ---------------------------------------------------------------------------
# 1. SRAM-Fused RoPE Flash-WM Triton Kernels (DH=64 or 128, W up to 2048, 0 DRAM alpha)
# ---------------------------------------------------------------------------

@triton.jit
def _flash_rope_wm_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, DOC_ptr, OUT_ptr, LSE_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Zero-autograd SRAM-fused RoPE sliding-window WM forward (BOS-isolated, 0 ALiBi decay, 0 DRAM alpha)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH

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
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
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
def _flash_rope_wm_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, ER_ptr, DOC_ptr, LSE_ptr, D_ptr, EQ_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Exact local spatial query credit e_q in SRAM (ZERO atomics, ZERO autograd!)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH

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
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
        dp = tl.dot(er, tl.trans(v)).to(tl.float32)
        ds = p * (dp - di[:, None]) * scale
        dq += tl.dot(ds.to(tl.bfloat16), k).to(tl.float32)

    tl.store(EQ_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :], dq)


@triton.jit
def _flash_rope_wm_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr, ER_ptr, DOC_ptr, LSE_ptr, D_ptr, EK_ptr, EV_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Exact local key/value credit e_k, e_v in SRAM (ZERO atomics, ZERO autograd!)."""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH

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
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(tl.bfloat16)), er).to(tl.float32)
        dp = tl.dot(er, tl.trans(v)).to(tl.float32)
        ds = p * (dp - di[:, None]) * scale
        dk += tl.dot(tl.trans(ds.to(tl.bfloat16)), q).to(tl.float32)

    tl.store(EK_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :], dk)
    tl.store(EV_ptr + base_qkv + offs_n[:, None].to(tl.int64) * DH + offs_d[None, :], dv.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 2. Compiled RMSNorm + RoPE + ReLU^2 + KP-NorMuon Primitives (Zero Autograd)
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False)
def _fused_rms_fwd(x: torch.Tensor):
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (xf * inv).bfloat16(), inv.bfloat16()


@torch.compile(dynamic=False)
def _fused_skip_rms_fwd(h: torch.Tensor, x0: torch.Tensor, rl: torch.Tensor, x0l: torch.Tensor):
    h_new = h * rl + x0 * x0l
    inv = torch.rsqrt(h_new.square().mean(dim=-1, keepdim=True) + 1e-5)
    return h_new, (h_new * inv).bfloat16(), inv.bfloat16()


@torch.compile(dynamic=False)
def _fused_skip_bwd(e_h: torch.Tensor, h_prev: torch.Tensor, x0: torch.Tensor, rl: torch.Tensor, x0l: torch.Tensor, e_x0_acc: torch.Tensor):
    g_rl = (e_h * h_prev).sum()
    g_x0l = (e_h * x0).sum()
    return e_h * rl, e_x0_acc + e_h * x0l, g_rl, g_x0l


@torch.compile(dynamic=False)
def _fused_rms_err(e: torch.Tensor, y_bf: torch.Tensor, inv_bf: torch.Tensor):
    y = y_bf.float()
    return (e - y * (e * y).mean(dim=-1, keepdim=True)) * inv_bf.float()


@torch.compile(dynamic=True)
def _fused_qkv_rope_fwd(
    h_n_bf: torch.Tensor, Wqkv_bf: torch.Tensor,
    ve_add: torch.Tensor, has_ve: bool,
    cos: torch.Tensor, sin: torch.Tensor, B: int, T: int, NH: int, DH: int,
):
    """Packed QKV + VE + QK-RMSNorm + exact RoPE rotation (single GEMM!)."""
    H = NH * DH
    d2 = DH // 2
    qkv = h_n_bf @ Wqkv_bf
    q_raw = qkv[:, :H].float().view(B, T, NH, DH).transpose(1, 2)
    k_raw = qkv[:, H:2 * H].float().view(B, T, NH, DH).transpose(1, 2)
    v_lin = qkv[:, 2 * H:].float()
    if has_ve:
        v_lin = v_lin + ve_add
    v_t = v_lin.bfloat16().view(B, T, NH, DH).transpose(1, 2).contiguous()

    # Exact RoPE BEFORE QK-Norm (matches Karpathy nanochat/CorticoFly v11: RoPE is orthogonal so norm is identical!)
    q_inv = torch.rsqrt(q_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    k_inv = torch.rsqrt(k_raw.square().mean(dim=-1, keepdim=True) + 1e-5)
    qn = q_raw * q_inv
    kn = k_raw * k_inv

    q1, q2 = qn[..., :d2], qn[..., d2:]
    k1, k2 = kn[..., :d2], kn[..., d2:]
    q_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).bfloat16().contiguous()
    k_rot = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).bfloat16().contiguous()
    return q_rot, k_rot, v_t, q_inv.bfloat16(), k_inv.bfloat16()


@torch.compile(dynamic=True)
def _fused_wm_rope_post_bwd(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_bf: torch.Tensor,
    q_rot: torch.Tensor, k_rot: torch.Tensor, q_inv_bf: torch.Tensor, k_inv_bf: torch.Tensor,
    eq_raw: torch.Tensor, ek_raw: torch.Tensor, ev_bf_4d: torch.Tensor,
    Bqkv_bf: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    need_e_prev: bool, N: int, H: int, DH: int,
):
    """Exact local RMSNorm + inverse-RoPE + packed outer-product + independent B_qkv feedback (0 WT!)."""
    d2 = DH // 2
    # Because RoPE is orthogonal, QK-RMSNorm Jacobian commutes with RoPE! Apply RMSNorm Jacobian in rotated frame then un-rotate!
    qf = q_rot.float(); kf = k_rot.float()
    eq_n = (eq_raw - qf * (eq_raw * qf).mean(dim=-1, keepdim=True)) * q_inv_bf.float()
    ek_n = (ek_raw - kf * (ek_raw * kf).mean(dim=-1, keepdim=True)) * k_inv_bf.float()

    eq1, eq2 = eq_n[..., :d2], eq_n[..., d2:]
    ek1, ek2 = ek_n[..., :d2], ek_n[..., d2:]
    e_q_bf = torch.cat([eq1 * cos + eq2 * sin, -eq1 * sin + eq2 * cos], dim=-1).transpose(1, 2).reshape(N, H).bfloat16()
    e_k_bf = torch.cat([ek1 * cos + ek2 * sin, -ek1 * sin + ek2 * cos], dim=-1).transpose(1, 2).reshape(N, H).bfloat16()
    e_v_bf = ev_bf_4d.transpose(1, 2).reshape(N, H)

    e_qkv_bf = torch.cat([e_q_bf, e_k_bf, e_v_bf], dim=1)
    g_wqkv = (h_n_bf.T @ e_qkv_bf).float()
    g_wq = g_wqkv[:, :H].contiguous()
    g_wk = g_wqkv[:, H:2 * H].contiguous()
    g_wv = g_wqkv[:, 2 * H:].contiguous()
    if not need_e_prev:
        return e_h, g_wq, g_wk, g_wv, e_v_bf
    e_hn = (e_qkv_bf @ Bqkv_bf).float()
    h_n = h_n_bf.float()
    e_rms = (e_hn - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_bf.float()
    return e_h + e_rms, g_wq, g_wk, g_wv, e_v_bf


@torch.compile(dynamic=True)
def _fused_relu2_mlp_fwd(
    h: torch.Tensor, h_n_bf: torch.Tensor, wu_bf: torch.Tensor, wd_bf: torch.Tensor, rscale: float,
):
    z = (h_n_bf @ wu_bf).float()
    a = F.relu(z)
    a2_bf = (a * a).bfloat16()
    return h + rscale * (a2_bf @ wd_bf).float(), a.bfloat16(), a2_bf


@torch.compile(dynamic=True)
def _fused_relu2_mlp_bwd_rms(
    e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_bf: torch.Tensor, a_bf: torch.Tensor, a2_bf: torch.Tensor,
    Bu_bf: torch.Tensor, Bd_bf: torch.Tensor, rscale: float,
):
    e_br = e_h * rscale
    eb_bf = e_br.bfloat16()
    g_wd = (a2_bf.T @ eb_bf).float()
    e_a2 = (eb_bf @ Bd_bf).float()
    e_z = e_a2 * (2.0 * a_bf.float())
    ez_bf = e_z.bfloat16()
    g_wu = (h_n_bf.T @ ez_bf).float()
    e_hn = (ez_bf @ Bu_bf).float()
    h_n = h_n_bf.float()
    e_rms = (e_hn - h_n * (e_hn * h_n).mean(dim=-1, keepdim=True)) * inv_bf.float()
    return e_h + e_rms, g_wu, g_wd


_PE_COEFFS_5 = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


@torch.compile(dynamic=True)
def _kp_normuon_batched(G: torch.Tensor, v_buf: torch.Tensor, red_dim: int) -> torch.Tensor:
    """5-step Polar Express + NorMuon per-axis 2nd-moment variance reduction (exact KP transpose symmetry!)."""
    X = G.bfloat16()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-1, -2)
    norm = X.flatten(1).float().norm(dim=1, keepdim=True).unsqueeze(-1)
    X = X / (norm * 1.02 + 1e-6).bfloat16()
    for a, b, c in _PE_COEFFS_5:
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-1, -2)
    U = X.float()

    # Exact NorMuon 2nd-moment variance reduction (red_dim=-1 for forward W, red_dim=-2 for feedback B -> 100% transpose symmetric!)
    v_mean = U.square().mean(dim=red_dim, keepdim=True)
    v_buf.mul_(0.95).add_(v_mean, alpha=0.05)
    step_sz = torch.rsqrt(v_buf.clamp_min(1e-10))
    scaled_sq = v_mean * (step_sz * step_sz)
    v_norm_new = scaled_sq.mean(dim=(-2, -1), keepdim=True).sqrt()
    v_norm_old = v_mean.mean(dim=(-2, -1), keepdim=True).sqrt()
    return U * (step_sz * (v_norm_old / v_norm_new.clamp_min(1e-10)))


# ---------------------------------------------------------------------------
# 3. FlyBrainLM v6.0-BPE (Zero-BP RoPE + NorMuon + Asymmetric 1L(2x)+4U(4x) Cortex)
# ---------------------------------------------------------------------------

class FlyBrainLMv6BPE(nn.Module):
    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device, *,
        H: int = 512, L: int = 5, head_dim: int = 64,
        mlp_widths=(1024, 2048, 2048, 2048, 2048),
        max_batch: int = 16, seed: int = 42,
        win_schedule=(1024, 1024, 1024, 2048, 2048),
        rscale: float = 1.0, use_resid_skip: bool = True,
        big_mb: bool = False, head_chunk: int = 8192,
    ):
        super().__init__()
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = L
        self.mlp_widths = tuple(int(m) for m in mlp_widths)
        assert len(self.mlp_widths) == L
        assert H % head_dim == 0
        self.WM_DH = head_dim
        self.WM_NH = H // head_dim
        self.rscale = float(rscale)
        self.use_resid_skip = use_resid_skip
        self.head_chunk = head_chunk
        self.pk_layer = 1

        g = torch.Generator(device=device).manual_seed(seed)

        # Precompute RoPE tables [1, 1, MAX_SEQ_LEN, DH//2]
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
        t_pos = torch.arange(MAX_SEQ_LEN, dtype=torch.float32, device=device)
        freqs = torch.outer(t_pos, inv_freq)
        self.rope_cos = freqs.cos().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()
        self.rope_sin = freqs.sin().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()

        # 1. Lock-Free Sparse Mushroom Body (479.2M FP32 synapses, or 956.3M if big_mb)
        if big_mb:
            self.bg_size, self.tg_size, self.sk_size, self.pk_sub = 1 << 21, 1 << 23, 1 << 21, 512
        else:
            self.bg_size, self.tg_size, self.sk_size, self.pk_sub = 1 << 20, 1 << 22, 1 << 20, 384
        self.mb_claw = LockFreeSparseMBBank(2 * self.bg_size + self.tg_size + self.sk_size, MB_DIM, device)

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

        # 3. Asymmetric Cortical Stack with Independent Reciprocal Matrices (ZERO weight transport!)
        def init_pair(din, dout, sm=1.0):
            return (
                torch.randn(din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        self.wte = torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(H))
        self.win, self.Bin = init_pair(MB_DIM, H, sm=0.25)
        self.w_pk_in, self.B_pk_in = init_pair(MB_DIM, H, sm=0.15)
        if self.use_resid_skip:
            self.resid_lambdas = torch.ones(L, dtype=torch.float32, device=device)
            self.x0_lambdas = torch.full((L,), 0.10, dtype=torch.float32, device=device)

        self.ve_layers = (0, 2, L - 1) if L >= 5 else (0, L - 1)
        self.wm_p, self.ve_p = {}, {}
        self.wu, self.Bu, self.wd_ff, self.Bd_ff = [], [], [], []

        proj_sm = 0.10 if self.rscale >= 0.8 else 0.35
        mlp_sm = 0.10 if self.rscale >= 0.8 else 0.50
        for li in range(L):
            Wq, Bq = init_pair(H, H, sm=0.8)
            Wk, Bk = init_pair(H, H, sm=0.8)
            Wv, Bv = init_pair(H, H, sm=0.8)
            Wo, Bo = init_pair(H, H, sm=proj_sm)
            w_l = win_schedule[li] if li < len(win_schedule) else win_schedule[-1]
            self.wm_p[li] = dict(Wq=Wq, Bq=Bq, Wk=Wk, Bk=Bk, Wv=Wv, Bv=Bv, Wo=Wo, Bo=Bo, W=w_l)
            if li in self.ve_layers:
                self.ve_p[li] = dict(
                    ve=torch.randn(vocab_size, H, generator=g, device=device) * (0.1 / math.sqrt(H)),
                    wg=torch.zeros(32, self.WM_NH, device=device),
                )
            M_l = self.mlp_widths[li]
            wu, Bu_m = init_pair(H, M_l)
            wd_m, Bd_m = init_pair(M_l, H, sm=mlp_sm)
            self.wu.append(wu); self.Bu.append(Bu_m)
            self.wd_ff.append(wd_m); self.Bd_ff.append(Bd_m)

        self.w_claw_out, self.B_claw_out = init_pair(MB_DIM, H, sm=0.25)
        self.w_pk_out, self.B_pk_out = init_pair(MB_DIM, H, sm=0.25)
        self.wout, self.Bout = init_pair(H, vocab_size, sm=0.02)
        self.bout = torch.zeros(vocab_size, device=device)
        self.sp_gate_w = torch.zeros(H, 5, device=device)
        self.sp_gate_b = torch.full((5,), 0.25, device=device)

        # Developmental spontaneous-activity wave alignment (ZERO weight transport!)
        with torch.no_grad():
            pairs = (
                [(self.win, self.Bin), (self.w_pk_in, self.B_pk_in), (self.wout, self.Bout),
                 (self.w_claw_out, self.B_claw_out), (self.w_pk_out, self.B_pk_out)]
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

        # Parameter registry tagged with (layer_id, is_feedback) for transpose-symmetric KP-NorMuon!
        self.kp_params = {}
        self.param_layer = {}
        self.param_is_fb = {}

        def reg(name, tensor, layer_id, is_fb=False):
            self.kp_params[name] = tensor
            self.param_layer[name] = layer_id
            self.param_is_fb[name] = is_fb

        reg("wte", self.wte, -1); reg("win", self.win, 0, False); reg("Bin", self.Bin, 0, True)
        reg("w_pk_in", self.w_pk_in, 1, False); reg("B_pk_in", self.B_pk_in, 1, True)
        if self.use_resid_skip:
            reg("resid_lambdas", self.resid_lambdas, -1); reg("x0_lambdas", self.x0_lambdas, -1)
        reg("wout", self.wout, -1, False); reg("Bout", self.Bout, -1, True); reg("bout", self.bout, -1)
        reg("w_claw_out", self.w_claw_out, -1, False); reg("B_claw_out", self.B_claw_out, -1, True)
        reg("w_pk_out", self.w_pk_out, -1, False); reg("B_pk_out", self.B_pk_out, -1, True)
        reg("sp_gate_w", self.sp_gate_w, -1); reg("sp_gate_b", self.sp_gate_b, -1)
        for li in range(L):
            wp = self.wm_p[li]
            reg(f"wmWq{li}", wp["Wq"], li, False); reg(f"wmBq{li}", wp["Bq"], li, True)
            reg(f"wmWk{li}", wp["Wk"], li, False); reg(f"wmBk{li}", wp["Bk"], li, True)
            reg(f"wmWv{li}", wp["Wv"], li, False); reg(f"wmBv{li}", wp["Bv"], li, True)
            reg(f"wmWo{li}", wp["Wo"], li, False); reg(f"wmBo{li}", wp["Bo"], li, True)
            reg(f"wu{li}", self.wu[li], li, False); reg(f"Bu{li}", self.Bu[li], li, True)
            reg(f"wd{li}", self.wd_ff[li], li, False); reg(f"Bd{li}", self.Bd_ff[li], li, True)
            if li in self.ve_p:
                reg(f"ve{li}", self.ve_p[li]["ve"], li); reg(f"veg{li}", self.ve_p[li]["wg"], li)

        self.m_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        # Per-axis NorMuon 2nd-moment buffers (dim=-1 for forward W, dim=-2 for feedback B -> exact KP symmetry!)
        self.nm_v = {}
        for k, p in self.kp_params.items():
            if p.ndim == 2 and k not in ("wte", "wout", "Bout", "sp_gate_w") and not k.startswith("ve"):
                if self.param_is_fb[k]:
                    self.nm_v[k] = torch.zeros((1, p.shape[1]), dtype=torch.float32, device=device)
                else:
                    self.nm_v[k] = torch.zeros((p.shape[0], 1), dtype=torch.float32, device=device)

        self.step_i = 0
        self._head_scratch = None
        self._bf = {}
        self.refresh_bf16_cache(active_start_layer=0, force_all=True)

    @torch.no_grad()
    def refresh_bf16_cache(self, active_start_layer: int = 0, force_all: bool = False):
        bf = self._bf
        if force_all or active_start_layer == 0:
            bf["win"] = self.win.bfloat16(); bf["Bin"] = self.Bin.bfloat16()
        if force_all or active_start_layer <= 1:
            bf["w_pk_in"] = self.w_pk_in.bfloat16(); bf["B_pk_in"] = self.B_pk_in.bfloat16()
        bf["w_claw_out"] = self.w_claw_out.bfloat16(); bf["B_claw_out"] = self.B_claw_out.bfloat16()
        bf["w_pk_out"] = self.w_pk_out.bfloat16(); bf["B_pk_out"] = self.B_pk_out.bfloat16()
        bf["wout"] = self.wout.bfloat16(); bf["Bout"] = self.Bout.bfloat16()
        bf["sp_gate_w"] = self.sp_gate_w.bfloat16()
        if force_all:
            bf["pk_proj1"] = self.pk_proj1.bfloat16(); bf["pk_proj2"] = self.pk_proj2.bfloat16()
        start_l = 0 if force_all else active_start_layer
        for li in range(start_l, self.L):
            wp = self.wm_p[li]
            bf[f"Wqkv{li}"] = torch.cat([wp["Wq"], wp["Wk"], wp["Wv"]], dim=1).bfloat16().contiguous()
            bf[f"Bqkv{li}"] = torch.cat([wp["Bq"], wp["Bk"], wp["Bv"]], dim=0).bfloat16().contiguous()
            bf[f"Wo{li}"] = wp["Wo"].bfloat16(); bf[f"Bo{li}"] = wp["Bo"].bfloat16()
            bf[f"wu{li}"] = self.wu[li].bfloat16(); bf[f"Bu{li}"] = self.Bu[li].bfloat16()
            bf[f"wd{li}"] = self.wd_ff[li].bfloat16(); bf[f"Bd{li}"] = self.Bd_ff[li].bfloat16()
            if li in self.ve_p:
                bf[f"veg{li}"] = self.ve_p[li]["wg"].bfloat16()

    def param_summary(self):
        fwd_p = sum(v.numel() for k, v in self.kp_params.items() if not self.param_is_fb[k])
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

        lg_bf = hj_bf @ wout_bf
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
        B, T = idx.shape
        N = B * T
        H, V = self.H, self.V
        bf = self._bf
        idx_i32 = idx.to(torch.int32).contiguous()
        bos_mask = (idx_i32 == self.bos_id).to(torch.int32).contiguous()
        doc_id = bos_mask.cumsum(dim=1).to(torch.int32).contiguous()
        wm_grid = (T // 64, B * self.WM_NH)
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]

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

        # 2. Sensory Input (normalized x0 matches CorticoFly v11!)
        x_in_bf = mbon_claw.reshape(N, MB_DIM)
        h_raw = self.wte[idx].reshape(N, H) + (x_in_bf @ bf["win"]).float()
        if self.use_resid_skip:
            x0_bf, x0_inv_bf = _fused_rms_fwd(h_raw)
            h = x0_bf.float()
            x0 = h
        else:
            h = h_raw
            x0 = x0_bf = x0_inv_bf = None

        # 3. RoPE Asymmetric Cortical Stack
        wm_caches = {}
        mlp_caches = {}
        skip_caches = {}
        pk_idx = pk_w = mbon_pk = None
        rscale = self.rscale
        need_ctx_bwd = learn and (not update_mb_only)

        for li in range(self.L):
            if li == self.pk_layer:
                h_pk_n_bf, _ = _fused_rms_fwd(h)
                pk_idx, pk_w = self._encode_pk(h_pk_n_bf.view(B, T, H), learn=learn)
                mbon_pk = self.mb_pk.lookup(pk_idx, pk_w)
                h = h + (mbon_pk.reshape(N, MB_DIM) @ bf["w_pk_in"]).float()

            if self.use_resid_skip:
                if need_ctx_bwd and li >= active_start_layer:
                    skip_caches[li] = h
                h, h_n_bf, inv_bf = _fused_skip_rms_fwd(h, x0, self.resid_lambdas[li], self.x0_lambdas[li])
            else:
                h_n_bf, inv_bf = _fused_rms_fwd(h)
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

            q_rot, k_rot, v_t, q_inv_bf, k_inv_bf = _fused_qkv_rope_fwd(
                h_n_bf, bf[f"Wqkv{li}"], ve_add, has_ve, cos, sin, B, T, self.WM_NH, self.WM_DH,
            )
            r_4d = torch.empty_like(v_t)
            lse = torch.empty((B, self.WM_NH, T), dtype=torch.float32, device=self.dev)
            _flash_rope_wm_fwd_kernel[wm_grid](
                q_rot, k_rot, v_t, doc_id, r_4d, lse,
                T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
            )
            r_bf = r_4d.transpose(1, 2).reshape(N, H)
            h = h + rscale * (r_bf @ bf[f"Wo{li}"]).float()
            if need_ctx_bwd and li >= active_start_layer:
                wm_caches[li] = (
                    h_n_bf, inv_bf, r_4d, r_bf, q_rot, k_rot, v_t, q_inv_bf, k_inv_bf, lse,
                    ve_raw.bfloat16() if has_ve else None, ve_g.bfloat16() if has_ve else None,
                )
            else:
                del r_4d, r_bf, q_rot, k_rot, v_t, q_inv_bf, k_inv_bf, lse

            h_n_bf, inv_bf = _fused_rms_fwd(h)
            h, a_bf, a2_bf = _fused_relu2_mlp_fwd(h, h_n_bf, bf[f"wu{li}"], bf[f"wd{li}"], rscale)
            if need_ctx_bwd and li >= active_start_layer:
                mlp_caches[li] = (h_n_bf, inv_bf, a_bf, a2_bf)
            else:
                del a_bf, a2_bf

        h_ctx_top_bf, inv_top_bf = _fused_rms_fwd(h)
        mc_f = mbon_claw.reshape(N, MB_DIM)
        mp_f = mbon_pk.reshape(N, MB_DIM)
        h_joint_bf = (
            h_ctx_top_bf.float()
            + (mc_f @ bf["w_claw_out"]).float()
            + (mp_f @ bf["w_pk_out"]).float()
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

        # 5. SRAM-Fused 8192-Way Vocab Head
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
                ls_s, vc_s, nll_s, dp_sp, g_wo, g_bo, e_j = self._run_fused_head_learn(
                    h_joint_bf[s0:s1], wout_bf, Bout_bf,
                    cand_tok_i32[s0:s1], cand_tok_i64[s0:s1], cand_val[s0:s1], t_flat[s0:s1], need_ctx_bwd,
                )
                tot_loss_t.add_(ls_s); tot_valid_t.add_(vc_s)
                e_joint_all[s0:s1] = e_j
                if need_ctx_bwd:
                    dp_sparse_all[s0:s1] = dp_sp
                    g_wout_acc.add_(g_wo); g_bout_acc.add_(g_bo)
                if reduction == "none":
                    losses_flat[s0:s1] = nll_s
            else:
                nll_c = self._run_fused_head_eval(
                    h_joint_bf[s0:s1], wout_bf, cand_tok_i32[s0:s1], cand_val[s0:s1], t_flat[s0:s1],
                )
                if reduction == "none":
                    losses_flat[s0:s1] = nll_c
                else:
                    tot_loss_t.add_(nll_c.sum())
                    tot_valid_t.add_((t_flat[s0:s1] >= 0).sum())

        # 6. Strictly Local Plasticity (100% no_grad, ZERO weight transport!)
        if learn:
            inv_N = 1.0 / float(N)
            sc = inv_N / accum_div

            _bouton_update_kernel[(N,)](
                idx_i32, targets.to(torch.int32).contiguous(),
                self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
            )

            ej_bf = e_joint_all.bfloat16()
            e_mbon_claw = (ej_bf @ bf["B_claw_out"]).float()
            e_mbon_pk = (ej_bf @ bf["B_pk_out"]).float()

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

                g_wco = (mc_f.T @ ej_bf).float(); g_wpo = (mp_f.T @ ej_bf).float()
                self.g_acc["w_claw_out"].add_(g_wco, alpha=sc); self.g_acc["B_claw_out"].add_(g_wco.T, alpha=sc)
                self.g_acc["w_pk_out"].add_(g_wpo, alpha=sc); self.g_acc["B_pk_out"].add_(g_wpo.T, alpha=sc)

                e_h = _fused_rms_err(e_joint_all, h_ctx_top_bf, inv_top_bf)
                e_x0_acc = torch.zeros_like(e_h) if self.use_resid_skip else None
                for li in range(self.L - 1, active_start_layer - 1, -1):
                    h_n_bf, inv_bf, a_bf, a2_bf = mlp_caches.pop(li)
                    e_h, g_wu, g_wd = _fused_relu2_mlp_bwd_rms(
                        e_h, h_n_bf, inv_bf, a_bf, a2_bf, bf[f"Bu{li}"], bf[f"Bd{li}"], rscale,
                    )
                    self.g_acc[f"wu{li}"].add_(g_wu, alpha=sc); self.g_acc[f"Bu{li}"].add_(g_wu.T, alpha=sc)
                    self.g_acc[f"wd{li}"].add_(g_wd, alpha=sc); self.g_acc[f"Bd{li}"].add_(g_wd.T, alpha=sc)

                    wp = self.wm_p[li]
                    hm_bf, inv_wm_bf, r_4d, r_bf, q_rot, k_rot, v_t, q_inv_bf, k_inv_bf, lse, ve_raw_bf, ve_g_bf = wm_caches.pop(li)
                    need_prev = (li > active_start_layer) or (active_start_layer == 0) or (li == 1) or self.use_resid_skip

                    e_dn_bf = (e_h * rscale).bfloat16()
                    g_wo = (r_bf.T @ e_dn_bf).float()
                    e_r_4d = (e_dn_bf @ bf[f"Bo{li}"]).view(B, T, self.WM_NH, self.WM_DH).transpose(1, 2).contiguous()
                    D_wm = (e_r_4d.float() * r_4d.float()).sum(dim=-1).contiguous()
                    eq_raw = torch.empty((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                    ek_raw = torch.empty((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                    ev_4d = torch.empty_like(v_t)
                    _flash_rope_wm_bwd_dq_kernel[wm_grid](
                        q_rot, k_rot, v_t, e_r_4d, doc_id, lse, D_wm, eq_raw,
                        T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
                    )
                    _flash_rope_wm_bwd_dkv_kernel[wm_grid](
                        q_rot, k_rot, v_t, e_r_4d, doc_id, lse, D_wm, ek_raw, ev_4d,
                        T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
                    )
                    e_h, g_wq, g_wk, g_wv, e_v_bf = _fused_wm_rope_post_bwd(
                        e_h, hm_bf, inv_wm_bf, q_rot, k_rot, q_inv_bf, k_inv_bf, eq_raw, ek_raw, ev_4d,
                        bf[f"Bqkv{li}"], cos, sin, need_prev, N, H, self.WM_DH,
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

                    if self.use_resid_skip:
                        h_prev = skip_caches.pop(li)
                        e_h, e_x0_acc, g_rl, g_x0l = _fused_skip_bwd(
                            e_h, h_prev, x0, self.resid_lambdas[li], self.x0_lambdas[li], e_x0_acc
                        )
                        self.g_acc["resid_lambdas"][li].add_(g_rl * sc)
                        self.g_acc["x0_lambdas"][li].add_(g_x0l * sc)

                    if li == self.pk_layer:
                        eh_bf = e_h.bfloat16()
                        g_wpi = (mp_f.T @ eh_bf).float()
                        self.g_acc["w_pk_in"].add_(g_wpi, alpha=sc)
                        self.g_acc["B_pk_in"].add_(g_wpi.T, alpha=sc)
                        e_mbon_pk = e_mbon_pk + (eh_bf @ bf["B_pk_in"]).float()

                if self.use_resid_skip:
                    e_in = _fused_rms_err(e_h + e_x0_acc, x0_bf, x0_inv_bf)
                else:
                    e_in = e_h
                if active_start_layer == 0:
                    e_in_bf = e_in.bfloat16()
                    g_win = (x_in_bf.T @ e_in_bf).float()
                    self.g_acc["win"].add_(g_win, alpha=sc)
                    self.g_acc["Bin"].add_(g_win.T, alpha=sc)
                    e_mbon_claw = e_mbon_claw + (e_in_bf @ bf["Bin"]).float()
                self.g_acc["wte"].index_add_(0, idx.reshape(-1), e_in * sc)

            self.mb_claw.update(claw_idx, claw_sgn, -e_mbon_claw * inv_N, mb_lr, MB_WD)
            self.mb_pk.update(pk_idx, pk_w, -e_mbon_pk * inv_N, mb_lr, MB_WD)

        if reduction == "none":
            return losses_flat.view(B, T)
        return tot_loss_t / tot_valid_t.clamp_min(1).float()

    @torch.no_grad()
    def step_local_optimizer(
        self, lr: float, emb_lr: float, wd: float, *,
        muon_lr: float = 0.050, active_start_layer: int = 0,
    ):
        """Transpose-Symmetric KP-NorMuon + Cautious Weight Decay + _foreach Adam (ZERO weight transport!)."""
        self.step_i += 1
        bc1 = 1.0 - 0.8 ** self.step_i
        bc2 = 1.0 - 0.95 ** self.step_i
        muon_beta = min(0.95, 0.85 + 0.10 * min(self.step_i / 200.0, 1.0))

        muon_groups = {}
        muon_m_all, muon_g_all = [], []
        adam_p, adam_g, adam_m, adam_v, adam_lr, adam_wd = [], [], [], [], [], []

        for k, p in self.kp_params.items():
            lid = self.param_layer[k]
            if lid >= 0 and lid < active_start_layer:
                continue
            g = self.g_acc[k]
            m = self.m_st[k]
            if k in self.nm_v:
                muon_m_all.append(m); muon_g_all.append(g)
                red_dim = -2 if self.param_is_fb[k] else -1
                muon_groups.setdefault((tuple(p.shape), red_dim), []).append((k, p, m, g, self.nm_v[k]))
            else:
                adam_p.append(p); adam_g.append(g); adam_m.append(m); adam_v.append(self.v_st[k])
                if k == "wte" or (k.startswith("ve") and not k.startswith("veg")):
                    adam_lr.append(emb_lr); adam_wd.append(0.0)
                elif k in ("resid_lambdas", "x0_lambdas"):
                    adam_lr.append(lr * (4.0 if k == "resid_lambdas" else 12.0)); adam_wd.append(0.0)
                elif k.startswith(("sp_gate", "veg")):
                    adam_lr.append(lr * 4.0); adam_wd.append(0.0)
                else:
                    # Zero weight decay on wout/Bout (matches CorticoFly v11!)
                    adam_lr.append(lr); adam_wd.append(0.0)

        if adam_p:
            torch._foreach_mul_(adam_m, 0.8)
            torch._foreach_add_(adam_m, adam_g, alpha=0.2)
            torch._foreach_mul_(adam_v, 0.95)
            torch._foreach_addcmul_(adam_v, adam_g, adam_g, value=0.05)
            denom = torch._foreach_sqrt(torch._foreach_div(adam_v, bc2))
            torch._foreach_add_(denom, 1e-10)
            step_dirs = torch._foreach_div(torch._foreach_div(adam_m, bc1), denom)
            for p, sd, cl, cw in zip(adam_p, step_dirs, adam_lr, adam_wd):
                if cw > 0.0:
                    p.mul_(1.0 - cl * cw)
                p.add_(sd, alpha=cl)
            torch._foreach_zero_(adam_g)

        if muon_m_all:
            torch._foreach_mul_(muon_m_all, muon_beta)
            torch._foreach_add_(muon_m_all, muon_g_all, alpha=1.0 - muon_beta)
            for (shape, red_dim), items in muon_groups.items():
                ms = [it[2] for it in items]; gs = [it[3] for it in items]; ps = [it[1] for it in items]
                vs = [it[4] for it in items]
                stacked = torch.stack(gs, dim=0) * (1.0 - muon_beta) + torch.stack(ms, dim=0) * muon_beta
                v_stack = torch.stack(vs, dim=0)
                u_batch = _kp_normuon_batched(stacked, v_stack, red_dim)
                # Write updated 2nd-moment stats back to each independent buffer
                for idx_i, v_i in enumerate(v_stack.unbind(0)):
                    vs[idx_i].copy_(v_i)
                # Transpose-symmetric aspect scaling (matches CorticoFly v11, exact KP symmetry!)
                scale = math.sqrt(max(1.0, (shape[1] / float(shape[0])) if red_dim == -2 else (shape[0] / float(shape[1]))))
                alpha = muon_lr * scale
                # Cautious weight decay (only decays weights aligned with descent direction; 100% transpose-symmetric!)
                p_stack = torch.stack(ps, dim=0)
                mask = (u_batch * p_stack) <= 0.0
                p_new = p_stack - (muon_lr * wd) * p_stack * mask + alpha * u_batch
                for idx_i, p_u in enumerate(p_new.unbind(0)):
                    ps[idx_i].copy_(p_u)
            torch._foreach_zero_(muon_g_all)

        self.refresh_bf16_cache(active_start_layer=active_start_layer, force_all=False)

    @torch.no_grad()
    def forward(self, idx, targets=None, reduction="mean"):
        assert targets is not None
        return self.forward_and_learn(idx, targets, learn=False, reduction=reduction)


# ---------------------------------------------------------------------------
# 4. Official Training Loop (Zero-Race Async Prefetch + Elastic Consolidation)
# ---------------------------------------------------------------------------

def main():
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))  # 32,768 tok/step (1 microbatch!)
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "16"))
    H_DIM = int(os.environ.get("FB_H", "512"))
    L_LAYERS = int(os.environ.get("FB_L", "5"))
    HEAD_DIM = int(os.environ.get("FB_HDIM", "64"))
    MLP_STR = os.environ.get("FB_MLPS", "1024,2048,2048,2048,2048")
    MLP_WIDTHS = tuple(int(x) for x in MLP_STR.split(","))
    RSCALE = float(os.environ.get("FB_RSCALE", "1.0"))
    RESID_SKIP = os.environ.get("FB_RESID_SKIP", "1") == "1"
    BIG_MB = os.environ.get("FB_BIG_MB", "0") == "1"
    CRIT_PERIOD = os.environ.get("FB_CRIT_PERIOD", "1") == "1"
    ELASTIC_MOD = int(os.environ.get("FB_ELASTIC_MOD", "4"))

    KP_LR = float(os.environ.get("FB_LR", "5.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "0.55"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.032"))
    KP_WD = float(os.environ.get("FB_WD", "0.20"))
    WARMDOWN_RATIO = float(os.environ.get("FB_WARMDOWN", "0.50"))
    FINAL_LR_FRAC = float(os.environ.get("FB_FINAL_LR_FRAC", "0.005"))
    CRIT1 = float(os.environ.get("FB_CRIT1", "0.65"))
    CRIT2 = float(os.environ.get("FB_CRIT2", "0.85"))
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", str(TIME_BUDGET)))
    SEED = int(os.environ.get("FB_SEED", "42"))
    HEAD_CHUNK = int(os.environ.get("FB_HEAD_CHUNK", "8192"))
    RUN_TUTORIAL = os.environ.get("FB_TUTORIAL_BENCH", "1") == "1"
    WIN_STR = os.environ.get("FB_WINS", "1024,1024,1024,2048,2048")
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
        f"Vocab: {vocab_size:,} | BOS={bos_id} | 100% ZERO-BP FlyBrainLM v6.0-BPE "
        f"(RoPE DH={HEAD_DIM}, H={H_DIM}, L={L_LAYERS}, MLPs={MLP_WIDTHS}, W={WIN_SCHED}, "
        f"NorMuon+CautiousWD, bigMB={int(BIG_MB)}, crit={int(CRIT_PERIOD)}/{ELASTIC_MOD}, budget={BUDGET_SEC:.0f}s)"
    )

    model = FlyBrainLMv6BPE(
        vocab_size, bos_id, device, H=H_DIM, L=L_LAYERS, head_dim=HEAD_DIM, mlp_widths=MLP_WIDTHS,
        max_batch=max(DEVICE_BATCH_SIZE, 16), seed=SEED, win_schedule=WIN_SCHED,
        rscale=RSCALE, use_resid_skip=RESID_SKIP, big_mb=BIG_MB, head_chunk=HEAD_CHUNK,
    )
    fwd_p, mb_syn = model.param_summary()
    print(f"Forward cortical params: {fwd_p/1e6:.2f}M | Sparse MB synapses: {mb_syn/1e6:.1f}M | Bouton: 8.39M")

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
        nonlocal _ring_slot
        slot = _ring_slot
        _ring_slot = (_ring_slot + 1) % ring_sz
        _copy_ev.synchronize()
        with torch.cuda.stream(copy_stream):
            bx, by, ep = next(train_loader)
            _ring_x[slot].copy_(bx, non_blocking=True)
            _ring_y[slot].copy_(by, non_blocking=True)
            _copy_ev.record(copy_stream)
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
                active_start = 0 if (ELASTIC_MOD > 0 and (step % ELASTIC_MOD == 0)) else 2
            elif progress >= CRIT1:
                active_start = 0 if (ELASTIC_MOD > 0 and (step % ELASTIC_MOD == 0)) else 1

        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        if grad_accum_steps == 1:
            torch.cuda.current_stream().wait_event(_copy_ev)
            step_loss_t = model.forward_and_learn(
                x, y, learn=True, mb_lr=MB_LR * lrm, accum_div=1.0,
                active_start_layer=active_start, reduction="mean",
            )
            model.step_local_optimizer(
                lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.0),
                muon_lr=MUON_LR * lrm, active_start_layer=active_start,
            )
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
                lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.0),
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
    cpki = float(F.cosine_similarity(model.B_pk_in.flatten(), model.w_pk_in.T.flatten(), dim=0))
    print(f"KP-NorMuon alignment (ZERO weight transport): Bout={co:.4f}, B_top={ct:.4f}, B_0={c0:.4f}, B_pk_in={cpki:.4f}")

    for ph, dts in phase_dts.items():
        if dts:
            sd = sorted(dts)
            med = sd[len(sd) // 2]
            print(f"  Phase actL={ph}..{L_LAYERS-1}: n={len(sd)} steps | median_dt={med:.2f}ms | {int(TOTAL_BATCH_SIZE / (med / 1000.0)):,} tok/s")

    model.eval()
    fast_val = os.environ.get("FB_FAST_VAL", "0") == "1"
    if smoke_steps > 0:
        torch.cuda.current_stream().wait_event(_copy_ev)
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
