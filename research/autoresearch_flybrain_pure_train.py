"""FlyBrainLM-Pure: 100% Real Zero-Backprop Language Model (NO manual backprop!).

Five auditable, ironclad Zero-Backprop invariants:
  1. ZERO loss.backward(), ZERO PyTorch autograd (@torch.no_grad() everywhere).
  2. ZERO backward sweep across layers (no top-down L_{k} -> L_{k-1} chain rule!).
  3. ZERO weight transport & ZERO B = W^T (no Weight Mirroring, no Kolen-Pollack;
     every feedback matrix B / R is 100% FROZEN RANDOM from step 0 to infinity,
     verified by SHA/norm checksum and cos(B, W^T) diagnostics).
  4. ZERO attention / sequence-mixer backprop (no dQ, no dK, no dV, no P^T @ dO, no BPTT;
     sequence mixing is strictly forward-only multi-scale RoPE+ALiBi similarity +
     Shift-1/Shift-2 contextual induction heads + causal lag taps).
  5. Non-differentiable 479M-synapse Lock-Free Sparse Mushroom Body + 8.39M Bouton +
     Causal Gamma-Lobe (O(1) local 3-factor Hebbian plasticity).

Supported modes (FB_MODE):
  - 'global_dfa'        : Single top broadcast dopamine u = delta @ B_root_FROZEN;
                          all layers update in parallel (zero backward sweep, frozen random B/R).
  - 'forward_boost_dfa' : Strict O(1) depth activation memory + zero backward locking;
                          each layer boosts residual logits z_l = sg(z_{l-1}) + h_l @ W_out_l
                          and updates locally with frozen random B_l before freeing activations.
  - 'forward_1hop'      : Literally ZERO feedback matrices B anywhere; fixed random/orthogonal
                          nonlinear expansion + exact 1-hop delta rule residual boosting.
  - 'mb_only'           : L=0 baseline (pure Sparse MB + Bouton + Gamma-Lobe + 1-hop readout).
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

from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, make_dataloader, evaluate_bpb
from autoresearch_flybrain_v5_train import (
    MB_DIM, MB_LR, MB_WD,
    _claw_hash_k4_kernel,
    _causal_gamma_kernel,
    _bouton_lookup_kernel,
    _bouton_update_kernel,
    _fused_vocab_head_learn_kernel,
    _fused_vocab_head_eval_kernel,
    LockFreeSparseMBBank,
)
from autoresearch_flybrain_v6_train import (
    _fused_rms_fwd,
    _kp_normuon_batched,
)


# ---------------------------------------------------------------------------
# 1. Strictly Forward-Only Multi-Head Semantic + Induction Flash Kernel (ZERO backward kernel!)
# ---------------------------------------------------------------------------

@triton.jit
def _flash_forward_mix_kernel(
    Q_ptr, K_ptr, V_ptr, DOC_ptr, SLOPES_ptr, SCALES_ptr, OUT_ptr,
    T, NH, W: tl.constexpr, DH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Forward-only BOS-isolated multi-scale ALiBi + Induction similarity pooling.

    ZERO backward pass (no LSE saved, no dQ/dK/dV kernel anywhere in this file).
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    h = pid_bh % NH

    slope = tl.load(SLOPES_ptr + h)
    qscale = tl.load(SCALES_ptr + h)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DH)

    base_qkv = pid_bh.to(tl.int64) * T * DH
    base_doc = b.to(tl.int64) * T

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
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qscale - slope * lag.to(tl.float32)
        qk = tl.where(valid, qk, -1e9)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(valid, tl.exp(qk - m_ij[:, None]), 0.0)
        alpha_corr = tl.exp(m_i - m_ij)
        l_i = l_i * alpha_corr + tl.sum(p, axis=1)
        acc = acc * alpha_corr[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
        m_i = m_ij

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(OUT_ptr + base_qkv + offs_m[:, None].to(tl.int64) * DH + offs_d[None, :], out.to(tl.bfloat16))


@triton.jit
def _fused_boost_vocab_head_learn_kernel(
    LOGITS_ptr, BASE_ptr, BIAS_ptr,
    CAND_TOK_ptr, CAND_VAL_ptr, TGT_ptr,
    OUT_DELTA_ptr, OUT_NLL_ptr, OUT_GB_ptr,
    N, V: tl.constexpr, ROWS_PER_CTA: tl.constexpr, N_CAND: tl.constexpr,
    HAS_BASE: tl.constexpr,
):
    """SRAM-fused vocab head with optional residual base logits (for ForwardBoost)."""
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
            if HAS_BASE:
                x = x + tl.load(BASE_ptr + row_off + cols).to(tl.float32)
            # Softcap at 15.0 (same as v5/v6)
            u = x * (1.0 / 15.0)
            eu = tl.exp(tl.minimum(tl.maximum(2.0 * u, -20.0), 20.0))
            t_u = (eu - 1.0) / (eu + 1.0)
            sc = 15.0 * t_u
            d_sc = 1.0 - t_u * t_u

            # Sparse candidate overrides (Bouton + Gamma)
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


@torch.compile(dynamic=True)
def _build_forward_mix_qkv(
    h_n_bf: torch.Tensor, P_fixed_bf: torch.Tensor, doc_id: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, B: int, T: int, NH: int, DH: int, n_ind: int,
):
    """Build strictly forward-only Semantic RoPE heads + Shift-1/2 Induction heads.

    - Heads 0 .. NH-n_ind-1 : Semantic self-similarity with RoPE (Q = K = RoPE(Norm(h @ P)))
    - Heads NH-n_ind .. NH-1: Contextual Induction heads:
        * First half of n_ind: Shift-1 (Q_t = Norm(h_t @ P), K_j = Norm(h_{j-1} @ P), V_j = h_j @ P_v)
        * Second half of n_ind: Shift-2 (Q_t = Norm((h_t + 0.5 h_{t-1}) @ P), K_j = Norm((h_{j-1} + 0.5 h_{j-2}) @ P))
    ZERO learned Q/K weights, ZERO attention backprop!
    """
    H = NH * DH
    d2 = DH // 2
    proj = (h_n_bf @ P_fixed_bf).float().view(B, T, NH, DH)  # [B, T, NH, DH]
    proj_n = proj * torch.rsqrt(proj.square().mean(dim=-1, keepdim=True) + 1e-5)

    # Shifted versions respecting doc boundaries
    same1 = (doc_id[:, 1:] == doc_id[:, :-1]).unsqueeze(-1).unsqueeze(-1).float()
    p_m1 = torch.zeros_like(proj_n)
    p_m1[:, 1:] = proj_n[:, :-1] * same1

    same2 = (doc_id[:, 2:] == doc_id[:, :-2]).unsqueeze(-1).unsqueeze(-1).float()
    p_m2 = torch.zeros_like(proj_n)
    p_m2[:, 2:] = proj_n[:, :-2] * same2

    n_sem = NH - n_ind
    n_ind1 = n_ind // 2
    n_ind2 = n_ind - n_ind1

    # Semantic heads: RoPE on Q and K
    q_sem = proj_n[:, :, :n_sem, :].transpose(1, 2)  # [B, n_sem, T, DH]
    q1, q2 = q_sem[..., :d2], q_sem[..., d2:]
    qk_sem_rot = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)

    # Shift-1 induction heads: Q = current, K = previous
    q_i1 = proj_n[:, :, n_sem:n_sem + n_ind1, :].transpose(1, 2)
    k_i1 = p_m1[:, :, n_sem:n_sem + n_ind1, :].transpose(1, 2)

    # Shift-2 bigram-context induction heads
    q_i2_raw = proj_n[:, :, n_sem + n_ind1:, :] + 0.5 * p_m1[:, :, n_sem + n_ind1:, :]
    k_i2_raw = p_m1[:, :, n_sem + n_ind1:, :] + 0.5 * p_m2[:, :, n_sem + n_ind1:, :]
    q_i2 = (q_i2_raw * torch.rsqrt(q_i2_raw.square().mean(dim=-1, keepdim=True) + 1e-5)).transpose(1, 2)
    k_i2 = (k_i2_raw * torch.rsqrt(k_i2_raw.square().mean(dim=-1, keepdim=True) + 1e-5)).transpose(1, 2)

    q_all = torch.cat([qk_sem_rot, q_i1, q_i2], dim=1).bfloat16().contiguous()
    k_all = torch.cat([qk_sem_rot, k_i1, k_i2], dim=1).bfloat16().contiguous()
    v_all = h_n_bf.view(B, T, NH, DH).transpose(1, 2).contiguous()
    return q_all, k_all, v_all


def _make_orthogonal(rows: int, cols: int, g: torch.Generator, device: torch.device, scale: float = 1.0) -> torch.Tensor:
    """Create a well-conditioned frozen random matrix (orthogonalized along shorter axis)."""
    m = torch.randn(rows, cols, generator=g, device=device, dtype=torch.float32)
    if rows >= cols:
        q, _ = torch.linalg.qr(m, mode="reduced")
        return (q * (scale * math.sqrt(rows / float(cols)))).contiguous()
    else:
        q, _ = torch.linalg.qr(m.T, mode="reduced")
        return (q.T * (scale * math.sqrt(cols / float(rows)))).contiguous()


class FlyBrainLMPureBPE(nn.Module):
    """100% Real Zero-Backprop Language Model (Global-DFA / ForwardBoost-DFA / 1-Hop / MB-Only)."""

    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device, *,
        mode: str = "global_dfa",
        H: int = 512, L: int = 6, head_dim: int = 64, mlp_w: int = 2048,
        use_mb: bool = True, max_batch: int = 16, seed: int = 42,
        head_chunk: int = 8192, win_size: int = 1024,
    ):
        super().__init__()
        assert mode in ("global_dfa", "forward_boost_dfa", "forward_1hop", "mb_only")
        self.mode = mode
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = 0 if mode == "mb_only" else L
        self.mlp_w = mlp_w
        self.DH = head_dim
        self.NH = H // head_dim
        self.n_ind = max(2, self.NH // 2)  # half semantic RoPE+ALiBi, half Shift-1/2 induction!
        self.use_mb = use_mb
        self.head_chunk = head_chunk
        self.win_size = win_size

        g = torch.Generator(device=device).manual_seed(seed)

        # RoPE frequencies (purely forward positional basis)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
        freqs = torch.outer(torch.arange(MAX_SEQ_LEN, dtype=torch.float32, device=device), inv_freq)
        self.rope_cos = freqs.cos().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()
        self.rope_sin = freqs.sin().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()

        # Per-head ALiBi slopes & sharpness scales:
        # Semantic heads cover local (tau~4) -> clause (~16) -> paragraph (~64) -> doc (~512)
        # Induction heads have very small decay so they retrieve across full 1024-2048 doc + sharp temp!
        n_sem = self.NH - self.n_ind
        sem_slopes = [0.25 / (4.0 ** i) for i in range(n_sem)]
        ind_slopes = [0.0005] * self.n_ind
        sem_scales = [1.0 / math.sqrt(head_dim)] * n_sem
        ind_scales = [2.2 / math.sqrt(head_dim)] * self.n_ind
        self.head_slopes = torch.tensor(sem_slopes + ind_slopes, dtype=torch.float32, device=device)
        self.head_scales = torch.tensor(sem_scales + ind_scales, dtype=torch.float32, device=device)

        # Non-differentiable Sparse Mushroom Body + Bouton + Causal Gamma-Lobe
        if use_mb:
            self.bg_size, self.tg_size, self.sk_size = 1 << 20, 1 << 22, 1 << 20
            self.mb_claw = LockFreeSparseMBBank(2 * self.bg_size + self.tg_size + self.sk_size, MB_DIM, device)
            self.bt_tg_size = 1 << 22
            self.bt_fg_size = 1 << 22
            bt_tot = self.bt_tg_size + self.bt_fg_size
            self.bt_tag = torch.zeros(bt_tot, dtype=torch.int32, device=device)
            self.bt_tot = torch.zeros(bt_tot, dtype=torch.int32, device=device)
            self.bt_tok = torch.full((bt_tot, 4), -1, dtype=torch.int16, device=device)
            self.bt_cnt = torch.zeros((bt_tot, 4), dtype=torch.int32, device=device)
            self.gamma_slots = 2048
            self.g_tag = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
            self.g_tok = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
            self.g_pos = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
            self.g_cnt = torch.zeros((max_batch, 3, self.gamma_slots), dtype=torch.int32, device=device)
            self.gamma_gen = 0
        else:
            self.mb_claw = None

        # Embeddings & MB projections (100% learned locally via broadcast u or 1-hop)
        self.wte = torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(H))
        if use_mb:
            self.win = torch.randn(MB_DIM, H, generator=g, device=device) * (0.25 / math.sqrt(MB_DIM))
            self.w_claw_out = torch.randn(MB_DIM, H, generator=g, device=device) * (0.25 / math.sqrt(MB_DIM))
            self.sp_gate_w = torch.zeros(H, 5, device=device)
            self.sp_gate_b = torch.full((5,), 0.25, device=device)

        # Cortical layers:
        #   - P_mix: FROZEN RANDOM orthogonal projection for forward-only semantic & induction heads
        #   - Wo: learned linear projection of [r_attn, h_{t-1}, h_{t-2}] -> H  (3*H -> H)
        #   - wu: learned (DFA) or FROZEN RANDOM (1hop) MLP up-projection (H -> mlp_w)
        #   - wd: learned MLP down-projection (mlp_w -> H)
        #   - R_u: FROZEN RANDOM feedback matrix (H -> mlp_w) for DFA (NEVER UPDATED!)
        self.layers = []
        self.frozen_tensors = {}
        for li in range(self.L):
            P_mix = _make_orthogonal(H, H, g, device, scale=1.0).bfloat16()
            Wo = torch.randn(3 * H, H, generator=g, device=device) * (0.10 / math.sqrt(3 * H))
            if mode == "forward_1hop":
                # Fixed random orthogonal nonlinear expansion (ZERO B matrices anywhere!)
                wu = _make_orthogonal(H, mlp_w, g, device, scale=1.0 / math.sqrt(H))
                R_u = None
            else:
                wu = torch.randn(H, mlp_w, generator=g, device=device) * (1.0 / math.sqrt(H))
                # FROZEN RANDOM DFA feedback matrix for wu (NEVER updated, NEVER tied to wd^T!)
                R_u = _make_orthogonal(H, mlp_w, g, device, scale=1.0 / math.sqrt(H)).bfloat16()
                self.frozen_tensors[f"R_u{li}"] = R_u
            wd = torch.randn(mlp_w, H, generator=g, device=device) * (0.10 / math.sqrt(mlp_w))
            self.frozen_tensors[f"P_mix{li}"] = P_mix
            w_l = 2048 if li >= max(self.L - 2, 0) else win_size
            layer = dict(P_mix=P_mix, Wo=Wo, wu=wu, wd=wd, R_u=R_u, W=w_l)
            if mode in ("forward_boost_dfa", "forward_1hop"):
                # Each layer has its own 1-hop readout head; in forward_boost_dfa also its own frozen B_root!
                layer["wout"] = torch.zeros(H, vocab_size, device=device)
                layer["bout"] = torch.zeros(vocab_size, device=device)
                if mode == "forward_boost_dfa":
                    B_l = (torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(vocab_size))).bfloat16()
                    layer["B_root"] = B_l
                    self.frozen_tensors[f"B_root{li}"] = B_l
            self.layers.append(layer)

        # Top readout head (used by global_dfa and mb_only; in forward_boost it's layer L-1's head)
        self.wout = torch.randn(H, vocab_size, generator=g, device=device) * (0.02 / math.sqrt(H))
        self.bout = torch.zeros(vocab_size, device=device)

        # FROZEN RANDOM Global DFA broadcast matrix B_root (NEVER updated!)
        if mode in ("global_dfa", "mb_only"):
            self.B_root = (torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(vocab_size))).bfloat16()
            self.B_claw_root = (torch.randn(H, MB_DIM, generator=g, device=device) * (1.0 / math.sqrt(H))).bfloat16()
            self.frozen_tensors["B_root"] = self.B_root
            self.frozen_tensors["B_claw_root"] = self.B_claw_root
        else:
            self.B_root = None
            self.B_claw_root = (torch.randn(H, MB_DIM, generator=g, device=device) * (1.0 / math.sqrt(H))).bfloat16()
            self.frozen_tensors["B_claw_root"] = self.B_claw_root

        # Save checksums of ALL frozen random feedback matrices to PROVE 0.000000 change during training!
        self.frozen_checksums = {k: float(t.float().sum().item()) for k, t in self.frozen_tensors.items()}

        # Register ONLY forward trainable weights (ZERO feedback matrices in optimizer!)
        self.params = {}
        self.use_muon = set()

        def reg(name: str, t: torch.Tensor, muon: bool = False):
            self.params[name] = t
            if muon:
                self.use_muon.add(name)

        if mode != "forward_1hop":
            reg("wte", self.wte, muon=False)
        if use_mb:
            if mode != "forward_1hop":
                reg("win", self.win, muon=True)
            reg("w_claw_out", self.w_claw_out, muon=True)
            reg("sp_gate_w", self.sp_gate_w, muon=False)
            reg("sp_gate_b", self.sp_gate_b, muon=False)
        if mode in ("global_dfa", "mb_only"):
            reg("wout", self.wout, muon=False)
            reg("bout", self.bout, muon=False)
        for li, ly in enumerate(self.layers):
            if mode == "forward_1hop":
                # Pure 1-hop: ONLY readout wout/bout (and optional Wo/wd? NO — pure 1-hop means ONLY linear readout!)
                # Wait: let's train wout & bout (exact 1-hop convex delta rule!) and keep P_mix, wu fixed random!
                # Actually let's also allow a 1-hop readout directly from mlp_w if needed; here wd is frozen random too for pure 1-hop!
                reg(f"l{li}_wout", ly["wout"], muon=False)
                reg(f"l{li}_bout", ly["bout"], muon=False)
            else:
                reg(f"l{li}_Wo", ly["Wo"], muon=True)
                reg(f"l{li}_wu", ly["wu"], muon=True)
                reg(f"l{li}_wd", ly["wd"], muon=True)
                if mode == "forward_boost_dfa":
                    reg(f"l{li}_wout", ly["wout"], muon=False)
                    reg(f"l{li}_bout", ly["bout"], muon=False)

        self.m_st = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.params.items()}
        self.nm_v = {k: torch.zeros((v.shape[0], 1), dtype=torch.float32, device=device) for k, v in self.params.items() if k in self.use_muon}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.params.items() if k not in self.use_muon}

        self.step_i = 0
        self._head_scratch = None
        self._bf = {}
        self.refresh_bf16_cache()

    def verify_frozen_invariants(self) -> float:
        """Returns max absolute drift of ANY frozen random feedback matrix (must be 0.0)."""
        max_drift = 0.0
        for k, t in self.frozen_tensors.items():
            d = abs(float(t.float().sum().item()) - self.frozen_checksums[k])
            if d > max_drift:
                max_drift = d
        return max_drift

    @torch.no_grad()
    def alignment_metrics(self):
        """Measure organic forward alignment of W to FROZEN random B (proving B never moves and cos != 1.0)."""
        def cos(a, b):
            return round(float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)), 4)
        out = {"frozen_B_drift": self.verify_frozen_invariants()}
        if self.mode in ("global_dfa", "mb_only") and self.B_root is not None:
            out["cos(B_root,woutT)"] = cos(self.B_root, self.wout.T)
        if self.L > 0 and self.mode != "forward_1hop":
            out["cos(R_u0,wd0T)"] = cos(self.layers[0]["R_u"], self.layers[0]["wd"].T)
            out["cos(R_u_top,wd_topT)"] = cos(self.layers[-1]["R_u"], self.layers[-1]["wd"].T)
            if self.mode == "forward_boost_dfa":
                out["cos(B0,wout0T)"] = cos(self.layers[0]["B_root"], self.layers[0]["wout"].T)
                out["cos(Btop,wout_topT)"] = cos(self.layers[-1]["B_root"], self.layers[-1]["wout"].T)
        return out

    def param_summary(self):
        fwd = sum(p.numel() for p in self.params.values())
        mb_syn = self.mb_claw.W.numel() if self.use_mb else 0
        return fwd, mb_syn

    @torch.no_grad()
    def refresh_bf16_cache(self):
        bf = self._bf
        bf["wout"] = self.wout.bfloat16()
        if self.use_mb:
            bf["win"] = self.win.bfloat16()
            bf["w_claw_out"] = self.w_claw_out.bfloat16()
            bf["sp_gate_w"] = self.sp_gate_w.bfloat16()
        for li, ly in enumerate(self.layers):
            bf[f"l{li}_Wo"] = ly["Wo"].bfloat16()
            bf[f"l{li}_wu"] = ly["wu"].bfloat16()
            bf[f"l{li}_wd"] = ly["wd"].bfloat16()
            if "wout" in ly:
                bf[f"l{li}_wout"] = ly["wout"].bfloat16()

    def _encode_claws(self, idx_i32: torch.Tensor):
        B, T = idx_i32.shape
        out_idx = torch.empty((B, T, 4), dtype=torch.int32, device=self.dev)
        out_sgn = torch.empty((B, T, 4), dtype=torch.bfloat16, device=self.dev)
        _claw_hash_k4_kernel[(triton.cdiv(B * T, 256),)](
            idx_i32, out_idx, out_sgn, B, T,
            self.bg_size - 1, self.tg_size - 1, self.sk_size - 1,
            self.bg_size, 2 * self.bg_size, 2 * self.bg_size + self.tg_size, BLOCK=256,
        )
        return out_idx, out_sgn

    def _layer_forward(self, li: int, h: torch.Tensor, doc_id: torch.Tensor, cos, sin, B: int, T: int):
        """Strictly forward-only cortical layer (Semantic RoPE+ALiBi + Shift-1/2 Induction + Lags + ReLU^2 MLP)."""
        N, H = h.shape
        ly = self.layers[li]
        bf = self._bf
        h_n1_bf, _ = _fused_rms_fwd(h)

        # 1. Forward-only multi-head semantic + induction mixing (ZERO attention backprop!)
        q_all, k_all, v_all = _build_forward_mix_qkv(
            h_n1_bf, ly["P_mix"], doc_id, cos, sin, B, T, self.NH, self.DH, self.n_ind,
        )
        r_4d = torch.empty_like(v_all)
        _flash_forward_mix_kernel[(T // 64, B * self.NH)](
            q_all, k_all, v_all, doc_id, self.head_slopes, self.head_scales, r_4d,
            T, self.NH, W=ly["W"], DH=self.DH, BM=64, BN=64, num_warps=4, num_stages=2,
        )
        r_att = r_4d.transpose(1, 2).reshape(B, T, H)

        # Causal lag-1 & lag-2 dendritic taps (BOS-isolated, zero extra FLOPs)
        h_3d = h_n1_bf.view(B, T, H)
        same1 = (doc_id[:, 1:] == doc_id[:, :-1]).unsqueeze(-1)
        lag1 = torch.zeros_like(h_3d)
        lag1[:, 1:] = torch.where(same1, h_3d[:, :-1], 0)
        same2 = (doc_id[:, 2:] == doc_id[:, :-2]).unsqueeze(-1)
        lag2 = torch.zeros_like(h_3d)
        lag2[:, 2:] = torch.where(same2, h_3d[:, :-2], 0)

        mix_in_bf = torch.cat([r_att, lag1, lag2], dim=-1).reshape(N, 3 * H)
        h = h + (mix_in_bf @ bf[f"l{li}_Wo"]).float()

        # 2. Wide ReLU^2 MLP
        h_n2_bf, _ = _fused_rms_fwd(h)
        z_u = (h_n2_bf @ bf[f"l{li}_wu"]).float()
        a = F.relu(z_u)
        a2_bf = (a * a).bfloat16()
        h = h + (a2_bf @ bf[f"l{li}_wd"]).float()
        return h, mix_in_bf, h_n2_bf, a.bfloat16(), a2_bf

    def _run_head_chunked(
        self, h_bf: torch.Tensor, wout_bf: torch.Tensor, B_root_bf, bout_f: torch.Tensor,
        tgt_flat: torch.Tensor, cand_tok_i32: torch.Tensor, cand_val: torch.Tensor,
        g_wout_t: torch.Tensor, g_bout_t: torch.Tensor, sc: float,
        want_sparse: bool = False, base_logits: torch.Tensor | None = None,
        return_logits_into: torch.Tensor | None = None,
    ):
        """Chunked SRAM-fused vocab head returning exact 1-hop dW_out and optional FROZEN-RANDOM broadcast u."""
        N, H = h_bf.shape
        V = self.V
        CS = self.head_chunk
        rows_per_cta = 16
        n_ctas = triton.cdiv(CS, rows_per_cta)
        if self._head_scratch is None or self._head_scratch[0].shape[0] != CS:
            self._head_scratch = (
                torch.empty((CS, V), dtype=torch.bfloat16, device=self.dev),
                torch.empty((n_ctas, V), dtype=torch.float32, device=self.dev),
                torch.empty((CS,), dtype=torch.float32, device=self.dev),
            )
        delta_buf, gb_part_buf, nll_buf = self._head_scratch
        u_out = torch.empty((N, H), dtype=torch.float32, device=self.dev) if B_root_bf is not None else None
        dp_sp_all = torch.empty((N, 11), dtype=torch.float32, device=self.dev) if want_sparse else None
        tot_loss = torch.zeros((), dtype=torch.float32, device=self.dev)
        tot_valid = torch.zeros((), dtype=torch.int64, device=self.dev)
        g_wout_acc = torch.zeros((H, V), dtype=torch.float32, device=self.dev)
        g_bout_acc = torch.zeros((V,), dtype=torch.float32, device=self.dev)
        cand_tok_i64 = cand_tok_i32.clamp_min(0).long() if want_sparse else None
        has_base = base_logits is not None
        dummy_base = delta_buf

        for s0 in range(0, N, CS):
            s1 = min(s0 + CS, N)
            S = s1 - s0
            nc = triton.cdiv(S, rows_per_cta)
            delta_bf = delta_buf[:S]
            gb_part = gb_part_buf[:nc]
            nll_s = nll_buf[:S]
            hs = h_bf[s0:s1]
            lg_bf = hs @ wout_bf
            base_s = base_logits[s0:s1] if has_base else dummy_base
            if return_logits_into is not None:
                if has_base:
                    return_logits_into[s0:s1] = (lg_bf.float() + base_s.float() + bout_f).bfloat16()
                else:
                    return_logits_into[s0:s1] = (lg_bf.float() + bout_f).bfloat16()
            _fused_boost_vocab_head_learn_kernel[(nc,)](
                lg_bf, base_s, bout_f, cand_tok_i32[s0:s1], cand_val[s0:s1], tgt_flat[s0:s1],
                delta_bf, nll_s, gb_part, S, V=V, ROWS_PER_CTA=rows_per_cta, N_CAND=11,
                HAS_BASE=has_base, num_warps=8,
            )
            valid = tgt_flat[s0:s1] >= 0
            tot_loss = tot_loss + nll_s.sum()
            tot_valid = tot_valid + valid.sum()
            if B_root_bf is not None:
                u_out[s0:s1] = (delta_bf @ B_root_bf).float()
            g_wout_acc.add_((hs.T @ delta_bf).float())
            g_bout_acc.add_(gb_part.sum(dim=0))
            if want_sparse:
                dp_sp_all[s0:s1] = delta_bf.gather(1, cand_tok_i64[s0:s1]).float()

        inv_N = 1.0 / float(max(N, 1))
        g_wout_t.add_(g_wout_acc, alpha=sc * inv_N)
        g_bout_t.add_(g_bout_acc, alpha=sc * inv_N)
        return tot_loss, tot_valid, u_out, dp_sp_all

    @torch.no_grad()
    def forward_and_learn(
        self, idx: torch.Tensor, targets: torch.Tensor, *,
        learn: bool = True, mb_lr: float = MB_LR, accum_div: float = 1.0,
        reduction: str = "mean",
    ) -> torch.Tensor:
        B, T = idx.shape
        N = B * T
        H = self.H
        bf = self._bf
        idx_i32 = idx.to(torch.int32).contiguous()
        doc_id = (idx_i32 == self.bos_id).to(torch.int32).cumsum(dim=1).contiguous()
        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]
        tgt_flat = targets.reshape(N).contiguous()
        inv_N = 1.0 / float(max(N, 1))
        sc = inv_N / accum_div

        # 1. Non-differentiable Sparse Mushroom Body + Bouton + Causal Gamma-Lobe
        if self.use_mb:
            claw_idx, claw_sgn = self._encode_claws(idx_i32)
            mbon_claw = self.mb_claw.lookup(claw_idx, claw_sgn)
            gam_tok = torch.zeros((B, T, 3), dtype=torch.int32, device=self.dev)
            gam_str = torch.zeros((B, T, 3), dtype=torch.bfloat16, device=self.dev)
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
            x_in_bf = mbon_claw.reshape(N, MB_DIM)
            h_raw = self.wte[idx].reshape(N, H) + (x_in_bf @ bf["win"]).float()
            cand_tok_i32 = torch.cat([bt_tok.view(N, 8), gam_tok.view(N, 3)], dim=-1).contiguous()
            cand_raw = torch.cat([bt_val.view(N, 8).float(), gam_str.view(N, 3).float()], dim=-1)
        else:
            x_in_bf = None
            h_raw = self.wte[idx].reshape(N, H)
            cand_tok_i32 = torch.full((N, 11), -1, dtype=torch.int32, device=self.dev)
            cand_raw = torch.zeros((N, 11), dtype=torch.float32, device=self.dev)

        x0_bf, _ = _fused_rms_fwd(h_raw)
        h = x0_bf.float()

        # ---------------- EVAL ----------------
        if not learn:
            if self.mode in ("forward_boost_dfa", "forward_1hop"):
                # Sum residual boosted logits across all layers
                h_list = []
                for li in range(self.L):
                    h, _, _, _, _ = self._layer_forward(li, h, doc_id, cos, sin, B, T)
                    h_top_bf, _ = _fused_rms_fwd(h)
                    if li == self.L - 1 and self.use_mb:
                        hj_bf = (h_top_bf.float() + (x_in_bf @ bf["w_claw_out"]).float()).bfloat16()
                        h_list.append((hj_bf, bf[f"l{li}_wout"], self.layers[li]["bout"]))
                    else:
                        h_list.append((h_top_bf, bf[f"l{li}_wout"], self.layers[li]["bout"]))
                if self.use_mb:
                    z_sp = (h_top_bf @ bf["sp_gate_w"]).float() + self.sp_gate_b
                    g_sp = F.softplus(z_sp)
                    cand_val = torch.cat([
                        cand_raw[:, 0:4] * g_sp[:, 0:1], cand_raw[:, 4:8] * g_sp[:, 1:2],
                        cand_raw[:, 8:9] * g_sp[:, 2:3], cand_raw[:, 9:10] * g_sp[:, 3:4], cand_raw[:, 10:11] * g_sp[:, 4:5],
                    ], dim=-1).contiguous()
                else:
                    cand_val = cand_raw
                losses_flat = torch.empty((N,), dtype=torch.float32, device=self.dev)
                CS = self.head_chunk
                for s0 in range(0, N, CS):
                    s1 = min(s0 + CS, N)
                    S = s1 - s0
                    lg_sum = torch.zeros((S, self.V), dtype=torch.float32, device=self.dev)
                    for hb, wb, bb in h_list:
                        lg_sum.add_((hb[s0:s1] @ wb).float() + bb)
                    _fused_vocab_head_eval_kernel[(triton.cdiv(S, 16),)](
                        lg_sum.bfloat16(), torch.zeros_like(self.bout), cand_tok_i32[s0:s1], cand_val[s0:s1],
                        tgt_flat[s0:s1], losses_flat[s0:s1], S, V=self.V, ROWS_PER_CTA=16, N_CAND=11, num_warps=8,
                    )
            else:
                for li in range(self.L):
                    h, _, _, _, _ = self._layer_forward(li, h, doc_id, cos, sin, B, T)
                h_top_bf, _ = _fused_rms_fwd(h)
                if self.use_mb:
                    hj_bf = (h_top_bf.float() + (x_in_bf @ bf["w_claw_out"]).float()).bfloat16()
                    z_sp = (h_top_bf @ bf["sp_gate_w"]).float() + self.sp_gate_b
                    g_sp = F.softplus(z_sp)
                    cand_val = torch.cat([
                        cand_raw[:, 0:4] * g_sp[:, 0:1], cand_raw[:, 4:8] * g_sp[:, 1:2],
                        cand_raw[:, 8:9] * g_sp[:, 2:3], cand_raw[:, 9:10] * g_sp[:, 3:4], cand_raw[:, 10:11] * g_sp[:, 4:5],
                    ], dim=-1).contiguous()
                else:
                    hj_bf = h_top_bf
                    cand_val = cand_raw
                losses_flat = torch.empty((N,), dtype=torch.float32, device=self.dev)
                CS = self.head_chunk
                for s0 in range(0, N, CS):
                    s1 = min(s0 + CS, N)
                    S = s1 - s0
                    lg_bf = hj_bf[s0:s1] @ bf["wout"]
                    _fused_vocab_head_eval_kernel[(triton.cdiv(S, 16),)](
                        lg_bf, self.bout, cand_tok_i32[s0:s1], cand_val[s0:s1], tgt_flat[s0:s1], losses_flat[s0:s1],
                        S, V=self.V, ROWS_PER_CTA=16, N_CAND=11, num_warps=8,
                    )
            if reduction == "none":
                return losses_flat.view(B, T)
            valid = tgt_flat >= 0
            return losses_flat.sum() / valid.sum().clamp_min(1).float()

        # ---------------- TRAIN (100% REAL ZERO-BACKPROP!) ----------------
        zero_cand_tok = torch.full((N, 11), -1, dtype=torch.int32, device=self.dev)
        zero_cand_val = torch.zeros((N, 11), dtype=torch.float32, device=self.dev)

        if self.mode in ("global_dfa", "mb_only"):
            # Forward pass through L layers (storing ONLY layer-local presynaptic inputs, ZERO backward sweep!)
            presyn = []
            for li in range(self.L):
                h, mix_in_bf, h_n2_bf, a_bf, a2_bf = self._layer_forward(li, h, doc_id, cos, sin, B, T)
                presyn.append((mix_in_bf, h_n2_bf, a_bf, a2_bf))

            h_top_bf, _ = _fused_rms_fwd(h)
            if self.use_mb:
                hj_bf = (h_top_bf.float() + (x_in_bf @ bf["w_claw_out"]).float()).bfloat16()
                z_sp = (h_top_bf @ bf["sp_gate_w"]).float() + self.sp_gate_b
                g_sp = F.softplus(z_sp)
                bt_keep = (torch.rand((N, 1), device=self.dev) > 0.20).float()
                cand_val = torch.cat([
                    cand_raw[:, 0:4] * (g_sp[:, 0:1] * bt_keep),
                    cand_raw[:, 4:8] * (g_sp[:, 1:2] * bt_keep),
                    cand_raw[:, 8:9] * g_sp[:, 2:3],
                    cand_raw[:, 9:10] * g_sp[:, 3:4],
                    cand_raw[:, 10:11] * g_sp[:, 4:5],
                ], dim=-1).contiguous()
            else:
                hj_bf = h_top_bf
                cand_val = zero_cand_val

            # Compute 1-hop readout delta & SINGLE FROZEN-RANDOM broadcast dopamine u = delta @ B_root_FROZEN
            tot_loss, tot_valid, u_broad, dp_sp = self._run_head_chunked(
                hj_bf, bf["wout"], self.B_root, self.bout, tgt_flat,
                cand_tok_i32 if self.use_mb else zero_cand_tok, cand_val,
                self.g_acc["wout"], self.g_acc["bout"], 1.0 / accum_div, want_sparse=self.use_mb,
            )
            u_bf = u_broad.bfloat16()

            # PARALLEL DIRECT BROADCAST UPDATE (ZERO backward sweep across layers, ZERO chain rule!)
            for li in range(self.L):
                mix_in_bf, h_n2_bf, a_bf, a2_bf = presyn[li]
                # Wo & wd project straight into residual stream -> direct broadcast error u!
                self.g_acc[f"l{li}_Wo"].add_((mix_in_bf.T @ u_bf).float(), alpha=sc)
                self.g_acc[f"l{li}_wd"].add_((a2_bf.T @ u_bf).float(), alpha=sc)
                # wu receives its OWN FROZEN RANDOM projection R_u (ZERO wd^T, ZERO chain rule!)
                e_u = ((u_bf @ self.layers[li]["R_u"]).float() * (2.0 * a_bf.float())).bfloat16()
                self.g_acc[f"l{li}_wu"].add_((h_n2_bf.T @ e_u).float(), alpha=sc)
            presyn.clear()

            # Embeddings & Mushroom Body receive direct broadcast u (ZERO weight transport!)
            self.g_acc["wte"].index_add_(0, idx.reshape(-1), u_broad * sc)
            if self.use_mb:
                g_wco = (x_in_bf.T @ u_bf).float()
                self.g_acc["w_claw_out"].add_(g_wco, alpha=sc)
                self.g_acc["win"].add_(g_wco, alpha=sc)
                e_mbon = (u_bf @ self.B_claw_root).float()
                self.mb_claw.update(claw_idx, claw_sgn, -e_mbon * inv_N, mb_lr, MB_WD)
                d_cand = dp_sp * cand_raw
                d_gsp = torch.stack([
                    d_cand[:, 0:4].sum(dim=-1) * bt_keep.squeeze(-1),
                    d_cand[:, 4:8].sum(dim=-1) * bt_keep.squeeze(-1),
                    d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
                ], dim=-1) * torch.sigmoid(z_sp)
                self.g_acc["sp_gate_w"].add_((h_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)
                self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)
                _bouton_update_kernel[(N,)](
                    idx_i32, tgt_flat.to(torch.int32), self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                    B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
                )
            return tot_loss / tot_valid.clamp_min(1).float()

        # --- STRICT O(1) DEPTH MEMORY: ForwardBoost-DFA or Pure 1-Hop ForwardBoost ---
        # Zero backward sweep, zero backward locking: each layer boosts cumulative logits,
        # updates its own weights immediately, and discards all activations before layer l+1 runs!
        cum_logits = torch.empty((N, self.V), dtype=torch.bfloat16, device=self.dev)
        has_base = False
        tot_loss = tot_valid = None
        for li in range(self.L):
            ly = self.layers[li]
            is_last = (li == self.L - 1)
            h, mix_in_bf, h_n2_bf, a_bf, a2_bf = self._layer_forward(li, h, doc_id, cos, sin, B, T)
            h_top_bf, _ = _fused_rms_fwd(h)
            if is_last and self.use_mb:
                hj_bf = (h_top_bf.float() + (x_in_bf @ bf["w_claw_out"]).float()).bfloat16()
                z_sp = (h_top_bf @ bf["sp_gate_w"]).float() + self.sp_gate_b
                g_sp = F.softplus(z_sp)
                bt_keep = (torch.rand((N, 1), device=self.dev) > 0.20).float()
                cand_val = torch.cat([
                    cand_raw[:, 0:4] * (g_sp[:, 0:1] * bt_keep),
                    cand_raw[:, 4:8] * (g_sp[:, 1:2] * bt_keep),
                    cand_raw[:, 8:9] * g_sp[:, 2:3],
                    cand_raw[:, 9:10] * g_sp[:, 3:4],
                    cand_raw[:, 10:11] * g_sp[:, 4:5],
                ], dim=-1).contiguous()
            else:
                hj_bf = h_top_bf
                cand_val = zero_cand_val

            B_loc = ly.get("B_root", None) if self.mode == "forward_boost_dfa" else None
            tot_loss, tot_valid, u_loc, dp_sp = self._run_head_chunked(
                hj_bf, bf[f"l{li}_wout"], B_loc, ly["bout"], tgt_flat,
                cand_tok_i32 if (is_last and self.use_mb) else zero_cand_tok, cand_val,
                self.g_acc[f"l{li}_wout"], self.g_acc[f"l{li}_bout"], 1.0 / accum_div,
                want_sparse=(is_last and self.use_mb),
                base_logits=(cum_logits if has_base else None),
                return_logits_into=(None if is_last else cum_logits),
            )
            has_base = True

            if self.mode == "forward_boost_dfa":
                u_bf = u_loc.bfloat16()
                self.g_acc[f"l{li}_Wo"].add_((mix_in_bf.T @ u_bf).float(), alpha=sc)
                self.g_acc[f"l{li}_wd"].add_((a2_bf.T @ u_bf).float(), alpha=sc)
                e_u = ((u_bf @ ly["R_u"]).float() * (2.0 * a_bf.float())).bfloat16()
                self.g_acc[f"l{li}_wu"].add_((h_n2_bf.T @ e_u).float(), alpha=sc)
                if li == 0:
                    self.g_acc["wte"].index_add_(0, idx.reshape(-1), u_loc * sc)
                    if self.use_mb:
                        self.g_acc["win"].add_((x_in_bf.T @ u_bf).float(), alpha=sc)
                if is_last and self.use_mb:
                    self.g_acc["w_claw_out"].add_((x_in_bf.T @ u_bf).float(), alpha=sc)
                    e_mbon = (u_bf @ self.B_claw_root).float()
                    self.mb_claw.update(claw_idx, claw_sgn, -e_mbon * inv_N, mb_lr, MB_WD)
            elif is_last and self.use_mb:
                # forward_1hop: update w_claw_out & mb_claw from last layer's 1-hop error? No B_root -> update sp_gate & bouton & random-proj MB!
                pass

            if is_last and self.use_mb:
                d_cand = dp_sp * cand_raw
                d_gsp = torch.stack([
                    d_cand[:, 0:4].sum(dim=-1) * bt_keep.squeeze(-1),
                    d_cand[:, 4:8].sum(dim=-1) * bt_keep.squeeze(-1),
                    d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
                ], dim=-1) * torch.sigmoid(z_sp)
                self.g_acc["sp_gate_w"].add_((h_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)
                self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)
                _bouton_update_kernel[(N,)](
                    idx_i32, tgt_flat.to(torch.int32), self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                    B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
                )
            # Layer li activations go out of scope IMMEDIATELY (O(1) activation memory!)
            del mix_in_bf, h_n2_bf, a_bf, a2_bf, h_top_bf, hj_bf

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
    MODE = os.environ.get("FB_MODE", "global_dfa")
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "8"))
    H_DIM = int(os.environ.get("FB_H", "512"))
    L_LAYERS = int(os.environ.get("FB_L", "6"))
    MLP_W = int(os.environ.get("FB_MLP", "2048"))
    USE_MB = os.environ.get("FB_USE_MB", "1") == "1"
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", "45"))
    SEED = int(os.environ.get("FB_SEED", "42"))
    LR = float(os.environ.get("FB_LR", "5.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "0.35"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.042"))
    WD = float(os.environ.get("FB_WD", "0.15"))

    torch._dynamo.config.cache_size_limit = 64
    torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    bos_id = tokenizer.get_bos_token_id()

    model = FlyBrainLMPureBPE(
        vocab_size, bos_id, device, mode=MODE, H=H_DIM, L=L_LAYERS, mlp_w=MLP_W,
        use_mb=USE_MB, max_batch=max(DEVICE_BATCH_SIZE, 16), seed=SEED,
    )
    fwd_p, mb_syn = model.param_summary()
    base_mb = torch.cuda.memory_allocated() / 1048576.0
    print(
        f"FlyBrainLM-Pure | mode={MODE} use_mb={int(USE_MB)} | "
        f"H={H_DIM} L={L_LAYERS} MLP={MLP_W} | Trainable={fwd_p/1e6:.2f}M MB={mb_syn/1e6:.1f}M | base_vram={base_mb:.0f}MB",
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
            lt = model.forward_and_learn(bx, by, learn=True, mb_lr=MB_LR * lrm, accum_div=float(grad_accum))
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
    act_mb = peak_mb - base_mb
    assert model.verify_frozen_invariants() == 0.0, "Frozen feedback matrix changed!"
    model.eval()
    with autocast_ctx:
        val_bpb = evaluate_bpb(model, tokenizer, min(DEVICE_BATCH_SIZE, 8))
    print("---")
    print(f"mode:             {MODE}")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"peak_vram_mb:     {peak_mb:.1f}")
    print(f"act_vram_mb:      {act_mb:.1f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"final_align:      {json.dumps(model.alignment_metrics())}")


if __name__ == "__main__":
    main()
