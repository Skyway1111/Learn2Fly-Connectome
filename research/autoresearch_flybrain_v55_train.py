"""FlyBrainLM v5.5-BPE: Unbounded-Slope Zero-Backprop Brain (0-BP Cortical MoE + W=2048 + 1B MB + Elastic Consolidation).

100% `torch.no_grad()` (zero `loss.backward()`, zero autograd, zero weight transport,
bit-exact strict causality `0.00e+00`) on frozen `karpathy/autoresearch` (`ClimbMix-400B`,
`V=8192`, single RTX 5080):

Engineered specifically to beat BOTH traditional AdamW and tuned Muon-GPT not only at 5 minutes,
but on the **long-horizon scaling slope** (`60s -> 300s -> 900s`, `15x` compute span):
  1. Zero-BP Sparse Cortical MoE MLPs (`torch._grouped_mm`, zero-atomic `inv_order` combine):
     Upper layers (`L1..L4`) pair an always-on shared `ReLU^2` expert (`D_sh=512`) with `E=16`
     routed experts (`D_e=512`, `top-K` routed via auxiliary-loss-free excitability homeostasis
     + independent KP reciprocal matrices `Bu_e, Bd_e` aligned by spontaneous waves & batched
     4-step Polar-Express `KP-Muon`). Pushes total cortical capacity past `63M` (`>50.3M` GPT)
     at `~31.6M`-equivalent active FLOPs!
  2. Full-Context Top Working Memory (`W = [128, 128, 256, 512, 2048]`):
     Eliminates the `W=512` asymptotic context ceiling in our SRAM-fused Flash-Theta-WM kernels
     while preserving BOS document isolation and `O(1)` episodic gamma-lobe beyond `T=2048`.
  3. Elastic (Slow-Clock) Sensory Consolidation (`L0` @ 60%, `L1` @ 82%, 1-in-4 refinement):
     Reclaims ~75% of sensory backward compute without permanently locking early features.
  4. ~1.0B-Synapse Lock-Free Triton Mushroom Body (`14.68M` BPE Claws + `262k` Oja PK = `956M`
     FP32 sparse synapses at constant `K=4` active FLOPs/token) + `8.39M` Tag-Verified Bouton
     + single-pass SRAM-fused Triton 8,192-way Vocab Head + zero-race async prefetch.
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

# Reuse all verified Triton kernels & primitives directly from v5.0 (single source of truth!)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autoresearch_flybrain_v5_train import (
    MB_DIM, MB_LR, MB_WD,
    _claw_hash_k4_kernel,
    _causal_gamma_kernel,
    _bouton_lookup_kernel,
    _bouton_update_kernel,
    _flash_theta_wm_fwd_kernel,
    _flash_theta_wm_bwd_dq_kernel,
    _flash_theta_wm_bwd_dkv_kernel,
    _fused_vocab_head_learn_kernel,
    _fused_vocab_head_eval_kernel,
    _fused_ln_fwd,
    _fused_ln_err,
    _fused_qkv_proj_packed,
    _fused_wm_post_bwd_packed,
    _fused_relu2_mlp_fwd,
    _fused_relu2_mlp_bwd_full,
    _local_polar_express_batched,
    LockFreeSparseMBBank,
    run_tutorial_schema_benchmark,
)


# ---------------------------------------------------------------------------
# 1. Zero-Atomic Compiled Primitives for 0-BP Cortical MoE (K=1 & K=2)
# ---------------------------------------------------------------------------

@torch.compile(dynamic=False)
def _fused_nesterov_bf16(g: torch.Tensor, m: torch.Tensor, beta_t: torch.Tensor) -> torch.Tensor:
    return (g * (1.0 - beta_t) + m * beta_t).bfloat16()


@torch.compile(dynamic=True)
def _pe4_from_bf16(X: torch.Tensor) -> torch.Tensor:
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-1, -2)
    norm = X.flatten(1).float().norm(dim=1, keepdim=True).unsqueeze(-1)
    X = X / (norm * 1.02 + 1e-6).bfloat16()
    for a, b, c in (
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (2.8500000000000000, -2.050000000000000, 0.4400000000000000),
    ):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(-1, -2)
    return X.float()


@torch.compile(dynamic=False)
def _moe_relu2_bf(z: torch.Tensor):
    a = F.relu(z)
    return a, a * a


@torch.compile(dynamic=False)
def _moe_relu2_bwd_bf(e_a2: torch.Tensor, a: torch.Tensor):
    return (e_a2.float() * (2.0 * a.float())).bfloat16()


@torch.compile(dynamic=True)
def _moe_combine_k1(y_s: torch.Tensor, inv: torch.Tensor, top_w: torch.Tensor):
    y_orig = y_s.index_select(0, inv).float()
    return y_orig * top_w, y_orig


@torch.compile(dynamic=True)
def _moe_combine_k2(y_s: torch.Tensor, inv0: torch.Tensor, inv1: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor):
    y0 = y_s.index_select(0, inv0).float()
    y1 = y_s.index_select(0, inv1).float()
    return y0 * w0 + y1 * w1, y0, y1


@torch.compile(dynamic=True)
def _moe_bwd_k1_pre(e_br: torch.Tensor, y_orig: torch.Tensor, top_w: torch.Tensor, tok_id: torch.Tensor, order: torch.Tensor):
    d_w = (e_br * y_orig).sum(dim=-1, keepdim=True)
    d_top_s = d_w * (top_w * (1.0 - 0.5 * top_w))
    w_s = top_w.reshape(-1).index_select(0, order).unsqueeze(1)
    eb_s = (e_br.index_select(0, tok_id) * w_s).bfloat16()
    return d_top_s, eb_s


@torch.compile(dynamic=True)
def _moe_bwd_k2_pre(e_br: torch.Tensor, y0: torch.Tensor, y1: torch.Tensor, top_w: torch.Tensor, tok_id: torch.Tensor, order: torch.Tensor):
    dw0 = (e_br * y0).sum(dim=-1)
    dw1 = (e_br * y1).sum(dim=-1)
    dot = top_w[:, 0] * dw0 + top_w[:, 1] * dw1
    d_top_s = torch.stack([top_w[:, 0] * (dw0 - dot), top_w[:, 1] * (dw1 - dot)], dim=-1)
    w_s = top_w.reshape(-1).index_select(0, order).unsqueeze(1)
    eb_s = (e_br.index_select(0, tok_id) * w_s).bfloat16()
    return d_top_s, eb_s


@torch.compile(dynamic=True)
def _moe_combine_err_k2(e_s: torch.Tensor, inv0: torch.Tensor, inv1: torch.Tensor):
    return e_s.index_select(0, inv0).float() + e_s.index_select(0, inv1).float()


# ---------------------------------------------------------------------------
# 2. FlyBrainLM v5.5-BPE (0-BP Sparse Cortical MoE + W=2048 + 1B MB)
# ---------------------------------------------------------------------------

class FlyBrainLMv55BPE(nn.Module):
    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device, *,
        H: int = 512, L: int = 5, l0_mlp: int = 1024,
        moe_start_layer: int = 1, moe_e: int = 16, moe_k: int = 1, moe_de: int = 512, moe_dsh: int = 512,
        max_batch: int = 16, seed: int = 42, win_schedule=(128, 128, 256, 512, 2048),
        big_mb: bool = True, head_chunk: int = 8192,
    ):
        super().__init__()
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = L
        self.l0_mlp = l0_mlp
        self.moe_start_layer = moe_start_layer
        self.moe_e = moe_e
        self.moe_k = moe_k
        self.moe_de = moe_de
        self.moe_dsh = moe_dsh
        self.rscale = 1.0 / math.sqrt(float(L))
        self.WM_NH = H // 64
        self.WM_DH = 64
        self.head_chunk = head_chunk
        self.pk_layer = 1

        g = torch.Generator(device=device).manual_seed(seed)

        # 1. Lock-Free Sparse Mushroom Body (~956M FP32 synapses if big_mb else 479.2M, same K=4 FLOPs!)
        if big_mb:
            self.bg_size = 1 << 21
            self.tg_size = 1 << 23
            self.sk_size = 1 << 21
            self.pk_sub = 512
        else:
            self.bg_size = 1 << 20
            self.tg_size = 1 << 22
            self.sk_size = 1 << 20
            self.pk_sub = 384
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

        # 3. Cortical Stack with Independent Reciprocal Feedback Matrices (ZERO weight transport!)
        def init_pair(din, dout, sm=1.0):
            return (
                torch.randn(din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        def init_pair_3d(E, din, dout, sm=1.0):
            return (
                torch.randn(E, din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(E, dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        self.wte = torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(H))
        self.win, self.Bin = init_pair(MB_DIM, H, sm=0.25)
        self.bin = torch.zeros(H, device=device)
        self.w_pk_in, self.B_pk_in = init_pair(MB_DIM, H, sm=0.10)

        self.alibi_slopes = torch.tensor(
            [2.0 ** (-8.0 * (i + 1) / self.WM_NH) for i in range(self.WM_NH)], dtype=torch.float32, device=device
        )
        self.ve_layers = (0, 2, L - 1) if L >= 5 else (0, L - 1)
        self.wm_p, self.ve_p = {}, {}
        self.dense_mlp = {}
        self.moe_p = {}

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
            if li < moe_start_layer or moe_e <= 1:
                M_l = l0_mlp
                wu, Bu = init_pair(H, M_l)
                wd, Bd = init_pair(M_l, H, sm=0.5)
                self.dense_mlp[li] = dict(wu=wu, Bu=Bu, bu=torch.zeros(M_l, device=device), wd=wd, Bd=Bd)
            else:
                Wu_e, Bu_e = init_pair_3d(moe_e, H, moe_de, sm=1.0)
                Wd_e, Bd_e = init_pair_3d(moe_e, moe_de, H, sm=0.5)
                W_r = torch.randn(H, moe_e, generator=g, device=device) * (0.02 / math.sqrt(H))
                b_r_homeo = torch.zeros(moe_e, device=device)
                mp = dict(Wu_e=Wu_e, Bu_e=Bu_e, Wd_e=Wd_e, Bd_e=Bd_e, W_r=W_r, b_r_homeo=b_r_homeo)
                if moe_dsh > 0:
                    wu_sh, Bu_sh = init_pair(H, moe_dsh)
                    wd_sh, Bd_sh = init_pair(moe_dsh, H, sm=0.5)
                    mp.update(wu_sh=wu_sh, Bu_sh=Bu_sh, bu_sh=torch.zeros(moe_dsh, device=device), wd_sh=wd_sh, Bd_sh=Bd_sh)
                self.moe_p[li] = mp

        self.w_claw_out, self.B_claw_out = init_pair(MB_DIM, H, sm=0.25)
        self.w_pk_out, self.B_pk_out = init_pair(MB_DIM, H, sm=0.25)
        self.wout, self.Bout = init_pair(H, vocab_size, sm=0.04)
        self.bout = torch.zeros(vocab_size, device=device)
        self.sp_gate_w = torch.zeros(H, 5, device=device)
        self.sp_gate_b = torch.full((5,), 0.25, device=device)

        # Developmental spontaneous-activity wave alignment (ZERO weight transport!)
        with torch.no_grad():
            pairs_2d = [
                (self.win, self.Bin), (self.w_pk_in, self.B_pk_in),
                (self.wout, self.Bout), (self.w_claw_out, self.B_claw_out), (self.w_pk_out, self.B_pk_out),
            ]
            for li in range(L):
                wp = self.wm_p[li]
                pairs_2d += [(wp["Wq"], wp["Bq"]), (wp["Wk"], wp["Bk"]), (wp["Wv"], wp["Bv"]), (wp["Wo"], wp["Bo"])]
                if li in self.dense_mlp:
                    dm = self.dense_mlp[li]
                    pairs_2d += [(dm["wu"], dm["Bu"]), (dm["wd"], dm["Bd"])]
                elif self.moe_dsh > 0:
                    mp = self.moe_p[li]
                    pairs_2d += [(mp["wu_sh"], mp["Bu_sh"]), (mp["wd_sh"], mp["Bd_sh"])]
            for _ in range(400):
                for W, Bm in pairs_2d:
                    z = torch.randn(256, W.shape[0], generator=g, device=device)
                    y = (z.bfloat16() @ W.bfloat16()).float()
                    Bm.mul_(0.95).add_((y.T @ z) / 256.0, alpha=0.05)
            # Batched 3D spontaneous-activity waves for all MoE experts (ZERO weight transport!)
            pairs_3d = []
            for li, mp in self.moe_p.items():
                pairs_3d += [(mp["Wu_e"], mp["Bu_e"]), (mp["Wd_e"], mp["Bd_e"])]
            if pairs_3d:
                for _ in range(400):
                    for W3, B3 in pairs_3d:
                        E_n, din, _ = W3.shape
                        z = torch.randn(E_n, 128, din, generator=g, device=device)
                        y = torch.bmm(z.bfloat16(), W3.bfloat16()).float()
                        B3.mul_(0.95).add_(torch.bmm(y.transpose(1, 2), z) / 128.0, alpha=0.05)

        # Parameter registry tagged with layer index (-1 = always plastic, 0..L-1 = cortical layer)
        self.kp_params = {}
        self.param_layer = {}

        def reg(name, tensor, layer_id):
            self.kp_params[name] = tensor
            self.param_layer[name] = layer_id

        reg("wte", self.wte, -1); reg("win", self.win, 0); reg("Bin", self.Bin, 0); reg("bin", self.bin, 0)
        reg("w_pk_in", self.w_pk_in, 1); reg("B_pk_in", self.B_pk_in, 1)
        reg("wout", self.wout, -1); reg("Bout", self.Bout, -1); reg("bout", self.bout, -1)
        reg("w_claw_out", self.w_claw_out, -1); reg("B_claw_out", self.B_claw_out, -1)
        reg("w_pk_out", self.w_pk_out, -1); reg("B_pk_out", self.B_pk_out, -1)
        reg("sp_gate_w", self.sp_gate_w, -1); reg("sp_gate_b", self.sp_gate_b, -1)
        for li in range(L):
            wp = self.wm_p[li]
            reg(f"wmWq{li}", wp["Wq"], li); reg(f"wmBq{li}", wp["Bq"], li)
            reg(f"wmWk{li}", wp["Wk"], li); reg(f"wmBk{li}", wp["Bk"], li)
            reg(f"wmWv{li}", wp["Wv"], li); reg(f"wmBv{li}", wp["Bv"], li)
            reg(f"wmWo{li}", wp["Wo"], li); reg(f"wmBo{li}", wp["Bo"], li)
            if li in self.ve_p:
                reg(f"ve{li}", self.ve_p[li]["ve"], li); reg(f"veg{li}", self.ve_p[li]["wg"], li)
            if li in self.dense_mlp:
                dm = self.dense_mlp[li]
                reg(f"wu{li}", dm["wu"], li); reg(f"Bu{li}", dm["Bu"], li); reg(f"bu{li}", dm["bu"], li)
                reg(f"wd{li}", dm["wd"], li); reg(f"Bd{li}", dm["Bd"], li)
            else:
                mp = self.moe_p[li]
                reg(f"moeWu{li}", mp["Wu_e"], li); reg(f"moeBu{li}", mp["Bu_e"], li)
                reg(f"moeWd{li}", mp["Wd_e"], li); reg(f"moeBd{li}", mp["Bd_e"], li)
                reg(f"moeWr{li}", mp["W_r"], li)
                if self.moe_dsh > 0:
                    reg(f"shWu{li}", mp["wu_sh"], li); reg(f"shBu{li}", mp["Bu_sh"], li); reg(f"shbu{li}", mp["bu_sh"], li)
                    reg(f"shWd{li}", mp["wd_sh"], li); reg(f"shBd{li}", mp["Bd_sh"], li)

        self.m_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.v_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.step_i = 0

        self._head_scratch = None
        self._arange_cache = {}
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
            if li in self.ve_p:
                bf[f"veg{li}"] = self.ve_p[li]["wg"].bfloat16()
            if li in self.dense_mlp:
                dm = self.dense_mlp[li]
                bf[f"wu{li}"] = dm["wu"].bfloat16(); bf[f"Bu{li}"] = dm["Bu"].bfloat16()
                bf[f"wd{li}"] = dm["wd"].bfloat16(); bf[f"Bd{li}"] = dm["Bd"].bfloat16()
            else:
                mp = self.moe_p[li]
                bf[f"moeWu{li}"] = mp["Wu_e"].bfloat16(); bf[f"moeBu{li}"] = mp["Bu_e"].bfloat16()
                bf[f"moeWd{li}"] = mp["Wd_e"].bfloat16(); bf[f"moeBd{li}"] = mp["Bd_e"].bfloat16()
                bf[f"moeWr{li}"] = mp["W_r"].bfloat16()
                if self.moe_dsh > 0:
                    bf[f"shWu{li}"] = mp["wu_sh"].bfloat16(); bf[f"shBu{li}"] = mp["Bu_sh"].bfloat16()
                    bf[f"shWd{li}"] = mp["wd_sh"].bfloat16(); bf[f"shBd{li}"] = mp["Bd_sh"].bfloat16()

    def param_summary(self):
        fwd_p = sum(
            v.numel() for k, v in self.kp_params.items()
            if not (k.startswith(("B", "b")) or k.startswith(("wmB", "moeB", "shB")))
        ) + self.bout.numel()
        active_p = fwd_p
        for li, mp in self.moe_p.items():
            # Subtract inactive routed experts to report true active cortical params per token
            inactive_frac = float(self.moe_e - self.moe_k) / float(self.moe_e)
            active_p -= int((mp["Wu_e"].numel() + mp["Wd_e"].numel()) * inactive_frac)
        mb_syn = self.mb_claw.W.numel() + self.mb_pk.W.numel()
        return fwd_p, active_p, mb_syn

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

    def _moe_fwd(self, li: int, h: torch.Tensor, h_n_bf: torch.Tensor, learn: bool, need_cache: bool):
        N, H = h_n_bf.shape
        E, K = self.moe_e, self.moe_k
        bf = self._bf
        mp = self.moe_p[li]
        NK = N * K
        if NK not in self._arange_cache:
            self._arange_cache[NK] = torch.arange(NK, dtype=torch.long, device=self.dev)
        arange_nk = self._arange_cache[NK]

        # Auxiliary-loss-free excitability-homeostasis routing (soft-bounded logits prevent router collapse!)
        s_raw = (h_n_bf @ bf[f"moeWr{li}"]).float()
        s = 3.0 * torch.tanh(s_raw * (1.0 / 3.0))
        _, top_idx = torch.topk(s + mp["b_r_homeo"], K, dim=-1)
        top_s = s.gather(1, top_idx)
        if K == 1:
            top_w = 2.0 * torch.sigmoid(top_s)
        else:
            top_w = 1.41421356 * F.softmax(top_s, dim=-1)

        flat_e = top_idx.reshape(-1)
        counts = torch.bincount(flat_e, minlength=E)
        if learn:
            load = counts.float() / float(NK)
            mp["b_r_homeo"].add_(torch.sign((1.0 / float(E)) - load), alpha=0.005).clamp_(-2.0, 2.0)

        offs = counts.cumsum(0, dtype=torch.int32)
        order = torch.argsort(flat_e)
        inv = torch.empty_like(order)
        inv.scatter_(0, order, arange_nk)
        tok_id = order if K == 1 else (order >> 1)

        x_s = h_n_bf.index_select(0, tok_id)
        z_s = torch._grouped_mm(x_s, bf[f"moeWu{li}"], offs=offs)
        a_s, a2_s = _moe_relu2_bf(z_s)
        y_s = torch._grouped_mm(a2_s, bf[f"moeWd{li}"], offs=offs)

        if K == 1:
            y_routed, y_orig = _moe_combine_k1(y_s, inv, top_w)
            y_aux = y_orig
        else:
            inv0, inv1 = inv[0::2], inv[1::2]
            y_routed, y0, y1 = _moe_combine_k2(y_s, inv0, inv1, top_w[:, 0:1], top_w[:, 1:2])
            y_aux = (y0, y1, inv0, inv1)

        if self.moe_dsh > 0:
            h_sh, a_sh, a2_sh = _fused_relu2_mlp_fwd(
                h, h_n_bf, bf[f"shWu{li}"], mp["bu_sh"], bf[f"shWd{li}"], self.rscale
            )
            h_out = h_sh + self.rscale * y_routed
        else:
            a_sh = a2_sh = None
            h_out = h + self.rscale * y_routed

        if need_cache:
            cache = (top_idx, top_w, offs, order, inv, tok_id, x_s, a_s, a2_s, y_aux, a_sh, a2_sh, s.bfloat16())
        else:
            cache = None
        return h_out, cache

    def _moe_bwd(self, li: int, e_h: torch.Tensor, h_n_bf: torch.Tensor, inv_s: torch.Tensor, cache, sc: float):
        N, H = h_n_bf.shape
        E, K = self.moe_e, self.moe_k
        bf = self._bf
        top_idx, top_w, offs, order, inv, tok_id, x_s, a_s, a2_s, y_aux, a_sh, a2_sh, s_bf = cache

        e_br = e_h * self.rscale
        # 1. Shared expert local backward
        if self.moe_dsh > 0:
            eb_sh = e_br.bfloat16()
            g_wd_sh = (a2_sh.T @ eb_sh).float()
            e_a2_sh = (eb_sh @ bf[f"shBd{li}"]).float()
            e_z_sh = e_a2_sh * (2.0 * a_sh.float())
            ez_sh_bf = e_z_sh.bfloat16()
            g_wu_sh = (h_n_bf.T @ ez_sh_bf).float()
            g_bu_sh = e_z_sh.sum(dim=0)
            e_hn_sh = (ez_sh_bf @ bf[f"shBu{li}"]).float()
            self.g_acc[f"shWu{li}"].add_(g_wu_sh, alpha=sc); self.g_acc[f"shBu{li}"].add_(g_wu_sh.T, alpha=sc)
            self.g_acc[f"shbu{li}"].add_(g_bu_sh, alpha=sc)
            self.g_acc[f"shWd{li}"].add_(g_wd_sh, alpha=sc); self.g_acc[f"shBd{li}"].add_(g_wd_sh.T, alpha=sc)
        else:
            e_hn_sh = None

        # 2. Routed experts + router local backward (ZERO atomics, ZERO weight transport!)
        if K == 1:
            d_top_s, eb_s = _moe_bwd_k1_pre(e_br, y_aux, top_w, tok_id, order)
        else:
            y0, y1, inv0, inv1 = y_aux
            d_top_s, eb_s = _moe_bwd_k2_pre(e_br, y0, y1, top_w, tok_id, order)

        d_s = torch.zeros((N, E), dtype=torch.float32, device=self.dev)
        d_s.scatter_add_(1, top_idx, d_top_s)
        # Apply local softcap Jacobian (1 - (s/3)^2)
        s_t = s_bf.float() * (1.0 / 3.0)
        d_s = d_s * (1.0 - s_t * s_t)
        self.g_acc[f"moeWr{li}"].add_((h_n_bf.T @ d_s.bfloat16()).float(), alpha=sc)

        g_wd_e = torch._grouped_mm(a2_s.T, eb_s, offs=offs).float()
        e_a2_s = torch._grouped_mm(eb_s, bf[f"moeBd{li}"], offs=offs)
        e_z_s = _moe_relu2_bwd_bf(e_a2_s, a_s)
        g_wu_e = torch._grouped_mm(x_s.T, e_z_s, offs=offs).float()
        e_hn_s = torch._grouped_mm(e_z_s, bf[f"moeBu{li}"], offs=offs)

        self.g_acc[f"moeWu{li}"].add_(g_wu_e, alpha=sc)
        self.g_acc[f"moeBu{li}"].add_(g_wu_e.transpose(1, 2), alpha=sc)
        self.g_acc[f"moeWd{li}"].add_(g_wd_e, alpha=sc)
        self.g_acc[f"moeBd{li}"].add_(g_wd_e.transpose(1, 2), alpha=sc)

        if K == 1:
            e_hn_r = e_hn_s.index_select(0, inv).float()
        else:
            e_hn_r = _moe_combine_err_k2(e_hn_s, inv0, inv1)

        e_hn = (e_hn_sh + e_hn_r) if e_hn_sh is not None else e_hn_r
        return e_h + _fused_ln_err(e_hn, h_n_bf, inv_s)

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

        # 3. Cortical Stack (Dense L0 + Sparse MoE L1..L4, W up to 2048!)
        wm_caches = {}
        mlp_caches = {}
        pk_idx = pk_w = mbon_pk = None
        rscale = self.rscale
        need_ctx_bwd = learn and (not update_mb_only)

        for li in range(self.L):
            if li == self.pk_layer:
                h_pk_n_bf, _ = _fused_ln_fwd(h)
                pk_idx, pk_w = self._encode_pk(h_pk_n_bf.view(B, T, H), learn=learn)
                mbon_pk = self.mb_pk.lookup(pk_idx, pk_w)
                h = h + (mbon_pk.reshape(N, MB_DIM) @ bf["w_pk_in"]).float()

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

            q_n, k_n, v_t, q_inv_bf, k_inv_bf = _fused_qkv_proj_packed(
                h_n_bf, bf[f"Wqkv{li}"], ve_add, has_ve, B, T, self.WM_NH, self.WM_DH,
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
            if li in self.dense_mlp:
                h, a_bf, a2_bf = _fused_relu2_mlp_fwd(
                    h, h_n_bf, bf[f"wu{li}"], self.dense_mlp[li]["bu"], bf[f"wd{li}"], rscale
                )
                if need_ctx_bwd and li >= active_start_layer:
                    mlp_caches[li] = ("dense", h_n_bf, inv_s, a_bf, a2_bf)
                else:
                    del a_bf, a2_bf
            else:
                h, mcache = self._moe_fwd(li, h, h_n_bf, learn=learn, need_cache=(need_ctx_bwd and li >= active_start_layer))
                if mcache is not None:
                    mlp_caches[li] = ("moe", h_n_bf, inv_s, mcache)

        h_ctx_top_bf, inv_top = _fused_ln_fwd(h)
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

                e_h = _fused_ln_err(e_joint_all, h_ctx_top_bf, inv_top)
                for li in range(self.L - 1, active_start_layer - 1, -1):
                    mc = mlp_caches.pop(li)
                    if mc[0] == "dense":
                        _, h_n_bf, inv_s, a_bf, a2_bf = mc
                        e_h, g_wu, g_bu, g_wd = _fused_relu2_mlp_bwd_full(
                            e_h, h_n_bf, inv_s, a_bf, a2_bf, bf[f"Bu{li}"], bf[f"Bd{li}"], rscale,
                        )
                        self.g_acc[f"wu{li}"].add_(g_wu, alpha=sc); self.g_acc[f"Bu{li}"].add_(g_wu.T, alpha=sc)
                        self.g_acc[f"bu{li}"].add_(g_bu, alpha=sc)
                        self.g_acc[f"wd{li}"].add_(g_wd, alpha=sc); self.g_acc[f"Bd{li}"].add_(g_wd.T, alpha=sc)
                    else:
                        _, h_n_bf, inv_s, mcache = mc
                        e_h = self._moe_bwd(li, e_h, h_n_bf, inv_s, mcache, sc)

                    wp = self.wm_p[li]
                    hm_bf, inv_wm, r_4d, r_bf, q_n, k_n, v_t, q_inv_bf, k_inv_bf, lse, ve_raw_bf, ve_g_bf = wm_caches.pop(li)
                    need_prev = (li > active_start_layer) or (active_start_layer == 0) or (li == 1)

                    e_dn_bf = (e_h * rscale).bfloat16()
                    g_wo = (r_bf.T @ e_dn_bf).float()
                    e_r_4d = (e_dn_bf @ bf[f"Bo{li}"]).view(B, T, self.WM_NH, self.WM_DH).transpose(1, 2).contiguous()
                    D_wm = (e_r_4d.float() * r_4d.float()).sum(dim=-1).contiguous()
                    eq_raw = torch.empty((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                    ek_raw = torch.empty((B, self.WM_NH, T, self.WM_DH), dtype=torch.float32, device=self.dev)
                    ev_4d = torch.empty_like(v_t)
                    _flash_theta_wm_bwd_dq_kernel[wm_grid](
                        q_n, k_n, v_t, e_r_4d, doc_id, self.alibi_slopes, lse, D_wm, eq_raw,
                        T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
                    )
                    _flash_theta_wm_bwd_dkv_kernel[wm_grid](
                        q_n, k_n, v_t, e_r_4d, doc_id, self.alibi_slopes, lse, D_wm, ek_raw, ev_4d,
                        T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
                    )
                    e_h, g_wq, g_wk, g_wv, e_v_bf = _fused_wm_post_bwd_packed(
                        e_h, hm_bf, inv_wm, q_n, k_n, q_inv_bf, k_inv_bf, eq_raw, ek_raw, ev_4d,
                        bf[f"Bqkv{li}"], need_prev, N, H,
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

                    if li == self.pk_layer:
                        eh_bf = e_h.bfloat16()
                        g_wpi = (mp_f.T @ eh_bf).float()
                        self.g_acc["w_pk_in"].add_(g_wpi, alpha=sc)
                        self.g_acc["B_pk_in"].add_(g_wpi.T, alpha=sc)
                        e_mbon_pk = e_mbon_pk + (eh_bf @ bf["B_pk_in"]).float()

                if active_start_layer == 0:
                    e_in_bf = e_h.bfloat16()
                    g_win = (x_in_bf.T @ e_in_bf).float()
                    self.g_acc["win"].add_(g_win, alpha=sc)
                    self.g_acc["Bin"].add_(g_win.T, alpha=sc)
                    self.g_acc["bin"].add_(e_h.sum(dim=0), alpha=sc)
                    e_mbon_claw = e_mbon_claw + (e_in_bf @ bf["Bin"]).float()
                self.g_acc["wte"].index_add_(0, idx.reshape(-1), e_h * sc)

            self.mb_claw.update(claw_idx, claw_sgn, -e_mbon_claw * inv_N, mb_lr, MB_WD)
            self.mb_pk.update(pk_idx, pk_w, -e_mbon_pk * inv_N, mb_lr, MB_WD)

        if reduction == "none":
            return losses_flat.view(B, T)
        return tot_loss_t / tot_valid_t.clamp_min(1).float()

    @torch.no_grad()
    def step_local_optimizer(
        self, lr: float, emb_lr: float, wd: float, *,
        muon_lr: float = 0.050, moe_opt: str = "muon", moe_adam_lr: float = 6.0e-3, active_start_layer: int = 0,
    ):
        """Vectorized _foreach 4-Step KP-Muon (handles 2D cortical + 3D MoE experts in 1 batched PE!) + Adam."""
        self.step_i += 1
        bc1 = 1.0 - 0.9 ** self.step_i
        bc2 = 1.0 - 0.99 ** self.step_i
        muon_beta = min(0.95, 0.85 + 0.10 * min(self.step_i / 150.0, 1.0))

        muon_2d = {}
        muon_3d = {}
        muon_m_all, muon_g_all = [], []
        adam_p, adam_g, adam_m, adam_v, adam_lr, adam_wd = [], [], [], [], [], []

        for k, p in self.kp_params.items():
            lid = self.param_layer[k]
            if lid >= 0 and lid < active_start_layer:
                continue
            g = self.g_acc[k]
            m = self.m_st[k]
            if p.ndim == 3 and moe_opt == "muon":
                muon_m_all.append(m); muon_g_all.append(g)
                muon_3d.setdefault((p.shape[1], p.shape[2]), []).append((k, p, m, g))
            elif p.ndim == 2 and k not in ("wte", "wout", "Bout", "sp_gate_w") and not k.startswith(("ve", "moeWr")):
                muon_m_all.append(m); muon_g_all.append(g)
                muon_2d.setdefault(tuple(p.shape), []).append((k, p, m, g))
            else:
                adam_p.append(p); adam_g.append(g); adam_m.append(m); adam_v.append(self.v_st[k])
                if k == "wte" or (k.startswith("ve") and not k.startswith("veg")):
                    adam_lr.append(emb_lr); adam_wd.append(0.0)
                elif p.ndim == 3:
                    adam_lr.append(moe_adam_lr); adam_wd.append(wd)
                elif k.startswith(("sp_gate", "veg")):
                    adam_lr.append(lr * 4.0); adam_wd.append(0.0)
                elif k.startswith("moeWr"):
                    adam_lr.append(lr * 0.25); adam_wd.append(0.05)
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

        if muon_m_all:
            torch._foreach_mul_(muon_m_all, muon_beta)
            torch._foreach_add_(muon_m_all, muon_g_all, alpha=1.0 - muon_beta)
            decay = 1.0 - muon_lr * wd

            for shape, items in muon_2d.items():
                ms = [it[2] for it in items]; gs = [it[3] for it in items]; ps = [it[1] for it in items]
                stacked = torch.stack(gs, dim=0) * (1.0 - muon_beta) + torch.stack(ms, dim=0) * muon_beta
                u_batch = _local_polar_express_batched(stacked)
                scale = math.sqrt(max(shape[0], shape[1]) / float(min(shape[0], shape[1])))
                alpha = muon_lr * scale * 0.5
                torch._foreach_mul_(ps, decay)
                torch._foreach_add_(ps, list(u_batch.unbind(0)), alpha=alpha)

            # 3D MoE experts: fused bf16 Nesterov (0-D tensor beta -> ZERO recompiles!) + batched PE
            beta_t = torch.tensor(muon_beta, dtype=torch.float32, device=self.dev)
            for (R, C), items in muon_3d.items():
                E_sz = items[0][1].shape[0]
                ps = [it[1] for it in items]
                cat_bf = torch.cat([_fused_nesterov_bf16(it[3], it[2], beta_t) for it in items], dim=0)
                u_all = _pe4_from_bf16(cat_bf)
                scale = math.sqrt(max(R, C) / float(min(R, C)))
                alpha = muon_lr * scale * 0.5
                u_chunks = list(u_all.split(E_sz, dim=0))
                torch._foreach_mul_(ps, decay)
                torch._foreach_add_(ps, u_chunks, alpha=alpha)

            torch._foreach_zero_(muon_g_all)

        self.refresh_bf16_cache(active_start_layer=active_start_layer, force_all=False)

    @torch.no_grad()
    def forward(self, idx, targets=None, reduction="mean"):
        assert targets is not None
        return self.forward_and_learn(idx, targets, learn=False, reduction=reduction)


# ---------------------------------------------------------------------------
# 3. Official Training Loop with Elastic Sensory Consolidation
# ---------------------------------------------------------------------------

def main():
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "16"))
    H_DIM = int(os.environ.get("FB_H", "512"))
    L_LAYERS = int(os.environ.get("FB_L", "5"))
    L0_MLP = int(os.environ.get("FB_L0_MLP", "1024"))
    MOE_START = int(os.environ.get("FB_MOE_START", "1"))
    MOE_E = int(os.environ.get("FB_MOE_E", "8"))
    MOE_K = int(os.environ.get("FB_MOE_K", "2"))
    MOE_DE = int(os.environ.get("FB_MOE_DE", "512"))
    MOE_DSH = int(os.environ.get("FB_MOE_DSH", "0"))
    MOE_OPT = os.environ.get("FB_MOE_OPT", "muon").lower()
    MOE_ADAM_LR = float(os.environ.get("FB_MOE_ADAM_LR", "6.0e-3"))
    BIG_MB = os.environ.get("FB_BIG_MB", "0") == "1"
    ELASTIC_CRIT = os.environ.get("FB_ELASTIC_CRIT", "1") == "1"
    ELASTIC_MOD = int(os.environ.get("FB_ELASTIC_MOD", "4"))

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
    HEAD_CHUNK = int(os.environ.get("FB_HEAD_CHUNK", "8192"))
    RUN_TUTORIAL = os.environ.get("FB_TUTORIAL_BENCH", "1") == "1"
    WIN_STR = os.environ.get("FB_WINS", "128,128,256,512,2048")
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
        f"Vocab: {vocab_size:,} | BOS={bos_id} | 100% ZERO-BP FlyBrainLM v5.5-BPE "
        f"(H={H_DIM}, L={L_LAYERS}, MoE=E{MOE_E}K{MOE_K}x{MOE_DE}+sh{MOE_DSH}@L{MOE_START}+, "
        f"W={WIN_SCHED}, bigMB={int(BIG_MB)}, elastic={int(ELASTIC_CRIT)}/{ELASTIC_MOD}, budget={BUDGET_SEC:.0f}s)"
    )

    model = FlyBrainLMv55BPE(
        vocab_size, bos_id, device, H=H_DIM, L=L_LAYERS, l0_mlp=L0_MLP,
        moe_start_layer=MOE_START, moe_e=MOE_E, moe_k=MOE_K, moe_de=MOE_DE, moe_dsh=MOE_DSH,
        max_batch=max(DEVICE_BATCH_SIZE, 16), seed=SEED, win_schedule=WIN_SCHED,
        big_mb=BIG_MB, head_chunk=HEAD_CHUNK,
    )
    fwd_p, act_p, mb_syn = model.param_summary()
    print(f"Total cortical params: {fwd_p/1e6:.2f}M (active/tok: {act_p/1e6:.2f}M) | Sparse MB synapses: {mb_syn/1e6:.1f}M | Bouton: 8.39M")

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

        # Elastic (Slow-Clock) Consolidation: skips 75% of sensory bwd after maturity, NEVER hard-locks!
        active_start = 0
        if progress >= CRIT2:
            active_start = 0 if (ELASTIC_CRIT and (step % ELASTIC_MOD == 0)) else 2
        elif progress >= CRIT1:
            active_start = 0 if (ELASTIC_CRIT and (step % ELASTIC_MOD == 0)) else 1

        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        if grad_accum_steps == 1:
            torch.cuda.current_stream().wait_event(_copy_ev)
            step_loss_t = model.forward_and_learn(
                x, y, learn=True, mb_lr=MB_LR * lrm, accum_div=1.0,
                active_start_layer=active_start, reduction="mean",
            )
            model.step_local_optimizer(
                lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.25),
                muon_lr=MUON_LR * lrm, moe_opt=MOE_OPT, moe_adam_lr=MOE_ADAM_LR * lrm, active_start_layer=active_start,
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
                lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - progress, 0.25),
                muon_lr=MUON_LR * lrm, moe_opt=MOE_OPT, moe_adam_lr=MOE_ADAM_LR * lrm, active_start_layer=active_start,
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
    cpki = float(F.cosine_similarity(model.B_pk_in.flatten(), model.w_pk_in.T.flatten(), dim=0))
    top_li = L_LAYERS - 1
    if top_li in model.moe_p:
        mp = model.moe_p[top_li]
        ct = float(F.cosine_similarity(mp["Bu_e"].flatten(), mp["Wu_e"].transpose(1, 2).flatten(), dim=0))
    else:
        dm = model.dense_mlp[top_li]
        ct = float(F.cosine_similarity(dm["Bu"].flatten(), dm["wu"].T.flatten(), dim=0))
    c0 = float(F.cosine_similarity(model.dense_mlp[0]["Bu"].flatten(), model.dense_mlp[0]["wu"].T.flatten(), dim=0))
    print(f"Kolen-Pollack alignment (ZERO weight transport): Bout={co:.4f}, B_moe_top={ct:.4f}, B_0={c0:.4f}, B_pk_in={cpki:.4f}")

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
    print(f"active_params_M:  {act_p / 1e6:.1f}")


if __name__ == "__main__":
    main()
