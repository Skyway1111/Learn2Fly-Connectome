"""FlyBrainLM-Local: True O(1)-Activation-Memory, Zero-Backward-Locking Language Model on ClimbMix-400B.

Eliminates ALL THREE classical backprop bottlenecks simultaneously:
  1. O(L) activation memory -> STRICT O(1) depth activation memory (activations of each local
     segment are freed immediately after its local readout update before the next layer runs!).
  2. Backward locking -> ZERO cross-segment backward pass (segment s finishes forward + weight
     gradient before segment s+1 even starts).
  3. Weight transport & pre-training mirroring -> When FB_NO_MIRROR=1 (default), every feedback
     matrix B starts purely random (cos(B, W^T) ~ 0.00) with ZERO pre-training mirroring waves,
     and aligns online via true Kolen-Pollack symmetric decay + transpose-symmetric KP-NorMuon.
  4. Non-differentiable associative memory -> 479.2M-synapse Lock-Free Sparse Mushroom Body +
     8.39M Tag-Verified Bouton + Causal Gamma-Lobe (O(1) lookup & local 3-factor plasticity).
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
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
from autoresearch_flybrain_v6_train import (
    _flash_rope_wm_fwd_kernel,
    _flash_rope_wm_bwd_dq_kernel,
    _flash_rope_wm_bwd_dkv_kernel,
    _fused_rms_fwd,
    _fused_rms_err,
    _fused_skip_rms_fwd,
    _fused_skip_bwd,
    _fused_qkv_rope_fwd,
    _fused_wm_rope_post_bwd,
    _fused_relu2_mlp_fwd,
    _fused_relu2_mlp_bwd_rms,
    _kp_normuon_batched,
)


class FlyBrainLMLocalBPE(nn.Module):
    def __init__(
        self, vocab_size: int, bos_id: int, device: torch.device, *,
        H: int = 512, L: int = 6, head_dim: int = 64, mlp_w: int = 1536,
        local_stride: int = 2, no_mirror: bool = True,
        max_batch: int = 16, seed: int = 42,
        win_size: int = 1024, head_chunk: int = 8192, use_mb: bool = True,
    ):
        super().__init__()
        self.V = vocab_size
        self.bos_id = bos_id
        self.dev = device
        self.H = H
        self.L = L
        self.mlp_w = mlp_w
        self.WM_DH = head_dim
        self.WM_NH = H // head_dim
        self.local_stride = local_stride  # 0 = full reverse-KP (for VRAM/accuracy comparison), >=1 = true O(1)-memory local!
        self.no_mirror = no_mirror
        self.head_chunk = head_chunk
        self.use_mb = use_mb
        self.win_size = win_size

        g = torch.Generator(device=device).manual_seed(seed)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim)))
        freqs = torch.outer(torch.arange(MAX_SEQ_LEN, dtype=torch.float32, device=device), inv_freq)
        self.rope_cos = freqs.cos().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()
        self.rope_sin = freqs.sin().view(1, 1, MAX_SEQ_LEN, head_dim // 2).contiguous()

        # Non-differentiable Sparse Mushroom Body + Bouton + Causal Gamma-Lobe
        if use_mb:
            self.bg_size, self.tg_size, self.sk_size, self.pk_sub = 1 << 20, 1 << 22, 1 << 20, 384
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

        def init_pair(din, dout, sm=1.0):
            return (
                torch.randn(din, dout, generator=g, device=device) * (sm / math.sqrt(din)),
                torch.randn(dout, din, generator=g, device=device) * (sm / math.sqrt(dout)),
            )

        self.wte = torch.randn(vocab_size, H, generator=g, device=device) * (1.0 / math.sqrt(H))
        self.resid_lambdas = torch.ones(L, dtype=torch.float32, device=device)
        self.x0_lambdas = torch.full((L,), 0.10, dtype=torch.float32, device=device)
        if use_mb:
            self.win, self.Bin = init_pair(MB_DIM, H, sm=0.25)
            self.w_claw_out, self.B_claw_out = init_pair(MB_DIM, H, sm=0.25)
            self.sp_gate_w = torch.zeros(H, 5, device=device)
            self.sp_gate_b = torch.full((5,), 0.25, device=device)

        self.wm_p, self.mlp_p = {}, {}
        for li in range(L):
            Wq, Bq = init_pair(H, H, sm=0.8)
            Wk, Bk = init_pair(H, H, sm=0.8)
            Wv, Bv = init_pair(H, H, sm=0.8)
            Wo, Bo = init_pair(H, H, sm=0.10)
            w_l = 2048 if li >= L - 2 else win_size
            self.wm_p[li] = dict(Wq=Wq, Bq=Bq, Wk=Wk, Bk=Bk, Wv=Wv, Bv=Bv, Wo=Wo, Bo=Bo, W=w_l)
            wu, Bu = init_pair(H, mlp_w)
            wd, Bd = init_pair(mlp_w, H, sm=0.10)
            self.mlp_p[li] = dict(wu=wu, Bu=Bu, wd=wd, Bd=Bd)

        self.wout, self.Bout = init_pair(H, vocab_size, sm=0.02)
        self.bout = torch.zeros(vocab_size, device=device)

        # Separate local readout heads at each segment boundary (discarded at inference!)
        self.local_heads = {}
        if local_stride > 0:
            for li in range(local_stride - 1, L - 1, local_stride):
                lw, lB = init_pair(H, vocab_size, sm=0.02)
                self.local_heads[li] = dict(wout=lw, Bout=lB, bout=torch.zeros(vocab_size, device=device))

        if not no_mirror:
            with torch.no_grad():
                pairs = [(self.wout, self.Bout)]
                if use_mb:
                    pairs += [(self.win, self.Bin), (self.w_claw_out, self.B_claw_out)]
                for li in range(L):
                    wp, mp = self.wm_p[li], self.mlp_p[li]
                    pairs += [(wp["Wq"], wp["Bq"]), (wp["Wk"], wp["Bk"]), (wp["Wv"], wp["Bv"]), (wp["Wo"], wp["Bo"]),
                              (mp["wu"], mp["Bu"]), (mp["wd"], mp["Bd"])]
                for lh in self.local_heads.values():
                    pairs.append((lh["wout"], lh["Bout"]))
                for _ in range(350):
                    for W, Bm in pairs:
                        z = torch.randn(256, W.shape[0], generator=g, device=device)
                        y = (z.bfloat16() @ W.bfloat16()).float()
                        Bm.mul_(0.95).add_((y.T @ z) / 256.0, alpha=0.05)

        self.kp_params, self.param_is_fb = {}, {}

        def reg(name, t, is_fb=False):
            self.kp_params[name] = t
            self.param_is_fb[name] = is_fb

        reg("wte", self.wte); reg("resid_lambdas", self.resid_lambdas); reg("x0_lambdas", self.x0_lambdas)
        reg("wout", self.wout, False); reg("Bout", self.Bout, True); reg("bout", self.bout)
        if use_mb:
            reg("win", self.win, False); reg("Bin", self.Bin, True)
            reg("w_claw_out", self.w_claw_out, False); reg("B_claw_out", self.B_claw_out, True)
            reg("sp_gate_w", self.sp_gate_w); reg("sp_gate_b", self.sp_gate_b)
        for li in range(L):
            wp, mp = self.wm_p[li], self.mlp_p[li]
            reg(f"wmWq{li}", wp["Wq"], False); reg(f"wmBq{li}", wp["Bq"], True)
            reg(f"wmWk{li}", wp["Wk"], False); reg(f"wmBk{li}", wp["Bk"], True)
            reg(f"wmWv{li}", wp["Wv"], False); reg(f"wmBv{li}", wp["Bv"], True)
            reg(f"wmWo{li}", wp["Wo"], False); reg(f"wmBo{li}", wp["Bo"], True)
            reg(f"wu{li}", mp["wu"], False); reg(f"Bu{li}", mp["Bu"], True)
            reg(f"wd{li}", mp["wd"], False); reg(f"Bd{li}", mp["Bd"], True)
        for li, lh in self.local_heads.items():
            reg(f"lh{li}_wout", lh["wout"], False); reg(f"lh{li}_Bout", lh["Bout"], True); reg(f"lh{li}_bout", lh["bout"])

        self.m_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.g_acc = {k: torch.zeros_like(v) for k, v in self.kp_params.items()}
        self.nm_v = {}
        for k, p in self.kp_params.items():
            if p.ndim == 2 and k not in ("wte", "wout", "Bout", "sp_gate_w") and not k.startswith("lh"):
                self.nm_v[k] = torch.zeros((1, p.shape[1]) if self.param_is_fb[k] else (p.shape[0], 1), dtype=torch.float32, device=device)
        self.v_st = {k: torch.zeros_like(v) for k, v in self.kp_params.items() if k not in self.nm_v}

        self.step_i = 0
        self._head_scratch = None
        self._bf = {}
        self.refresh_bf16_cache()

    def param_summary(self):
        fwd = sum(p.numel() for k, p in self.kp_params.items() if not self.param_is_fb[k] and not k.startswith("lh"))
        mb_syn = self.mb_claw.W.numel() if self.use_mb else 0
        return fwd, mb_syn

    @torch.no_grad()
    def alignment_metrics(self):
        def cos(a, b):
            return round(float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)), 4)
        return {
            "Bout": cos(self.Bout, self.wout.T),
            "Bq0": cos(self.wm_p[0]["Bq"], self.wm_p[0]["Wq"].T),
            "Bu0": cos(self.mlp_p[0]["Bu"], self.mlp_p[0]["wu"].T),
            "Bu_top": cos(self.mlp_p[self.L - 1]["Bu"], self.mlp_p[self.L - 1]["wu"].T),
        }

    @torch.no_grad()
    def refresh_bf16_cache(self):
        bf = self._bf
        bf["wout"] = self.wout.bfloat16(); bf["Bout"] = self.Bout.bfloat16()
        if self.use_mb:
            bf["win"] = self.win.bfloat16(); bf["Bin"] = self.Bin.bfloat16()
            bf["w_claw_out"] = self.w_claw_out.bfloat16(); bf["B_claw_out"] = self.B_claw_out.bfloat16()
            bf["sp_gate_w"] = self.sp_gate_w.bfloat16()
        for li in range(self.L):
            wp, mp = self.wm_p[li], self.mlp_p[li]
            bf[f"Wqkv{li}"] = torch.cat([wp["Wq"], wp["Wk"], wp["Wv"]], dim=1).bfloat16().contiguous()
            bf[f"Bqkv{li}"] = torch.cat([wp["Bq"], wp["Bk"], wp["Bv"]], dim=0).bfloat16().contiguous()
            bf[f"Wo{li}"] = wp["Wo"].bfloat16(); bf[f"Bo{li}"] = wp["Bo"].bfloat16()
            bf[f"wu{li}"] = mp["wu"].bfloat16(); bf[f"Bu{li}"] = mp["Bu"].bfloat16()
            bf[f"wd{li}"] = mp["wd"].bfloat16(); bf[f"Bd{li}"] = mp["Bd"].bfloat16()
        for li, lh in self.local_heads.items():
            bf[f"lh{li}_wout"] = lh["wout"].bfloat16(); bf[f"lh{li}_Bout"] = lh["Bout"].bfloat16()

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

    def _run_head_chunked(
        self, h_bf: torch.Tensor, wout_bf: torch.Tensor, Bout_bf: torch.Tensor, bout_f: torch.Tensor,
        tgt_flat: torch.Tensor, cand_tok_i32: torch.Tensor, cand_val: torch.Tensor,
        g_wout_t: torch.Tensor, g_bout_t: torch.Tensor, sc: float,
        want_sparse: bool = False,
    ):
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
        e_h = torch.empty((N, H), dtype=torch.float32, device=self.dev)
        dp_sp_all = torch.empty((N, 11), dtype=torch.float32, device=self.dev) if want_sparse else None
        tot_loss = torch.zeros((), dtype=torch.float32, device=self.dev)
        tot_valid = torch.zeros((), dtype=torch.int64, device=self.dev)
        g_wout_acc = torch.zeros((H, V), dtype=torch.float32, device=self.dev)
        g_bout_acc = torch.zeros((V,), dtype=torch.float32, device=self.dev)
        cand_tok_i64 = cand_tok_i32.clamp_min(0).long() if want_sparse else None

        for s0 in range(0, N, CS):
            s1 = min(s0 + CS, N)
            S = s1 - s0
            nc = triton.cdiv(S, rows_per_cta)
            delta_bf = delta_buf[:S]
            gb_part = gb_part_buf[:nc]
            nll_s = nll_buf[:S]
            hs = h_bf[s0:s1]
            lg_bf = hs @ wout_bf
            _fused_vocab_head_learn_kernel[(nc,)](
                lg_bf, bout_f, cand_tok_i32[s0:s1], cand_val[s0:s1], tgt_flat[s0:s1],
                delta_bf, nll_s, gb_part, S, V=V, ROWS_PER_CTA=rows_per_cta, N_CAND=11, num_warps=8,
            )
            valid = tgt_flat[s0:s1] >= 0
            tot_loss = tot_loss + nll_s.sum()
            tot_valid = tot_valid + valid.sum()
            e_h[s0:s1] = (delta_bf @ Bout_bf).float()
            g_wout_acc.add_((hs.T @ delta_bf).float())
            g_bout_acc.add_(gb_part.sum(dim=0))
            if want_sparse:
                dp_sp_all[s0:s1] = delta_bf.gather(1, cand_tok_i64[s0:s1]).float()

        inv_N = 1.0 / float(max(N, 1))
        g_wout_t.add_(g_wout_acc, alpha=sc * inv_N)
        g_bout_t.add_(g_bout_acc, alpha=sc * inv_N)
        return tot_loss, tot_valid, e_h, dp_sp_all, g_wout_acc * inv_N

    def _block_fwd(self, li: int, h: torch.Tensor, x0: torch.Tensor, doc_id, cos, sin, B: int, T: int, need_cache: bool):
        N, H = h.shape
        bf = self._bf
        wp = self.wm_p[li]
        wm_grid = (T // 64, B * self.WM_NH)
        h_prev = h if need_cache else None
        h, h_n1_bf, inv1_bf = _fused_skip_rms_fwd(h, x0, self.resid_lambdas[li], self.x0_lambdas[li])
        q_rot, k_rot, v_t, q_inv_bf, k_inv_bf = _fused_qkv_rope_fwd(
            h_n1_bf, bf[f"Wqkv{li}"], h, False, cos, sin, B, T, self.WM_NH, self.WM_DH,
        )
        r_4d = torch.empty_like(v_t)
        lse = torch.empty((B, self.WM_NH, T), dtype=torch.float32, device=self.dev)
        _flash_rope_wm_fwd_kernel[wm_grid](
            q_rot, k_rot, v_t, doc_id, r_4d, lse,
            T, self.WM_NH, W=wp["W"], DH=self.WM_DH, BM=64, BN=64, num_warps=4, num_stages=2,
        )
        r_bf = r_4d.transpose(1, 2).reshape(N, H)
        h = h + (r_bf @ bf[f"Wo{li}"]).float()
        h_n2_bf, inv2_bf = _fused_rms_fwd(h)
        h, a_bf, a2_bf = _fused_relu2_mlp_fwd(h, h_n2_bf, bf[f"wu{li}"], bf[f"wd{li}"], 1.0)
        if need_cache:
            return h, (h_prev, h_n1_bf, inv1_bf, r_4d, r_bf, q_rot, k_rot, v_t, q_inv_bf, k_inv_bf, lse, h_n2_bf, inv2_bf, a_bf, a2_bf)
        return h, None

    def _block_bwd(self, li: int, e_h: torch.Tensor, x0: torch.Tensor, e_x0_acc: torch.Tensor, cache, doc_id, cos, sin, B: int, T: int, sc: float):
        N, H = e_h.shape
        bf = self._bf
        wp = self.wm_p[li]
        wm_grid = (T // 64, B * self.WM_NH)
        h_prev, h_n1_bf, inv1_bf, r_4d, r_bf, q_rot, k_rot, v_t, q_inv_bf, k_inv_bf, lse, h_n2_bf, inv2_bf, a_bf, a2_bf = cache

        e_h, g_wu, g_wd = _fused_relu2_mlp_bwd_rms(e_h, h_n2_bf, inv2_bf, a_bf, a2_bf, bf[f"Bu{li}"], bf[f"Bd{li}"], 1.0)
        self.g_acc[f"wu{li}"].add_(g_wu, alpha=sc); self.g_acc[f"Bu{li}"].add_(g_wu.T, alpha=sc)
        self.g_acc[f"wd{li}"].add_(g_wd, alpha=sc); self.g_acc[f"Bd{li}"].add_(g_wd.T, alpha=sc)

        e_dn_bf = e_h.bfloat16()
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
        e_h, g_wq, g_wk, g_wv, _ = _fused_wm_rope_post_bwd(
            e_h, h_n1_bf, inv1_bf, q_rot, k_rot, q_inv_bf, k_inv_bf, eq_raw, ek_raw, ev_4d,
            bf[f"Bqkv{li}"], cos, sin, True, N, H, self.WM_DH,
        )
        self.g_acc[f"wmWo{li}"].add_(g_wo, alpha=sc); self.g_acc[f"wmBo{li}"].add_(g_wo.T, alpha=sc)
        self.g_acc[f"wmWq{li}"].add_(g_wq, alpha=sc); self.g_acc[f"wmBq{li}"].add_(g_wq.T, alpha=sc)
        self.g_acc[f"wmWk{li}"].add_(g_wk, alpha=sc); self.g_acc[f"wmBk{li}"].add_(g_wk.T, alpha=sc)
        self.g_acc[f"wmWv{li}"].add_(g_wv, alpha=sc); self.g_acc[f"wmBv{li}"].add_(g_wv.T, alpha=sc)

        e_h, e_x0_acc, g_rl, g_x0l = _fused_skip_bwd(e_h, h_prev, x0, self.resid_lambdas[li], self.x0_lambdas[li], e_x0_acc)
        self.g_acc["resid_lambdas"][li].add_(g_rl * sc)
        self.g_acc["x0_lambdas"][li].add_(g_x0l * sc)
        return e_h, e_x0_acc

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

        # Sparse Mushroom Body + Bouton + Causal Gamma-Lobe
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

        x0_bf, x0_inv_bf = _fused_rms_fwd(h_raw)
        h = x0_bf.float()
        x0 = h

        if not learn:
            for li in range(self.L):
                h, _ = self._block_fwd(li, h, x0, doc_id, cos, sin, B, T, need_cache=False)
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

        # --- TRAINING: True O(1)-Memory Block-Local OR Full Reverse-KP ---
        zero_cand_tok = torch.full((N, 11), -1, dtype=torch.int32, device=self.dev)
        zero_cand_val = torch.zeros((N, 11), dtype=torch.float32, device=self.dev)

        if self.local_stride > 0:
            seg_caches = []
            e_x0_tot = torch.zeros_like(x0)
            tot_loss = tot_valid = None
            e_mbon_claw = torch.zeros((N, MB_DIM), dtype=torch.float32, device=self.dev) if self.use_mb else None
            for li in range(self.L):
                h, c = self._block_fwd(li, h, x0, doc_id, cos, sin, B, T, need_cache=True)
                seg_caches.append((li, c))
                is_last = (li == self.L - 1)
                if li in self.local_heads or is_last:
                    h_top_bf, inv_top_bf = _fused_rms_fwd(h)
                    if is_last:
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
                        tot_loss, tot_valid, e_joint, dp_sp, g_wo_norm = self._run_head_chunked(
                            hj_bf, bf["wout"], bf["Bout"], self.bout, tgt_flat,
                            cand_tok_i32 if self.use_mb else zero_cand_tok, cand_val,
                            self.g_acc["wout"], self.g_acc["bout"], 1.0 / accum_div, want_sparse=self.use_mb,
                        )
                        self.g_acc["Bout"].add_(g_wo_norm.T, alpha=1.0 / accum_div)
                        if self.use_mb:
                            ej_bf = e_joint.bfloat16()
                            g_wco = (x_in_bf.T @ ej_bf).float()
                            self.g_acc["w_claw_out"].add_(g_wco, alpha=sc)
                            self.g_acc["B_claw_out"].add_(g_wco.T, alpha=sc)
                            e_mbon_claw = e_mbon_claw + (ej_bf @ bf["B_claw_out"]).float()
                            d_cand = dp_sp * cand_raw
                            d_gsp = torch.stack([
                                d_cand[:, 0:4].sum(dim=-1) * bt_keep.squeeze(-1),
                                d_cand[:, 4:8].sum(dim=-1) * bt_keep.squeeze(-1),
                                d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
                            ], dim=-1) * torch.sigmoid(z_sp)
                            self.g_acc["sp_gate_w"].add_((h_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)
                            self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)
                        e_seg = _fused_rms_err(e_joint, h_top_bf, inv_top_bf)
                    else:
                        lh = self.local_heads[li]
                        _, _, e_loc, _, g_lw_norm = self._run_head_chunked(
                            h_top_bf, bf[f"lh{li}_wout"], bf[f"lh{li}_Bout"], lh["bout"], tgt_flat,
                            zero_cand_tok, zero_cand_val,
                            self.g_acc[f"lh{li}_wout"], self.g_acc[f"lh{li}_bout"], 1.0 / accum_div, want_sparse=False,
                        )
                        self.g_acc[f"lh{li}_Bout"].add_(g_lw_norm.T, alpha=1.0 / accum_div)
                        e_seg = _fused_rms_err(e_loc, h_top_bf, inv_top_bf)

                    # Local update ONLY through this short segment, then IMMEDIATELY FREE activations!
                    e_x0_seg = torch.zeros_like(x0)
                    for sli, scache in reversed(seg_caches):
                        e_seg, e_x0_seg = self._block_bwd(sli, e_seg, x0, e_x0_seg, scache, doc_id, cos, sin, B, T, sc)
                    if seg_caches[0][0] == 0:
                        e_x0_tot = e_x0_tot + e_seg + e_x0_seg
                    else:
                        e_x0_tot = e_x0_tot + e_x0_seg
                    seg_caches.clear()  # STRICT O(1) activation memory in depth!
            e_in = _fused_rms_err(e_x0_tot, x0_bf, x0_inv_bf)
        else:
            # Full reverse-KP (O(L) activation memory — exact comparison baseline!)
            caches = []
            for li in range(self.L):
                h, c = self._block_fwd(li, h, x0, doc_id, cos, sin, B, T, need_cache=True)
                caches.append(c)
            h_top_bf, inv_top_bf = _fused_rms_fwd(h)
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
            tot_loss, tot_valid, e_joint, dp_sp, g_wo_norm = self._run_head_chunked(
                hj_bf, bf["wout"], bf["Bout"], self.bout, tgt_flat,
                cand_tok_i32 if self.use_mb else zero_cand_tok, cand_val,
                self.g_acc["wout"], self.g_acc["bout"], 1.0 / accum_div, want_sparse=self.use_mb,
            )
            self.g_acc["Bout"].add_(g_wo_norm.T, alpha=1.0 / accum_div)
            e_mbon_claw = None
            if self.use_mb:
                ej_bf = e_joint.bfloat16()
                g_wco = (x_in_bf.T @ ej_bf).float()
                self.g_acc["w_claw_out"].add_(g_wco, alpha=sc)
                self.g_acc["B_claw_out"].add_(g_wco.T, alpha=sc)
                e_mbon_claw = (ej_bf @ bf["B_claw_out"]).float()
                d_cand = dp_sp * cand_raw
                d_gsp = torch.stack([
                    d_cand[:, 0:4].sum(dim=-1) * bt_keep.squeeze(-1),
                    d_cand[:, 4:8].sum(dim=-1) * bt_keep.squeeze(-1),
                    d_cand[:, 8], d_cand[:, 9], d_cand[:, 10],
                ], dim=-1) * torch.sigmoid(z_sp)
                self.g_acc["sp_gate_w"].add_((h_top_bf.T @ d_gsp.bfloat16()).float(), alpha=sc)
                self.g_acc["sp_gate_b"].add_(d_gsp.sum(dim=0), alpha=sc)
            e_h = _fused_rms_err(e_joint, h_top_bf, inv_top_bf)
            e_x0_acc = torch.zeros_like(x0)
            for li in range(self.L - 1, -1, -1):
                c = caches.pop()
                e_h, e_x0_acc = self._block_bwd(li, e_h, x0, e_x0_acc, c, doc_id, cos, sin, B, T, sc)
            e_in = _fused_rms_err(e_h + e_x0_acc, x0_bf, x0_inv_bf)

        if self.use_mb:
            e_in_bf = e_in.bfloat16()
            g_win = (x_in_bf.T @ e_in_bf).float()
            self.g_acc["win"].add_(g_win, alpha=sc); self.g_acc["Bin"].add_(g_win.T, alpha=sc)
            e_mbon_claw = e_mbon_claw + (e_in_bf @ bf["Bin"]).float()
            self.mb_claw.update(claw_idx, claw_sgn, -e_mbon_claw * inv_N, mb_lr, MB_WD)
            _bouton_update_kernel[(N,)](
                idx_i32, tgt_flat.to(torch.int32), self.bt_tag, self.bt_tot, self.bt_tok, self.bt_cnt,
                B, T, self.bt_tg_size - 1, self.bt_fg_size - 1, self.bt_tg_size, num_warps=1,
            )
        self.g_acc["wte"].index_add_(0, idx.reshape(-1), e_in * sc)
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
        for k, p in self.kp_params.items():
            g, m = self.g_acc[k], self.m_st[k]
            if k in self.nm_v:
                muon_m_all.append(m); muon_g_all.append(g)
                red_dim = -2 if self.param_is_fb[k] else -1
                muon_groups.setdefault((tuple(p.shape), red_dim), []).append((p, m, g, self.nm_v[k]))
            else:
                adam_p.append(p); adam_g.append(g); adam_m.append(m); adam_v.append(self.v_st[k])
                adam_lr.append(emb_lr if k == "wte" else (lr * 4.0 if k.startswith(("sp_gate", "resid", "x0")) else lr))

        if adam_p:
            torch._foreach_mul_(adam_m, 0.8); torch._foreach_add_(adam_m, adam_g, alpha=0.2)
            torch._foreach_mul_(adam_v, 0.95); torch._foreach_addcmul_(adam_v, adam_g, adam_g, value=0.05)
            denom = torch._foreach_sqrt(torch._foreach_div(adam_v, bc2))
            torch._foreach_add_(denom, 1e-10)
            step_dirs = torch._foreach_div(torch._foreach_div(adam_m, bc1), denom)
            kp_a_dec = (0.008 * math.exp(-self.step_i / 400.0)) if self.no_mirror else 0.0
            for p, sd, cl in zip(adam_p, step_dirs, adam_lr):
                if kp_a_dec > 0.0 and p.ndim == 2:
                    p.mul_(1.0 - kp_a_dec)
                p.add_(sd, alpha=cl)
            torch._foreach_zero_(adam_g)

        if muon_m_all:
            torch._foreach_mul_(muon_m_all, muon_beta); torch._foreach_add_(muon_m_all, muon_g_all, alpha=1.0 - muon_beta)
            kp_m_dec = (0.006 * math.exp(-self.step_i / 400.0)) if self.no_mirror else 0.0
            for (shape, red_dim), items in muon_groups.items():
                ps = [it[0] for it in items]; ms = [it[1] for it in items]
                gs = [it[2] for it in items]; vs = [it[3] for it in items]
                stacked = torch.stack(gs, dim=0) * (1.0 - muon_beta) + torch.stack(ms, dim=0) * muon_beta
                v_stack = torch.stack(vs, dim=0)
                u_batch = _kp_normuon_batched(stacked, v_stack, red_dim)
                for idx_i, v_i in enumerate(v_stack.unbind(0)):
                    vs[idx_i].copy_(v_i)
                scale = math.sqrt(max(1.0, (shape[1] / float(shape[0])) if red_dim == -2 else (shape[0] / float(shape[1]))))
                p_stack = torch.stack(ps, dim=0)
                if kp_m_dec > 0.0:
                    p_stack = p_stack * (1.0 - kp_m_dec)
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
    TOTAL_BATCH_SIZE = 2 ** int(os.environ.get("FB_BATCH_POW", "15"))
    DEVICE_BATCH_SIZE = int(os.environ.get("FB_DEV_BATCH", "8"))
    H_DIM = int(os.environ.get("FB_H", "512"))
    L_LAYERS = int(os.environ.get("FB_L", "6"))
    MLP_W = int(os.environ.get("FB_MLP", "2048"))
    LOCAL_STRIDE = int(os.environ.get("FB_LOCAL_STRIDE", "2"))
    NO_MIRROR = os.environ.get("FB_NO_MIRROR", "1") == "1"
    USE_MB = os.environ.get("FB_USE_MB", "1") == "1"
    BUDGET_SEC = float(os.environ.get("FB_BUDGET_SEC", "300"))
    SMOKE_STEPS = int(os.environ.get("FB_SMOKE_STEPS", "0"))
    SEED = int(os.environ.get("FB_SEED", "42"))
    KP_LR = float(os.environ.get("FB_LR", "5.0e-3"))
    EMB_LR = float(os.environ.get("FB_EMB_LR", "0.55"))
    MUON_LR = float(os.environ.get("FB_MUON_LR", "0.042"))
    KP_WD = float(os.environ.get("FB_WD", "0.20"))

    torch._dynamo.config.cache_size_limit = 64
    torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    bos_id = tokenizer.get_bos_token_id()

    model = FlyBrainLMLocalBPE(
        vocab_size, bos_id, device, H=H_DIM, L=L_LAYERS, mlp_w=MLP_W,
        local_stride=LOCAL_STRIDE, no_mirror=NO_MIRROR,
        max_batch=max(DEVICE_BATCH_SIZE, 16), seed=SEED, use_mb=USE_MB,
    )
    fwd_p, mb_syn = model.param_summary()
    base_mb = torch.cuda.memory_allocated() / 1048576.0
    print(
        f"FlyBrainLM-Local | stride={LOCAL_STRIDE} no_mirror={int(NO_MIRROR)} use_mb={int(USE_MB)} | "
        f"H={H_DIM} L={L_LAYERS} MLP={MLP_W} | Cortical={fwd_p/1e6:.2f}M MB={mb_syn/1e6:.1f}M | base_vram={base_mb:.0f}MB",
        flush=True,
    )
    print(f"Step 0 init alignment: {json.dumps(model.alignment_metrics())}", flush=True)

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
    grad_accum = max(1, TOTAL_BATCH_SIZE // (DEVICE_BATCH_SIZE * MAX_SEQ_LEN))
    total_training_time = 0.0
    step = 0
    t_start = time.time()

    while True:
        torch.cuda.synchronize()
        t0 = time.time()
        prog = min(total_training_time / max(BUDGET_SEC, 1.0), 1.0)
        lrm = 1.0 if prog < 0.50 else max((1.0 - prog) / 0.50, 0.005)
        step_loss = 0.0
        for _ in range(grad_accum):
            bx, by, _ = next(train_loader)
            lt = model.forward_and_learn(bx, by, learn=True, mb_lr=MB_LR * lrm, accum_div=float(grad_accum))
            step_loss += float(lt.item()) / grad_accum
        model.step_local_optimizer(lr=KP_LR * lrm, emb_lr=EMB_LR * lrm, wd=KP_WD * max(1.0 - prog, 0.0), muon_lr=MUON_LR * lrm)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if step > 5:
            total_training_time += dt
        step += 1
        if step in (10, 25, 50, 100, 250, 500, 1000) or step % 1000 == 0:
            print(f"ALIGN step={step} loss={step_loss:.4f} {json.dumps(model.alignment_metrics())}", flush=True)
        if step % 200 == 0:
            print(f"step {step:05d} ({100*prog:.1f}%) | loss {step_loss:.4f} | dt {dt*1000:.1f}ms | {int(TOTAL_BATCH_SIZE/max(dt,1e-6)):,} tok/s", flush=True)
        if SMOKE_STEPS > 0 and step >= SMOKE_STEPS:
            break
        if step > 5 and total_training_time >= BUDGET_SEC:
            break

    peak_mb = torch.cuda.max_memory_allocated() / 1048576.0
    act_mb = peak_mb - base_mb
    if SMOKE_STEPS > 0:
        val_bpb = float("nan")
    else:
        model.eval()
        with autocast_ctx:
            val_bpb = evaluate_bpb(model, tokenizer, min(DEVICE_BATCH_SIZE, 8))
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"base_vram_mb:     {base_mb:.1f}")
    print(f"act_vram_mb:      {act_mb:.1f}")
    print(f"peak_vram_mb:     {peak_mb:.1f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"final_align:      {json.dumps(model.alignment_metrics())}")


if __name__ == "__main__":
    main()
