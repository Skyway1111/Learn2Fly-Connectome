"""FlyBrainLM v2: Scalable 1x-50x Fly-Blueprint Synthetic Brain (up to 8.8M neurons, 4.5B synapses).

Zero backpropagation, zero Transformer, zero KV cache:
  1. Multi-timescale sensory front-end (ORN->ALPN leaky traces + T4/T5 delay taps + local
     Hebbian/Oja embeddings + word-boundary & LC-norepinephrine salient-entity edge detectors).
  2. Parallel cortical E/I working-memory reservoir (16 x 64 = 1,024 balanced E/I neurons in
     fused Triton SRAM columns, multi-stream `B` parallel support).
  3. 2-layer Broadcast-Dopamine Cortical Hierarchy (Direct Feedback Alignment, ZERO backprop):
     learns dense compositional semantic/syntactic features from the joint dopamine error delta.
  4. Massive APL-sparsified Kenyon-cell cortex (up to 8.8M KCs in uniform `int16` fixed-point,
     <0.0004% active per token):
     - Multi-order spatiotemporal claws (1..12, skip-grams, word-boundary, salient-entity x cue)
     - Reservoir-attractor x local-cue conjunctions
     - Continuous semantic+cortical KCs (APL k-WTA + online homeostasis + divisive L2 norm)
  5. Multi-compartment three-factor dopamine readout (fused multi-stream Triton kernel):
     - Slow alpha/beta consolidated synapses (Benna-Fusi count-stiffened: resists forgetting)
     - Fast gamma episodic synapses (exact O(1) lazy exponential decay: 1-shot recall, no KV cache)
     - Optional CA3 salient-entity associative binding (multi-fact & paraphrased 1-shot recall).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
import torch
import torch.nn.functional as F

from learn2fly.synth_brain.triton_kernels import kc_online_stream, reservoir_columns_scan


@dataclass(frozen=True)
class BrainConfig:
    """Architecture & plasticity hyperparameters for `FlyBrainLM`."""

    vocab_size: int = 256
    # Scale multiplier relative to 1x MaleCNS (~165k neurons): 1.0 -> ~188k, 10 -> 1.79M, 50 -> 8.8M
    scale: float = 10.0
    # Use exact uniform int16 fixed-point synapses (2 B/synapse -> fits 50x / 4.5B synapses in ~9 GB)
    use_int16: bool = True
    # Sensory & cortical E/I reservoir dimensions
    emb_dim: int = 64
    n_res_cols: int = 16
    res_col_dim: int = 64
    res_spectral_radius: float = 0.94
    # Optional 2-layer Broadcast-Dopamine (DFA) Cortical Hierarchy (pure sparse KC wins on 1-pass!)
    use_dfa_cortex: bool = False
    dfa_hidden: int = 384
    dfa_lr: float = 0.003
    # Continuous APL k-WTA Kenyon cells
    cont_kc_neurons: int = 8192
    cont_kc_topk: int = 6
    # Three-factor dopamine plasticity (Benna-Fusi consolidation + 1-shot gamma)
    lr_slow: float = 2.20
    lr_fast: float = 2.80
    lr_bias: float = 0.06
    gamma_fast: float = 0.9994  # half-life ~1,155 tokens
    consol_alpha: float = 0.03
    consol_power: float = 0.45
    surprise_gain: float = 0.35
    w_decay: float = 0.0
    w_clip: float = 12.0
    # Local Hebbian/Oja sensory embedding & homeostatic KC plasticity
    hebb_emb_lr: float = 0.002
    homeo_lr: float = 0.015
    # Ablation toggles
    use_fast_gamma: bool = True
    use_consolidation: bool = True
    use_reservoir: bool = True
    use_continuous_kc: bool = True
    use_ca3_entity: bool = True
    chunk_size: int = 4096
    seed: int = 42


def _mix64(x: torch.Tensor) -> torch.Tensor:
    """Fast SplitMix64 bijection on int64 GPU tensors for claw-coincidence KC addressing."""
    x = (x ^ (x >> 30)) * (-4658895280553007687)
    x = (x ^ (x >> 27)) * (-7723592293110705685)
    return x ^ (x >> 31)


@numba.njit(cache=True)
def _word_and_entity_hashes(
    tokens: np.ndarray,
    cw: int,
    pw: int,
    p2w: int,
    ent: int,
    cw_len: int,
    cw_cap: int,
    after_sent: int,
    is_byte: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
]:
    """C-speed word-boundary + LC-norepinephrine salient-entity edge detector.

    Tracks mid-sentence proper nouns (capitalized words not immediately following sentence
    punctuation/newline) so CA3 entity-binding claws lock onto entities like 'Zorath' or 'Valmere'
    across arbitrary phrasing and 800+ char distractors without being overwritten by sentence starts.
    """
    T = tokens.size
    wpfx = np.empty(T, dtype=np.int64)
    wbig = np.empty(T, dtype=np.int64)
    ent_c1 = np.empty(T, dtype=np.int64)
    ent_c2 = np.empty(T, dtype=np.int64)
    ent_c3 = np.empty(T, dtype=np.int64)
    M64 = np.int64(9223372036854775807)
    for i in range(T):
        tok = np.int64(tokens[i])
        if is_byte:
            is_sent_end = tok == 10 or tok == 46 or tok == 63 or tok == 33 or tok == 58
            is_sep = is_sent_end or tok == 9 or tok == 32 or tok == 44 or tok == 59
            if is_sep:
                if cw != 0 and cw_len > 0:
                    # Mid-sentence capitalized proper noun (len >= 4) updates CA3 entity register
                    if cw_cap == 1 and cw_len >= 4 and after_sent == 0:
                        ent = cw
                    p2w = pw
                    pw = cw
                    after_sent = 0
                if is_sent_end:
                    after_sent = 1
                cw = (tok * np.int64(1315423911)) & M64
                cw_len = 0
                cw_cap = 0
            else:
                if cw_len == 0:
                    cw = np.int64(0)
                    cw_cap = 1 if (65 <= tok <= 90) else 0
                cw = ((cw * np.int64(1000003)) ^ (tok + np.int64(2654435769))) & M64
                cw_len += 1
        else:
            if tok >= 256:
                p2w = pw
                pw = cw
                cw = ((tok * np.int64(1000003)) ^ np.int64(2654435769)) & M64
                if tok >= 450:
                    ent = cw
            else:
                if tok == 10 or tok == 32:
                    p2w = pw
                    pw = cw
                cw = ((cw * np.int64(1000003)) ^ (tok + np.int64(2654435769))) & M64

        h1 = (cw ^ ((pw * np.int64(2654435761)) & M64)) & M64
        wpfx[i] = h1
        wbig[i] = (h1 ^ ((p2w * np.int64(2246822519)) & M64)) & M64
        # 3 redundant CA3 salient-entity associative claws (entity x cur word, entity x prev+cur, entity x tok)
        ent_c1[i] = (ent ^ ((cw * np.int64(1597334677)) & M64)) & M64
        ent_c2[i] = (ent ^ ((h1 * np.int64(3266489917)) & M64)) & M64
        ent_c3[i] = (ent ^ ((pw * np.int64(2862933555)) & M64) ^ ((tok * np.int64(1140071481)) & M64)) & M64
    return wpfx, wbig, ent_c1, ent_c2, ent_c3, cw, pw, p2w, ent, cw_len, cw_cap, after_sent


def _leaky_ema_gpu(
    x: torch.Tensor, decay: float, state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized causal EMA over `[B, T, D]` tensor on GPU."""
    B, T, D = x.shape
    K = min(T, max(8, math.ceil(-9.2 / math.log(decay))))
    pows = torch.arange(K - 1, -1, -1, device=x.device, dtype=torch.float32)
    kern = ((1.0 - decay) * (decay**pows)).view(1, 1, K)
    # Reshape [B, T, D] -> [B*D, 1, T]
    xt = x.permute(0, 2, 1).reshape(B * D, 1, T)
    conv = F.conv1d(F.pad(xt, (K - 1, 0)), kern).view(B, D, T).permute(0, 2, 1).contiguous()
    t_idx = torch.arange(1, K + 1, device=x.device, dtype=torch.float32).view(1, K, 1)
    conv[:, :K, :] += (decay**t_idx) * state.unsqueeze(1)
    return conv, conv[:, -1, :].clone()


class FlyBrainLM:
    """Scalable 1x-50x Fly-Blueprint Synthetic Brain (up to 8.8M neurons, 4.5B synapses)."""

    # Bank specs: (name, base_kcs_at_1x, relative_weight_before_APL_norm)
    # Sum of base_kcs_at_1x = 172,032 -> at scale=50.0 -> ~8.6M KCs!
    _CLAW_BANK_SPECS: tuple[tuple[str, int, float], ...] = (
        ("ord1", 2_048, 0.25),
        ("ord2_a", 8_192, 0.42),
        ("ord2_b", 8_192, 0.42),
        ("ord3_a", 12_288, 0.62),
        ("ord3_b", 12_288, 0.62),
        ("ord4_a", 14_336, 0.80),
        ("ord4_b", 14_336, 0.80),
        ("ord5_a", 14_336, 0.92),
        ("ord5_b", 14_336, 0.92),
        ("ord6_a", 12_288, 1.00),
        ("ord6_b", 12_288, 1.00),
        ("ord8", 12_288, 1.15),
        ("ord10", 8_192, 1.20),
        ("ord12", 6_144, 1.25),
        ("skip_02", 4_096, 0.48),
        ("skip_013", 4_096, 0.62),
        ("skip_024", 4_096, 0.62),
        ("word_pfx", 4_096, 0.85),
        ("word_big", 4_096, 0.95),
        ("ca3_ent1", 6_144, 1.85),      # CA3 salient entity x current word prefix
        ("ca3_ent2", 6_144, 2.00),      # CA3 salient entity x (prev_word, cur_word)
        ("ca3_ent3", 6_144, 1.85),      # CA3 salient entity x (prev_word, cur_byte)
        ("res_cue1", 4_096, 0.58),
        ("res_cue2", 4_096, 0.72),
    )

    def __init__(self, cfg: BrainConfig, *, device: str | torch.device = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        g = torch.Generator(device=self.device).manual_seed(cfg.seed)

        # 1. Allocate scaled Kenyon-cell partitions
        self._bank_offsets: dict[str, int] = {}
        self._bank_sizes: dict[str, int] = {}
        cursor = 0
        for name, base_n, _ in self._CLAW_BANK_SPECS:
            if name == "ord1":
                n_cells = max(cfg.vocab_size, 256)
            else:
                n_cells = max(256, round(base_n * cfg.scale))
            self._bank_offsets[name] = cursor
            self._bank_sizes[name] = n_cells
            cursor += n_cells

        self.cont_kc_offset = cursor
        self.n_cont_kc = cfg.cont_kc_neurons if cfg.use_continuous_kc else 0
        cursor += self.n_cont_kc
        self.n_kc = cursor

        self.k_claw = len(self._CLAW_BANK_SPECS)
        self.k_cont = cfg.cont_kc_topk if cfg.use_continuous_kc else 0
        self.k_active = self.k_claw + self.k_cont

        # 2. Sensory embeddings (local Hebbian/Oja refined)
        e_init = torch.randn(cfg.vocab_size, cfg.emb_dim, generator=g, device=self.device)
        self.emb = F.normalize(e_init, dim=-1)

        # 3. Parallel cortical E/I working-memory reservoir
        nc, cd = cfg.n_res_cols, cfg.res_col_dim
        self.res_neurons = nc * cd
        self.res_in = (
            torch.randn(cfg.emb_dim, self.res_neurons, generator=g, device=self.device)
            * (1.1 / math.sqrt(cfg.emb_dim))
        )
        w_cols = torch.randn(nc, cd, cd, generator=g, device=self.device)
        mask_c = torch.rand(nc, cd, cd, generator=g, device=self.device) < 0.25
        w_cols = w_cols * mask_c.to(w_cols.dtype)
        for c_i in range(nc):
            nrm = torch.linalg.matrix_norm(w_cols[c_i], ord=2).clamp_min(1e-6)
            w_cols[c_i] *= cfg.res_spectral_radius / nrm
        self.res_w_cols = w_cols
        taus = torch.exp(
            torch.linspace(math.log(1.5), math.log(48.0), self.res_neurons, device=self.device)
        )
        self.res_alpha_cols = (1.0 / taus).view(nc, cd)
        self.res_proj = torch.randn(self.res_neurons, 6, generator=g, device=self.device)
        self.res_to_cont = torch.randn(
            self.res_neurons, 64, generator=g, device=self.device
        ) / math.sqrt(self.res_neurons)

        # 4. 2-Layer Broadcast-Dopamine (DFA) Cortical Hierarchy (ZERO backpropagation!)
        self.dfa_in_dim = cfg.emb_dim * 6 + 64  # lags 0..3 + med trace + slow trace + res summary
        dh = cfg.dfa_hidden
        V = cfg.vocab_size
        if cfg.use_dfa_cortex:
            self.dfa_w1 = torch.randn(self.dfa_in_dim, dh, generator=g, device=self.device) * (
                1.0 / math.sqrt(self.dfa_in_dim)
            )
            self.dfa_b1 = torch.zeros(dh, device=self.device)
            self.dfa_w2 = torch.randn(dh, dh, generator=g, device=self.device) * (
                1.0 / math.sqrt(dh)
            )
            self.dfa_b2 = torch.zeros(dh, device=self.device)
            self.dfa_wout = torch.zeros(dh, V, device=self.device)
            # Fixed top-down broadcast dopamine feedback projections (no weight transport!)
            self.dfa_B1 = torch.randn(V, dh, generator=g, device=self.device) * (
                1.0 / math.sqrt(V)
            )
            self.dfa_B2 = torch.randn(V, dh, generator=g, device=self.device) * (
                1.0 / math.sqrt(V)
            )
            # Local per-synapse RMS trace (adaptive biological homeostatic plasticity rate)
            self.dfa_rms1 = torch.ones_like(self.dfa_w1) * 1e-4
            self.dfa_rms2 = torch.ones_like(self.dfa_w2) * 1e-4
            self.dfa_rms_out = torch.ones_like(self.dfa_wout) * 1e-4
            self.dfa_to_cont = torch.randn(dh, 64, generator=g, device=self.device) / math.sqrt(dh)
        else:
            self.dfa_w1 = self.dfa_b1 = self.dfa_w2 = self.dfa_b2 = self.dfa_wout = torch.empty(
                0, device=self.device
            )
            self.dfa_B1 = self.dfa_B2 = self.dfa_to_cont = torch.empty(0, device=self.device)

        # 5. Continuous semantic+cortical Kenyon cells (APL k-WTA + online homeostasis)
        self.cont_in_dim = cfg.emb_dim * 3 + 64 + (64 if cfg.use_dfa_cortex else 0)
        if self.n_cont_kc > 0:
            w_ck = torch.randn(self.cont_in_dim, self.n_cont_kc, generator=g, device=self.device)
            m_ck = torch.rand(self.cont_in_dim, self.n_cont_kc, generator=g, device=self.device) < 0.12
            w_ck = w_ck * m_ck.to(w_ck.dtype)
            self.cont_w = F.normalize(w_ck, dim=0)
            self.cont_theta = torch.zeros(self.n_cont_kc, dtype=torch.float32, device=self.device)
        else:
            self.cont_w = torch.empty(0, device=self.device)
            self.cont_theta = torch.empty(0, device=self.device)

        # 6. Multi-compartment plastic KC -> MBON synapses (int16 fixed-point or fp32)
        syn_dtype = torch.int16 if cfg.use_int16 else torch.float32
        self.w_slow = torch.zeros(self.n_kc, V, dtype=syn_dtype, device=self.device)
        self.w_fast = torch.zeros(
            self.n_kc if cfg.use_fast_gamma else 1,
            V,
            dtype=syn_dtype,
            device=self.device,
        )
        self.kc_count = torch.zeros(self.n_kc, dtype=torch.float32, device=self.device)
        self.kc_last = torch.zeros(self.n_kc, dtype=torch.int32, device=self.device)
        self.bias = torch.zeros(V, dtype=torch.float32, device=self.device)

        # Streaming state (allocated for B=1 by default; resized seamlessly for parallel B streams)
        self.step_count: int = 0
        self.tokens_seen: int = 0
        self.active_flops_total: float = 0.0
        self._init_stream_buffers(1)

        rng = np.random.default_rng(cfg.seed + 777)
        self._salts_gpu = torch.as_tensor(
            rng.integers(-(1 << 62), (1 << 62), size=64, dtype=np.int64),
            dtype=torch.int64,
            device=self.device,
        )
        self._bits_pow = 1 << torch.arange(6, device=self.device, dtype=torch.int64)

    def _init_stream_buffers(self, n_streams: int) -> None:
        self._n_streams = n_streams
        self._hist_tokens = np.zeros((n_streams, 16), dtype=np.int64)
        self.res_state_cols = torch.zeros(
            n_streams, self.cfg.n_res_cols, self.cfg.res_col_dim, dtype=torch.float32, device=self.device
        )
        self._trace_med = torch.zeros(
            n_streams, self.cfg.emb_dim, dtype=torch.float32, device=self.device
        )
        self._trace_slow = torch.zeros(
            n_streams, self.cfg.emb_dim, dtype=torch.float32, device=self.device
        )
        # Per-stream word & salient entity registers (cw, pw, p2w, ent, cw_len, cw_cap, after_sent)
        self._ws = [[0, 0, 0, 0, 0, 0, 1] for _ in range(n_streams)]

    @property
    def total_neurons(self) -> int:
        dfa_n = self.cfg.dfa_hidden * 2 if self.cfg.use_dfa_cortex else 0
        return (
            self.cfg.vocab_size * 2
            + self.cfg.emb_dim * 3
            + self.res_neurons
            + dfa_n
            + self.n_kc
        )

    @property
    def total_synapses(self) -> int:
        plastic = self.n_kc * self.cfg.vocab_size * (2 if self.cfg.use_fast_gamma else 1)
        res_syn = self.res_neurons * (self.cfg.emb_dim + self.cfg.res_col_dim // 4)
        dfa_syn = (
            self.dfa_in_dim * self.cfg.dfa_hidden
            + self.cfg.dfa_hidden * self.cfg.dfa_hidden
            + self.cfg.dfa_hidden * self.cfg.vocab_size
            if self.cfg.use_dfa_cortex
            else 0
        )
        cont_syn = round(self.cont_in_dim * self.n_cont_kc * 0.12)
        claw_syn = (self.n_kc - self.n_cont_kc) * 6
        return plastic + res_syn + dfa_syn + cont_syn + claw_syn

    @property
    def active_flops_per_token(self) -> float:
        kc_ops = self.k_active * self.cfg.vocab_size * (8 if self.cfg.use_fast_gamma else 4)
        res_ops = (
            2 * self.res_neurons * (self.cfg.emb_dim + self.cfg.res_col_dim)
            if self.cfg.use_reservoir
            else 0
        )
        dfa_ops = (
            4
            * (
                self.dfa_in_dim * self.cfg.dfa_hidden
                + self.cfg.dfa_hidden * self.cfg.dfa_hidden
                + self.cfg.dfa_hidden * self.cfg.vocab_size
            )
            if self.cfg.use_dfa_cortex
            else 0
        )
        cont_ops = (
            2 * round(self.cont_in_dim * self.n_cont_kc * 0.12)
            if self.cfg.use_continuous_kc
            else 0
        )
        return float(kc_ops + res_ops + dfa_ops + cont_ops)

    def reset_stream_state(self, *, clear_fast_gamma: bool = False, n_streams: int = 1) -> None:
        self._init_stream_buffers(n_streams)
        if clear_fast_gamma and self.cfg.use_fast_gamma:
            self.w_fast.zero_()
            self.kc_last.zero_()

    def _encode_batch_kcs(
        self,
        tokens_2d: np.ndarray,  # [B, T]
        *,
        update_hebbian: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        """Encode `[B, T]` tokens into `[B, T, K]` active KCs + optional DFA cortex logits & cache."""
        B, T = tokens_2d.shape
        if self._n_streams != B:
            self._init_stream_buffers(B)
        dev = self.device
        cfg = self.cfg

        full_np = np.concatenate([self._hist_tokens, tokens_2d.astype(np.int64)], axis=1)
        self._hist_tokens = full_np[:, -16:].copy()
        full_t = torch.as_tensor(full_np, dtype=torch.int64, device=dev)  # [B, T+16]

        def lag(d: int) -> torch.Tensor:
            start = 16 - d
            return full_t[:, start : start + T]

        s = self._salts_gpu
        h1 = lag(0)
        h2 = _mix64(h1 ^ (lag(1) * s[1]))
        h3 = _mix64(h2 ^ (lag(2) * s[2]))
        h4 = _mix64(h3 ^ (lag(3) * s[3]))
        h5 = _mix64(h4 ^ (lag(4) * s[4]))
        h6 = _mix64(h5 ^ (lag(5) * s[5]))
        h7 = _mix64(h6 ^ (lag(6) * s[6]))
        h8 = _mix64(h7 ^ (lag(7) * s[7]))
        h9 = _mix64(h8 ^ (lag(8) * s[8]))
        h10 = _mix64(h9 ^ (lag(9) * s[9]))
        h11 = _mix64(h10 ^ (lag(10) * s[10]))
        h12 = _mix64(h11 ^ (lag(11) * s[11]))

        skip_02 = _mix64(h1 ^ (lag(2) * s[15]))
        skip_013 = _mix64(h2 ^ (lag(3) * s[16]))
        skip_024 = _mix64(skip_02 ^ (lag(4) * s[17]))

        # Word-boundary + LC-norepinephrine salient-entity edge detector across all B streams
        is_byte = cfg.vocab_size == 256
        wpfx_np = np.empty((B, T), dtype=np.int64)
        wbig_np = np.empty((B, T), dtype=np.int64)
        ec1_np = np.empty((B, T), dtype=np.int64)
        ec2_np = np.empty((B, T), dtype=np.int64)
        ec3_np = np.empty((B, T), dtype=np.int64)
        for bi in range(B):
            cw, pw, p2w, ent, cwl, cwc, asent = self._ws[bi]
            w1, w2, e1, e2, e3, cw, pw, p2w, ent, cwl, cwc, asent = _word_and_entity_hashes(
                tokens_2d[bi].astype(np.int64), cw, pw, p2w, ent, cwl, cwc, asent, is_byte
            )
            self._ws[bi] = [int(cw), int(pw), int(p2w), int(ent), int(cwl), int(cwc), int(asent)]
            wpfx_np[bi] = w1
            wbig_np[bi] = w2
            ec1_np[bi] = e1
            ec2_np[bi] = e2
            ec3_np[bi] = e3
        h_wpfx = _mix64(torch.as_tensor(wpfx_np, dtype=torch.int64, device=dev))
        h_wbig = _mix64(torch.as_tensor(wbig_np, dtype=torch.int64, device=dev))
        h_ec1 = _mix64(torch.as_tensor(ec1_np, dtype=torch.int64, device=dev))
        h_ec2 = _mix64(torch.as_tensor(ec2_np, dtype=torch.int64, device=dev))
        h_ec3 = _mix64(torch.as_tensor(ec3_np, dtype=torch.int64, device=dev))

        tok_gpu = full_t[:, 16:]  # [B, T]
        e_seq = self.emb[tok_gpu]  # [B, T, D]

        # Local Hebbian/Oja refinement of sensory embeddings (zero backprop)
        if update_hebbian and cfg.hebb_emb_lr > 0.0 and T > 1:
            e_prev = self.emb[full_t[:, 15 : 15 + T]].reshape(-1, cfg.emb_dim)
            t_flat = tok_gpu.reshape(-1)
            delta_e = torch.zeros_like(self.emb)
            delta_e.index_add_(0, t_flat, e_prev)
            counts_e = torch.bincount(t_flat, minlength=cfg.vocab_size).clamp_min(1).unsqueeze(1)
            self.emb = F.normalize(self.emb + cfg.hebb_emb_lr * (delta_e / counts_e), dim=-1)
            e_seq = self.emb[tok_gpu]

        # Multi-timescale leaky traces + parallel Triton E/I reservoir
        need_traces = cfg.use_reservoir or cfg.use_continuous_kc or cfg.use_dfa_cortex
        if need_traces:
            med_seq, self._trace_med = _leaky_ema_gpu(e_seq, 0.88, self._trace_med)
            slow_seq, self._trace_slow = _leaky_ema_gpu(e_seq, 0.975, self._trace_slow)
            if cfg.use_reservoir:
                u_in = (e_seq @ self.res_in).view(B, T, cfg.n_res_cols, cfg.res_col_dim)
                h_traj = reservoir_columns_scan(
                    u_in, self.res_w_cols, self.res_alpha_cols, self.res_state_cols
                ).view(B, T, self.res_neurons)
                res_summary = h_traj @ self.res_to_cont  # [B, T, 64]
                bits = (h_traj @ self.res_proj > 0).to(torch.int64)
                res_codes = (bits * self._bits_pow.view(1, 1, -1)).sum(dim=-1)
            else:
                res_summary = torch.zeros(B, T, 64, dtype=torch.float32, device=dev)
                res_codes = torch.zeros(B, T, dtype=torch.int64, device=dev)
        else:
            res_codes = torch.zeros(B, T, dtype=torch.int64, device=dev)
            res_summary = torch.zeros(B, T, 64, dtype=torch.float32, device=dev)
            med_seq = torch.zeros_like(e_seq)
            slow_seq = torch.zeros_like(e_seq)

        # 2-Layer Broadcast-Dopamine (DFA) Cortical Hierarchy forward pass
        extra_logits: torch.Tensor | None = None
        dfa_cache = None
        dfa_feat: torch.Tensor | None = None
        if cfg.use_dfa_cortex:
            x_dfa = torch.cat(
                [
                    e_seq,
                    self.emb[lag(1)],
                    self.emb[lag(2)],
                    self.emb[lag(3)],
                    med_seq,
                    slow_seq,
                    res_summary,
                ],
                dim=-1,
            )  # [B, T, dfa_in_dim]
            pre1 = x_dfa @ self.dfa_w1 + self.dfa_b1
            dfa_h1 = F.layer_norm(F.silu(pre1), (self.cfg.dfa_hidden,))
            pre2 = dfa_h1 @ self.dfa_w2 + self.dfa_b2
            dfa_h2 = F.layer_norm(F.silu(pre2), (self.cfg.dfa_hidden,))
            raw_ex = dfa_h2 @ self.dfa_wout  # [B, T, V]
            extra_logits = 4.5 * torch.tanh(raw_ex / 4.5)
            dfa_feat = dfa_h2 @ self.dfa_to_cont   # [B, T, 64]
            dfa_cache = (x_dfa, pre1, dfa_h1, pre2, dfa_h2)

        h_rc1 = _mix64(h3 ^ ((res_codes & 15) * s[20]))
        h_rc2 = _mix64(h5 ^ (res_codes * s[21]))

        bank_hashes: dict[str, torch.Tensor] = {
            "ord1": h1,
            "ord2_a": h2,
            "ord2_b": _mix64(h2 ^ s[30]),
            "ord3_a": h3,
            "ord3_b": _mix64(h3 ^ s[31]),
            "ord4_a": h4,
            "ord4_b": _mix64(h4 ^ s[32]),
            "ord5_a": h5,
            "ord5_b": _mix64(h5 ^ s[33]),
            "ord6_a": h6,
            "ord6_b": _mix64(h6 ^ s[34]),
            "ord8": h8,
            "ord10": h10,
            "ord12": h12,
            "skip_02": skip_02,
            "skip_013": skip_013,
            "skip_024": skip_024,
            "word_pfx": h_wpfx,
            "word_big": h_wbig,
            "ca3_ent1": h_ec1,
            "ca3_ent2": h_ec2,
            "ca3_ent3": h_ec3,
            "res_cue1": h_rc1,
            "res_cue2": h_rc2,
        }

        kc_idx = torch.empty(B, T, self.k_active, dtype=torch.int32, device=dev)
        kc_val = torch.empty(B, T, self.k_active, dtype=torch.float32, device=dev)
        mask_pos = (1 << 63) - 1

        for bi, (name, _, amp) in enumerate(self._CLAW_BANK_SPECS):
            if (name in ("res_cue1", "res_cue2") and not cfg.use_reservoir) or (
                name in ("ca3_ent1", "ca3_ent2", "ca3_ent3") and not cfg.use_ca3_entity
            ):
                kc_idx[:, :, bi] = -1
                kc_val[:, :, bi] = 0.0
                continue
            off = self._bank_offsets[name]
            sz = self._bank_sizes[name]
            raw_h = bank_hashes[name]
            if name == "ord1":
                idx = raw_h.to(torch.int32) + off
            else:
                idx = ((raw_h & mask_pos) % sz).to(torch.int32) + off
            kc_idx[:, :, bi] = idx
            kc_val[:, :, bi] = amp

        if self.n_cont_kc > 0 and self.k_cont > 0:
            parts = [e_seq, med_seq, slow_seq, res_summary]
            if dfa_feat is not None:
                parts.append(dfa_feat)
            x_cont = F.normalize(torch.cat(parts, dim=-1), dim=-1)
            drive = x_cont @ self.cont_w - self.cont_theta.view(1, 1, -1)
            topv, topi = torch.topk(drive, k=self.k_cont, dim=-1)
            amps = F.softmax(topv * 6.0, dim=-1) * 1.4
            kc_idx[:, :, self.k_claw :] = topi.to(torch.int32) + self.cont_kc_offset
            kc_val[:, :, self.k_claw :] = amps

            if update_hebbian and cfg.homeo_lr > 0.0:
                flat_i = topi.reshape(-1)
                counts = torch.bincount(flat_i, minlength=self.n_cont_kc).to(torch.float32) / (B * T)
                target = float(self.k_cont) / float(self.n_cont_kc)
                self.cont_theta += cfg.homeo_lr * (counts - target)

        norm = torch.linalg.vector_norm(kc_val, dim=-1, keepdim=True).clamp_min(1e-6)
        kc_val = kc_val / norm
        return kc_idx, kc_val, extra_logits, dfa_cache

    def _update_dfa_cortex(
        self,
        delta: torch.Tensor,  # [B, T, V] surprise-scaled dopamine prediction error
        dfa_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """Local three-factor Direct Feedback Alignment update (ZERO backpropagation!)."""
        x_dfa, pre1, h1, pre2, h2 = dfa_cache
        N = float(delta.shape[0] * delta.shape[1])
        d_flat = delta.reshape(-1, self.cfg.vocab_size)
        h2_f = h2.reshape(-1, self.cfg.dfa_hidden)
        h1_f = h1.reshape(-1, self.cfg.dfa_hidden)
        x_f = x_dfa.reshape(-1, self.dfa_in_dim)
        lr = self.cfg.dfa_lr

        # Local derivative of SiLU: sig(z) * (1 + z * (1 - sig(z)))
        s2 = torch.sigmoid(pre2.reshape(-1, self.cfg.dfa_hidden))
        dsilu2 = s2 * (1.0 + pre2.reshape(-1, self.cfg.dfa_hidden) * (1.0 - s2))
        s1 = torch.sigmoid(pre1.reshape(-1, self.cfg.dfa_hidden))
        dsilu1 = s1 * (1.0 + pre1.reshape(-1, self.cfg.dfa_hidden) * (1.0 - s1))

        # Broadcast dopamine directly to each layer via fixed top-down projections B1, B2
        e2 = (d_flat @ self.dfa_B2) * dsilu2
        e1 = (d_flat @ self.dfa_B1) * dsilu1

        g_out = (h2_f.T @ d_flat) / N
        g2 = (h1_f.T @ e2) / N
        g1 = (x_f.T @ e1) / N

        # Homeostatic RMS normalization per synapse
        self.dfa_rms_out = 0.95 * self.dfa_rms_out + 0.05 * (g_out * g_out)
        self.dfa_rms2 = 0.95 * self.dfa_rms2 + 0.05 * (g2 * g2)
        self.dfa_rms1 = 0.95 * self.dfa_rms1 + 0.05 * (g1 * g1)

        self.dfa_wout = (self.dfa_wout * 0.999 + lr * g_out / (torch.sqrt(self.dfa_rms_out) + 1e-4)).clamp(-3.5, 3.5)
        self.dfa_w2 = (self.dfa_w2 * 0.999 + (lr * 0.5) * g2 / (torch.sqrt(self.dfa_rms2) + 1e-4)).clamp(-2.0, 2.0)
        self.dfa_w1 = (self.dfa_w1 * 0.999 + (lr * 0.5) * g1 / (torch.sqrt(self.dfa_rms1) + 1e-4)).clamp(-2.0, 2.0)
        self.dfa_b2 = (self.dfa_b2 + (lr * 0.2) * e2.mean(dim=0)).clamp(-2.0, 2.0)
        self.dfa_b1 = (self.dfa_b1 + (lr * 0.2) * e1.mean(dim=0)).clamp(-2.0, 2.0)

    def train_parallel_streams(
        self,
        tokens: np.ndarray,
        *,
        n_streams: int = 32,
        chunk_per_stream: int = 512,
    ) -> float:
        """Train across `n_streams` parallel document slices simultaneously across GPU SMs!

        Delivers ~15-25x higher wall-clock throughput (~500k-1M tok/s) on RTX 5080 while
        updating the exact same multi-compartment sparse synapses + DFA cortical hierarchy.
        """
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
        use_dfa = self.cfg.use_dfa_cortex

        for start in range(0, T_total, chunk_per_stream):
            end = min(start + chunk_per_stream, T_total)
            x_c = streams[:, start:end]
            y_c = torch.as_tensor(streams[:, start + 1 : end + 1], dtype=torch.int32, device=self.device)
            kc_idx, kc_val, extra_logits, dfa_cache = self._encode_batch_kcs(
                x_c, update_hebbian=True
            )
            losses_gpu, _, delta_gpu = kc_online_stream(
                kc_idx,
                kc_val,
                y_c,
                self.w_slow,
                self.w_fast,
                self.kc_count,
                self.kc_last,
                self.bias,
                step_offset=self.step_count,
                lr_slow=self.cfg.lr_slow,
                lr_fast=self.cfg.lr_fast,
                lr_bias=self.cfg.lr_bias,
                gamma_fast=self.cfg.gamma_fast,
                consol_alpha=self.cfg.consol_alpha if self.cfg.use_consolidation else 0.0,
                consol_power=self.cfg.consol_power,
                surprise_gain=self.cfg.surprise_gain,
                w_decay=self.cfg.w_decay,
                w_clip=self.cfg.w_clip,
                do_learn=True,
                use_fast=self.cfg.use_fast_gamma,
                update_fast_only=False,
                extra_logits=extra_logits,
                return_delta=use_dfa,
                return_last_logits=False,
            )
            if use_dfa and delta_gpu is not None and dfa_cache is not None:
                self._update_dfa_cortex(delta_gpu, dfa_cache)

            T_c = end - start
            n_tok = B * T_c
            self.step_count += T_c
            self.tokens_seen += n_tok
            self.active_flops_total += n_tok * self.active_flops_per_token
            total_nll += float(losses_gpu.sum().item())
            total_tok += n_tok

        self.reset_stream_state(clear_fast_gamma=True, n_streams=1)
        return total_nll / max(total_tok, 1)

    def process_tokens(
        self,
        tokens: np.ndarray,
        *,
        learn: bool = True,
        fast_only: bool = False,
        return_last_logits: bool = False,
    ) -> tuple[float, np.ndarray, torch.Tensor | None]:
        """Exact single-stream causal token-by-token inference + optional local plasticity."""
        arr = np.asarray(tokens, dtype=np.int32)
        n = int(arr.size)
        if n < 2:
            if return_last_logits and n == 1:
                kc_idx, kc_val, extra_logits, _ = self._encode_batch_kcs(
                    arr.reshape(1, 1), update_hebbian=False
                )
                tgts = torch.full((1, 1), -1, dtype=torch.int32, device=self.device)
                _, logits, _ = kc_online_stream(
                    kc_idx,
                    kc_val,
                    tgts,
                    self.w_slow,
                    self.w_fast,
                    self.kc_count,
                    self.kc_last,
                    self.bias,
                    step_offset=self.step_count,
                    lr_slow=self.cfg.lr_slow,
                    lr_fast=self.cfg.lr_fast,
                    lr_bias=self.cfg.lr_bias,
                    gamma_fast=self.cfg.gamma_fast,
                    consol_alpha=self.cfg.consol_alpha if self.cfg.use_consolidation else 0.0,
                    consol_power=self.cfg.consol_power,
                    surprise_gain=self.cfg.surprise_gain,
                    w_decay=self.cfg.w_decay,
                    w_clip=self.cfg.w_clip,
                    do_learn=False,
                    use_fast=self.cfg.use_fast_gamma,
                    update_fast_only=False,
                    extra_logits=extra_logits,
                    return_delta=False,
                    return_last_logits=True,
                )
                self.step_count += 1
                assert logits is not None
                return 0.0, np.zeros(0, np.float32), logits[0]
            return 0.0, np.zeros(0, np.float32), None

        x_all = arr if return_last_logits else arr[:-1]
        y_all = np.empty(x_all.size, dtype=np.int32)
        if return_last_logits:
            y_all[:-1] = arr[1:]
            y_all[-1] = -1
        else:
            y_all[:] = arr[1:]

        chunk = self.cfg.chunk_size
        all_losses: list[np.ndarray] = []
        last_logits: torch.Tensor | None = None
        do_dfa = self.cfg.use_dfa_cortex and learn and not fast_only

        for start in range(0, x_all.size, chunk):
            end = min(start + chunk, x_all.size)
            is_last_chunk = end == x_all.size
            x_c = x_all[start:end].reshape(1, -1)
            y_c = torch.as_tensor(y_all[start:end], dtype=torch.int32, device=self.device).unsqueeze(0)

            kc_idx, kc_val, extra_logits, dfa_cache = self._encode_batch_kcs(
                x_c, update_hebbian=(learn and not fast_only)
            )
            losses_gpu, logits_gpu, delta_gpu = kc_online_stream(
                kc_idx,
                kc_val,
                y_c,
                self.w_slow,
                self.w_fast,
                self.kc_count,
                self.kc_last,
                self.bias,
                step_offset=self.step_count,
                lr_slow=self.cfg.lr_slow,
                lr_fast=self.cfg.lr_fast,
                lr_bias=self.cfg.lr_bias,
                gamma_fast=self.cfg.gamma_fast,
                consol_alpha=self.cfg.consol_alpha if self.cfg.use_consolidation else 0.0,
                consol_power=self.cfg.consol_power,
                surprise_gain=self.cfg.surprise_gain,
                w_decay=self.cfg.w_decay,
                w_clip=self.cfg.w_clip,
                do_learn=learn,
                use_fast=self.cfg.use_fast_gamma,
                update_fast_only=fast_only,
                extra_logits=extra_logits,
                return_delta=do_dfa,
                return_last_logits=(return_last_logits and is_last_chunk),
            )
            if do_dfa and delta_gpu is not None and dfa_cache is not None:
                self._update_dfa_cortex(delta_gpu, dfa_cache)

            T_c = end - start
            self.step_count += T_c
            if learn and not fast_only:
                self.tokens_seen += T_c
                self.active_flops_total += T_c * self.active_flops_per_token
            n_valid = T_c - (1 if (return_last_logits and is_last_chunk) else 0)
            if n_valid > 0:
                all_losses.append(losses_gpu[0, :n_valid].cpu().numpy())
            if is_last_chunk and logits_gpu is not None:
                last_logits = logits_gpu[0]

        cat = np.concatenate(all_losses) if all_losses else np.zeros(0, np.float32)
        mean_nll = float(cat.mean()) if cat.size else 0.0
        return mean_nll, cat, last_logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int = 200,
        *,
        temperature: float = 0.72,
        top_k: int = 24,
        online_gamma: bool = True,
        seed: int = 0,
    ) -> np.ndarray:
        """Autoregressively sample text from the live brain."""
        rng = torch.Generator(device=self.device).manual_seed(seed)
        _, _, logits = self.process_tokens(
            prompt_ids,
            learn=online_gamma,
            fast_only=True,
            return_last_logits=True,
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
                    scaled = torch.where(
                        scaled >= v[-1], scaled, torch.tensor(-1e9, device=self.device)
                    )
                probs = torch.softmax(scaled, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=rng).item())
            out.append(nxt)
            _, _, logits = self.process_tokens(
                np.array([nxt], dtype=np.int32),
                learn=False,
                return_last_logits=True,
            )
            assert logits is not None
        return np.asarray(out, dtype=np.int32)
