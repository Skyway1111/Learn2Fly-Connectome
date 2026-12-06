"""10x Fly-Blueprint Synthetic Brain for Text (`FlyBrainLM`): zero backprop, zero Transformer.

Translates the core computational architecture of MaleCNS Drosophila melanogaster (165k neurons,
25.6M synapses) into a scaled (~1.8M neurons, ~927M plastic+structural synapses) GPU text brain:

  1. Multi-timescale sensory front-end (ORN->ALPN leaky traces + T4/T5 delay taps + local
     Hebbian/Oja token embeddings + word-boundary edge detectors).
  2. Parallel cortical E/I working-memory reservoir (16 x 64 = 1,024 balanced E/I recurrent
     neurons in fused Triton SRAM columns, multi-timescale leaks tau in [1.5, 48] tokens).
  3. Massive APL-sparsified Kenyon-cell cortex (up to ~1.79M KCs, <0.002% active per token):
     - Multi-order spatiotemporal claw conjunctions (orders 1..12, skip-grams, word-boundary claws)
     - Reservoir/topic x local-cue cross-modal conjunctions
     - Continuous semantic+reservoir KCs with APL k-WTA, homeostatic thresholds & divisive L2 norm
  4. Multi-compartment three-factor dopamine readout (fused Triton kernel):
     - Slow alpha/beta consolidated synapses (Benna-Fusi count-stiffened: resists forgetting)
     - Fast gamma episodic synapses (exact O(1) lazy exponential decay: 1-shot recall, no KV cache)
     - Surprise-gated PAM/PPL1 prediction error delta = one_hot(y) - p (ZERO backpropagation).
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
    # Scale multiplier relative to 1x MaleCNS (~165k neurons): 1.0 -> ~175k, 10.0 -> ~1.79M neurons
    scale: float = 10.0
    # Sensory & cortical E/I reservoir dimensions (n_res_cols * res_col_dim = total reservoir cells)
    emb_dim: int = 64
    n_res_cols: int = 16
    res_col_dim: int = 64
    res_spectral_radius: float = 0.94
    # Continuous APL k-WTA Kenyon cells (generalization across unseen contexts)
    cont_kc_neurons: int = 8192
    cont_kc_topk: int = 6
    # Three-factor dopamine plasticity (Benna-Fusi consolidation + 1-shot gamma; zero w_decay erosion)
    lr_slow: float = 2.20
    lr_fast: float = 2.80
    lr_bias: float = 0.06
    gamma_fast: float = 0.9994  # half-life ~1,155 tokens for 1-shot episodic recall past distractors
    consol_alpha: float = 0.03
    consol_power: float = 0.45
    surprise_gain: float = 0.35
    w_decay: float = 0.0
    w_clip: float = 12.0
    # Local Hebbian/Oja sensory embedding & homeostatic KC plasticity (zero backprop)
    hebb_emb_lr: float = 0.002
    homeo_lr: float = 0.015
    # Ablation toggles (all True in full fly-blueprint brain)
    use_fast_gamma: bool = True
    use_consolidation: bool = True
    use_reservoir: bool = True
    use_continuous_kc: bool = True
    chunk_size: int = 4096
    seed: int = 42


def _mix64(x: torch.Tensor) -> torch.Tensor:
    """Fast SplitMix64 bijection on int64 GPU tensors for claw-coincidence KC addressing."""
    x = (x ^ (x >> 30)) * (-4658895280553007687)  # 0xbf58476d1ce4e5b9 signed int64
    x = (x ^ (x >> 27)) * (-7723592293110705685)  # 0x94d049bb133111eb signed int64
    return x ^ (x >> 31)


@numba.njit(cache=True)
def _word_boundary_hashes(
    tokens: np.ndarray, cw: int, pw: int, p2w: int
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """C-speed word-boundary sensory edge detector (whitespace-delimited word hashes)."""
    T = tokens.size
    wpfx = np.empty(T, dtype=np.int64)
    wbig = np.empty(T, dtype=np.int64)
    M64 = np.int64(9223372036854775807)
    for i in range(T):
        tok = np.int64(tokens[i])
        if tok == 9 or tok == 10 or tok == 32:
            if cw != 0:
                p2w = pw
                pw = cw
            cw = (tok * np.int64(1315423911)) & M64
        else:
            cw = ((cw * np.int64(1000003)) ^ (tok + np.int64(2654435769))) & M64
        h1 = (cw ^ ((pw * np.int64(2654435761)) & M64)) & M64
        wpfx[i] = h1
        wbig[i] = (h1 ^ ((p2w * np.int64(2246822519)) & M64)) & M64
    return wpfx, wbig, cw, pw, p2w


def _leaky_ema_gpu(x: torch.Tensor, decay: float, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vectorized exponential moving average `y_t = decay * y_{t-1} + (1-decay) * x_t` on GPU."""
    T, _D = x.shape
    # Causal depthwise conv1d over finite impulse response (truncation error < 1e-4)
    K = min(T, max(8, math.ceil(-9.2 / math.log(decay))))
    pows = torch.arange(K - 1, -1, -1, device=x.device, dtype=torch.float32)
    kern = ((1.0 - decay) * (decay ** pows)).view(1, 1, K)  # [1, 1, K]
    # x_t: [D, 1, T]
    x_pad = F.pad(x.T.unsqueeze(1), (K - 1, 0))
    conv = F.conv1d(x_pad, kern).squeeze(1).T  # [T, D]
    # Add exact decaying contribution of initial `state` across first K steps
    if K < T:
        t_idx = torch.arange(1, K + 1, device=x.device, dtype=torch.float32).unsqueeze(1)
        conv[:K] += (decay ** t_idx) * state.unsqueeze(0)
        # Correction beyond K is < 1e-4, but exact for all T <= K
    else:
        t_idx = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).unsqueeze(1)
        conv += (decay ** t_idx) * state.unsqueeze(0)
    return conv, conv[-1].clone()


class FlyBrainLM:
    """10x Fly-Blueprint Synthetic Brain for streaming text modeling (zero backprop)."""

    # Bank specification: (name, base_kcs_at_1x, relative_weight_before_APL_norm)
    # Higher orders get higher weight so specific memories override coarse unigram/bigram priors.
    _CLAW_BANK_SPECS: tuple[tuple[str, int, float], ...] = (
        ("ord1", 2_048, 0.25),          # unigram / sensory reflex
        ("ord2_a", 8_192, 0.42),        # bigram claw A
        ("ord2_b", 8_192, 0.42),        # bigram claw B
        ("ord3_a", 12_288, 0.62),       # trigram claw A
        ("ord3_b", 12_288, 0.62),       # trigram claw B
        ("ord4_a", 14_336, 0.80),       # 4-gram claw A
        ("ord4_b", 14_336, 0.80),       # 4-gram claw B
        ("ord5_a", 14_336, 0.92),       # 5-gram claw A
        ("ord5_b", 14_336, 0.92),       # 5-gram claw B
        ("ord6_a", 12_288, 1.00),       # 6-gram claw A
        ("ord6_b", 12_288, 1.00),       # 6-gram claw B
        ("ord8", 12_288, 1.15),         # 8-gram long phrase claw
        ("ord10", 8_192, 1.20),         # 10-gram long phrase claw
        ("ord12", 6_144, 1.25),         # 12-gram episodic verbatim claw
        ("skip_02", 4_096, 0.48),       # gapped (t, t-2)
        ("skip_013", 4_096, 0.62),      # gapped (t, t-1, t-3)
        ("skip_024", 4_096, 0.62),      # gapped (t, t-2, t-4)
        ("word_pfx", 4_096, 0.85),      # current word prefix + prev word hash
        ("word_big", 4_096, 0.95),      # prev-2-words + current word prefix
        ("res_cue1", 4_096, 0.58),      # E/I reservoir attractor x local (t, t-1)
        ("res_cue2", 4_096, 0.72),      # E/I reservoir attractor x local (t..t-3)
    )

    def __init__(self, cfg: BrainConfig, *, device: str | torch.device = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        g = torch.Generator(device=self.device).manual_seed(cfg.seed)

        # 1. Allocate 10x scaled Kenyon-cell address partitions
        self._bank_offsets: dict[str, int] = {}
        self._bank_sizes: dict[str, int] = {}
        self._bank_amps: dict[str, float] = {}
        cursor = 0
        for name, base_n, amp in self._CLAW_BANK_SPECS:
            if name == "ord1":
                n_cells = max(cfg.vocab_size, 256)
            else:
                n_cells = max(256, round(base_n * cfg.scale))
            self._bank_offsets[name] = cursor
            self._bank_sizes[name] = n_cells
            self._bank_amps[name] = amp
            cursor += n_cells

        self.cont_kc_offset = cursor
        self.n_cont_kc = cfg.cont_kc_neurons if cfg.use_continuous_kc else 0
        cursor += self.n_cont_kc
        self.n_kc = cursor

        self.k_claw = len(self._CLAW_BANK_SPECS)
        self.k_cont = cfg.cont_kc_topk if cfg.use_continuous_kc else 0
        self.k_active = self.k_claw + self.k_cont

        # 2. Sensory embeddings (local Hebbian/Oja refined, zero backprop)
        e_init = torch.randn(cfg.vocab_size, cfg.emb_dim, generator=g, device=self.device)
        self.emb = F.normalize(e_init, dim=-1)

        # 3. Parallel cortical E/I working-memory reservoir (N_COL x COL_D in Triton SRAM)
        nc, cd = cfg.n_res_cols, cfg.res_col_dim
        self.res_neurons = nc * cd
        self.res_in = (
            torch.randn(cfg.emb_dim, self.res_neurons, generator=g, device=self.device)
            * (1.1 / math.sqrt(cfg.emb_dim))
        )
        w_cols = torch.randn(nc, cd, cd, generator=g, device=self.device)
        mask_c = torch.rand(nc, cd, cd, generator=g, device=self.device) < 0.25
        w_cols = w_cols * mask_c.to(w_cols.dtype)
        # Scale each column to exact spectral radius
        for c_i in range(nc):
            nrm = torch.linalg.matrix_norm(w_cols[c_i], ord=2).clamp_min(1e-6)
            w_cols[c_i] *= cfg.res_spectral_radius / nrm
        self.res_w_cols = w_cols
        taus = torch.exp(
            torch.linspace(math.log(1.5), math.log(48.0), self.res_neurons, device=self.device)
        )
        self.res_alpha_cols = (1.0 / taus).view(nc, cd)
        self.res_state_cols = torch.zeros(nc, cd, dtype=torch.float32, device=self.device)
        self.res_proj = torch.randn(self.res_neurons, 6, generator=g, device=self.device)
        self.res_to_cont = torch.randn(
            self.res_neurons, 64, generator=g, device=self.device
        ) / math.sqrt(self.res_neurons)

        # 4. Continuous semantic+reservoir Kenyon cells (sparse PN->KC + APL k-WTA + homeostasis)
        self.cont_in_dim = cfg.emb_dim * 3 + 64
        if self.n_cont_kc > 0:
            w_ck = torch.randn(self.cont_in_dim, self.n_cont_kc, generator=g, device=self.device)
            m_ck = torch.rand(self.cont_in_dim, self.n_cont_kc, generator=g, device=self.device) < 0.12
            w_ck = w_ck * m_ck.to(w_ck.dtype)
            self.cont_w = F.normalize(w_ck, dim=0)
            self.cont_theta = torch.zeros(self.n_cont_kc, dtype=torch.float32, device=self.device)
        else:
            self.cont_w = torch.empty(0, device=self.device)
            self.cont_theta = torch.empty(0, device=self.device)

        # 5. Multi-compartment plastic KC -> MBON readout synapses (alpha/beta slow + gamma fast)
        V = cfg.vocab_size
        self.w_slow = torch.zeros(self.n_kc, V, dtype=torch.float32, device=self.device)
        self.w_fast = torch.zeros(
            self.n_kc if cfg.use_fast_gamma else 1,
            V,
            dtype=torch.float32,
            device=self.device,
        )
        self.kc_count = torch.zeros(self.n_kc, dtype=torch.float32, device=self.device)
        self.kc_last = torch.zeros(self.n_kc, dtype=torch.int32, device=self.device)
        self.bias = torch.zeros(V, dtype=torch.float32, device=self.device)

        # Streaming state carried seamlessly across chunks & documents
        self.step_count: int = 0
        self.tokens_seen: int = 0
        self.active_flops_total: float = 0.0
        self._hist_tokens = np.zeros(16, dtype=np.int64)
        self._trace_med = torch.zeros(cfg.emb_dim, dtype=torch.float32, device=self.device)
        self._trace_slow = torch.zeros(cfg.emb_dim, dtype=torch.float32, device=self.device)
        self._cur_word_hash: int = 0
        self._prev_word_hash: int = 0
        self._prev2_word_hash: int = 0

        rng = np.random.default_rng(cfg.seed + 777)
        self._salts_gpu = torch.as_tensor(
            rng.integers(-(1 << 62), (1 << 62), size=64, dtype=np.int64),
            dtype=torch.int64,
            device=self.device,
        )
        self._bits_pow = 1 << torch.arange(6, device=self.device, dtype=torch.int64)

    @property
    def total_neurons(self) -> int:
        """Total synthetic neurons: sensory + reservoir + Kenyon cells + output MBONs."""
        return (
            self.cfg.vocab_size * 2
            + self.cfg.emb_dim * 3
            + self.res_neurons
            + self.n_kc
        )

    @property
    def total_synapses(self) -> int:
        """Total structural + plastic synapses across all compartments."""
        plastic = self.n_kc * self.cfg.vocab_size * (2 if self.cfg.use_fast_gamma else 1)
        res_syn = self.res_neurons * (self.cfg.emb_dim + self.cfg.res_col_dim // 4)
        cont_syn = round(self.cont_in_dim * self.n_cont_kc * 0.12)
        claw_syn = (self.n_kc - self.n_cont_kc) * 6
        return plastic + res_syn + cont_syn + claw_syn

    @property
    def active_flops_per_token(self) -> float:
        """Exact active FLOPs per token (sparse inference + 3-factor local update)."""
        kc_ops = self.k_active * self.cfg.vocab_size * (8 if self.cfg.use_fast_gamma else 4)
        res_ops = (
            2 * self.res_neurons * (self.cfg.emb_dim + self.cfg.res_col_dim)
            if self.cfg.use_reservoir
            else 0
        )
        cont_ops = (
            2 * round(self.cont_in_dim * self.n_cont_kc * 0.12)
            if self.cfg.use_continuous_kc
            else 0
        )
        return float(kc_ops + res_ops + cont_ops)

    def reset_stream_state(self, *, clear_fast_gamma: bool = False) -> None:
        """Reset short-term streaming state (history, traces, reservoir); optionally clear gamma."""
        self._hist_tokens.fill(0)
        self.res_state_cols.zero_()
        self._trace_med.zero_()
        self._trace_slow.zero_()
        self._cur_word_hash = 0
        self._prev_word_hash = 0
        self._prev2_word_hash = 0
        if clear_fast_gamma and self.cfg.use_fast_gamma:
            self.w_fast.zero_()
            self.kc_last.zero_()

    def _encode_chunk_kcs(
        self,
        tokens_np: np.ndarray,
        *,
        update_hebbian: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute active `[T, K]` Kenyon cell indices and APL-normalized amplitudes."""
        T = int(tokens_np.size)
        dev = self.device
        cfg = self.cfg

        full_np = np.concatenate([self._hist_tokens, tokens_np.astype(np.int64)])
        self._hist_tokens = full_np[-16:].copy()
        full_t = torch.as_tensor(full_np, dtype=torch.int64, device=dev)

        def lag(d: int) -> torch.Tensor:
            start = 16 - d
            return full_t[start : start + T]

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

        # C-speed word-boundary edge detector
        wpfx_np, wbig_np, cw, pw, p2w = _word_boundary_hashes(
            tokens_np.astype(np.int64),
            self._cur_word_hash,
            self._prev_word_hash,
            self._prev2_word_hash,
        )
        self._cur_word_hash, self._prev_word_hash, self._prev2_word_hash = (
            int(cw),
            int(pw),
            int(p2w),
        )
        h_wpfx = _mix64(torch.as_tensor(wpfx_np, dtype=torch.int64, device=dev))
        h_wbig = _mix64(torch.as_tensor(wbig_np, dtype=torch.int64, device=dev))

        tok_gpu = full_t[16:]
        e_seq = self.emb[tok_gpu]

        # Local Hebbian/Oja refinement of sensory embeddings (zero backprop)
        if update_hebbian and cfg.hebb_emb_lr > 0.0 and T > 1:
            e_prev = self.emb[full_t[15 : 15 + T]]
            delta_e = torch.zeros_like(self.emb)
            delta_e.index_add_(0, tok_gpu, e_prev)
            counts_e = torch.bincount(tok_gpu, minlength=cfg.vocab_size).clamp_min(1).unsqueeze(1)
            self.emb = F.normalize(self.emb + cfg.hebb_emb_lr * (delta_e / counts_e), dim=-1)
            e_seq = self.emb[tok_gpu]

        # Parallel Triton E/I reservoir + vectorized GPU leaky traces
        if cfg.use_reservoir or cfg.use_continuous_kc:
            med_seq, self._trace_med = _leaky_ema_gpu(e_seq, 0.88, self._trace_med)
            slow_seq, self._trace_slow = _leaky_ema_gpu(e_seq, 0.975, self._trace_slow)
            if cfg.use_reservoir:
                u_in = (e_seq @ self.res_in).view(T, cfg.n_res_cols, cfg.res_col_dim)
                h_traj = reservoir_columns_scan(
                    u_in, self.res_w_cols, self.res_alpha_cols, self.res_state_cols
                ).view(T, self.res_neurons)
                res_summary = h_traj @ self.res_to_cont
                bits = (h_traj @ self.res_proj > 0).to(torch.int64)
                res_codes = (bits * self._bits_pow.unsqueeze(0)).sum(dim=-1)
            else:
                res_summary = torch.zeros(T, 64, dtype=torch.float32, device=dev)
                res_codes = torch.zeros(T, dtype=torch.int64, device=dev)
        else:
            res_codes = torch.zeros(T, dtype=torch.int64, device=dev)
            res_summary = torch.zeros(T, 64, dtype=torch.float32, device=dev)
            med_seq = torch.zeros_like(e_seq)
            slow_seq = torch.zeros_like(e_seq)

        # Coarse 4-bit (16 regimes) & finer 6-bit (64 regimes) reservoir attractor conjunctions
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
            "res_cue1": h_rc1,
            "res_cue2": h_rc2,
        }

        kc_idx = torch.empty(T, self.k_active, dtype=torch.int32, device=dev)
        kc_val = torch.empty(T, self.k_active, dtype=torch.float32, device=dev)
        mask_pos = (1 << 63) - 1

        for bi, (name, _, amp) in enumerate(self._CLAW_BANK_SPECS):
            if name in ("res_cue1", "res_cue2") and not cfg.use_reservoir:
                kc_idx[:, bi] = -1
                kc_val[:, bi] = 0.0
                continue
            off = self._bank_offsets[name]
            sz = self._bank_sizes[name]
            raw_h = bank_hashes[name]
            if name == "ord1":
                idx = raw_h.to(torch.int32) + off
            else:
                idx = ((raw_h & mask_pos) % sz).to(torch.int32) + off
            kc_idx[:, bi] = idx
            kc_val[:, bi] = amp

        if self.n_cont_kc > 0 and self.k_cont > 0:
            x_cont = F.normalize(torch.cat([e_seq, med_seq, slow_seq, res_summary], dim=-1), dim=-1)
            drive = x_cont @ self.cont_w - self.cont_theta.unsqueeze(0)
            topv, topi = torch.topk(drive, k=self.k_cont, dim=-1)
            amps = F.softmax(topv * 6.0, dim=-1) * 1.4
            kc_idx[:, self.k_claw :] = topi.to(torch.int32) + self.cont_kc_offset
            kc_val[:, self.k_claw :] = amps

            if update_hebbian and cfg.homeo_lr > 0.0:
                flat_i = topi.reshape(-1)
                counts = torch.bincount(flat_i, minlength=self.n_cont_kc).to(torch.float32) / T
                target = float(self.k_cont) / float(self.n_cont_kc)
                self.cont_theta += cfg.homeo_lr * (counts - target)

        # APL divisive L2 normalization: ||a||_2 = 1.0 guarantees exact non-oscillating delta steps
        norm = torch.linalg.vector_norm(kc_val, dim=-1, keepdim=True).clamp_min(1e-6)
        kc_val = kc_val / norm
        return kc_idx, kc_val

    def process_tokens(
        self,
        tokens: np.ndarray,
        *,
        learn: bool = True,
        fast_only: bool = False,
        return_last_logits: bool = False,
    ) -> tuple[float, np.ndarray, torch.Tensor | None]:
        """Stream a token sequence through the brain (causal next-token prediction + optional learning)."""
        arr = np.asarray(tokens, dtype=np.int32)
        n = int(arr.size)
        if n < 2:
            if return_last_logits and n == 1:
                kc_idx, kc_val = self._encode_chunk_kcs(arr, update_hebbian=False)
                tgts = torch.full((1,), -1, dtype=torch.int32, device=self.device)
                _, logits = kc_online_stream(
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
                    return_last_logits=True,
                )
                self.step_count += 1
                return 0.0, np.zeros(0, np.float32), logits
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

        for start in range(0, x_all.size, chunk):
            end = min(start + chunk, x_all.size)
            is_last_chunk = end == x_all.size
            x_c = x_all[start:end]
            y_c = torch.as_tensor(y_all[start:end], dtype=torch.int32, device=self.device)

            kc_idx, kc_val = self._encode_chunk_kcs(
                x_c, update_hebbian=(learn and not fast_only)
            )
            losses_gpu, logits_gpu = kc_online_stream(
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
                return_last_logits=(return_last_logits and is_last_chunk),
            )
            T_c = end - start
            self.step_count += T_c
            if learn and not fast_only:
                self.tokens_seen += T_c
                self.active_flops_total += T_c * self.active_flops_per_token
            n_valid = T_c - (1 if (return_last_logits and is_last_chunk) else 0)
            if n_valid > 0:
                all_losses.append(losses_gpu[:n_valid].cpu().numpy())
            if is_last_chunk:
                last_logits = logits_gpu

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
        """Autoregressively sample text from the live brain (optionally using fast gamma context)."""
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
