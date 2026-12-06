"""CorticoFly v2: Bidirectional Complementary Learning Systems (RoPE Neocortex + 2.5B Sparse MB).

Upgrades over CorticoFly v1 designed specifically to achieve BOTH lower BPC AND a STEEPER
asymptotic scaling slope `-d(log BPC)/d(log Compute)` than dense Transformers on fresh tokens:
  1. Modernized Neocortex: Rotary Positional Embeddings (RoPE) + QK-Norm + SwiGLU + Flash SDPA
     at `block_size=256`, split at mid-depth `split_layer` to expose `h_mid`.
  2. True Bidirectional Cortico-Hippocampal Co-Training (`train_joint_stream`):
     - Bottom-up (`Lower Cortex -> MB`): `h_mid` + local claws query the `1B-5B`-synapse `int16`
       Mushroom Body in parallel (`kc_gather_parallel`, ~0.08 ms/batch across all 84 SMs).
     - Top-down (`MB -> Upper Cortex`): retrieved memory `softmax(mb_logits)` is projected via
       `W_mem_in` + learned zero-init residual gate directly into `h_mid'` BEFORE Upper Cortex
       attention/SwiGLU—letting Upper Cortex reason over and refine retrieved MB memories!
     - Confidence-Gated Residual Fusion: per-token learned gate `(g_ctx, g_mb)` blends
       `logits_joint = g_ctx * logits_ctx + g_mb * mb_logits` using Neocortex entropy + MB norm.
     - Residual Specialization: AdamW trains Neocortex on `CE(logits_joint, y)` so 100% of dense
       gradient capacity focuses on hard compositional structure while the sparse MB absorbs
       factual/lexical residuals online via fused Triton three-factor dopamine plasticity!
  3. Awake/Sleep Continual Life & Plato's Key Procrustes Memory Transplantation preserved 100%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learn2fly.synth_brain.brain import _mix64, _word_and_entity_hashes
from learn2fly.synth_brain.gpt_baseline import _RMSNorm
from learn2fly.synth_brain.triton_kernels import kc_gather_parallel, kc_online_stream


@dataclass(frozen=True)
class CorticoFlyConfig:
    """Configuration for `CorticoFly` v2 (bidirectional Neocortex + Semantic Mushroom Body)."""

    vocab_size: int = 256
    # Modernized Neocortex (RoPE + QK-Norm + SwiGLU + top-down memory injection)
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    split_layer: int = 3  # mid-depth Plato's Key tap (50% depth)
    dropout: float = 0.0
    cortex_lr: float = 1.2e-3
    cortex_batch_size: int = 32
    use_rope: bool = True
    use_qk_norm: bool = True
    # Bidirectional v2 architectural switches (verified by Stage A lab ablations A1-A11!)
    use_topdown_injection: bool = True
    use_confidence_gate: bool = False
    aux_ctx_loss_weight: float = 0.35  # keeps Neocortex & h_mid sharp while co-training joint residual!
    # Semantic Product-FlyHash Mushroom Body (driven directly by Neocortex `h_mid`!)
    n_fly_coarse: int = 12   # 12 trees x 2^10 (1,024) KCs
    n_fly_med: int = 12      # 12 trees x 2^13 (8,192) KCs
    n_fly_sharp: int = 12    # 12 trees x 2^15 (32,768) KCs
    # Spatiotemporal + CA3 entity claw scale (25x ~ 3.69M claw KCs -> ~4.19M total KCs, ~2.15B int16 syn)
    claw_scale: float = 25.0
    use_int16: bool = True
    # Three-factor dopamine plasticity (residual learning on top of Neocortex logits!)
    lr_slow: float = 1.55
    lr_fast: float = 2.60
    lr_bias: float = 0.025
    gamma_fast: float = 0.9995
    consol_alpha: float = 0.025
    consol_power: float = 0.45
    surprise_gain: float = 0.35
    w_clip: float = 10.0
    seed: int = 42


def _precompute_rope(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(cos, sin)` tables for Rotary Positional Embeddings `[1, 1, T, head_dim//2]`."""
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    return freqs.cos().view(1, 1, seq_len, half), freqs.sin().view(1, 1, seq_len, half)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to `[B, H, T, D]` tensor."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos[:, :, : x.shape[2], :].to(x.dtype)
    s = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class _ModernBlock(nn.Module):
    """RoPE + QK-Norm + SwiGLU + Flash SDPA Transformer block."""

    def __init__(self, cfg: CorticoFlyConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.use_rope = cfg.use_rope
        self.use_qk_norm = cfg.use_qk_norm
        self.ln1 = _RMSNorm(cfg.n_embd)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        if cfg.use_qk_norm:
            self.q_norm = _RMSNorm(self.head_dim)
            self.k_norm = _RMSNorm(self.head_dim)
        self.ln2 = _RMSNorm(cfg.n_embd)
        hidden = ((int(cfg.n_embd * 8 / 3) + 63) // 64) * 64
        self.w12 = nn.Linear(cfg.n_embd, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = cfg.dropout

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.use_rope and cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        h1, h2 = self.w12(self.ln2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(h1) * h2)
        return x


class CompactNeocortex(nn.Module):
    """Split-depth RoPE+QK-Norm Neocortex with top-down hippocampal injection & confidence gate."""

    def __init__(self, cfg: CorticoFlyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = None if cfg.use_rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.lower = nn.ModuleList([_ModernBlock(cfg) for _ in range(cfg.split_layer)])
        self.upper = nn.ModuleList(
            [_ModernBlock(cfg) for _ in range(cfg.n_layer - cfg.split_layer)]
        )
        self.mid_norm = _RMSNorm(cfg.n_embd)
        self.ln_f = _RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        # Top-down hippocampal memory injection (MB retrieved distribution -> Upper Cortex!)
        self.use_topdown = cfg.use_topdown_injection
        if cfg.use_topdown_injection:
            self.mem_in = nn.Linear(cfg.vocab_size + 1, cfg.n_embd, bias=False)
            self.mem_norm = _RMSNorm(cfg.n_embd)
            # Zero-initialized residual gate so training starts identically to clean Neocortex
            self.mem_gate = nn.Parameter(torch.zeros(cfg.n_embd))

        # Per-token confidence / entropy gate blending Neocortex vs Mushroom Body logits
        self.use_gate = cfg.use_confidence_gate
        if cfg.use_confidence_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(cfg.n_embd + 2, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.zeros_(self.gate_net[-1].bias)

        self.apply(self._init_weights)
        if cfg.use_confidence_gate:
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.zeros_(self.gate_net[-1].bias)
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _get_rope(self, T: int, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.cfg.use_rope:
            return None, None
        if self._rope_cache is None or self._rope_cache[0].shape[2] < T or self._rope_cache[0].device != device:
            self._rope_cache = _precompute_rope(max(T, self.cfg.block_size), self.cfg.n_embd // self.cfg.n_head, device)
        return self._rope_cache

    def forward_lower(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Lower Cortex -> `(x_mid_raw, h_mid_normed)`."""
        _, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        cos, sin = self._get_rope(T, idx.device)
        for blk in self.lower:
            x = blk(x, cos, sin)
        return x, self.mid_norm(x)

    def forward_upper(
        self,
        x_mid: torch.Tensor,
        mb_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run Upper Cortex with optional top-down MB injection & confidence gate.

        Returns `(logits_ctx, logits_joint, optional_g_mb_scale)`.
        """
        _, T, _ = x_mid.shape
        cos, sin = self._get_rope(T, x_mid.device)
        x = x_mid
        mb_conf: torch.Tensor | None = None

        if mb_logits is not None and self.use_topdown:
            mb_f = mb_logits.float()
            mb_probs = F.softmax(mb_f, dim=-1)
            # Scalar memory strength (L2 norm of MB logits / 10) tells cortex how strong the hit is
            mb_conf = torch.linalg.vector_norm(mb_f, dim=-1, keepdim=True) * 0.1
            mem_feat = torch.cat([mb_probs, mb_conf], dim=-1).to(x.dtype)
            m_vec = self.mem_norm(self.mem_in(mem_feat))
            x = x + self.mem_gate.to(x.dtype) * m_vec

        for blk in self.upper:
            x = blk(x, cos, sin)
        h_top = self.ln_f(x)
        logits_ctx = self.head(h_top)

        if mb_logits is None:
            return logits_ctx, logits_ctx, None

        if self.use_gate:
            ctx_f = logits_ctx.detach().float()
            p_ctx = F.softmax(ctx_f, dim=-1)
            ent_ctx = -(p_ctx * torch.log(p_ctx.clamp_min(1e-7))).sum(dim=-1, keepdim=True) / 5.5
            if mb_conf is None:
                mb_conf = torch.linalg.vector_norm(mb_logits.float(), dim=-1, keepdim=True) * 0.1
            g_in = torch.cat([h_top.detach().float(), ent_ctx, mb_conf], dim=-1).to(h_top.dtype)
            raw_g = self.gate_net(g_in).float()
            # Centered smoothly around (1.0, 1.0) in [0.25, 2.25]
            g_ctx = 0.25 + 1.50 * torch.sigmoid(raw_g[..., 0:1])
            g_mb = 0.25 + 1.50 * torch.sigmoid(raw_g[..., 1:2])
            logits_joint = g_ctx * logits_ctx.float() + g_mb * mb_logits.float()
            return logits_ctx, logits_joint, g_mb

        logits_joint = logits_ctx.float() + mb_logits.float()
        return logits_ctx, logits_joint, None

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Standard cortex-only forward `(logits, h_mid, optional_loss)`."""
        x_mid, h_mid = self.forward_lower(idx)
        logits, _, _ = self.forward_upper(x_mid, mb_logits=None)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, h_mid, loss


class CorticoFly:
    """CorticoFly v2: Bidirectional Complementary Learning Systems hybrid."""

    _CLAW_SPECS: tuple[tuple[str, int, float], ...] = (
        ("ord2", 8_192, 0.35),
        ("ord3", 12_288, 0.55),
        ("ord4", 16_384, 0.72),
        ("ord5", 16_384, 0.85),
        ("ord6", 16_384, 0.95),
        ("ord8", 16_384, 1.05),
        ("ord10", 12_288, 1.12),
        ("ord12", 8_192, 1.18),
        ("word_pfx", 8_192, 0.85),
        ("word_big", 8_192, 0.95),
        ("ca3_ent1", 8_192, 1.75),
        ("ca3_ent2", 8_192, 1.90),
        ("ca3_ent3", 8_192, 1.75),
    )

    def __init__(
        self,
        cfg: CorticoFlyConfig,
        *,
        device: str | torch.device = "cuda",
        use_claw_banks: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.use_claw_banks = use_claw_banks

        # 1. Modernized Split-Depth Neocortex
        self.cortex = CompactNeocortex(cfg).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.cortex.parameters(),
            lr=cfg.cortex_lr,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            fused=(self.device.type == "cuda"),
        )
        self._cortex_params = sum(p.numel() for p in self.cortex.parameters())
        self._cortex_train_flops_tok = float(
            6 * self._cortex_params + 12 * cfg.n_layer * cfg.n_embd * cfg.block_size
        )
        self._cortex_infer_flops_tok = self._cortex_train_flops_tok / 3.0

        # 2. Multi-Resolution Semantic Product-FlyHash Projection Matrices
        g = torch.Generator(device=self.device).manual_seed(cfg.seed + 1337)
        d = cfg.n_embd
        self.fly_bits_coarse = 10
        self.fly_bits_med = 13
        self.fly_bits_sharp = 15

        self.fly_specs: list[tuple[str, int, int, float]] = []
        for i in range(cfg.n_fly_coarse):
            self.fly_specs.append((f"fly_c{i}", self.fly_bits_coarse, 1 << self.fly_bits_coarse, 0.50))
        for i in range(cfg.n_fly_med):
            self.fly_specs.append((f"fly_m{i}", self.fly_bits_med, 1 << self.fly_bits_med, 0.78))
        for i in range(cfg.n_fly_sharp):
            self.fly_specs.append((f"fly_s{i}", self.fly_bits_sharp, 1 << self.fly_bits_sharp, 1.05))

        self.total_fly_bits = sum(b for _, b, _, _ in self.fly_specs)
        proj = torch.randn(d, self.total_fly_bits, generator=g, device=self.device)
        self.fly_proj = F.normalize(proj, dim=0)
        self.h_mid_mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        self._h_mid_mean_ready = False

        # 3. Mushroom Body KC address space
        cursor = 0
        self._fly_offsets: list[int] = []
        for _, _, sz, _ in self.fly_specs:
            self._fly_offsets.append(cursor)
            cursor += sz
        self.n_semantic_kc = cursor

        self._claw_offsets: dict[str, int] = {}
        self._claw_sizes: dict[str, int] = {}
        if use_claw_banks:
            for name, base_n, _ in self._CLAW_SPECS:
                sz = max(256, round(base_n * cfg.claw_scale))
                self._claw_offsets[name] = cursor
                self._claw_sizes[name] = sz
                cursor += sz
        self.n_kc = cursor

        self.k_fly = len(self.fly_specs)
        self.k_claw = len(self._CLAW_SPECS) if use_claw_banks else 0
        self.k_active = self.k_fly + self.k_claw

        # 4. Multi-Compartment Plastic Mushroom Body Synapses
        V = cfg.vocab_size
        syn_dtype = torch.int16 if cfg.use_int16 else torch.float32
        self.w_slow = torch.zeros(self.n_kc, V, dtype=syn_dtype, device=self.device)
        self.w_fast = torch.zeros(self.n_kc, V, dtype=syn_dtype, device=self.device)
        self.kc_count = torch.zeros(self.n_kc, dtype=torch.float32, device=self.device)
        self.kc_last = torch.zeros(self.n_kc, dtype=torch.int32, device=self.device)
        self.mb_bias = torch.zeros(V, dtype=torch.float32, device=self.device)

        self._pow_c = 1 << torch.arange(self.fly_bits_coarse, device=self.device, dtype=torch.int32)
        self._pow_m = 1 << torch.arange(self.fly_bits_med, device=self.device, dtype=torch.int32)
        self._pow_s = 1 << torch.arange(self.fly_bits_sharp, device=self.device, dtype=torch.int32)
        rng = np.random.default_rng(cfg.seed + 777)
        self._salts_gpu = torch.as_tensor(
            rng.integers(-(1 << 62), (1 << 62), size=32, dtype=np.int64),
            dtype=torch.int64,
            device=self.device,
        )

        # Accounting & streaming state
        self.step_count: int = 0
        self.cortex_tokens_seen: int = 0
        self.mb_tokens_seen: int = 0
        self.flops_total: float = 0.0
        self._init_stream_buffers(1)

    def _init_stream_buffers(self, n_streams: int) -> None:
        self._n_streams = n_streams
        self._hist_tokens = np.zeros((n_streams, 16), dtype=np.int64)
        self._ws = [[0, 0, 0, 0, 0, 0, 1] for _ in range(n_streams)]

    @property
    def cortex_params(self) -> int:
        return self._cortex_params

    @property
    def mb_synapses(self) -> int:
        return self.n_kc * self.cfg.vocab_size * 2

    @property
    def mb_active_flops_tok(self) -> float:
        fly_ops = 2 * self.cfg.n_embd * self.total_fly_bits
        kc_ops = self.k_active * self.cfg.vocab_size * 10  # gather + online residual update
        return float(fly_ops + kc_ops)

    def reset_stream_state(self, *, clear_fast_gamma: bool = False, n_streams: int = 1) -> None:
        self._init_stream_buffers(n_streams)
        if clear_fast_gamma:
            self.w_fast.zero_()
            self.kc_last.zero_()

    # ------------------------------------------------------------------
    # KC Encoding (Product-FlyHash on `h_mid` + Spatiotemporal & CA3 Claws)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode_kcs_from_hmid(
        self,
        tokens_2d: np.ndarray,
        h_mid: torch.Tensor,  # [B, T, d]
        *,
        update_hmid_ema: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_mid.shape
        if self._n_streams != B:
            self._init_stream_buffers(B)
        dev = self.device
        cfg = self.cfg

        if update_hmid_ema:
            batch_mu = h_mid.float().reshape(-1, cfg.n_embd).mean(dim=0)
            if not self._h_mid_mean_ready:
                self.h_mid_mean.copy_(batch_mu)
                self._h_mid_mean_ready = True
            else:
                self.h_mid_mean.mul_(0.98).add_(batch_mu, alpha=0.02)

        kc_idx = torch.empty(B, T, self.k_active, dtype=torch.int32, device=dev)
        kc_val = torch.empty(B, T, self.k_active, dtype=torch.float32, device=dev)

        h_f = h_mid.float()
        h_centered = h_f - self.h_mid_mean.view(1, 1, -1) if self._h_mid_mean_ready else h_f
        proj_all = (h_centered @ self.fly_proj > 0).to(torch.int32)

        bit_cur = 0
        slot = 0
        for n_trees, n_bits, pow_vec in (
            (cfg.n_fly_coarse, self.fly_bits_coarse, self._pow_c),
            (cfg.n_fly_med, self.fly_bits_med, self._pow_m),
            (cfg.n_fly_sharp, self.fly_bits_sharp, self._pow_s),
        ):
            if n_trees <= 0:
                continue
            chunk_bits = proj_all[:, :, bit_cur : bit_cur + n_trees * n_bits].view(
                B, T, n_trees, n_bits
            )
            codes = (chunk_bits * pow_vec.view(1, 1, 1, n_bits)).sum(dim=-1)
            for ti in range(n_trees):
                kc_idx[:, :, slot] = codes[:, :, ti] + self._fly_offsets[slot]
                kc_val[:, :, slot] = self.fly_specs[slot][3]
                slot += 1
            bit_cur += n_trees * n_bits

        if self.use_claw_banks:
            full_np = np.concatenate([self._hist_tokens, tokens_2d.astype(np.int64)], axis=1)
            self._hist_tokens = full_np[:, -16:].copy()
            full_t = torch.as_tensor(full_np, dtype=torch.int64, device=dev)

            def lag(d_lag: int) -> torch.Tensor:
                s0 = 16 - d_lag
                return full_t[:, s0 : s0 + T]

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
                wpfx_np[bi], wbig_np[bi], ec1_np[bi], ec2_np[bi], ec3_np[bi] = w1, w2, e1, e2, e3

            claw_hashes = {
                "ord2": h2,
                "ord3": h3,
                "ord4": h4,
                "ord5": h5,
                "ord6": h6,
                "ord8": h8,
                "ord10": h10,
                "ord12": h12,
                "word_pfx": _mix64(torch.as_tensor(wpfx_np, dtype=torch.int64, device=dev)),
                "word_big": _mix64(torch.as_tensor(wbig_np, dtype=torch.int64, device=dev)),
                "ca3_ent1": _mix64(torch.as_tensor(ec1_np, dtype=torch.int64, device=dev)),
                "ca3_ent2": _mix64(torch.as_tensor(ec2_np, dtype=torch.int64, device=dev)),
                "ca3_ent3": _mix64(torch.as_tensor(ec3_np, dtype=torch.int64, device=dev)),
            }
            mask_pos = (1 << 63) - 1
            for name, _, amp in self._CLAW_SPECS:
                off = self._claw_offsets[name]
                sz = self._claw_sizes[name]
                kc_idx[:, :, slot] = ((claw_hashes[name] & mask_pos) % sz).to(torch.int32) + off
                kc_val[:, :, slot] = amp
                slot += 1

        norm = torch.linalg.vector_norm(kc_val, dim=-1, keepdim=True).clamp_min(1e-6)
        kc_val = kc_val / norm
        return kc_idx, kc_val

    # ------------------------------------------------------------------
    # Phase A: Bidirectional Joint Co-Training (Neocortex + Mushroom Body Together!)
    # ------------------------------------------------------------------

    def train_joint_stream(
        self,
        tokens: np.ndarray,
        *,
        total_schedule_tokens: int | None = None,
        warmup_steps: int = 80,
        use_fast_in_train: bool = True,
        step_counter: list[int] | None = None,
    ) -> float:
        """True bidirectional joint co-training over contiguous parallel streams (1-epoch fresh!).

        Every `[B, block_size]` batch executes:
          1. Lower Cortex -> `h_mid`
          2. Parallel Triton Mushroom Body query (`kc_gather_parallel`, ~0.08 ms) -> `mb_logits`
          3. Upper Cortex WITH top-down `mb_logits` injection & confidence gate -> `logits_joint`
          4. AdamW step on Neocortex minimizing `CE(logits_joint, y)` (residual specialization!)
          5. Online multi-stream Triton MB update on exact joint residual `y - p_joint`!
        """
        self.cortex.train()
        arr = np.asarray(tokens, dtype=np.int32)
        B = self.cfg.cortex_batch_size
        bs = self.cfg.block_size
        seg_len = arr.size // B
        n_chunks = (seg_len - 1) // bs
        if n_chunks <= 0:
            return 0.0

        streams_np = arr[: B * seg_len].reshape(B, seg_len)
        streams_t = torch.as_tensor(streams_np, dtype=torch.long, device=self.device)
        if self._n_streams != B:
            self.reset_stream_state(clear_fast_gamma=False, n_streams=B)

        tot_tok = arr.size if total_schedule_tokens is None else total_schedule_tokens
        total_steps = max(1, tot_tok // (B * bs))
        s_box = [0] if step_counter is None else step_counter
        last_loss_t: torch.Tensor | None = None

        for ci in range(n_chunks):
            s_box[0] += 1
            step = s_box[0]
            if step <= warmup_steps:
                lr_cur = self.cfg.cortex_lr * (step / warmup_steps)
            else:
                prog = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
                lr_cur = self.cfg.cortex_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_cur

            p0 = ci * bs
            x_np = streams_np[:, p0 : p0 + bs]
            x_t = streams_t[:, p0 : p0 + bs]
            y_t = streams_t[:, p0 + 1 : p0 + bs + 1]

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_mid, h_mid = self.cortex.forward_lower(x_t)

            # Query Mushroom Body in parallel across all B*T tokens (~0.08 ms!)
            kc_idx, kc_val = self._encode_kcs_from_hmid(x_np, h_mid.detach(), update_hmid_ema=True)
            mb_logits = kc_gather_parallel(
                kc_idx,
                kc_val,
                self.w_slow,
                self.w_fast,
                self.kc_last,
                self.mb_bias,
                cur_step=self.step_count,
                gamma_fast=self.cfg.gamma_fast,
                w_clip=self.cfg.w_clip,
                use_fast=use_fast_in_train,
            )

            # Upper Cortex sees top-down MB memory & computes dual-objective loss (joint + aux ctx)!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_ctx, logits_joint, g_mb = self.cortex.forward_upper(x_mid, mb_logits=mb_logits)
                w_aux = self.cfg.aux_ctx_loss_weight
                if w_aux >= 1.0:
                    loss = F.cross_entropy(logits_ctx.reshape(-1, logits_ctx.size(-1)), y_t.reshape(-1))
                elif w_aux > 0.0:
                    loss_joint = F.cross_entropy(
                        logits_joint.reshape(-1, logits_joint.size(-1)), y_t.reshape(-1)
                    )
                    loss_ctx = F.cross_entropy(
                        logits_ctx.reshape(-1, logits_ctx.size(-1)), y_t.reshape(-1)
                    )
                    loss = (1.0 - w_aux) * loss_joint + w_aux * loss_ctx
                else:
                    loss = F.cross_entropy(
                        logits_joint.reshape(-1, logits_joint.size(-1)), y_t.reshape(-1)
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.cortex.parameters(), 1.0)
            self.optimizer.step()

            # Simultaneous online Mushroom Body update on the EXACT joint residual!
            with torch.no_grad():
                if g_mb is not None:
                    # Pass effective cortex residual logits scaled to MB frame
                    ctx_eff = (logits_joint.detach().float() - g_mb.detach().float() * mb_logits) / g_mb.detach().float().clamp_min(0.25)
                else:
                    ctx_eff = logits_ctx.detach().float()
                kc_online_stream(
                    kc_idx,
                    kc_val,
                    y_t.to(torch.int32),
                    self.w_slow,
                    self.w_fast,
                    self.kc_count,
                    self.kc_last,
                    self.mb_bias,
                    step_offset=self.step_count,
                    lr_slow=self.cfg.lr_slow,
                    lr_fast=self.cfg.lr_fast,
                    lr_bias=self.cfg.lr_bias,
                    gamma_fast=self.cfg.gamma_fast,
                    consol_alpha=self.cfg.consol_alpha,
                    consol_power=self.cfg.consol_power,
                    surprise_gain=self.cfg.surprise_gain,
                    w_decay=0.0,
                    w_clip=self.cfg.w_clip,
                    do_learn=True,
                    use_fast=use_fast_in_train,
                    update_fast_only=False,
                    extra_logits=ctx_eff,
                    return_delta=False,
                    return_last_logits=False,
                )

            n_tok = B * bs
            self.step_count += bs
            self.cortex_tokens_seen += n_tok
            self.mb_tokens_seen += n_tok
            self.flops_total += n_tok * (self._cortex_train_flops_tok + self.mb_active_flops_tok)
            last_loss_t = loss.detach()

        return float(last_loss_t.item()) if last_loss_t is not None else 0.0

    # ------------------------------------------------------------------
    # Phase B: Decoupled Neocortex Training & Awake Online Streaming (for Continual/Transplant)
    # ------------------------------------------------------------------

    def train_cortex(
        self,
        tokens: np.ndarray,
        *,
        epochs: int = 1,
        shuffle: bool = True,
        lr_scale: float = 1.0,
        seed: int = 0,
    ) -> float:
        """Train Neocortex alone (for decoupled v1 comparisons, arithmetic, and Plato's Key)."""
        self.cortex.train()
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.cfg.cortex_lr * lr_scale

        arr = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        bs = self.cfg.block_size
        n_blocks = (arr.numel() - 1) // bs
        if n_blocks <= 0:
            return 0.0

        starts = torch.arange(0, n_blocks * bs, bs, device=self.device)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        batch_sz = min(self.cfg.cortex_batch_size, max(1, n_blocks))
        last_loss_t: torch.Tensor | None = None

        for _ in range(epochs):
            order = (
                starts[torch.randperm(n_blocks, generator=rng, device=self.device)]
                if shuffle
                else starts
            )
            for i in range(0, n_blocks, batch_sz):
                b_starts = order[i : i + batch_sz]
                idx_mat = b_starts.unsqueeze(1) + torch.arange(bs + 1, device=self.device).unsqueeze(0)
                chunk = arr[idx_mat]
                x, y = chunk[:, :-1], chunk[:, 1:]
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, _, loss = self.cortex(x, y)
                assert loss is not None
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.cortex.parameters(), 1.0)
                self.optimizer.step()
                n_tok = int(x.numel())
                self.cortex_tokens_seen += n_tok
                self.flops_total += n_tok * self._cortex_train_flops_tok
                last_loss_t = loss.detach()

        self.calibrate_h_mid_center(tokens[: min(len(tokens), 16_384)])
        return float(last_loss_t.item()) if last_loss_t is not None else 0.0

    @torch.no_grad()
    def calibrate_h_mid_center(self, tokens: np.ndarray) -> torch.Tensor:
        _, h_mid = self._run_lower_chunks(tokens.reshape(1, -1))
        self.h_mid_mean = h_mid.reshape(-1, self.cfg.n_embd).mean(dim=0)
        self._h_mid_mean_ready = True
        return self.h_mid_mean

    @torch.no_grad()
    def _run_lower_chunks(self, tokens_2d: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Lower Cortex over `[B, T]` in 50%-overlapping windows -> `(x_mid, h_mid)`."""
        self.cortex.eval()
        B, T = tokens_2d.shape
        bs = self.cfg.block_size
        d = self.cfg.n_embd
        dev = self.device

        out_xmid = torch.empty(B, T, d, dtype=torch.float32, device=dev)
        out_hmid = torch.empty(B, T, d, dtype=torch.float32, device=dev)
        tok_t = torch.as_tensor(tokens_2d, dtype=torch.long, device=dev)

        stride = max(1, bs // 2)
        pos = 0
        while pos < T:
            win_end = min(pos + bs, T)
            win_start = max(0, win_end - bs)
            x_win = tok_t[:, win_start:win_end]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xm, hm = self.cortex.forward_lower(x_win)
            keep_from = pos - win_start
            out_xmid[:, pos:win_end, :] = xm[:, keep_from:, :].float()
            out_hmid[:, pos:win_end, :] = hm[:, keep_from:, :].float()
            if win_end == T:
                break
            pos = win_end if (win_end - pos) < stride else pos + stride
        return out_xmid, out_hmid

    @torch.no_grad()
    def _run_upper_chunks(
        self, x_mid: torch.Tensor, mb_logits: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Upper Cortex over `[B, T, d]` in 50%-overlapping windows -> `(logits_ctx, logits_joint)`."""
        self.cortex.eval()
        B, T, _ = x_mid.shape
        bs = self.cfg.block_size
        V = self.cfg.vocab_size
        dev = self.device

        out_ctx = torch.empty(B, T, V, dtype=torch.float32, device=dev)
        out_joint = torch.empty(B, T, V, dtype=torch.float32, device=dev)

        stride = max(1, bs // 2)
        pos = 0
        while pos < T:
            win_end = min(pos + bs, T)
            win_start = max(0, win_end - bs)
            xm_w = x_mid[:, win_start:win_end, :]
            mb_w = mb_logits[:, win_start:win_end, :] if mb_logits is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lc, lj, _ = self.cortex.forward_upper(xm_w, mb_logits=mb_w)
            keep_from = pos - win_start
            out_ctx[:, pos:win_end, :] = lc[:, keep_from:, :].float()
            out_joint[:, pos:win_end, :] = lj[:, keep_from:, :].float()
            if win_end == T:
                break
            pos = win_end if (win_end - pos) < stride else pos + stride
        return out_ctx, out_joint

    @torch.no_grad()
    def awake_stream_parallel(
        self,
        tokens: np.ndarray,
        *,
        n_streams: int = 32,
        chunk_per_stream: int = 512,
        learn: bool = True,
    ) -> float:
        """Awake online learning: Neocortex frozen (zero forgetting), Mushroom Body learns residual!"""
        arr = np.asarray(tokens, dtype=np.int32)
        B = max(1, min(n_streams, arr.size // 256))
        seg_len = arr.size // B
        streams = arr[: B * seg_len].reshape(B, seg_len)
        self.reset_stream_state(clear_fast_gamma=True, n_streams=B)

        total_nll = 0.0
        total_tok = 0
        T_total = seg_len - 1
        for start in range(0, T_total, chunk_per_stream):
            end = min(start + chunk_per_stream, T_total)
            x_c = streams[:, start:end]
            y_c = torch.as_tensor(streams[:, start + 1 : end + 1], dtype=torch.int32, device=self.device)
            x_mid, h_mid = self._run_lower_chunks(x_c)
            kc_idx, kc_val = self._encode_kcs_from_hmid(x_c, h_mid)
            mb_pre = kc_gather_parallel(
                kc_idx,
                kc_val,
                self.w_slow,
                self.w_fast,
                self.kc_last,
                self.mb_bias,
                cur_step=self.step_count,
                gamma_fast=self.cfg.gamma_fast,
                w_clip=self.cfg.w_clip,
                use_fast=True,
            )
            _, logits_joint_pre = self._run_upper_chunks(x_mid, mb_pre)
            ctx_eff = logits_joint_pre - mb_pre
            losses_gpu, _, _ = kc_online_stream(
                kc_idx,
                kc_val,
                y_c,
                self.w_slow,
                self.w_fast,
                self.kc_count,
                self.kc_last,
                self.mb_bias,
                step_offset=self.step_count,
                lr_slow=self.cfg.lr_slow,
                lr_fast=self.cfg.lr_fast,
                lr_bias=self.cfg.lr_bias,
                gamma_fast=self.cfg.gamma_fast,
                consol_alpha=self.cfg.consol_alpha,
                consol_power=self.cfg.consol_power,
                surprise_gain=self.cfg.surprise_gain,
                w_decay=0.0,
                w_clip=self.cfg.w_clip,
                do_learn=learn,
                use_fast=True,
                update_fast_only=False,
                extra_logits=ctx_eff,
                return_delta=False,
                return_last_logits=False,
            )
            T_c = end - start
            n_tok = B * T_c
            self.step_count += T_c
            if learn:
                self.mb_tokens_seen += n_tok
                self.flops_total += n_tok * (self._cortex_infer_flops_tok + self.mb_active_flops_tok)
            total_nll += float(losses_gpu.sum().item())
            total_tok += n_tok

        self.reset_stream_state(clear_fast_gamma=True, n_streams=1)
        return total_nll / max(total_tok, 1)

    @torch.no_grad()
    def eval_or_adapt(
        self,
        tokens: np.ndarray,
        *,
        learn: bool = False,
        fast_only: bool = False,
        cortex_only: bool = False,
        chunk_size: int = 2048,
    ) -> float:
        """Evaluate (or 1-shot fast-gamma adapt) cleanly with full v2 top-down injection & gate."""
        arr = np.asarray(tokens, dtype=np.int32)
        if arr.size < 2:
            return 0.0
        x_all = arr[:-1]
        y_all = arr[1:]
        total_nll = 0.0
        total_tok = 0

        for start in range(0, x_all.size, chunk_size):
            end = min(start + chunk_size, x_all.size)
            x_c = x_all[start:end].reshape(1, -1)
            y_c = torch.as_tensor(y_all[start:end], dtype=torch.long, device=self.device)
            x_mid, h_mid = self._run_lower_chunks(x_c)

            if cortex_only:
                lc, _ = self._run_upper_chunks(x_mid, mb_logits=None)
                total_nll += float(F.cross_entropy(lc[0], y_c, reduction="sum").item())
                total_tok += end - start
                continue

            kc_idx, kc_val = self._encode_kcs_from_hmid(x_c, h_mid)
            if not learn:
                mb_lg = kc_gather_parallel(
                    kc_idx,
                    kc_val,
                    self.w_slow,
                    self.w_fast,
                    self.kc_last,
                    self.mb_bias,
                    cur_step=self.step_count,
                    gamma_fast=self.cfg.gamma_fast,
                    w_clip=self.cfg.w_clip,
                    use_fast=True,
                )
                _, lj = self._run_upper_chunks(x_mid, mb_lg)
                total_nll += float(F.cross_entropy(lj[0], y_c, reduction="sum").item())
                total_tok += end - start
                self.step_count += end - start
            else:
                # Causal online test-time fast-gamma adaptation (or slow+fast)
                # Use bs//2 sub-chunks with full causal left-context overlap in Upper Cortex
                # (matching frozen eval & NanoGPT so live eval has zero cold-start boundaries).
                bs = self.cfg.block_size
                sub_sz = max(1, bs // 2)
                n_sub = end - start
                mb_buf = torch.empty(1, n_sub, self.cfg.vocab_size, dtype=torch.float32, device=self.device)
                self.cortex.eval()
                for s0 in range(0, n_sub, sub_sz):
                    s1 = min(s0 + sub_sz, n_sub)
                    k_i = kc_idx[:, s0:s1, :]
                    k_v = kc_val[:, s0:s1, :]
                    mb_pre = kc_gather_parallel(
                        k_i,
                        k_v,
                        self.w_slow,
                        self.w_fast,
                        self.kc_last,
                        self.mb_bias,
                        cur_step=self.step_count,
                        gamma_fast=self.cfg.gamma_fast,
                        w_clip=self.cfg.w_clip,
                        use_fast=True,
                    )
                    mb_buf[:, s0:s1, :] = mb_pre
                    win_start = max(0, s1 - bs)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, lj_w, _ = self.cortex.forward_upper(
                            x_mid[:, win_start:s1, :],
                            mb_logits=mb_buf[:, win_start:s1, :],
                        )
                    keep_from = s0 - win_start
                    lj_pre = lj_w[:, keep_from:, :].float()
                    ctx_eff = lj_pre - mb_pre
                    losses_gpu, _, _ = kc_online_stream(
                        k_i,
                        k_v,
                        y_c[s0:s1].to(torch.int32).unsqueeze(0),
                        self.w_slow,
                        self.w_fast,
                        self.kc_count,
                        self.kc_last,
                        self.mb_bias,
                        step_offset=self.step_count,
                        lr_slow=self.cfg.lr_slow,
                        lr_fast=self.cfg.lr_fast,
                        lr_bias=self.cfg.lr_bias,
                        gamma_fast=self.cfg.gamma_fast,
                        consol_alpha=self.cfg.consol_alpha,
                        consol_power=self.cfg.consol_power,
                        surprise_gain=self.cfg.surprise_gain,
                        w_decay=0.0,
                        w_clip=self.cfg.w_clip,
                        do_learn=True,
                        use_fast=True,
                        update_fast_only=fast_only,
                        extra_logits=ctx_eff,
                        return_delta=False,
                        return_last_logits=False,
                    )
                    total_nll += float(losses_gpu.sum().item())
                    total_tok += s1 - s0
                    self.step_count += s1 - s0
        return total_nll / max(total_tok, 1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int = 200,
        *,
        temperature: float = 0.68,
        top_k: int = 24,
        online_gamma: bool = True,
        seed: int = 0,
    ) -> np.ndarray:
        """Autoregressively sample using bidirectional Neocortex + Mushroom Body."""
        rng = torch.Generator(device=self.device).manual_seed(seed)
        arr = np.asarray(prompt_ids, dtype=np.int32)
        out = [int(x) for x in arr]
        bs = self.cfg.block_size

        # Prime stream state (and optionally fast gamma) on prompt
        if arr.size > 1:
            self.eval_or_adapt(arr, learn=online_gamma, fast_only=True)
        else:
            self._encode_kcs_from_hmid(arr.reshape(1, 1), self._run_lower_chunks(arr.reshape(1, 1))[1])

        self.cortex.eval()
        for _ in range(max_new_tokens):
            ctx_win = torch.as_tensor(out[-bs:], dtype=torch.long, device=self.device).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_mid, h_mid = self.cortex.forward_lower(ctx_win)
            # Compute MB logits for the window so Upper Cortex sees top-down memory!
            # Use last token's streaming state cleanly for claw hashes
            win_np = np.asarray(out[-bs:], dtype=np.int32).reshape(1, -1)
            saved_h = self._hist_tokens.copy()
            saved_ws = [row[:] for row in self._ws]
            self._init_stream_buffers(1)
            kc_i, kc_v = self._encode_kcs_from_hmid(win_np, h_mid.float())
            self._hist_tokens = saved_h
            self._ws = saved_ws

            mb_lg = kc_gather_parallel(
                kc_i,
                kc_v,
                self.w_slow,
                self.w_fast,
                self.kc_last,
                self.mb_bias,
                cur_step=self.step_count,
                gamma_fast=self.cfg.gamma_fast,
                w_clip=self.cfg.w_clip,
                use_fast=True,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, lj, _ = self.cortex.forward_upper(x_mid, mb_logits=mb_lg)
            logits = lj[0, -1].float()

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
            self.step_count += 1

        return np.asarray(out, dtype=np.int32)

    @staticmethod
    @torch.no_grad()
    def transplant_mushroom_body(
        donor: CorticoFly,
        recipient: CorticoFly,
        alignment_tokens: np.ndarray,
        *,
        use_rotation: bool = True,
    ) -> dict[str, float]:
        """Plato's Key closed-form Procrustes transplant of `donor`'s semantic MB onto `recipient`."""
        arr = np.asarray(alignment_tokens, dtype=np.int32).reshape(1, -1)
        _, h_a = donor._run_lower_chunks(arr)
        _, h_b = recipient._run_lower_chunks(arr)
        za, zb = h_a[0], h_b[0]
        mu_a, mu_b = za.mean(dim=0), zb.mean(dim=0)
        za_c, zb_c = za - mu_a, zb - mu_b

        cov = zb_c.T @ za_c
        u, _, vt = torch.linalg.svd(cov)
        R = u @ vt

        cos_before = float(F.cosine_similarity(za_c, zb_c, dim=-1).mean().item())
        cos_after = float(F.cosine_similarity(za_c @ R.T, zb_c, dim=-1).mean().item())

        recipient.w_slow.copy_(donor.w_slow)
        recipient.w_fast.copy_(donor.w_fast)
        recipient.kc_count.copy_(donor.kc_count)
        recipient.kc_last.copy_(donor.kc_last)
        recipient.mb_bias.copy_(donor.mb_bias)
        recipient.h_mid_mean.copy_(mu_b)
        recipient._h_mid_mean_ready = True
        recipient.fly_proj.copy_(R @ donor.fly_proj if use_rotation else donor.fly_proj)
        return {"cos_before": cos_before, "cos_after": cos_after}
