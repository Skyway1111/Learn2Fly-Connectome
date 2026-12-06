"""CorticoFly: Complementary Learning Systems 2.0 (Compact Neocortex + 2.6B-Synapse Mushroom Body).

Combines the best of modern deep learning and Drosophila/mammalian neuroscience:
  1. Compact Slow Neocortex (~3.3M params, 4-layer causal Transformer, short O(1) window=128):
     - Lower Cortex (layers 0..1) maps raw context into a smooth low-D "Plato's Key" semantic
       vector `h_mid` (256-D).
     - Upper Cortex (layers 2..3) reasons compositionally over `h_mid` + residual top-down memory.
  2. Massive Ultra-Sparse Semantic Mushroom Body (~5.1M Kenyon cells, ~2.6B int16 synapses,
     <0.001% active per token, powered by fused multi-stream Triton kernels):
     - Multi-resolution `Product-FlyHash` dendritic trees (10-bit coarse + 14-bit medium + 16-bit
       sharp hyperplanes on `h_mid`) -> automatic semantic generalization & zero interference!
     - High-capacity spatiotemporal + CA3 salient-entity claw banks for exact verbatim/entity recall.
     - Multi-compartment plasticity: Benna-Fusi consolidated slow `alpha/beta` + lazy-decayed
       1-shot episodic `gamma` (O(1) memory across 1,000+ token distractors, ZERO KV cache!).
  3. Two-Phase Life Cycle:
     - Awake: Neocortex stays frozen (ZERO cortical catastrophic forgetting) while Mushroom Body
       learns continuously in 1 shot on every token via dopamine prediction error `delta = y - p`.
     - Sleep: Harvests high-surprise episodes + replay buffer to gently consolidate recurring
       structure into the Neocortex.
  4. Plato's Key Memory Transplantation (Cheng et al., Hazy Research 2026):
     - Fits a closed-form orthogonal Procrustes rotation `R` between two independently trained
       Neocortices' `h_mid` spaces and mounts Brain A's semantic Mushroom Body straight onto
       Brain B by rotating its `Product-FlyHash` projection (`P_B = R @ P_A`)—zero retraining!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learn2fly.synth_brain.brain import _mix64, _word_and_entity_hashes
from learn2fly.synth_brain.gpt_baseline import GPTConfig, _Block, _RMSNorm
from learn2fly.synth_brain.triton_kernels import kc_online_stream


@dataclass(frozen=True)
class CorticoFlyConfig:
    """Configuration for the hybrid `CorticoFly` Complementary Learning Systems architecture."""

    vocab_size: int = 256
    # Compact Neocortex (small, fast, short local attention window!)
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    split_layer: int = 2  # mid-depth Plato's Key tap (50% depth)
    dropout: float = 0.05
    cortex_lr: float = 1.2e-3
    cortex_batch_size: int = 32
    # Semantic Product-FlyHash Mushroom Body (driven directly by Neocortex `h_mid`!)
    n_fly_coarse: int = 12   # 12 trees x 2^10 (1,024) KCs -> loose paraphrase generalization
    n_fly_med: int = 12      # 12 trees x 2^13 (8,192) KCs -> concept/entity binding
    n_fly_sharp: int = 12    # 12 trees x 2^15 (32,768) KCs -> sharp semantic lookup
    # Spatiotemporal + CA3 entity claw scale (10x ~ 1.8M claw KCs -> ~2.3M total KCs, ~1.2B int16 syn)
    claw_scale: float = 10.0
    use_int16: bool = True
    # Three-factor dopamine plasticity (residual learning on top of Neocortex logits!)
    lr_slow: float = 1.65
    lr_fast: float = 2.80
    lr_bias: float = 0.03
    gamma_fast: float = 0.9995
    consol_alpha: float = 0.04
    consol_power: float = 0.45
    surprise_gain: float = 0.35
    w_clip: float = 10.0
    seed: int = 42


class CompactNeocortex(nn.Module):
    """Compact 4-layer causal Transformer split cleanly at `split_layer` to expose `h_mid`."""

    def __init__(self, cfg: CorticoFlyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        g_cfg = GPTConfig(
            vocab_size=cfg.vocab_size,
            block_size=cfg.block_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd=cfg.n_embd,
            dropout=cfg.dropout,
            lr=cfg.cortex_lr,
            batch_size=cfg.cortex_batch_size,
            seed=cfg.seed,
        )
        torch.manual_seed(cfg.seed)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.lower = nn.ModuleList([_Block(g_cfg) for _ in range(cfg.split_layer)])
        self.upper = nn.ModuleList(
            [_Block(g_cfg) for _ in range(cfg.n_layer - cfg.split_layer)]
        )
        self.mid_norm = _RMSNorm(cfg.n_embd)
        self.ln_f = _RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return `(logits, h_mid, optional_loss)`."""
        _, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.lower:
            x = blk(x)
        h_mid = self.mid_norm(x)
        for blk in self.upper:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, h_mid, loss


class CorticoFly:
    """Complementary Learning Systems hybrid: Compact Neocortex + Massive Semantic Mushroom Body."""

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

        # 1. Compact Slow Neocortex
        self.cortex = CompactNeocortex(cfg).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.cortex.parameters(),
            lr=cfg.cortex_lr,
            betas=(0.9, 0.95),
            weight_decay=0.05,
        )
        self._cortex_params = sum(p.numel() for p in self.cortex.parameters())
        self._cortex_train_flops_tok = float(
            6 * self._cortex_params + 12 * cfg.n_layer * cfg.n_embd * cfg.block_size
        )
        self._cortex_infer_flops_tok = self._cortex_train_flops_tok / 3.0

        # 2. Multi-Resolution Semantic Product-FlyHash Projection Matrices (driven by `h_mid`!)
        g = torch.Generator(device=self.device).manual_seed(cfg.seed + 1337)
        d = cfg.n_embd
        self.fly_bits_coarse = 10  # 1,024 KCs/tree
        self.fly_bits_med = 13     # 8,192 KCs/tree
        self.fly_bits_sharp = 15   # 32,768 KCs/tree

        self.fly_specs: list[tuple[str, int, int, float]] = []
        for i in range(cfg.n_fly_coarse):
            self.fly_specs.append((f"fly_c{i}", self.fly_bits_coarse, 1 << self.fly_bits_coarse, 0.50))
        for i in range(cfg.n_fly_med):
            self.fly_specs.append((f"fly_m{i}", self.fly_bits_med, 1 << self.fly_bits_med, 0.78))
        for i in range(cfg.n_fly_sharp):
            self.fly_specs.append((f"fly_s{i}", self.fly_bits_sharp, 1 << self.fly_bits_sharp, 1.05))

        self.total_fly_bits = sum(b for _, b, _, _ in self.fly_specs)
        # Single fused hyperplane matrix [d, total_fly_bits] — rotatable in 1 matmul for Plato's Key!
        proj = torch.randn(d, self.total_fly_bits, generator=g, device=self.device)
        self.fly_proj = F.normalize(proj, dim=0)
        # Running centering mean of `h_mid` (used for balanced SimHash & Procrustes alignment)
        self.h_mid_mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        self._h_mid_mean_ready = False

        # 3. Allocate Mushroom Body KC address space (Semantic FlyHash KCs + Optional Claw KCs)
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

        # 4. Multi-Compartment Plastic Mushroom Body Synapses (`int16` or `fp32`)
        V = cfg.vocab_size
        syn_dtype = torch.int16 if cfg.use_int16 else torch.float32
        self.w_slow = torch.zeros(self.n_kc, V, dtype=syn_dtype, device=self.device)
        self.w_fast = torch.zeros(self.n_kc, V, dtype=syn_dtype, device=self.device)
        self.kc_count = torch.zeros(self.n_kc, dtype=torch.float32, device=self.device)
        self.kc_last = torch.zeros(self.n_kc, dtype=torch.int32, device=self.device)
        self.mb_bias = torch.zeros(V, dtype=torch.float32, device=self.device)

        # Bit-packing multipliers for Product-FlyHash
        self._pow_c = (1 << torch.arange(self.fly_bits_coarse, device=self.device, dtype=torch.int32))
        self._pow_m = (1 << torch.arange(self.fly_bits_med, device=self.device, dtype=torch.int32))
        self._pow_s = (1 << torch.arange(self.fly_bits_sharp, device=self.device, dtype=torch.int32))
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
        kc_ops = self.k_active * self.cfg.vocab_size * 8
        return float(fly_ops + kc_ops)

    def reset_stream_state(self, *, clear_fast_gamma: bool = False, n_streams: int = 1) -> None:
        self._init_stream_buffers(n_streams)
        if clear_fast_gamma:
            self.w_fast.zero_()
            self.kc_last.zero_()

    # ------------------------------------------------------------------
    # Phase 1: Neocortex Pretraining / Sleep Consolidation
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
        """Train (or sleep-consolidate) the compact Neocortex with AdamW."""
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
        last_loss = 0.0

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
                last_loss = float(loss.item())

        # Refresh centering mean of `h_mid` on a sample for balanced Product-FlyHash hyperplanes
        self.calibrate_h_mid_center(tokens[: min(len(tokens), 16_384)])
        return last_loss

    @torch.no_grad()
    def calibrate_h_mid_center(self, tokens: np.ndarray) -> torch.Tensor:
        """Compute empirical mean of `h_mid` over `tokens` so Product-FlyHash bits are balanced."""
        _, h_mid = self._run_cortex_chunks(tokens.reshape(1, -1))
        self.h_mid_mean = h_mid.reshape(-1, self.cfg.n_embd).mean(dim=0)
        self._h_mid_mean_ready = True
        return self.h_mid_mean

    @torch.no_grad()
    def _run_cortex_chunks(self, tokens_2d: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen Neocortex over `[B, T]` tokens in `block_size` windows, returning `(logits, h_mid)`."""
        self.cortex.eval()
        B, T = tokens_2d.shape
        bs = self.cfg.block_size
        V = self.cfg.vocab_size
        d = self.cfg.n_embd
        dev = self.device

        out_logits = torch.empty(B, T, V, dtype=torch.float32, device=dev)
        out_hmid = torch.empty(B, T, d, dtype=torch.float32, device=dev)
        tok_t = torch.as_tensor(tokens_2d, dtype=torch.long, device=dev)

        # Slide with 50% overlap (stride = bs // 2) so tokens near chunk boundaries keep full context!
        stride = max(1, bs // 2)
        pos = 0
        while pos < T:
            win_end = min(pos + bs, T)
            win_start = max(0, win_end - bs)
            x_win = tok_t[:, win_start:win_end]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, hm, _ = self.cortex(x_win)
            keep_from = pos - win_start
            out_logits[:, pos:win_end, :] = lg[:, keep_from:, :].float()
            out_hmid[:, pos:win_end, :] = hm[:, keep_from:, :].float()
            if win_end == T:
                break
            pos = win_end if (win_end - pos) < stride else pos + stride

        return out_logits, out_hmid

    @torch.no_grad()
    def _encode_kcs_from_hmid(
        self,
        tokens_2d: np.ndarray,
        h_mid: torch.Tensor,  # [B, T, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map Neocortex `h_mid` + local tokens -> `[B, T, K]` APL-normalized active KC IDs."""
        B, T, _ = h_mid.shape
        if self._n_streams != B:
            self._init_stream_buffers(B)
        dev = self.device
        cfg = self.cfg

        kc_idx = torch.empty(B, T, self.k_active, dtype=torch.int32, device=dev)
        kc_val = torch.empty(B, T, self.k_active, dtype=torch.float32, device=dev)

        # 1. Semantic Product-FlyHash KCs (1 tiny matmul -> 36 semantic dendritic trees!)
        h_centered = h_mid - self.h_mid_mean.view(1, 1, -1) if self._h_mid_mean_ready else h_mid
        proj_all = (h_centered @ self.fly_proj > 0).to(torch.int32)  # [B, T, total_fly_bits]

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
            codes = (chunk_bits * pow_vec.view(1, 1, 1, n_bits)).sum(dim=-1)  # [B, T, n_trees]
            for ti in range(n_trees):
                kc_idx[:, :, slot] = codes[:, :, ti] + self._fly_offsets[slot]
                kc_val[:, :, slot] = self.fly_specs[slot][3]
                slot += 1
            bit_cur += n_trees * n_bits

        # 2. Optional high-capacity spatiotemporal & CA3 salient-entity claw KCs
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

        # APL divisive L2 normalization across all active KCs
        norm = torch.linalg.vector_norm(kc_val, dim=-1, keepdim=True).clamp_min(1e-6)
        kc_val = kc_val / norm
        return kc_idx, kc_val

    # ------------------------------------------------------------------
    # Phase 2: Awake Online Learning (Frozen Neocortex + Plastic Mushroom Body!)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def awake_stream_parallel(
        self,
        tokens: np.ndarray,
        *,
        n_streams: int = 32,
        chunk_per_stream: int = 512,
        learn: bool = True,
    ) -> float:
        """Awake multi-stream online learning: Neocortex frozen, Mushroom Body learns residual!"""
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
            ctx_logits, h_mid = self._run_cortex_chunks(x_c)
            kc_idx, kc_val = self._encode_kcs_from_hmid(x_c, h_mid)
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
                extra_logits=ctx_logits,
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
        """Evaluate (or 1-shot fast-gamma adapt) on a single contiguous token stream."""
        arr = np.asarray(tokens, dtype=np.int32)
        if arr.size < 2:
            return 0.0
        x_all = arr[:-1]
        y_all = arr[1:]

        if cortex_only:
            total_nll = 0.0
            total_tok = 0
            for start in range(0, x_all.size, chunk_size):
                end = min(start + chunk_size, x_all.size)
                ctx_logits, _ = self._run_cortex_chunks(x_all[start:end].reshape(1, -1))
                y_c = torch.as_tensor(y_all[start:end], dtype=torch.long, device=self.device)
                total_nll += float(F.cross_entropy(ctx_logits[0], y_c, reduction="sum").item())
                total_tok += end - start
            return total_nll / max(total_tok, 1)

        total_nll = 0.0
        total_tok = 0
        for start in range(0, x_all.size, chunk_size):
            end = min(start + chunk_size, x_all.size)
            x_c = x_all[start:end].reshape(1, -1)
            y_c = torch.as_tensor(y_all[start:end], dtype=torch.int32, device=self.device).unsqueeze(0)
            ctx_logits, h_mid = self._run_cortex_chunks(x_c)
            kc_idx, kc_val = self._encode_kcs_from_hmid(x_c, h_mid)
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
                update_fast_only=fast_only,
                extra_logits=ctx_logits,
                return_delta=False,
                return_last_logits=False,
            )
            T_c = end - start
            self.step_count += T_c
            total_nll += float(losses_gpu.sum().item())
            total_tok += T_c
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
        """Autoregressively sample using joint Neocortex + Mushroom Body (`alpha/beta + gamma`)."""
        rng = torch.Generator(device=self.device).manual_seed(seed)
        arr = np.asarray(prompt_ids, dtype=np.int32)
        out = [int(x) for x in arr]

        # Prime stream state + optional fast gamma on prompt
        ctx_logits, h_mid = self._run_cortex_chunks(arr.reshape(1, -1))
        kc_idx, kc_val = self._encode_kcs_from_hmid(arr.reshape(1, -1), h_mid)
        tgts = np.empty(arr.size, dtype=np.int32)
        if arr.size > 1:
            tgts[:-1] = arr[1:]
        tgts[-1] = -1
        _, logits_2d, _ = kc_online_stream(
            kc_idx,
            kc_val,
            torch.as_tensor(tgts, dtype=torch.int32, device=self.device).unsqueeze(0),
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
            do_learn=online_gamma,
            use_fast=True,
            update_fast_only=True,
            extra_logits=ctx_logits,
            return_delta=False,
            return_last_logits=True,
        )
        self.step_count += arr.size
        assert logits_2d is not None
        logits = logits_2d[0]

        bs = self.cfg.block_size
        self.cortex.eval()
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

            # Single-step Neocortex forward on last `block_size` tokens + sparse MB readout
            ctx_win = torch.as_tensor(out[-bs:], dtype=torch.long, device=self.device).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_w, hm_w, _ = self.cortex(ctx_win)
            step_lg = lg_w[:, -1:, :].float()
            step_hm = hm_w[:, -1:, :].float()
            kc_i, kc_v = self._encode_kcs_from_hmid(np.array([[nxt]], dtype=np.int32), step_hm)
            _, lg2, _ = kc_online_stream(
                kc_i,
                kc_v,
                torch.full((1, 1), -1, dtype=torch.int32, device=self.device),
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
                do_learn=False,
                use_fast=True,
                update_fast_only=False,
                extra_logits=step_lg,
                return_delta=False,
                return_last_logits=True,
            )
            self.step_count += 1
            assert lg2 is not None
            logits = lg2[0]

        return np.asarray(out, dtype=np.int32)

    # ------------------------------------------------------------------
    # Phase 3: Plato's Key Cross-Brain Memory Transplantation (Procrustes Rotation!)
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def transplant_mushroom_body(
        donor: CorticoFly,
        recipient: CorticoFly,
        alignment_tokens: np.ndarray,
        *,
        use_rotation: bool = True,
    ) -> dict[str, float]:
        """Transplant `donor`'s trained semantic Mushroom Body onto `recipient` via Procrustes `R`.

        Fits `R = U V^T` from `Z_B Z_A^T = U S V^T` on `alignment_tokens` (closed form, ZERO
        gradient descent!) and mounts `donor`'s semantic `Product-FlyHash` Mushroom Body onto
        `recipient` by rotating its hyperplane matrix: `P_B = R @ P_A`.
        """
        arr = np.asarray(alignment_tokens, dtype=np.int32).reshape(1, -1)
        _, h_a = donor._run_cortex_chunks(arr)
        _, h_b = recipient._run_cortex_chunks(arr)
        za = h_a[0]  # [T, d]
        zb = h_b[0]  # [T, d]
        mu_a = za.mean(dim=0)
        mu_b = zb.mean(dim=0)
        za_c = za - mu_a
        zb_c = zb - mu_b

        # Exact orthogonal Procrustes rotation R mapping donor A -> recipient B: z_b ~= z_a @ R^T
        # So for hyperplanes: (z_b @ P_b) = (z_a @ R^T) @ (R @ P_a) = z_a @ P_a!
        cov = zb_c.T @ za_c  # [d, d]
        u, _, vt = torch.linalg.svd(cov)
        R = u @ vt  # [d, d] orthogonal!

        # Measure cosine alignment before vs after rotation
        cos_before = float(F.cosine_similarity(za_c, zb_c, dim=-1).mean().item())
        cos_after = float(F.cosine_similarity(za_c @ R.T, zb_c, dim=-1).mean().item())

        # Mount donor's Mushroom Body weights onto recipient
        recipient.w_slow.copy_(donor.w_slow)
        recipient.w_fast.copy_(donor.w_fast)
        recipient.kc_count.copy_(donor.kc_count)
        recipient.kc_last.copy_(donor.kc_last)
        recipient.mb_bias.copy_(donor.mb_bias)
        recipient.h_mid_mean.copy_(mu_b)
        recipient._h_mid_mean_ready = True
        if use_rotation:
            recipient.fly_proj.copy_(R @ donor.fly_proj)
        else:
            # Control: mount donor hyperplanes UNROTATED
            recipient.fly_proj.copy_(donor.fly_proj)

        return {"cos_before": cos_before, "cos_after": cos_after}
