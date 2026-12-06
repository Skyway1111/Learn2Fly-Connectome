"""Clean, authentic PyTorch causal Transformer (`NanoGPT`) baseline with exact FLOP accounting.

Used strictly as the apples-to-apples traditional LLM baseline against `FlyBrainLM` on identical
corpora, tokenizers, wall-clock budgets, and FLOP budgets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class GPTConfig:
    """Standard modern causal Transformer (RMSNorm + SwiGLU + Flash SDPA)."""

    vocab_size: int = 256
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.05
    lr: float = 1.5e-3
    weight_decay: float = 0.05
    batch_size: int = 32
    seed: int = 42


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.ln1 = _RMSNorm(cfg.n_embd)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.ln2 = _RMSNorm(cfg.n_embd)
        hidden = int(cfg.n_embd * 8 / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.w12 = nn.Linear(cfg.n_embd, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        h1, h2 = self.w12(self.ln2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(h1) * h2)
        return x


class NanoGPT(nn.Module):
    """Authentic mini-GPT causal Transformer baseline with exact dense FLOP accounting."""

    def __init__(self, cfg: GPTConfig, *, device: str | torch.device = "cuda") -> None:
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        torch.manual_seed(cfg.seed)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([_Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = _RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying (standard GPT-2)
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        self.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.weight_decay,
        )
        self.tokens_seen: int = 0
        self.flops_total: float = 0.0
        self._n_params = sum(p.numel() for p in self.parameters())
        # Standard Kaplan/Hoffmann 6*N + attention FLOPs per training token (fwd + bwd)
        self._train_flops_per_tok = float(
            6 * self._n_params + 12 * cfg.n_layer * cfg.n_embd * cfg.block_size
        )

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @property
    def n_params(self) -> int:
        return self._n_params

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def train_stream_pass(
        self,
        tokens: np.ndarray,
        *,
        epochs: int = 1,
        shuffle: bool = False,
        seed: int = 0,
    ) -> float:
        """Train on `tokens` for `epochs` passes (sequential streaming if `shuffle=False`)."""
        self.train()
        arr = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        bs = self.cfg.block_size
        n_blocks = (arr.numel() - 1) // bs
        if n_blocks <= 0:
            return 0.0

        starts = torch.arange(0, n_blocks * bs, bs, device=self.device)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        last_loss = 0.0
        batch_sz = min(self.cfg.batch_size, max(1, n_blocks))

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
                    _, loss = self(x, y)
                assert loss is not None
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()
                n_tok = int(x.numel())
                self.tokens_seen += n_tok
                self.flops_total += n_tok * self._train_flops_per_tok
                last_loss = float(loss.item())
        return last_loss

    @torch.no_grad()
    def eval_nll(self, tokens: np.ndarray) -> float:
        """Evaluate exact causal cross-entropy (nats/token) over `tokens` in sliding blocks."""
        self.eval()
        arr = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        bs = self.cfg.block_size
        n_blocks = (arr.numel() - 1) // bs
        if n_blocks <= 0:
            x = arr[:-1].unsqueeze(0)
            y = arr[1:].unsqueeze(0)
            _, loss = self(x, y)
            return float(loss.item()) if loss is not None else 0.0

        total_nll = 0.0
        total_tok = 0
        for i in range(0, n_blocks, self.cfg.batch_size):
            b_end = min(i + self.cfg.batch_size, n_blocks)
            starts = torch.arange(i * bs, b_end * bs, bs, device=self.device)
            idx_mat = starts.unsqueeze(1) + torch.arange(bs + 1, device=self.device).unsqueeze(0)
            chunk = arr[idx_mat]
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = self(x, y)
            assert loss is not None
            total_nll += float(loss.item()) * int(x.numel())
            total_tok += int(x.numel())
        return total_nll / max(total_tok, 1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int = 200,
        *,
        temperature: float = 0.75,
        top_k: int = 32,
        seed: int = 0,
    ) -> np.ndarray:
        """Standard autoregressive sampling within finite `block_size` context window."""
        self.eval()
        rng = torch.Generator(device=self.device).manual_seed(seed)
        idx = torch.as_tensor(prompt_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size :]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = self(ctx)
            last = logits[0, -1].float()
            if temperature <= 1e-4:
                nxt = torch.argmax(last, keepdim=True)
            else:
                scaled = last / temperature
                if 0 < top_k < scaled.numel():
                    v, _ = torch.topk(scaled, top_k)
                    scaled = torch.where(scaled >= v[-1], scaled, torch.tensor(-1e9, device=self.device))
                probs = F.softmax(scaled, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=rng)
            idx = torch.cat([idx, nxt.unsqueeze(0)], dim=1)
        return idx[0].cpu().numpy().astype(np.int32)

    @staticmethod
    def bpc(nll_nats: float) -> float:
        return nll_nats / math.log(2.0)
