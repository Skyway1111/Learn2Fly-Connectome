"""Not a fly task: random bit patterns, each seen once with a reward or a punishment.

Capacity: a block of P random `BITS`-long patterns, half good, half bad, each presented once in
a random order with its outcome, then tested on the trained patterns (memory) and on copies
with a tenth of their bits flipped (generalization), for P of 4 to 32. Then, at the block of
8: the outcomes of half the patterns are reversed and that half presented once more
(reversal: the reversed half's new sign, the other half's old one), and a second block of new
patterns is learned and the first tested again (interference). Every learner sees the same
stream and the same signed outcome and answers by the sign of its value.

The distilled fly (`general`) gets the bits through its random expansion, each pattern with its
outcome for PRESENT_S (a reward writes slowly, as the fly's sugar does) then REST_S of nothing.
The comparators get the raw bits: a linear unit, a two-layer network and a two-layer transformer
over the bits as tokens, each trained by Adam on the squared error of the outcome, with one or
ten steps per presentation.
"""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import torch

from learn2fly.learning import general

BITS, SEEDS = 24, 3
BLOCKS = (4, 8, 16, 32)
FLIP = 0.1
PRESENT_S, REST_S = 10.0, 10.0
LR = 3e-3


@dataclass
class Block:
    x: np.ndarray  # (P, bits)
    sign: np.ndarray  # (P,) +1 good, -1 bad
    noisy: np.ndarray  # (P, bits), FLIP of the bits flipped

    @classmethod
    def make(cls, rng: np.random.Generator, size: int) -> Block:
        x = rng.integers(0, 2, (size, BITS)).astype(float)
        sign = np.ones(size)
        sign[rng.choice(size, size // 2, replace=False)] = -1.0
        return cls(x, sign, np.abs(x - (rng.random((size, BITS)) < FLIP)))


class Fly:
    """The distilled learner: a pattern's code for PRESENT_S with its outcome, then REST_S."""

    def __init__(self, design: general.Design, rule: general.Rule, reference: np.ndarray,
                 seed: int) -> None:  # fmt: skip
        self.enc = general.Encoder(BITS, reference, seed=seed)
        self.net = general.Learner(design, rule, self.enc(reference), seed=seed)
        self.size = int(np.prod(self.net.w.shape))

    def value(self, x: np.ndarray) -> np.ndarray:
        return np.array([self.net.value(c[None])[0] for c in self.enc(x)])

    def learn(self, x: np.ndarray, sign: float) -> None:
        self.net.present(self.enc(x[None]), np.array([int(sign)]), PRESENT_S)
        self.net.wait(REST_S)


class Online:
    """A torch model trained online: `steps` Adam steps on (value - outcome)^2 per presentation."""

    def __init__(self, model: torch.nn.Module, steps: int, seed: int, lr: float = LR) -> None:
        torch.manual_seed(seed)
        self.model, self.steps = model, steps
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.size = sum(p.numel() for p in model.parameters())

    def value(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model(torch.as_tensor(x, dtype=torch.float32)).squeeze(-1).numpy()

    def learn(self, x: np.ndarray, sign: float) -> None:
        xt = torch.as_tensor(x[None], dtype=torch.float32)
        for _ in range(self.steps):
            loss = (self.model(xt).squeeze(-1) - sign) ** 2
            self.opt.zero_grad()
            loss.mean().backward()
            self.opt.step()


class BitTransformer(torch.nn.Module):
    """Each bit a token (its value and position embedded), two encoder layers, a class token
    read out to one value."""

    def __init__(self, bits: int = BITS, d: int = 32, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.bit = torch.nn.Embedding(2, d)
        self.pos = torch.nn.Parameter(torch.randn(bits + 1, d) * 0.02)
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, d))
        layer = torch.nn.TransformerEncoderLayer(
            d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True
        )  # post-norm collapses at batch 1
        self.body = torch.nn.TransformerEncoder(layer, layers)
        self.out = torch.nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.bit(x.long())
        tok = torch.cat([self.cls.expand(x.shape[0], -1, -1), tok], 1) + self.pos
        return self.out(self.body(tok)[:, 0])


def learners(design: general.Design | None, rule: general.Rule | None, reference: np.ndarray | None,
             seed: int) -> dict[str, object]:  # fmt: skip
    out: dict[str, object] = {}
    if design is not None:
        out["distilled fly"] = Fly(design, rule, reference, seed)
    for steps in (1, 10):
        out[f"linear x{steps}"] = Online(torch.nn.Linear(BITS, 1), steps, seed)
        out[f"two-layer 256 x{steps}"] = Online(
            torch.nn.Sequential(torch.nn.Linear(BITS, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)),
            steps, seed)  # fmt: skip
        out[f"transformer 2x32 x{steps}"] = Online(BitTransformer(), steps, seed, lr=1e-3)
    return out


def accuracy(agent: object, x: np.ndarray, sign: np.ndarray) -> float:
    return float((np.sign(agent.value(x)) == sign).mean())


def one_pass(agent: object, block: Block, rng: np.random.Generator, which: np.ndarray | None = None,
             sign: np.ndarray | None = None) -> None:  # fmt: skip
    sign = block.sign if sign is None else sign
    for i in rng.permutation(len(block.x) if which is None else which):
        agent.learn(block.x[i], sign[i])


def updating(agent: object, block: Block, rng: np.random.Generator) -> dict[str, float]:
    """After one pass over `block`: reversal of half, then a second block."""
    half = np.zeros(len(block.x), bool)
    half[rng.choice(len(block.x), len(block.x) // 2, replace=False)] = True
    new = np.where(half, -block.sign, block.sign)
    one_pass(agent, block, rng, np.flatnonzero(half), new)
    out = {"reversed": accuracy(agent, block.x[half], new[half]),
           "unreversed": accuracy(agent, block.x[~half], new[~half])}  # fmt: skip
    block2 = Block.make(rng, len(block.x))
    one_pass(agent, block2, rng)
    out["block 2"] = accuracy(agent, block2.x, block2.sign)
    out["block 1 after"] = accuracy(agent, block.x, new)
    return out


def table(title: str, rows: dict[str, list[dict[str, float]]], sizes: dict[str, int],
          walls: dict[str, float], seeds: int) -> None:  # fmt: skip
    cols = list(next(iter(rows.values()))[0])
    print(f"\n{title}\n")
    print(f"{'learner':22s} {'params':>7s} " + " ".join(f"{c:>12s}" for c in cols) + "   wall")
    for name, got in rows.items():
        means = {c: np.mean([r[c] for r in got]) for c in cols}
        print(f"{name:22s} {sizes[name]:7d} " + " ".join(f"{means[c]:12.2f}" for c in cols)
              + f"   {walls[name] / seeds:4.0f} s")  # fmt: skip


def passes_to_memorize(
    seed: int, size: int = BLOCKS[-1], limit: int = 200
) -> dict[str, int | None]:
    """Offline: passes over a block of `size` until each gradient learner answers every pattern."""
    out = {}
    for name, agent in learners(None, None, None, seed).items():
        if isinstance(agent, Fly):
            continue
        if name.endswith("x1"):
            rng = np.random.default_rng(1000 * seed + size)
            block = Block.make(rng, size)
            out[name[:-3]] = next((k for k in range(1, limit + 1)
                                   if (one_pass(agent, block, rng), accuracy(agent, block.x, block.sign))[1] == 1.0),
                                  None)  # fmt: skip
    return out


def main(seeds: int = SEEDS) -> int:
    design, rule = general.distill()
    cap: dict[str, list[dict[str, float]]] = {}
    upd: dict[str, list[dict[str, float]]] = {}
    sizes: dict[str, int] = {}
    walls: dict[str, float] = {}
    for seed in range(seeds):
        row: dict[str, dict[str, float]] = {}
        for size in BLOCKS:
            rng = np.random.default_rng(1000 * seed + size)
            block = Block.make(rng, size)
            for name, agent in learners(design, rule, block.x, seed).items():
                rng = np.random.default_rng([seed, size])  # every learner the same stream
                t0 = time.perf_counter()
                one_pass(agent, block, rng)
                row.setdefault(name, {})[f"P={size}"] = accuracy(agent, block.x, block.sign)
                row[name][f"noisy P={size}"] = accuracy(agent, block.noisy, block.sign)
                if size == BLOCKS[1]:
                    upd.setdefault(name, []).append(updating(agent, block, rng))
                walls[name] = walls.get(name, 0.0) + time.perf_counter() - t0
                sizes[name] = agent.size
        for name, r in row.items():
            cap.setdefault(name, []).append(r)
    table(f"Memory after one pass over P {BITS}-bit patterns, and on copies with a tenth of the "
          f"bits flipped (noisy); {seeds} seeds (chance 0.50)", cap, sizes, walls, seeds)  # fmt: skip
    table(f"At P={BLOCKS[1]}: half the outcomes reversed and that half seen once more, then a "
          f"second block of {BLOCKS[1]} and the first tested again", upd, sizes, walls, seeds)  # fmt: skip
    offline = [passes_to_memorize(seed) for seed in range(seeds)]
    print(f"\nOffline, passes over the block of {BLOCKS[-1]} until every pattern is right (None: "
          f"not within 200): " + "; ".join(f"{k} {[o[k] for o in offline]}" for k in offline[0]))  # fmt: skip
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    raise SystemExit(main(ap.parse_args().seeds))
