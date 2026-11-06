"""Not a fly task: handwritten digits by reward alone, the classes arriving two at a time.

Each 8x8 digit (scikit-learn's 1,797) is raw bits, every pixel's level as four thermometer bits.
The distilled fly (`general`) keeps one value bank per label; it answers with the label whose
bank approaches the digit most (ties at random, a tenth of answers random) and is rewarded or
punished, that bank alone, for 1 s with the digit, then rests 10 s. The baseline, an online
two-layer network, gets the same bits and the same answers' rewards as a regression target for
the chosen output. After each pair of classes both are tested on held-out digits of every class
seen so far; the drop on the first pair is the forgetting.
"""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from learn2fly.learning import general

PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
TRIALS = 200  # per pair
EXPLORE = 0.1
LEVELS = (2, 6, 10, 14)  # a pixel's thermometer bits: above each of these of 16


def bits(images: np.ndarray) -> np.ndarray:
    return np.concatenate([images > t for t in LEVELS], 1).astype(float)


def split(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.datasets import load_digits  # noqa: PLC0415

    d = load_digits()
    rng = np.random.default_rng(seed)
    test = rng.random(len(d.target)) < 0.2
    x = bits(d.data)
    return x[~test], d.target[~test], x[test], d.target[test]


class Fly:
    """The distilled learner, one bank per label."""

    def __init__(
        self, design: general.Design, rule: general.Rule, train: np.ndarray, seed: int
    ) -> None:
        self.enc = general.Encoder(train.shape[1], train, seed=seed)
        n = self.enc.wiring.shape[0]
        self.net = general.Learner(design, rule, np.zeros((1, n)), batch=10)

    def values(self, x: np.ndarray) -> np.ndarray:
        """(images, 10)."""
        codes = self.enc(x)
        return np.stack([self.net.value(np.repeat(c[None], 10, 0)) for c in codes])

    def learn(self, x: np.ndarray, action: int, reward: int) -> None:
        rows = np.zeros((10, self.enc.wiring.shape[0]))
        rows[action] = self.enc(x[None])[0]
        us = np.zeros(10, dtype=int)
        us[action] = reward
        self.net.present(rows, us, 1.0)
        self.net.wait(10.0)


class Backprop:
    """An online two-layer network: the chosen output regressed on the reward."""

    def __init__(self, inputs: int, seed: int, hidden: int = 256, lr: float = 1e-3) -> None:
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(inputs, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, 10))  # fmt: skip
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def values(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.as_tensor(x, dtype=torch.float32)).numpy()

    def learn(self, x: np.ndarray, action: int, reward: int) -> None:
        out = self.net(torch.as_tensor(x[None], dtype=torch.float32))[0, action]
        loss = (out - reward) ** 2
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()


def run(agent: Fly | Backprop, seed: int) -> list[list[float]]:
    """Per pair, after its trials: test accuracy on each pair seen so far."""
    xtr, ytr, xte, yte = split(seed)
    rng = np.random.default_rng(seed + 1)
    table = []
    for k, pair in enumerate(PAIRS):
        pool = np.flatnonzero(np.isin(ytr, pair))
        for i in rng.choice(pool, TRIALS):
            v = agent.values(xtr[i][None])[0] + 1e-9 * rng.random(10)
            a = int(rng.integers(10)) if rng.random() < EXPLORE else int(np.argmax(v))
            agent.learn(xtr[i], a, 1 if a == ytr[i] else -1)
        pred = agent.values(xte).argmax(1)
        table.append([float((pred[np.isin(yte, p)] == yte[np.isin(yte, p)]).mean())
                      for p in PAIRS[: k + 1]])  # fmt: skip
    return table


def main(seed: int = 0) -> int:
    design, rule = general.distill()
    xtr = split(seed)[0]
    for name, agent in (("distilled fly", Fly(design, rule, xtr, seed)),
                        ("backprop", Backprop(xtr.shape[1], seed))):  # fmt: skip
        t0 = time.perf_counter()
        table = run(agent, seed)
        print(
            f"\n{name} ({time.perf_counter() - t0:.0f} s): test accuracy per pair after each pair"
        )
        for k, row in enumerate(table):
            print(f"  after {PAIRS[k]}: " + "  ".join(f"{a:.2f}" for a in row))
        print(f"  first pair kept {table[-1][0]:.2f} of {table[0][0]:.2f}; mean over all "
              f"{np.mean(table[-1]):.2f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    raise SystemExit(main(ap.parse_args().seed))
