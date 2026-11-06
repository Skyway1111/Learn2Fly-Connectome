"""How the rate fly's rule values were chosen: a cross-entropy search over the rule's
per-individual parameters, each within a range the physiology allows, scored by the battery's
core margins (each capped, so no row buys the others) less a penalty for any physiological
residual (`mbrate.rule`: Handler, Aso and Rubin, odour alone for every odour, Berry) beyond two
of its declared scales. Every candidate of a generation runs every battery arm in one batch.

    python -m learn2fly.learning.search --generations 8
"""

# ruff: noqa: T201 - the printed generations are the report

from __future__ import annotations

import argparse
import json
import time
import numpy as np

from learn2fly.learning import battery, mbrate

# Each parameter's physiological range: time constants around the measured windows (Handler's
# seconds, Galili's and Aso and Rubin's tens of seconds, Konig's minutes), the write threshold
# between the largest odour-evoked (9.3 Hz) and reinforcer (20 to 29 Hz) dopamine (Huang 2024)
SPACE = {"tau_k": (0.1, 1.0), "tau_k2": (1.0, 20.0), "k2": (0.05, 2.0), "tau_1": (0.3, 6.0),
         "eta_dep": (0.01, 0.1), "eta_pot": (0.005, 0.1), "tau_z": (20.0, 400.0),
         "eta_z": (1e-3, 0.2), "da_half_hz": (9.3, 20.0), "hill": (2.0, 16.0),
         "eta_rest": (2e-4, 0.03), "adapt_depth": (0.01, 0.95), "sens_max": (1.01, 4.0),
         "sens_rate": (1e-4, 1.0)}  # fmt: skip
CAP, TOLERANCE, PENALTY = 0.2, 2.0, 0.05


def main(generations: int, population: int = 8, elite: int = 3, seed: int = 0) -> int:
    names = list(SPACE)
    lo, hi = (np.log([SPACE[n][i] for n in names]) for i in (0, 1))
    core = [r for r in battery.ROWS if not r.weak]
    g = mbrate.graph()
    code = mbrate.codes(battery.stimuli(battery.ROWS), g)
    p = mbrate.network(g, code)
    mean = np.clip(np.log([getattr(p, n) for n in names]), lo, hi)
    sd = (hi - lo) / 6
    rng = np.random.default_rng(seed)
    best = (-np.inf, {}, None)
    for gen in range(generations):
        t0 = time.perf_counter()
        xs = np.clip(mean + sd * rng.standard_normal((population, len(names))), lo, hi)
        xs[0] = mean
        cands = [dict(zip(names, np.exp(x).tolist(), strict=True)) for x in xs]
        arms = battery.evaluate(cands, core, p)
        margins = np.array([[s.margin for s in battery.score(battery.RateFly(a), core)]
                            for a in arms])  # fmt: skip
        phys = mbrate.rule(g, p, code, names, xs)
        penalty = (np.maximum(np.abs(phys) - TOLERANCE, 0.0) ** 2).sum(1)
        fit = np.minimum(np.nan_to_num(margins, neginf=-1.0), CAP).sum(1) - PENALTY * penalty
        order = np.argsort(-fit)
        if fit[order[0]] > best[0]:
            best = (fit[order[0]], cands[order[0]], margins[order[0]])
        mean = xs[order[:elite]].mean(0)
        sd = np.maximum(xs[order[:elite]].std(0), (hi - lo) / 40)
        print(f"generation {gen} ({time.perf_counter() - t0:.0f} s): best {fit[order[0]]:.2f}, "
              f"passes {(margins[order[0]] > 0).sum()}/{len(core)}, penalty {penalty[order[0]]:.1f}, "
              f"margins {np.round(margins[order[0]], 2).tolist()}", flush=True)  # fmt: skip
    print("best", json.dumps({k: float(f"{v:.3g}") for k, v in best[1].items()}))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=int, default=8)
    raise SystemExit(main(ap.parse_args().generations))
