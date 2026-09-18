"""Every benchmark on PARAMS in one table, after the per-family rules read from recordings."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import contextlib
import sys
import time

import numpy as np

from learn2fly.core import connectome, lif, model_identity
from learn2fly.learning import loop
from learn2fly.olfaction import operating
from learn2fly.validation import heldout, propagation, reflexes
from learn2fly.vision import waveform

HELDOUT_SEEDS = 3


def print_resistance(c: connectome.Connectome) -> None:
    """The input-resistance rule's calibration: R x N per recorded family, its mean, the error."""
    mean, rms, lines = lif.r_x_n(c)
    print(f"input resistance: {len(lines)} recorded families (lif.R_IN) read their recording; "
          f"every other cell R_X_N / input synapses at the geometric mean R x N {mean:.4f} "
          f"GOhm.syn ({lif.R_X_N} pinned), RMS log10 error {rms:.3f}")  # fmt: skip
    print("\n".join(lines))


def evaluate(c: connectome.Connectome, p: lif.Params, seeds: int) -> dict[str, float]:
    """Every frozen benchmark on the real wiring at `p`; a saturated gate run counts as failed."""
    out = {}
    failed = 0
    for seed in range(seeds):
        try:
            failed += sum(not ch.ok for ch in reflexes.checks(reflexes.measure(c, p, seed)))
        except OverflowError:
            failed += len(reflexes.CHECKS)
    out["gate_failed"] = failed
    # A benchmark whose run passes a cap is a saturated brain: nan in the table, not a crash.
    try:
        out["heldout_ba"] = float(np.mean([
            heldout.summary(heldout.score(c, p, seed))["mean"] for seed in range(HELDOUT_SEEDS)
        ]))  # fmt: skip
    except OverflowError:
        out["heldout_ba"] = np.nan
    try:
        scored = waveform.score(waveform.predict(c, p), waveform.targets())
        at = scored.set_index(["condition", "r_v", "observable"])
        out["gf_r2"] = at.loc[("intact", 40, "r2"), "sim"]
        out["lc4_decay"] = at.loc[("lc4", 20, "decay_ms"), "sim"]
        out["lc4_decay_rec"] = at.loc[("lc4", 20, "decay_ms"), "recorded"]
    except OverflowError:
        out |= {"gf_r2": np.nan, "lc4_decay": np.nan, "lc4_decay_rec": np.nan}
    out |= propagation.evaluate(c, p, propagation.targets(), seeds)
    return out


COLUMNS = [
    ("gate_failed", "gate checks failed", "{:.0f}"),
    ("heldout_ba", "held-out BA", "{:.3f}"),
    ("gf_r2", "GF R2 r/v 40", "{:.2f}"),
    ("lc4_decay", "LC4 decay ms r/v 20", "{:.0f}"),
    ("ba", "propagation BA", "{:.3f}"),
    ("rho", "Spearman", "{:.3f}"),
    ("is_p_misses", "IS-P misses", "{:.0f}"),
    ("picrotoxin_censored", "picrotoxin censored", "{:.0f}"),
    ("ignite_epg", "E-PG ignites", "{:.0%}"),
    ("ignite_pen2", "P-EN2 ignites", "{:.0%}"),
]


def main(seeds: int, *, candidate: bool = False) -> int:
    """The scorecard at the frozen identity, or under 13A's candidate for the whole brain."""
    t0 = time.perf_counter()
    c = connectome.load()
    routes = contextlib.nullcontext()
    if candidate:  # the level on every KC-to-MBON edge and the APL-to-MBON weight (loop.py)
        c = loop.apl_graph(c, loop.APL_AT)
        routes = operating.routes(loop.level_table(loop.LEVEL))
        print(f"13A's candidate: KC-to-MBON level {loop.LEVEL:g}, APL-to-MBON {loop.APL_AT:g}")
    with routes:
        return scorecard(c, seeds, t0)


def scorecard(c: connectome.Connectome, seeds: int, t0: float) -> int:
    model_identity.print_identity(c, reflexes.PARAMS)
    print(f"PARAMS: {reflexes.PARAMS}")
    print_resistance(c)
    print(f"\n  gate on {seeds} seeds, held-out on {HELDOUT_SEEDS}, waveform on {waveform.SEEDS}, "
          f"propagation on {seeds}")  # fmt: skip
    print(f"\n  {'':12s}" + "".join(f"{label:>22s}" for _, label, _ in COLUMNS)
          + f"{'LC4 decay recorded':>20s}")  # fmt: skip
    r = evaluate(c, reflexes.PARAMS, seeds)
    print(f"  {'PARAMS':12s}" + "".join(fmt.format(r[key]).rjust(22) for key, _, fmt in COLUMNS)
          + f"{r['lc4_decay_rec']:20.0f}", flush=True)  # fmt: skip
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--candidate", action="store_true", help="13A's candidate on the whole brain")
    args = ap.parse_args()
    sys.exit(main(args.seeds, candidate=args.candidate))
