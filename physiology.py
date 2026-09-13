"""Step 7c: the two per-neuron rules pinned from recordings, never fit, through every benchmark."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace

import numpy as np

import connectome
import heldout
import lif
import propagation
import reflexes
import waveform

# Nagel, Hong and Wilson 2015, the ORN to PN synapse under 10 Hz trains: the EPSC keeps 0.78 of
# its amplitude per spike and recovers with 893 ms; the unitary EPSP is 7 mV in DM6 and VM2 PNs.
RETAINED, TAU_REC_MS, UNITARY_PN_MV = 0.78, 893.0, 7.0
GLOMERULI = {"DM6": ("ORN_DM6", "DM6_adPN"), "VM2": ("ORN_VM2", "VM2_adPN")}
HELDOUT_SEEDS = 3


def epsp_peak(p: lif.Params) -> float:
    """Peak mV of one synapse's EPSP per unit of `g` increment at `p`."""
    t = np.arange(0, 10 * p.tau_m, p.dt)
    shape = np.exp(-t / p.tau_m) - np.exp(-t / p.tau_s)
    return float(p.tau_s / (p.tau_m - p.tau_s) * shape.max())


def size_power(c: connectome.Connectome, p: lif.Params) -> tuple[float, list[str]]:
    """The exponent that lifts the model's ORN to PN unitary EPSP to Nagel's 7 mV, GF fixed."""
    # Per glomerulus: the median synapses one ORN puts on one PN times the per-synapse peak at
    # `p` is the model's unitary EPSP; (SIZE_REF / in_synapses) ** power closes the gap.
    powers, lines = [], []
    for glom, (orn_type, pn_type) in GLOMERULI.items():
        orns, pns = c.select([orn_type]), c.select([pn_type])
        per_pair = np.median([c.synapses(np.array([i]), pns) / pns.size for i in orns])
        in_syn = np.median(c.in_synapses[pns])
        model_mv = per_pair * p.gain * p.w_syn * epsp_peak(p)
        power = np.log(UNITARY_PN_MV / model_mv) / np.log(lif.SIZE_REF / in_syn)
        powers.append(power)
        lines.append(f"  {glom}: {orns.size} ORNs, {pns.size} PNs at {in_syn:,.0f} input synapses, "
                     f"{per_pair:.1f} synapses per pair, model EPSP {model_mv:.2f} mV against "
                     f"{UNITARY_PN_MV:.0f}: power {power:.3f}")  # fmt: skip
    return float(np.mean(powers)), lines


def variants(c: connectome.Connectome) -> tuple[dict[str, lif.Params], list[str]]:
    """identical (PARAMS), depression, size and both, every number from a paper."""
    p = reflexes.PARAMS
    power, lines = size_power(c, p)
    depression = {"release": 1 - RETAINED, "tau_rec": TAU_REC_MS}
    return {
        "identical": p,
        "depression": replace(p, **depression),
        "size": replace(p, size_power=power),
        "both": replace(p, size_power=power, **depression),
    }, lines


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
        out["lc4_decay"] = at.loc[("lc4", 40, "decay_ms"), "sim"]
        out["lc4_decay_rec"] = at.loc[("lc4", 40, "decay_ms"), "recorded"]
    except OverflowError:
        out |= {"gf_r2": np.nan, "lc4_decay": np.nan, "lc4_decay_rec": np.nan}
    out |= propagation.evaluate(c, p, propagation.targets(), seeds)
    return out


COLUMNS = [
    ("gate_failed", "gate checks failed", "{:.0f}"),
    ("heldout_ba", "held-out BA", "{:.3f}"),
    ("gf_r2", "GF R2 r/v 40", "{:.2f}"),
    ("lc4_decay", "LC4 decay ms", "{:.0f}"),
    ("ba", "propagation BA", "{:.3f}"),
    ("rho", "Spearman", "{:.3f}"),
    ("is_p_misses", "IS-P misses", "{:.0f}"),
    ("picrotoxin_saturated", "picrotoxin saturated", "{:.0f}"),
    ("ignite_epg", "E-PG ignites", "{:.0%}"),
    ("ignite_pen2", "P-EN2 ignites", "{:.0%}"),
]


def main(seeds: int, only: list[str] | None) -> int:
    t0 = time.perf_counter()
    c = connectome.load()
    vs, lines = variants(c)
    print(f"PARAMS: {reflexes.PARAMS}")
    print(f"depression: release {1 - RETAINED:.2f}, tau_rec {TAU_REC_MS:.0f} ms (Nagel 2015); "
          "size rule from the unitary ORN to PN EPSP:")  # fmt: skip
    print("\n".join(lines))
    print(f"  size_power {vs['size'].size_power:.3f}; gate on {seeds} seeds, held-out on "
          f"{HELDOUT_SEEDS}, waveform on {waveform.SEEDS}, propagation on {seeds}")  # fmt: skip
    print(f"\n  {'variant':12s}" + "".join(f"{label:>22s}" for _, label, _ in COLUMNS)
          + f"{'LC4 decay recorded':>20s}")  # fmt: skip
    for name, p in vs.items():
        if only and name not in only:
            continue
        r = evaluate(c, p, seeds)
        print(f"  {name:12s}" + "".join(fmt.format(r[key]).rjust(22) for key, _, fmt in COLUMNS)
              + f"{r['lc4_decay_rec']:20.0f}", flush=True)  # fmt: skip
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--only", nargs="*", help="variant names to run")
    a = ap.parse_args()
    sys.exit(main(a.seeds, a.only))
