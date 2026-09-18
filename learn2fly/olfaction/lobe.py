"""Step 12: the antennal lobe's inhibitory configurations under a PN leak pinned where recorded."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus
from learn2fly.olfaction import operating, siz

if TYPE_CHECKING:
    from collections.abc import Iterator

OUT = f"{DATA}/lobe-step12.parquet"
ALPN = ("class", "ALPN")
GLN = (("class", "ALLN"), ("nt", "gaba"))
# Gouwens and Wilson 2009: the PN's rest without ORN input and its in-vivo spread, the leak's
# pin and its two sensitivity arms; the rest under input, -44.8 uncorrected, n 12, 2 SEM 3.0.
LEAKS_MV = (operating.NO_INPUT_REST_MV, operating.NO_INPUT_REST_MV + operating.NO_INPUT_SPREAD_MV,
            operating.NO_INPUT_REST_MV - operating.NO_INPUT_SPREAD_MV)  # fmt: skip
REST_MV, REST_BAR_MV = lif.FAMILIES[ALPN][0], 3.0
SD_MV, SD_BAR = 3.4, 0.25  # Gouwens Fig 7A, one DM1 trace; the 25% is an assumption
RECORDED = "DM1_lPN"  # Gouwens' glomerulus: the voltage and SD rows are read on its PNs
# No PN GABA-A decay is sourced: the value before step 2, Nagel's nicotinic one in force, and 20.
TAU_I_MS = (5.0, lif.TAU_S[ALPN], 20.0)
INHIBITORY = ("gaba", "glutamate")
SEEDS, REST_MS = 6, 3000.0
VALIDATED = 3  # terminals per glomerulus whose probed `gb` checks the rate-based factor
SUSTAINED_HZ = 100.0  # the transform's late-over-peak read pools the ORN rates from here up
LATERAL = ("VM2", 50.0, 500.0)  # the glomerulus, the ORN rate and the ms of the lateral sign row
# Yaksi and Wilson 2010 Fig 4C, read by eye, n 37 pairs: the eLN-to-PN somatic coupling
# coefficient for hyperpolarisation and depolarisation of the eLN, the authors' underestimate.
COUPLING = {"hyperpolarisation": 0.0026, "depolarisation": 0.0088}
GATE_KEYS = ("weak_mn9", "quiet_return_hz", "quiet_mn9", "sugar_mn9", "rest_epn_hz", "rest_gln_hz",
             "odour_pn_rms")  # fmt: skip
GATE_SEEDS = ("weak_mn9", "quiet_return_hz", "quiet_mn9")  # the checks counted per passing seed
ROWS = ("voltage", "PN rate", "LN rate", "SD", "transform", "lateral sign")


@contextlib.contextmanager
def constrained(c: connectome.Connectome, leak_mv: float = LEAKS_MV[0]) -> Iterator[None]:
    """The PN's leak at `leak_mv`, its rest an output; the ORN route re-pinned at that leak."""
    # Kazama recorded the uEPSP with the antennae removed, so the 6.19 mV is read from this leak.
    kept = lif.FAMILIES, lif.IN_VIVO, lif.ORN_PN_GAIN, lif.ROUTES
    rest, v_th, _, tau_m = lif.FAMILIES[ALPN]
    lif.FAMILIES = lif.FAMILIES | {ALPN: (leak_mv, v_th, rest, tau_m)}
    lif.IN_VIVO = lif.IN_VIVO - {ALPN}
    try:
        lif.ORN_PN_GAIN = operating.physiological_gain(c)
        lif.ROUTES = lif.ROUTES | {operating.ORN_TO_PN: lif.orn_shares()}
        yield
    finally:
        lif.FAMILIES, lif.IN_VIVO, lif.ORN_PN_GAIN, lif.ROUTES = kept


@contextlib.contextmanager
def gaba_a(tau_i: float, *, matched: bool = True) -> Iterator[None]:
    """The PN's `gi` decaying over `tau_i`, each event's charge kept when `matched`."""
    kept = lif.TAU_I, lif.ROUTES
    scale = lif.TAU_S[ALPN] / tau_i if matched else 1.0
    rows = {}
    for nt in INHIBITORY:
        fast, slow = lif.ROUTES.get((("nt", nt), ALPN), (1.0, 0.0))
        rows[("nt", nt), ALPN] = (fast * scale, slow)
    lif.TAU_I, lif.ROUTES = lif.TAU_I | {ALPN: tau_i}, lif.ROUTES | rows
    try:
        yield
    finally:
        lif.TAU_I, lif.ROUTES = kept


def delivered(sub: connectome.Connectome, p: lif.Params, hz: np.ndarray) -> np.ndarray:
    """Per neuron, the presynaptic factor its mean `gb` gives under the senders' rates `hz`."""
    # `gb` decays over 563 ms under hundreds of LN spikes a second, so its mean stands for it;
    # `rest` prints the probed terminals' own time-mean factor beside this one.
    slow = np.maximum(-lif.conductances(sub, p)[1], 0)
    gb = np.bincount(sub.post, slow * hz[sub.pre] / 1000, sub.n) * lif.by_family(
        sub, lif.GABA_B, lif.TAU_GB
    )
    presynaptic = lif.by_family(sub, lif.PRESYNAPTIC, 0.0) > 0
    return np.where(presynaptic, 1 / (1 + gb / (lif.PRE_HALF * p.gain)), 1.0)


def excitation_share(g: np.ndarray, rule: dict[str, float]) -> tuple[float, float]:
    """The excitation share and the leak in mV that each alone rest a PN at REST_MV."""
    # Both at the PN's mean conductances: the share at the leak in force, the leak at the share 1.
    ge, gi, gs, gb = g
    v, r = REST_MV, rule["r"]
    inhibition = gi * (v - rule["e_i"]) + gb * (v - lif.E_K)
    want = ((v - rule["v_rest"]) / r + inhibition) / (lif.E_E - v)
    leak = v - r * ((ge + gs) * (lif.E_E - v) - inhibition)
    return float(want / (ge + gs)), float(leak)


def steady_drive(f: float, hz: float) -> float:
    """An ORN's steady charge per second at presynaptic factor `f`, over its undepressed one."""
    # The factor scales release and depletion alike (`lif._kernel`), so each resource settles
    # at 1 / (1 + u f r tau) and the drive saturates at 1 / (u tau) whatever the factor.
    u, tau, u2, tau2 = lif.DEPRESSION[operating.ORN]
    q = lif.ORN_SLOW_CHARGE
    return (1 - q) * f / (1 + u * f * hz * tau / 1000) + q * f / (1 + u2 * f * hz * tau2 / 1000)


def needed_factor(share: float, f: float, hz: float) -> float:
    """The presynaptic factor whose steady drive is `share` of the drive at `f`."""
    want, lo, hi = share * steady_drive(f, hz), 1e-6, 1e3
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if steady_drive(mid, hz) < want else (lo, mid)
    return float(np.sqrt(lo * hi))


def rest(sub: connectome.Connectome, p: lif.Params, seeds: int = SEEDS) -> dict[str, float]:
    """The lobe at rest under the tables in force: every resting row, per recorded glomerulus."""
    pns = np.concatenate([sub.select([t]) for t in siz.PROBED])
    orns = [sub.select([f"ORN_{t.split('_')[0]}"]) for t in siz.PROBED]
    probe = np.concatenate([pns, *(o[:VALIDATED] for o in orns)])
    got = parallel.run_many([lif.Job(sub, p, REST_MS, [], s, probe) for s in range(seeds)])
    hz = np.mean([np.bincount(s.neuron[s.t_ms >= 0], minlength=sub.n) for s in got], 0)
    hz /= REST_MS / 1000
    hz = np.where(lif.terminals(sub), lif.spontaneous(sub), hz)  # a terminal's raster is its rate
    rules = lif.rules(sub, p)
    decays = np.stack([rules[k][pns] for k in ("ag", "agi", "ags", "agb")], 1)[:, :, None]
    g = np.mean([s.g[: pns.size] for s in got], 0) / decays  # the step's conductance, as siz reads
    f, half = delivered(sub, p, hz), lif.PRE_HALF * p.gain
    probed = np.mean([(1 / (1 + s.g[pns.size :, 3] / half)).mean(1) for s in got], 0)
    epn = lif.family(sub, operating.EPN)
    out = {"pn_median": float(np.median(hz[epn])), "pn_mean": float(hz[epn].mean()),
           "pn_active": float((hz[epn] > 0).mean()),
           "gln_hz": float(hz[lif.family(sub, GLN)].mean()),
           "ln_hz": float(hz[(sub.neurons["class"] == "ALLN").to_numpy()].mean()),
           "censored": float(any(s.censored for s in got))}  # fmt: skip
    types = sub.neurons.type.to_numpy()[pns]
    for k, t in enumerate(siz.PROBED):
        at = np.flatnonzero(types == t)
        name = t.split("_")[0]
        out[f"v_{name}"] = float(np.mean([s.v[at].mean() for s in got]))
        out[f"sd_{name}"] = float(np.mean([s.v[at].std(1).mean() for s in got]))
        out[f"hz_{name}"] = float(hz[pns[at]].mean())
        out[f"f_{name}"] = float(f[orns[k]].mean())
        out[f"f_probed_{name}"] = float(probed[k * VALIDATED : (k + 1) * VALIDATED].mean())
        out[f"f_rate_{name}"] = float(f[orns[k][:VALIDATED]].mean())
        keys = ("r", "v_rest", "e_i")
        share, leak = np.mean([excitation_share(g[q].mean(1), {n: rules[n][pns[q]] for n in keys})
                               for q in at], 0)  # fmt: skip
        out[f"share_{name}"], out[f"leak_{name}"] = float(share), float(leak)
        own_hz = float(lif.spontaneous(sub)[orns[k]].mean())
        out[f"needed_{name}"] = needed_factor(share, out[f"f_{name}"], own_hz)
    return out


def lateral(sub: connectome.Connectome, p: lif.Params, seeds: int = 3) -> dict[str, float]:
    """One glomerulus's PNs under their own ORNs at a rate, alone and with every other ORN."""
    name, hz, ms = LATERAL
    own, pn = sub.select([f"ORN_{name}"]), sub.select([f"{name}_adPN"])
    others = np.setdiff1d(np.flatnonzero(lif.family(sub, operating.ORN)), own)
    t0 = operating.T0_MS
    arms = {"alone": [Stimulus(own, hz, t0, t0 + ms)],
            "with": [Stimulus(own, hz, t0, t0 + ms),
                     Stimulus(others, hz, t0, t0 + ms)]}  # fmt: skip
    jobs = [lif.Job(sub, p, t0 + ms, stimuli, s, pn) for stimuli in arms.values()
            for s in range(seeds)]  # fmt: skip
    got = parallel.run_many(jobs)
    out, at = {}, slice(p.steps(t0), None)
    for k, arm in enumerate(arms):
        runs = got[k * seeds : (k + 1) * seeds]
        starts = np.arange(t0, t0 + ms - operating.PEAK_MS + 1, 10)
        peaks = [max(s.rate(pn, t, t + operating.PEAK_MS) for t in starts) for s in runs]
        out[f"peak_{arm}"] = float(np.mean(peaks))
        out[f"v_{arm}"] = float(np.mean([s.v[:, at].mean() for s in runs]))
        out[f"exc_{arm}"] = float(np.mean([(s.g[:, 0, at] + s.g[:, 2, at]).mean() for s in runs]))
    return out


def coupling(sub: connectome.Connectome, p: lif.Params) -> pd.DataFrame:
    """Yaksi's coefficients on the graph's eLN-to-PN pairs: each recorded PN's shift in mV."""
    # A pair's conductance is its coefficient over the PN's resistance; the shift is the linear
    # steady state on the probed means, the PN's own synaptic load in its denominator.
    pns = sub.select([RECORDED])
    eln = lif.family(sub, lif.ELN)
    pairs = [np.flatnonzero((sub.post == j) & eln[sub.pre]) for j in pns]
    senders = np.unique(np.concatenate([sub.pre[e] for e in pairs]))
    probe = np.concatenate([pns, senders])
    s = parallel.run_many([lif.Job(sub, p, 1000.0, [operating.odour(sub)], 0, probe)])[0]
    windows = {"rest": (0.0, operating.ODOUR_MS[0]), "odour": (operating.ODOUR_MS[0] + 100,
                                                                operating.ODOUR_MS[1])}  # fmt: skip
    r = lif.resistance(sub)
    rows = []
    for k, (j, edges) in enumerate(zip(pns, pairs, strict=True)):
        contacts = np.abs(sub.weight[edges])
        col = pns.size + np.searchsorted(senders, sub.pre[edges])
        for window, (t0, t1) in windows.items():
            at = slice(p.steps(t0), p.steps(t1))
            v_pn, v_eln = s.v[k, at].mean(), s.v[col, at].mean(1)
            load = s.g[k, :, at].sum(0).mean()
            for reading, cc in COUPLING.items():
                spread = {"uniform": np.ones(edges.size), "contacts": contacts / contacts.mean()}
                for weights, w in spread.items():
                    g = cc / r[j] * w
                    shift = (g * (v_eln - v_pn)).sum() / (1 / r[j] + load + g.sum())
                    rows.append({"cell": int(j), "pairs": edges.size, "window": window,
                                 "reading": reading, "weights": weights, "v_pn": v_pn,
                                 "v_eln": float(v_eln.mean()), "g_total_ns": float(g.sum()),
                                 "shift_mv": float(shift)})  # fmt: skip
    return pd.DataFrame(rows)


def verdicts(row: dict[str, float]) -> dict[str, bool]:
    """ROWS' verdicts for one configuration; a row it did not run is absent."""
    name = RECORDED.partition("_")[0]
    (pn_lo, pn_hi), (ln_lo, ln_hi) = operating.REST_HZ["ALPN"], operating.REST_HZ["ALLN"]
    out = {"voltage": abs(row[f"v_{name}"] - REST_MV) <= REST_BAR_MV,
           "PN rate": pn_lo <= row["pn_median"] <= pn_hi,
           "LN rate": ln_lo <= row["ln_hz"] <= ln_hi,
           "SD": abs(row[f"sd_{name}"] / SD_MV - 1) <= SD_BAR}  # fmt: skip
    if "transform_r" in row:
        out["transform"] = bool(row["transform_ok"])
    if "peak_with" in row:  # a silent PN carries the sign in its excitation
        fell = (row["peak_with"] < row["peak_alone"]) if row["peak_alone"] > 0 else (
            row["exc_with"] < row["exc_alone"])  # fmt: skip
        out["lateral sign"] = bool(fell)
    return out


def print_rest(label: str, row: dict[str, float]) -> None:
    names = [t.split("_")[0] for t in siz.PROBED]
    print(f"  {label:34s} PN median {row['pn_median']:5.2f} mean {row['pn_mean']:6.2f} active "
          f"{row['pn_active']:4.0%}  LN {row['ln_hz']:5.2f} GABA LN {row['gln_hz']:5.2f}"
          f"{'  CENSORED' if row['censored'] else ''}")  # fmt: skip
    for key, title, width in (("v", "mV", "7.1f"), ("sd", "SD mV", "7.2f"), ("hz", "Hz", "7.2f"),
                              ("f", "delivered factor", "7.2f"),
                              ("share", "excitation share", "7.2f"),
                              ("leak", "or the leak, mV", "7.1f"),
                              ("needed", "needed factor", "7.3f")):  # fmt: skip
        print(f"    {title:18s}" + "".join(f"{n:>5s}{row[f'{key}_{n}']:{width}}" for n in names))
    print(
        "    the probed terminals' time-mean factor against the rate-based one: "
        + ", ".join(f"{n} {row[f'f_probed_{n}']:.2f} {row[f'f_rate_{n}']:.2f}" for n in names)
    )


def odour_rows(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params) -> dict:
    """The transform against Bhandawat's curves with its sustained read, and the lateral sign."""
    pred = operating.transform(c, p, 3)
    r, rms, _, ok = operating.score_transform(pred)
    high = pred[pred.orn_hz >= SUSTAINED_HZ]
    late = float(high.late_hz.sum() / max(high.pn_hz.sum(), 1e-9))
    row = {"transform_r": r, "transform_rms": rms, "transform_ok": ok, "late_over_peak": late,
           **lateral(sub, p)}  # fmt: skip
    operating.print_transform(pred)
    print(f"    the last {operating.PEAK_MS:.0f} ms over the peak from {SUSTAINED_HZ:.0f} Hz of "
          f"ORN input up: {late:.2f}; {LATERAL[0]} at {LATERAL[1]:.0f} Hz alone and with every "
          f"other ORN: peak {row['peak_alone']:.1f} and {row['peak_with']:.1f} Hz, "
          f"{row['v_alone']:.1f} and {row['v_with']:.1f} mV, excitation "
          f"{row['exc_alone']:.2f} and {row['exc_with']:.2f} nS")  # fmt: skip
    return row


def configurations(
    c: connectome.Connectome, p: lif.Params, seeds: int, *, full: bool
) -> list[dict]:
    """Every mechanism under each pinned leak: the resting rows, then the odour rows at the pin."""
    rows = []
    for leak in LEAKS_MV if full else LEAKS_MV[:1]:
        with constrained(c, leak):
            sub, _, _ = operating.antennal_lobe(c)
            scope = int(lif.family(sub, ALPN).sum())
            print(f"\nthe PN leak at {leak:.0f} mV on {scope} ALPN cells of the lobe, the ORN "
                  f"route re-pinned at {lif.ORN_PN_GAIN:.4f}; LNs keep their solved leak"
                  )  # fmt: skip
            for name, table in operating.MECHANISMS.items():
                with operating.routes(lif.ROUTES | table):
                    model_identity.print_identity(sub, p)
                    row = {"block": "rest", "leak_mv": leak, "mechanism": name}
                    row |= rest(sub, p, seeds)
                    print_rest(f"{name}, leak {leak:.0f}", row)
                    if full and leak == LEAKS_MV[0]:
                        row |= odour_rows(c, sub, p)
                    rows.append(row)
    return rows


def kinetics(c: connectome.Connectome, p: lif.Params, seeds: int) -> list[dict]:
    """The PN's GABA-A decay across its bracket at matched charge, under two configurations."""
    rows = []
    with constrained(c):
        sub, _, _ = operating.antennal_lobe(c)
        print("\nthe PN's GABA-A decay at matched charge per event, the leak at the pin")
        for name in ("fast", "all"):
            for tau in TAU_I_MS:
                with operating.routes(lif.ROUTES | operating.MECHANISMS[name]), gaba_a(tau):
                    row = {"block": "kinetics", "mechanism": name, "tau_i": tau,
                           "leak_mv": LEAKS_MV[0], **rest(sub, p, seeds)}  # fmt: skip
                print_rest(f"{name}, tau_i {tau:g} ms", row)
                rows.append(row)
    return rows


def print_coupling(c: connectome.Connectome, p: lif.Params, rest_rows: list[dict]) -> pd.DataFrame:
    """The coupling bound per mechanism, and the voltage row with the bound's shift added."""
    tables = []
    with constrained(c):
        sub, _, _ = operating.antennal_lobe(c)
        for name, routes in operating.MECHANISMS.items():
            with operating.routes(lif.ROUTES | routes):
                tables.append(coupling(sub, p).assign(block="coupling", mechanism=name))
    table = pd.concat(tables, ignore_index=True)
    wide = table.pivot_table("shift_mv", ["mechanism", "reading", "weights"], "window", sort=False)
    wide["lateral"] = wide.odour - wide.rest
    print(f"\nelectrical coupling bounded on {RECORDED}, {table.pairs.unique().tolist()} graph "
          f"pairs: Yaksi and Wilson 2010 Fig 4C's coefficients {COUPLING} over the PN's "
          f"resistance, {table.g_total_ns.min():.2f} to {table.g_total_ns.max():.2f} nS a cell; "
          "the linear shift in mV of the PN's mean voltage at rest and under ethyl butyrate, "
          "and their difference, the lateral excitation")  # fmt: skip
    print("  " + wide.round(2).to_string().replace("\n", "\n  "))
    name = RECORDED.partition("_")[0]
    at_pin = {r["mechanism"]: r[f"v_{name}"] for r in rest_rows
              if r["block"] == "rest" and r["leak_mv"] == LEAKS_MV[0]}  # fmt: skip
    for reading in COUPLING:
        shifted = {m: v + wide.rest[m, reading, "uniform"] for m, v in at_pin.items()}
        print(f"  the voltage row with the {reading} reading's shift: " + ", ".join(
            f"{m} {v:.1f} {'holds' if abs(v - REST_MV) <= REST_BAR_MV else 'MISS'}"
            for m, v in shifted.items()))  # fmt: skip
    return table


def gate(c: connectome.Connectome, seeds: int) -> list[dict]:
    """The whole-brain gate's taste and lobe rows under each arm; a censored seed is left out."""
    from learn2fly.validation import (
        reflexes,  # noqa: PLC0415 - the gate owns the trials and the checks
    )

    def split_e() -> contextlib.AbstractContextManager:  # ge back on 5 ms, its gain re-derived
        stack = contextlib.ExitStack()
        kept = lif.TAU_S, lif.ORN_PN_GAIN
        stack.callback(
            lambda: (setattr(lif, "TAU_S", kept[0]), setattr(lif, "ORN_PN_GAIN", kept[1]))
        )
        stack.enter_context(gaba_a(kept[0][ALPN], matched=False))
        lif.TAU_S = lif.TAU_S | {ALPN: TAU_I_MS[0]}
        lif.ORN_PN_GAIN = operating.physiological_gain(c)
        stack.enter_context(operating.routes(lif.ROUTES | {operating.ORN_TO_PN: lif.orn_shares()}))
        return stack

    def pinned(name: str) -> contextlib.AbstractContextManager:
        stack = contextlib.ExitStack()
        stack.enter_context(constrained(c))
        stack.enter_context(operating.routes(lif.ROUTES | operating.MECHANISMS[name]))
        return stack

    arms = {"the frozen model": contextlib.nullcontext,
            "gi alone on 5 ms": lambda: gaba_a(TAU_I_MS[0], matched=False),
            "ge alone on 5 ms": split_e,
            "leak pinned, GABA-A alone": lambda: pinned("fast"),
            "leak pinned, all three": lambda: pinned("all")}  # fmt: skip
    rows = []
    print(f"\nthe whole-brain gate, {seeds} seeds, no nulls: the seed mean of each read, the seeds "
          "passing the weak dose and the return, the checks passed on every seed")  # fmt: skip
    print(f"  {'arm':28s}" + "".join(f"{k:>16s}" for k in GATE_KEYS)
          + f"{'weak':>8s}{'return':>8s}{'MN9':>8s}{'green':>7s}")  # fmt: skip
    for label, arm in arms.items():
        with arm():
            model_identity.print_identity(c, reflexes.PARAMS)
            got = [reflexes.measure_many(c, [reflexes.PARAMS], s)[0] for s in range(seeds)]
        ms = [m for m in got if not isinstance(m, OverflowError)]
        checks = [reflexes.checks(m) for m in ms]
        keys = [k for k, _, _ in reflexes.CHECKS]
        red = [key for k, key in enumerate(keys) if not all(ch[k].ok for ch in checks)]
        green = len(keys) - len(red) if checks else 0
        ok = {k: sum(ch[keys.index(k)].ok for ch in checks) for k in GATE_SEEDS}
        mean = {k: float(np.mean([m[k] for m in ms])) if ms else np.nan for k in GATE_KEYS}
        print(f"  {label:28s}" + "".join(f"{mean[k]:16.3f}" for k in GATE_KEYS)
              + "".join(f"{ok[k]:8d}" for k in GATE_SEEDS) + f"{green:4d}/{len(keys)}"
              + (f"  {seeds - len(ms)} censored" if len(ms) < seeds else "")
              + "  red: " + ", ".join(red))  # fmt: skip
        rows.append({"block": "gate", "mechanism": label, **mean, "green": green,
                     "seeds": len(ms), **{f"{k}_seeds": n for k, n in ok.items()}})  # fmt: skip
    return rows


def print_verdict(rows: list[dict]) -> int:
    """The plan's three branches over the configurations at the pinned leak."""
    at_pin = [r for r in rows if r["block"] == "rest" and r["leak_mv"] == LEAKS_MV[0]]
    print(f"\nthe verdict at the pinned leak, {RECORDED}'s voltage {REST_MV} +- {REST_BAR_MV} mV, "
          f"the PN median in {operating.REST_HZ['ALPN']}, the LN mean in "
          f"{operating.REST_HZ['ALLN']}, the SD {SD_MV} +- {SD_BAR:.0%}, the transform's bars, "
          "the lateral sign")  # fmt: skip
    missed = {}
    for r in at_pin:
        v = verdicts(r)
        missed[r["mechanism"]] = [k for k in ROWS if not v.get(k, False)]
        print(f"  {r['mechanism']:14s}" + "".join(f"{k}: {'holds' if v.get(k) else 'MISS':6s} "
                                                  for k in ROWS))  # fmt: skip
    fewest = min(map(len, missed.values()))
    branch = 1 if fewest == 0 else 2 if fewest == 1 else 3
    best = [m for m, rows_ in missed.items() if len(rows_) == fewest]
    print(f"  branch {branch}: {', '.join(best)} misses {fewest} of {len(ROWS)} rows, "
          + "; ".join(f"{m}: {', '.join(missed[m]) or 'none'}" for m in best))  # fmt: skip
    return branch


BLOCKS = ("rest", "kinetics", "coupling", "gate")


def main(seeds: int, blocks: list[str], *, full: bool) -> int:
    t0 = time.perf_counter()
    c = connectome.load()
    p = lif.Params(gain=lif.NETWORK_GAIN)
    model_identity.print_identity(c, p)
    rows: list[dict] = []
    if "rest" in blocks:
        rows += configurations(c, p, seeds, full=full)
    if "kinetics" in blocks:
        rows += kinetics(c, p, seeds)
    tables = [pd.DataFrame(rows)] if rows else []
    if "coupling" in blocks:
        tables.append(print_coupling(c, p, rows))
    if "gate" in blocks:
        tables.append(pd.DataFrame(gate(c, seeds)))
    branch = print_verdict(rows) if "rest" in blocks and full else 0
    if blocks == list(BLOCKS) and full:
        pd.concat(tables, ignore_index=True).assign(branch=branch).to_parquet(OUT, index=False)
        print(f"\n{OUT}")
    print(f"{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--blocks", default=",".join(BLOCKS), help=f"a subset of {BLOCKS}")
    ap.add_argument("--quick", action="store_true", help="the pinned leak's resting rows alone")
    a = ap.parse_args()
    sys.exit(main(a.seeds, a.blocks.split(","), full=not a.quick))
