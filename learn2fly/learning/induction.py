"""Step 9's induction rows: the ceiling, the tonic rates, the start, the dose and the sensor."""

# The record is research/learning/induction.md, the plan docs/plans/2026-09-16-induction.md.
# Every row runs on learning.OneKC, the repository kernel on one KC and its tiling DAN cells.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the six induction rows share one instrument and one verdict

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import optimize, stats

from learn2fly.core import connectome
from learn2fly.learning import conditioning, learning, plasticity
from learn2fly.learning.learning import ISIS, PINNED, RECORD, OneKC
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Sequence

SEEDS = learning.SEEDS
LEAD_MS = 7000.0  # of silence before a cue, learning.OneKC.strength's own run-in
TAIL_MS = 10000.0  # from the cue's onset to the read
SAMPLE_MS = 25.0  # the messenger row samples cAMP and ER this often through a pairing
# Row 1's ceiling arms. The map is homogeneous of degree one in the strength and the ceiling,
# so a start given as a share of W_MAX reads the same ratios at every ceiling.
CEILINGS = (plasticity.W_MAX, 16.0, 32.0)
COMMON_SHARE = 0.4  # of W_MAX: the start the homogeneity row reads at every ceiling
HOMOGENEOUS = 1e-12  # the spread those ratios may show
GAIN_POINTS, GAIN_RANGE = 25, (1e-4, 20.0)  # eta_e in the reachability scan
ETA_A_BRACKET = (1e-7, 1e-2)  # eta_a follows Handler's forward pin inside this
FIXED_POINT_STARTS = (1.0, 2.0)  # two starts read one pairing's affine map and its fixed point
# Vrontou 2021 Fig 4's per-type baselines, `build_vrontou.py`, the sourced rate distribution.
# TONIC applies PPL1-gamma1pedc's CS- rate, 0.888657 Hz, to every tiling cell of every type.
REST_SPREAD = 0.05  # the resting share may vary this much across those rates
RATE_PRODUCT = 0.15  # the relaxation time constant times the rate may vary this much
RATE_HOURS = 72  # of background per rate, long enough to fit the slowest type's relaxation
RATE_READ_MIN, RATE_READS = 2.0, 60  # the first read, and the geometric reads out to RATE_HOURS
# Row 1's dose rows at Hige's 2 Hz. Both his compartments tile with one cell, so the anatomy
# gives them the same dose per spike and the instrument one curve.
PULSE_GAP_MS = 500.0
DOSES = (1, 2, 4, 8, 16, 32, 64, 120)
HIGE_ONE, ALPHA2_PULSES = 1, 120  # Hige S6F's single pulse in gamma1pedc, his 120 in alpha2sc
CLEARANCES = (100.0, 30.0)  # the adopted low-level constant and the bank's slow column
# Row 1's window rows, DAN onset before cue onset, s. Aso and Rubin 2016 read gamma1pedc
# relief when the DAN leads by 20 to 60 s; Handler's gamma4 peak is 1.2 s.
LEADS_S = (0.5, 1.2, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0)
RELIEF_S = 20.0  # the shortest lead Aso and Rubin's relief covers
HALF = 0.5  # of the peak write: the window's own half point
# Row 3's sensor bracket. Sun 2018 puts GRAB-DA1m's off constant at 0.7 s in cultured cells
# and about 3 s in slices; SENSOR_K is step 4's saturated and linear half-saturating dopamine.
SENSOR_OFFS = (learning.SENSOR_OFF, 3000.0)
SENSOR_SEARCH = (0.05, 1.895e3)  # ms: the off constants the largest admissible one is sought in
# Row 2's messenger comparison. Handler's Figs 6B, 6D, 6F and 6G are held out: no fit saw them.
ARM_PANELS = {"dopr1": "DopR1", "dopr2": "DopR2"}
PLASTICITY_PANEL = {"dopr1": "6F", "dopr2": "6G"}
ARM_TOL = 0.25  # a predicted plasticity ratio may sit this far from Handler's, as a share
MESSENGER_TOL = 0.30  # and a predicted messenger ratio to wild type this far from his
NEAR_ZERO = 0.1  # a target this small is read as absent, and the model's own value against it
GAIN_SCALES = (0.1, 0.3, 1.0, 3.0, 10.0)  # of the potentiation gain, the joint reachability row
SHAPE_RHO = 0.8  # Spearman over the six intervals against Fig 5E's shapes
BLOCKS = ("ceiling", "rates", "start", "dose", "window", "sensor", "messengers")


def base_rule() -> dict:
    """Candidate b's constants with the two gains refit on Handler's pins: the instrument's rule."""
    return OneKC({**learning.STEP3, "tau_k": learning.SCAN_K, **learning.clearance(100.0)}).solve()


def strength_after(toy: OneKC, isi: float, geometry: learning.Geometry, w0: float) -> float:
    """The strength after one pairing at `isi` from `w0`, on the silent background."""
    lead = LEAD_MS + max(0.0, -isi)
    events = toy.cue(lead, geometry) + toy.pulses(lead + isi, geometry)
    read = lead + max(geometry.cue_ms, TAIL_MS) + geometry.pulses[-1]
    return float(toy.run(events, [read], w0=w0)[0, 0])


def affine_map(toy: OneKC, isi: float, geometry: learning.Geometry) -> tuple[float, float, float]:
    """One pairing's map `w -> a w + b` read from two starts, and its own fixed point."""
    # Every update is affine in the strength, so two starts identify the map exactly and the
    # fixed point says which way the pairing moves a strength that starts above or below it.
    lo, hi = FIXED_POINT_STARTS
    w_lo, w_hi = (strength_after(toy, isi, geometry, w0) for w0 in (lo, hi))
    a = (w_hi - w_lo) / (hi - lo)
    b = w_lo - a * lo
    return a, b, b / (1 - a) if a < 1 else np.inf


def ceiling_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 1's ceiling: the pins from a common share of every ceiling, then from each own rest."""
    rule, want = base_rule(), learning.targets()
    print(f"\n== the ceiling: gains {  {k: rule[k] for k in ('eta_a', 'eta_e')} }; Handler's "
          f"pins {want}; the start as a share {COMMON_SHARE:g} of W_MAX")  # fmt: skip
    rows = []
    for ceiling in CEILINGS:
        toy = OneKC({**rule, "w_max": ceiling})
        start = COMMON_SHARE * ceiling
        shared = [toy.strength(isi, w0=start) / start for isi in PINNED]
        rest, hours = toy.rest()
        rows.append({"w_max": ceiling, "share_start": start,
                     **{f"share_{isi:g}": v for isi, v in zip(PINNED, shared, strict=True)},
                     "rest": rest, "rest_share": rest / ceiling, "settled_h": hours,
                     **{f"rest_{isi:g}": toy.strength(isi, w0=rest) / rest
                        for isi in PINNED}})  # fmt: skip
    table = pd.DataFrame(rows)
    learning.show(table, 6)
    spread = max(float(table[f"share_{isi:g}"].std()) for isi in PINNED)
    return [
        (f"ceiling: the pinned ratios from a common share spread {spread:.3g}, within "
         f"{HOMOGENEOUS:g}: the ceiling is a scale and not headroom", spread <= HOMOGENEOUS),
        (f"ceiling: some ceiling reaches Handler's backward pin {want[-1200.0]:.3f} from its own "
         f"rest, best {table['rest_-1200'].max():.4f}",
         bool((table["rest_-1200"] >= want[-1200.0]).any())),
    ], table  # fmt: skip


def reach_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 1's reachability: at each eta_e, eta_a on the forward pin, read from that rule's rest."""
    # The resting share is the gain ratio, so a refit moves the start it is read from: this scan
    # solves the pins and the rest together, where the audit's item 5 made one pass from a rest.
    base, want = base_rule(), learning.targets()
    print(
        f"\n== reachability: {GAIN_POINTS} values of eta_e, eta_a on the forward pin "
        f"{want[500.0]:.4f} at each, every ratio read from that rule's own measured rest"
    )
    rows = []
    for eta_e in np.geomspace(*GAIN_RANGE, GAIN_POINTS):
        toy = OneKC({**base, "eta_e": float(eta_e)})

        def forward(log_a: float, kc: OneKC = toy) -> float:
            kc.rule = {**kc.rule, "eta_a": float(np.exp(log_a))}
            return np.log(kc.strength(PINNED[0]) / want[PINNED[0]])

        try:  # the solver's last probe need not be its root, so the gain is set from the root
            toy.rule = {**toy.rule,
                        "eta_a": float(np.exp(optimize.brentq(forward, *np.log(ETA_A_BRACKET),
                                                              xtol=1e-9)))}  # fmt: skip
        except ValueError:
            continue
        rest, hours = toy.rest()
        fixed = affine_map(toy, PINNED[1], learning.HANDLER)[2]
        rows.append({"eta_e": float(eta_e), "eta_a": toy.rule["eta_a"], "rest": rest,
                     "rest_share": rest / toy.rule["w_max"], "settled_h": hours,
                     "forward_from_rest": toy.strength(PINNED[0], w0=rest) / rest,
                     "backward_from_rest": toy.strength(PINNED[1], w0=rest) / rest,
                     "backward_fixed_point": fixed})  # fmt: skip
    table = pd.DataFrame(rows)
    learning.show(table, 5)
    best = float(table.backward_from_rest.max())
    print(
        f"the backward pairing's own fixed point stays below the rest at every gain: "
        f"{int((table.backward_fixed_point < table.rest).sum())} of {len(table)} rows"
    )
    return [
        (
            f"reachability: some gain pair reaches the backward pin {want[-1200.0]:.3f} from "
            f"its own rest, best {best:.4f}",
            best >= want[-1200.0],
        ),
    ], table


def vrontou_rates() -> pd.DataFrame:
    """Vrontou Fig 4's pre-odour baselines per PPL1 type, the sourced tonic rate distribution."""
    df = pd.read_parquet("data/vrontou-2021/vrontou.parquet")
    baselines = df[df.measure == "baseline"]
    return baselines.groupby("type").value.mean().sort_values().reset_index(name="dan_hz")


def relaxation_at(toy: OneKC, hours: int = RATE_HOURS) -> tuple[float, float]:
    """The strength's asymptote and relaxation time constant from the anatomical start."""
    # The reads are geometric: a rate that settles in minutes and one that takes a day are both
    # identified from the same schedule, where a linear one resolves only the slower.
    reads = np.geomspace(RATE_READ_MIN, hours * 60, RATE_READS) * 60000.0
    curve = toy.run([], reads, w0=plasticity.W_START, tonic=True, seeds=SEEDS, seed=100).mean(0)
    return learning.relaxation(reads / 1000.0, curve)


def rates_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 1's rate distribution: each Vrontou type's own rate through the one-tiling instrument."""
    rule = base_rule()
    types = vrontou_rates()
    print(
        f"\n== the tonic rates: Vrontou Fig 4's six PPL1 baselines at one tiling cell, "
        f"{RATE_HOURS} h each, beside TONIC's {learning.TONIC['dan_hz']:g} Hz"
    )
    rows = []
    for row in types.itertuples():
        background = {**learning.TONIC, "dan_hz": float(row.dan_hz)}
        toy = OneKC(rule, learning.TILING["gamma1pedc"], background=background)
        w, tau = relaxation_at(toy)
        closed = learning.resting(rule, float(row.dan_hz), learning.TONIC["kc_hz"])
        rows.append({"type": row.type, "dan_hz": row.dan_hz, "w_star": w,
                     "rest_share": w / rule["w_max"], "tau_min": tau / 60,
                     "tau_x_hz": tau * row.dan_hz / 60, "closed_w": closed[0],
                     "closed_tau_min": closed[1] / 60})  # fmt: skip
    table = pd.DataFrame(rows)
    learning.show(table, 5)
    share, product = table.rest_share, table.tau_x_hz
    spread = float(share.max() / share.min() - 1)
    drift = float(product.max() / product.min() - 1)
    return [
        (
            f"rates: the resting share spreads {spread:.4f} across the six sourced rates, within "
            f"{REST_SPREAD:g}: the rest is the gain ratio and not the rate",
            spread <= REST_SPREAD,
        ),
        (
            f"rates: the relaxation time constant times the rate spreads {drift:.4f}, within "
            f"{RATE_PRODUCT:g}: a rate sets the clock and not the resting point",
            drift <= RATE_PRODUCT,
        ),
    ], table


def handler_rows(toy: OneKC, start: float) -> tuple[learning.Bounds, dict]:
    """Handler's six intervals from `start`: the withheld bounds through `learning.bounds`."""
    changes = [toy.strength(isi, w0=start) / start - 1 for isi in ISIS]
    rows = learning.bounds(pd.DataFrame({"isi_ms": ISIS, "change": changes}))
    return rows, {f"change_{isi / 1000:g}": v for isi, v in zip(ISIS, changes, strict=True)}


def start_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 1's start: Handler's explant and Hige's in vivo preparation read from 1 and the rest."""
    rule = base_rule()
    gamma4 = OneKC(rule, learning.TILING["gamma4"])
    gamma1 = OneKC(rule, learning.TILING["gamma1pedc"])
    rest4, rest1 = gamma4.rest()[0], gamma1.rest()[0]
    print(
        f"\n== the start: gamma4 rests at {rest4:.4f} and gamma1pedc at {rest1:.4f}; "
        f"the fit's declared start is {learning.FIT_START:g}"
    )
    rows, table = [], []
    for name, start in (("explant start 1", learning.FIT_START), ("the tonic rest", rest4)):
        print(f"Handler's six intervals from {name}:")
        got, changes = handler_rows(gamma4, start)
        rows += [(f"start {name}: {label}", ok) for label, ok in got]
        table.append({"preparation": f"Handler, {name}", "start": start, **changes})
    for name, start in (("start 1", learning.FIT_START), ("the tonic rest", rest1)):
        forward = gamma1.strength(conditioning.FORWARD_MS, RECORD, w0=start) / start
        backward = gamma1.strength(learning.HIGE_BACKWARD, RECORD, w0=start) / start
        one = gamma1.strength(learning.HIGE_ONE_PULSE_MS, learning.ONE_PULSE, w0=start) / start
        cell = 1 - learning.whole_cell(forward, start)  # the audit's conditional map at the start
        table.append({"preparation": f"Hige gamma1pedc, {name}", "start": start,
                      "forward_strength": forward, "forward_whole_cell_fall": cell,
                      "one_pulse_strength": one, "backward_strength": backward})  # fmt: skip
        rows.append((f"Hige backward from {name}: strength ratio {backward:.4f} is the null "
                     f"Fig 1J reads, within {ARM_TOL:g}",
                     abs(backward - 1) <= ARM_TOL))  # fmt: skip
    got = pd.DataFrame(table)
    learning.show(got, 4)
    return rows, got


def train(pulses: int) -> learning.Geometry:
    """Hige's protocol at `pulses` pulses: 2 Hz under a cue that lasts as long as the train."""
    cue = max(RECORD.cue_ms, PULSE_GAP_MS * pulses)
    return learning.Geometry(cue, RECORD.hz, tuple(PULSE_GAP_MS * k for k in range(pulses)),
                             read_ms=RECORD.cue_ms)  # fmt: skip


def dose_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 1's dose sigmoid: the write against the pulse count, at each tiling and clearance."""
    print(
        f"\n== the dose: {DOSES} pulses at {1000 / PULSE_GAP_MS:g} Hz from each column's own "
        f"rest; Hige S6F induces gamma1pedc LTD with {HIGE_ONE} pulse where his alpha2sc "
        f"protocol needs {ALPHA2_PULSES}; tiling cells {learning.TILING}"
    )
    rows = []
    for low in CLEARANCES:
        constants = {**learning.STEP3, "tau_k": learning.SCAN_K, **learning.clearance(low)}
        rule = OneKC(constants).solve()
        for name, cells in learning.TILING.items():
            toy = OneKC(rule, cells)
            rest = toy.rest()[0]
            for pulses in DOSES:
                w = strength_after(toy, conditioning.FORWARD_MS, train(pulses), rest)
                rows.append({"clearance_ms": low, "compartment": name, "tiling": cells,
                             "pulses": pulses, "rest": rest,
                             "write": (rest - w) / rest})  # fmt: skip
    table = pd.DataFrame(rows)
    learning.show(table.pivot_table(index=["clearance_ms", "compartment"], columns="pulses",
                                    values="write"), 4)  # fmt: skip
    adopted = table[table.clearance_ms == CLEARANCES[0]].set_index(["compartment", "pulses"]).write
    one, many = adopted[("gamma1pedc", HIGE_ONE)], adopted[("alpha2sc", ALPHA2_PULSES)]
    short = adopted[("alpha2sc", HIGE_ONE)]
    print(
        f"gamma1pedc's {HIGE_ONE} pulse writes {one:.4f}, where alpha2sc's writes {short:.4f} "
        f"and only its {ALPHA2_PULSES} pulses write {many:.4f}: Hige induces LTD with one "
        "pulse in gamma1pedc and with 120 in alpha2sc, where four fail"
    )
    return [
        (
            f"dose: one pulse writes less in alpha2sc than in gamma1pedc, {short:.4f} against "
            f"{one:.4f}, as Hige's two protocols order them",
            short < one,
        ),
    ], table


def window_block(rule: dict | None = None) -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 1's potentiation window: the write against the DAN's lead, at gamma4 and gamma1pedc."""
    rule = base_rule() if rule is None else rule
    print(
        f"\n== the window: the DAN train leading the cue by {LEADS_S} s, from each column's "
        f"own rest; Aso and Rubin read gamma1pedc relief at {RELIEF_S:g} to 60 s. A tiling "
        "count divides the dose, so the two rows differ only through the rest each settles at"
    )
    rows = []
    for name in ("gamma4", "gamma1pedc"):
        toy = OneKC(rule, learning.TILING[name])
        rest = toy.rest()[0]
        for lead in LEADS_S:
            w = strength_after(toy, -1000.0 * lead, RECORD, rest)
            rows.append({"compartment": name, "lead_s": lead, "rest": rest,
                         "change": (w - rest) / rest})  # fmt: skip
    table = pd.DataFrame(rows)
    learning.show(table.pivot_table(index="compartment", columns="lead_s", values="change"), 5)
    at = table[table.compartment == "gamma1pedc"].set_index("lead_s").change
    peak = float(at.abs().max())
    return [
        (
            f"window: at a {RELIEF_S:g} s lead gamma1pedc still writes "
            f"{abs(at[RELIEF_S]) / peak:.4f} of its peak, at least {HALF:g}",
            abs(at[RELIEF_S]) >= HALF * peak,
        ),
    ], table


def sensor_arm(low: float, k: float, off: float) -> dict | None:
    """The clearance a sensor with off constant `off` leaves, or None when it pins none."""
    # A sensor held above its half-saturating dopamine decays more slowly than the dopamine
    # driving it, so an off constant at or above Handler's 1.9 s train decay pins no clearance.
    try:
        return learning.sensor(low, k, off)
    except ValueError:
        return None


def sensor_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 3's bracket: each sensor arm's pinned clearance and the induction rows under it."""
    print(
        f"\n== the sensor bracket: off constants {SENSOR_OFFS} ms at half-saturating dopamine "
        f"{learning.SENSOR_K} pulse units, against Handler's {plasticity.RULE['tau_d']:g} ms "
        "train decay"
    )
    rows, table = [], []
    for k in learning.SENSOR_K:
        largest = optimize.brentq(
            lambda off, half=k: 1.0 if sensor_arm(100.0, half, off) is None else -1.0,
            *SENSOR_SEARCH, xtol=1.0,
        )  # fmt: skip
        print(
            f"half-saturating dopamine {k:g}: the largest off constant that pins a clearance "
            f"is {largest:.0f} ms"
        )
        for off in SENSOR_OFFS:
            pins = sensor_arm(100.0, k, off)
            table.append({"k_hill": k, "off_ms": off, "largest_off_ms": largest,
                          "km": None if pins is None else pins["km"],
                          "vmax": None if pins is None else pins["vmax"]})  # fmt: skip
            rows.append((f"sensor: an off constant of {off:g} ms pins a clearance at "
                         f"half-saturating dopamine {k:g}", pins is not None))  # fmt: skip
            if pins is None:
                continue
            got, measured = learning.candidate_rows(f"3: sensor off {off:g} ms, K {k:g}",
                                                    {"tau_k": learning.SCAN_K, **pins})  # fmt: skip
            for label, ok in got:
                print(f"  {'holds' if ok else 'MISS '}: {label}")
            table[-1] |= {"held": sum(bool(ok) for _, ok in got), "rows": len(got),
                          "hige_forward": measured["hige_forward"],
                          "rest_31": measured["rest_31"],
                          "s4_40_1": measured["s4_40_1"]}  # fmt: skip
    got = pd.DataFrame(table)
    learning.show(got, 5)
    return rows, got


def panel(name: str) -> pd.Series:
    """One digitized Handler panel, indexed by its own series and x."""
    df = learning.handler()
    return df[df.panel == name].set_index(["series", "x"]).value


def mbon_ratio(name: str, genotype: str, direction: str) -> float:
    """A gamma-4 MBON panel's post over pre for one genotype and direction."""
    values = panel(name)
    series = f"{genotype} gamma4 MBON dF/F"
    return float(values[(series, f"{direction} post")] / values[(series, f"{direction} pre")])


def observables(toy: OneKC, isi: float, arm: str, w0: float) -> tuple[float, float, float]:
    """One pairing's peak cAMP, peak ER release and final strength, sampled through the trial."""
    lead = LEAD_MS + max(0.0, -isi)
    geometry = learning.HANDLER
    events = toy.cue(lead, geometry) + toy.pulses(lead + isi, geometry)
    end = lead + max(geometry.cue_ms, TAIL_MS) + geometry.pulses[-1]
    w = toy.run(events, np.arange(SAMPLE_MS, end + SAMPLE_MS, SAMPLE_MS), w0=w0, arm=arm,
                watch=True)  # fmt: skip
    samples = toy.last.samples
    return (max(float(s[1][0]) for s in samples), max(float(s[2][0]) for s in samples),
            float(w[0, -1]) / w0)  # fmt: skip


def messenger_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """Row 2: each receptor arm's messengers and plasticity from the wild-type gains, no refit."""
    rule = base_rule()
    rows, got = messenger_rows(rule)
    return [*rows, dopr1_reachable(rule)], got


def messenger_rows(rule: dict) -> tuple[learning.Bounds, pd.DataFrame]:
    """Every arm's peak cAMP, ER release and strength at `rule`'s gains beside Handler's panels."""
    toy = OneKC(rule, learning.TILING["gamma4"])
    print(
        "\n== the messengers: every arm at the wild-type gains, no refit; Handler's Figs 6B, "
        "6D, 6F and 6G are held out and Fig 5E's shapes are development data"
    )
    rows, table = [], []
    for arm in ("wt", "dopr1", "dopr2", "gq"):
        for isi in ISIS:
            camp, er, ratio = observables(toy, isi, arm, learning.FIT_START)
            table.append({"arm": arm, "isi_ms": isi, "camp": camp, "er": er, "strength": ratio})
    got = pd.DataFrame(table)
    learning.show(got.pivot_table(index="arm", columns="isi_ms", values="strength"), 4)
    shapes = panel("5E")
    wt = got[got.arm == "wt"].set_index("isi_ms")
    for name, series, sign in (("cAMP", "KC cAMP dR/R", 1.0),
                               ("ER release", "KC ER calcium dF/F", -1.0)):  # fmt: skip
        measured = [float(shapes[(series, f"{isi / 1000:g}")]) * sign for isi in ISIS]
        model = wt.loc[list(ISIS), "camp" if name == "cAMP" else "er"].to_numpy()
        rho = float(stats.spearmanr(model, measured).statistic)
        print(f"wild-type {name} over the six intervals: Spearman {rho:.3f} against Fig 5E")
        rows.append((f"messengers: wild-type {name} shape {rho:.3f} against Fig 5E, at least "
                     f"{SHAPE_RHO:g}", rho >= SHAPE_RHO))  # fmt: skip
    for arm, genotype in ARM_PANELS.items():
        at = got[got.arm == arm].set_index("isi_ms")
        for isi, direction in zip(PINNED, ("forward", "backward"), strict=True):
            want = mbon_ratio(PLASTICITY_PANEL[arm], genotype, direction)
            model = float(at.loc[isi, "strength"])
            rows.append((f"messengers: {genotype} {direction} plasticity {model:.3f} against "
                         f"Fig {PLASTICITY_PANEL[arm]}'s {want:.3f}, within {ARM_TOL:.0%}",
                         abs(model / want - 1) <= ARM_TOL))  # fmt: skip
        # Handler's forward ER-calcium points sit at his own noise, +0.008 against the backward
        # release of -0.090, so only the backward direction carries a signal to bound ER on.
        for name, column, source, directions in (("cAMP", "camp", "6B", ("forward", "backward")),
                                                 ("ER", "er", "6D", ("backward",))):  # fmt: skip
            tail = "cAMP dR/R" if name == "cAMP" else "ER calcium dF/F"
            series, values, wild = f"{genotype} KC {tail}", panel(source), f"WT KC {tail}"
            for direction in directions:
                isi = PINNED[0] if direction == "forward" else PINNED[1]
                want = float(values[(series, direction)] / values[(wild, direction)])
                base = float(wt.loc[isi, column])
                model = float(at.loc[isi, column]) / base if base else np.nan
                rows.append(messenger_row(genotype, direction, name, source, (model, want)))
    er = panel("6D")
    release = -float(er[("WT KC ER calcium dF/F", "forward")] /
                     er[("WT KC ER calcium dF/F", "backward")])  # fmt: skip
    model = float(wt.loc[PINNED[0], "er"] / wt.loc[PINNED[1], "er"])
    rows.append((f"messengers: wild-type forward ER release {model:.3f} of the backward release "
                 f"against Fig 6D's {release:.3f}, both under {NEAR_ZERO:g}",
                 abs(model) < NEAR_ZERO and abs(release) < NEAR_ZERO))  # fmt: skip
    forward = float(got.set_index(["arm", "isi_ms"]).strength[("dopr1", PINNED[0])])
    rows.append(
        (
            f"messengers: the DopR1 arm writes at all under forward pairing, strength "
            f"ratio {forward:.5f}",
            forward != 1.0,
        )
    )
    return rows, got


def messenger_row(genotype: str, direction: str, name: str, panel_name: str,
                  measured: tuple[float, float]) -> tuple[str, bool]:  # fmt: skip
    """One messenger's predicted share of wild type against Handler's, relative or against zero."""
    # A target under NEAR_ZERO is a signal Handler reads as absent, so the model is scored
    # against that floor and not against a ratio whose denominator is his noise.
    model, want = measured
    if abs(want) < NEAR_ZERO:
        held, how = abs(model) < NEAR_ZERO, f"both under {NEAR_ZERO:g}"
    else:
        held, how = abs(model / want - 1) <= MESSENGER_TOL, f"within {MESSENGER_TOL:.0%}"
    return (f"messengers: {genotype} {direction} {name} {model:.3f} of wild type against "
            f"Fig {panel_name}'s {want:.3f}, {how}", held)  # fmt: skip


def dopr1_reachable(rule: dict) -> tuple[str, bool]:
    """Whether one potentiation gain holds Fig 6E's wild-type pin and Fig 6F's DopR1 row."""
    # The arm deletes the depression gain alone, so its backward ratio is above the wild type's
    # at every gain. Fig 6F reads 1.698 below Fig 6E's 2.350, the other way round.
    toy = OneKC(rule, learning.TILING["gamma4"])
    wild, arm = learning.targets()[PINNED[1]], mbon_ratio("6F", "DopR1", "backward")
    rows, reached = [], False
    for scale in GAIN_SCALES:
        toy.rule = {**rule, "eta_e": rule["eta_e"] * scale}
        got = [toy.strength(PINNED[1], arm=a) for a in ("wt", "dopr1")]
        rows.append({"eta_e_scale": scale, "wt_backward": got[0], "dopr1_backward": got[1]})
        reached |= abs(got[0] / wild - 1) <= ARM_TOL and abs(got[1] / arm - 1) <= ARM_TOL
    learning.show(pd.DataFrame(rows), 4)
    print(
        f"Handler's wild-type backward pin is {wild:.4f} and his DopR1 backward {arm:.4f}, "
        "below it; the arm's ratio is above the wild type's at every gain"
    )
    return (
        f"messengers: one potentiation gain holds Fig 6E's {wild:.3f} and Fig 6F's "
        f"{arm:.3f} together, within {ARM_TOL:.0%}",
        reached,
    )


def main(only: Sequence[str] | None = None) -> int:
    """Every block under the rule hash; nonzero on a miss or a failed block."""
    circ = conditioning.circuit(connectome.load())
    # Every row runs on the instrument's own refit and not on the frozen rule, so the identity
    # line names that rule and the frozen one it departs from.
    rule = base_rule()
    blocks = {"ceiling": (ceiling_block, reach_block), "rates": (rates_block,),
              "start": (start_block,), "dose": (dose_block,), "window": (window_block,),
              "sensor": (sensor_block,), "messengers": (messenger_block,)}  # fmt: skip
    return learning.report(
        blocks,
        only,
        "data/induction-step9.parquet",
        lambda name: learning.identity(
            circ,
            reflexes.PARAMS,
            rule,
            block=name,
            instrument="induction",
            tonic=learning.TONIC,
            start=learning.FIT_START,
            frozen=plasticity.rule_hash(),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=BLOCKS, help="the blocks to run")
    raise SystemExit(main(ap.parse_args().blocks))
