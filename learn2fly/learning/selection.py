"""Step 9R: nested candidates at matched acquisition, M1's transduction first."""

# The records are research/learning/causal-induction.md and
# research/learning/persistence-candidates.md, the plan docs/plans/2026-09-18-model-selection.md.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the candidates, their rows and the selection share one verdict

from __future__ import annotations

import argparse
import time
from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, sparse

from learn2fly.core import connectome, lif, session
from learn2fly.learning import (
    benchmark,
    causal,
    conditioning,
    induction,
    interference,
    learning,
    loop,
    persistence,
    plasticity,
)
from learn2fly.learning.learning import PINNED, OneKC
from learn2fly.mushroom_body import kenyon, representation
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.lif import Params

SEEDS = learning.SEEDS
ELIGIBILITIES = (0.0, 1.0, 3.0)  # the calcium sensor's order: absent, then 1 and 3
# sightline-ok: 26 - the product of three declared axes
VARIANTS = {f"{form}, {scale}, m {m:g}": causal.spec(scale, m, form)
            for form in causal.FORMS for scale in causal.SCALES for m in ELIGIBILITIES}  # fmt: skip
X0 = {"level": (1e-8, 0.03), "production": (1e-4, 0.03)}  # each form's refit start
REACH_GRID = (1e-3, 1e3, 40)  # eta_e over which a refused form's backward pin is sought
# The development rows by the labels `learning.candidate_rows` and `induction.messenger_rows`
# print, with the two pins themselves: they select. Every other row is held out.
DEVELOPMENT = ("a read at rest moves", "half the pairing's depression", "wild-type cAMP shape",
               "wild-type ER release shape")  # fmt: skip
M0_OFF_TARGET = 0.298  # candidate b's weak cell at 0.5 Hz over its cued write (gate.md)
# Handler's DopR1 rows, which branch 1 needs held together.
DOPR1 = ("DopR1 forward plasticity", "DopR1 backward plasticity", "DopR1 forward cAMP",
         "DopR1 backward cAMP", "DopR1 backward ER", "the DopR1 arm writes at all")  # fmt: skip
# The selected M1, declared from the transduction block's refit (data/selection-9r-m1.log): the
# production form at the sensor bracket's linear end with no calcium sensor.
M1_NAME = "production, linear, m 0"
M1 = {**VARIANTS[M1_NAME], "eta_a": 0.002619903181462796, "eta_e": 0.304802391744157}
DECLARED_TOL = 1e-9  # the declared gains against the block's own refit, relative
# Manoim Wolkovitz 2026 Fig 3A: mAChR-B's EC50 at two potentials, no Boltzmann; a spike's axonal
# peak, which the LIF's reset hides, is read at the second for 1 ms, an assumption.
MACHR_MV, MACHR_EC50 = (-80.0, 40.0), (516.0, 1470.0)
SPIKE_MV, SPIKE_MS = 40.0, 1.0
VOLTAGE_CELLS = 150  # probed KCs per group
VOLTAGE_TAIL_MS = 200.0  # after the odour's end, inside the window its membrane is read over
GATE_SHIFT = 0.9  # weak responders' EC50 over the called cells' at most this, for a gate
# The network's M1: the level solved at its rest over this span of REST_LEVEL, and one scalar
# on both gains matching the called cells' MBON05 write to M0's, solved in this bracket.
LEVEL_SPAN = (0.25, 0.5, 1.0, 2.0)
MATCH_BRACKET, MATCH_TOL = (0.05, 20.0), 1e-3
M0_SUMMARY = "research/assets/bundles/benchmark-19a/data/benchmark-19a-summary.parquet"
# M2's constants, declared before any row reads them; research/learning/persistence-candidates.md
# derives each: Zhao Fig 2B pins the protection, one record read's half gap the latent.
ZHAO_LOSS = 0.3493333333333334  # 1 - 48.8 / 75, persistence.ZHAO_PI
TAU_P = 1326105.4550059803  # ms: 20 min over ln(0.349333 / 0.141333), 0.141333 = 1 - 64.4 / 75
M2_LATENT = {"rho": 0.046209812037329684, "k_r": 5.0, "tau_t": 60000.0, "theta": 0.1}  # ln 2 / 15
LAM_BRACKET, PROTECT_ITERATIONS = (1e-4, 1e3), 4
DRAW_STRIDE = persistence.DRAW_STRIDE
ZHAO_FRESH_MIN = conditioning.ITI_MS / persistence.MINUTE  # A one trial before B, Zhao's 0 min
RECOVERY_MARGIN = 0.05  # of acquisition: a restored or a lost contrast smaller than this is none
SWAP_DELAY_MS, SWAP_READS, SWAP_READ_MS = 10 * 60000.0, 3, 10 * 60000.0
SWAP_CONTENT = 0.1  # of the trained content, or of the mock's own move: the swap's resolution
AXIS_SPAN_MS, AXIS_OFFSET_MS, OVERLAP_PAIRINGS = 40 * 60000.0, 1000.0, 3
AXES = {
    "delay": (10, 40, 120, 240),
    "reads": (0, 4, 16, 64),
    "distractors": (0, 1, 4, 8),
    "overlap": (0, 1, 2, 3),
}  # minutes, then counts; overlap counts three pairings' shared
# M3's module rows: MBON-alpha2sc as the silent store Yang reads, the readout's teachers, and
# PPL1-alpha'2alpha2, whose activity his recovery needs.
M3_STORE, M3_DAN, M3_TEACHERS = "MBON18", "PPL105", ("PPL101", "PAM07", "PAM08")
ROUTE_SHARE = 0.01  # of a target type's input synapses: a route below this does not reach it
COUPLED = {"M2-latent": 2, "M2-both": 3}  # variables per driver: the strength and M2's state
BLOCKS = ("transduction", "voltage", "anatomy", "stream", "persistence", "coupled")


class Network(NamedTuple):
    """The stream's preparation: 19A's circuit, its codes and its individuals."""

    circ: conditioning.Circuit
    p: Params
    code: benchmark.Codes
    named: set[str]
    seeds: int


def refit(spec: dict) -> dict:
    """The variant's two gains on Fig 6E's pins from the explant start; ValueError if unreached."""
    return OneKC(spec).solve(x0=X0[spec["form"]])


def reach(spec: dict) -> dict[str, float]:
    """Why a refused variant is refused: eta_a on the forward pin, then the backward pin's reach."""
    # The forward pairing is pure depression, so the forward pin fixes eta_a alone. The backward
    # ratio is then at most W_MAX exp(-D_b), whatever eta_e; D_b is that pairing's depression.
    want = learning.targets()

    def forward(log_a: float) -> float:
        toy = OneKC({**spec, "eta_a": float(np.exp(log_a)), "eta_e": 0.0})
        return np.log(toy.strength(PINNED[0]) / want[PINNED[0]])

    eta_a = float(np.exp(optimize.brentq(forward, np.log(1e-14), np.log(1e-2), xtol=1e-12)))
    backward = OneKC({**spec, "eta_a": eta_a, "eta_e": 0.0}).strength(PINNED[1])
    best = max(OneKC({**spec, "eta_a": eta_a, "eta_e": float(e)}).strength(PINNED[1])
               for e in np.geomspace(*REACH_GRID))  # fmt: skip
    return {"eta_a": eta_a, "d_forward": -np.log(want[PINNED[0]]), "d_backward": -np.log(backward),
            "reach": plasticity.W_MAX * backward, "best_backward": best}  # fmt: skip


def single_inputs(rule: dict) -> tuple[learning.Bounds, dict]:
    """Dopamine alone and KC spikes alone from gamma1pedc's rest, silent background: no write."""
    toy = OneKC(rule, learning.TILING["gamma1pedc"])
    rest, lead = toy.rest()[0], persistence.LEAD_MS
    read = lead + learning.RECORD.cue_ms + persistence.READ_MS + learning.RECORD.pulses[-1]
    alone = {"dopamine": toy.pulses(lead + conditioning.FORWARD_MS, learning.RECORD),
             "KC spikes": toy.cue(lead)}  # fmt: skip
    got = {name: float(toy.run(record, [read], w0=rest)[0, 0]) for name, record in alone.items()}
    return [(f"single input: {name} alone from the rest {rest:.4f} leaves {w:.6f}, exactly the "
             "start", w == rest) for name, w in got.items()], {"rest_1": rest}  # fmt: skip


def off_target(rule: dict) -> tuple[learning.Bounds, dict]:
    """The weak cell's log change at WEAK_HZ over the cued cell's, both at the variant's gains."""
    cued = np.log(interference.acquisition(rule))
    ratio = abs(interference.off_target(rule, interference.WEAK_HZ) / cued)
    return [(f"off-target: a weak cell at {interference.WEAK_HZ:g} Hz writes {ratio:.4f} of the "
             f"cued cell, under M0's {M0_OFF_TARGET}", ratio < M0_OFF_TARGET)], {
        "off_target": ratio, "cued_log": float(cued)}  # fmt: skip


def rows_of(name: str, rule: dict) -> tuple[learning.Bounds, dict]:
    """Every declared row at `rule`'s gains, each labelled development or held out."""
    got, measured = learning.candidate_rows(name, {**rule, "gains": "frozen"})
    messages, table = induction.messenger_rows(rule)
    at = table.set_index(["arm", "isi_ms"])
    measured |= {
        "dopr1_forward": at.strength[("dopr1", PINNED[0])],
        "dopr1_backward": at.strength[("dopr1", PINNED[1])],
        "dopr1_camp": at.camp[("dopr1", PINNED[0])] / at.camp[("wt", PINNED[0])],
        "dopr2_camp": at.camp[("dopr2", PINNED[0])] / at.camp[("wt", PINNED[0])],
        "dopr1_er": at.er[("dopr1", PINNED[1])] / at.er[("wt", PINNED[1])],
    }
    baseline, days = persistence.dopr2_block(SEEDS, rule)
    measured["dopr2_baseline"] = float(days.set_index("arm").loc["dopr2 of wt"].min())
    window, lead = induction.window_block(rule)
    peak = lead[lead.compartment == "gamma1pedc"].set_index("lead_s").change
    measured["relief_20s"] = float(abs(peak[induction.RELIEF_S]) / peak.abs().max())
    singles, rest = single_inputs(rule)
    weak, ratio = off_target(rule)
    rows = [*got, *messages, *baseline, *window, *singles, *weak]
    return [(f"{'development' if any(d in label for d in DEVELOPMENT) else 'held out'}: {label}",
             ok) for label, ok in rows], measured | rest | ratio  # fmt: skip


def counts(rows: learning.Bounds, kind: str) -> tuple[int, int, int]:
    """Held, scored and unsupported rows of one kind."""
    mine = [ok for label, ok in rows if label.startswith(kind)]
    kept = [bool(ok) for ok in mine if ok != learning.UNSUPPORTED]
    return sum(kept), len(kept), len(mine) - len(kept)


def transduction_block() -> tuple[learning.Bounds, pd.DataFrame]:
    """M0 and every M1 variant: refit on the pins, the development rows, then the held-out rows."""
    print(f"\n== M1's grid: {len(VARIANTS)} variants, each refit on Fig 6E's pins from the start "
          f"{learning.FIT_START:g}; Himmelreich's EC50s {causal.EC50_UM} uM, DAMB's Gs share "
          f"{causal.DAMB_GS}, the scales {causal.SCALES} uM per pulse unit, the sensor's K "
          f"{causal.ELIGIBILITY_K} and orders {ELIGIBILITIES}")  # fmt: skip
    candidates = {"M0, candidate b": induction.base_rule()}
    table, rows = [], []
    for name, spec in VARIANTS.items():
        try:
            candidates[name] = refit(spec)
        except ValueError as refused:
            got = reach(spec)
            print(f"\n== {name}: {refused}. With eta_a {got['eta_a']:.3g} on the forward pin, "
                  f"the -1.2 s pairing depresses {got['d_backward']:.3f} in log strength against "
                  f"the forward pairing's {got['d_forward']:.3f}, so W_MAX exp(-D_b) is "
                  f"{got['reach']:.3f}; the best backward ratio over eta_e is "
                  f"{got['best_backward']:.3f} against the pin's "
                  f"{learning.targets()[PINNED[1]]:.3f}")  # fmt: skip
            table.append({"candidate": name, "refit": False, **got})
            rows.append((f"{name}: development: the two-gain refit reaches Fig 6E's pins", False))
    grid = {}
    for name, rule in candidates.items():
        got, measured = rows_of(name, rule)
        grid[name] = got
        for label, ok in got:
            print(f"  {'n/a  ' if ok == learning.UNSUPPORTED else 'holds' if ok else 'MISS '}: "
                  f"{label}")  # fmt: skip
        dev, held = counts(got, "development"), counts(got, "held out")
        table.append({"candidate": name, "refit": True, "rule": plasticity.rule_hash(rule),
                      "dev_held": dev[0], "dev_rows": dev[1], "held": held[0], "rows": held[1],
                      "unsupported": held[2], **measured})  # fmt: skip
    got = pd.DataFrame(table)
    shown = ["candidate", "eta_a", "eta_e", "dev_held", "dev_rows", "held", "rows", "rest_31",
             "moved_31", "retained_31", "hige_forward", "s4_40_1", "dopr1_forward",
             "dopr1_backward", "dopr1_camp", "dopr1_er", "dopr2_camp", "dopr2_baseline",
             "relief_20s", "off_target"]  # fmt: skip
    print("\nM0 and M1's variants, the development rows held and the held-out rows held:")
    learning.show(got[got.refit][shown], 4)
    admitted = got[got.refit & (got.dev_held == got.dev_rows)
                   & (got.candidate != "M0, candidate b")]  # fmt: skip
    for name in got.candidate[got.refit]:
        dev = counts(grid[name], "development")
        rows.append((f"{name}: development rows hold, {dev[0]} of {dev[1]}", dev[0] == dev[1]))
    if admitted.empty:
        rows.append(("M1: some variant holds every development row", False))
        return rows, got
    chosen = admitted.sort_values(["held", "off_target"], ascending=[False, True]).candidate.iloc[0]
    drift = max(abs(candidates[chosen][k] / M1[k] - 1) for k in ("eta_a", "eta_e"))
    rows.append(
        (
            f"the declared M1 is the selected {chosen}, its gains within {drift:.2g} of the "
            f"refit, at most {DECLARED_TOL:g}",
            chosen == M1_NAME and drift <= DECLARED_TOL,
        )
    )
    print(f"\nthe selected M1, the most held-out rows then the least off-target write: {chosen}; "
          f"its held-out rows below are development data from here on")  # fmt: skip
    rows += [(f"selected {chosen}: {label}", ok) for label, ok in grid[chosen]
             if label.startswith("held out")]  # fmt: skip
    dopr1 = [ok for label, ok in grid[chosen] if any(d in label for d in DOPR1)]
    rows.append((f"branch 1: the selected M1 holds Handler's DopR1 rows, {sum(map(bool, dopr1))} "
                 f"of {len(dopr1)}", all(dopr1)))  # fmt: skip
    return rows, got


# The voltage arm's module row: what mAChR-B's measured voltage dependence can tell apart.


def ec50(v_mv: np.ndarray) -> np.ndarray:
    """mAChR-B's EC50 in nM at `v_mv`, log-linear through Manoim Wolkovitz's two points."""
    (v0, v1), (e0, e1) = MACHR_MV, MACHR_EC50
    return e0 * (e1 / e0) ** ((np.asarray(v_mv) - v0) / (v1 - v0))


def voltage_block(c: connectome.Connectome, net: Network) -> tuple[learning.Bounds, pd.DataFrame]:
    """A's called cells, weak responders and silent cells under A: their membrane and EC50."""
    members = groups(net)
    rng = np.random.default_rng(benchmark.DRAW_SEED)
    probe = {name: rng.choice(cells, min(VOLTAGE_CELLS, cells.size), replace=False)
             for name, cells in members.items()}  # fmt: skip
    cells = np.concatenate(list(probe.values()))
    table, run_circ = benchmark.configured(net.circ, benchmark.CANDIDATE)
    comp, n = learning.comps(c, run_circ), run_circ.sub.n
    t0, ms = kenyon.T0, kenyon.T0 + kenyon.ODOUR_MS + VOLTAGE_TAIL_MS
    window = (t0, t0 + kenyon.ODOUR_MS + VOLTAGE_TAIL_MS)
    print(f"\n== voltage: {benchmark.A} at Turner's dilution, {net.seeds} individuals on TONIC at "
          f"the stream's level {benchmark.REST_LEVEL:g}; {VOLTAGE_CELLS} probed KCs per group of "
          f"{ {k: v.size for k, v in members.items()} }; mAChR-B's EC50 log-linear through "
          f"{MACHR_EC50} nM at {MACHR_MV} mV, a spike read at {SPIKE_MV:g} mV for {SPIKE_MS:g} "
          "ms, an assumption")  # fmt: skip
    with operating.routes(table):
        brain = session.Session(run_circ.sub, net.p, range(net.seeds))
        brain.run(learning.RUN_IN_MS, learning.tonic_stimuli(comp, n, learning.RUN_IN_MS))
        odour = kenyon.odour_stimulus(run_circ.sub, net.named, benchmark.A, t0,
                                      net.code.dilution[benchmark.A])  # fmt: skip
        origin = brain.t_ms  # spikes come back on session time, the membrane from the run's 0
        got = brain.run(ms, learning.tonic_stimuli(comp, n, ms, [odour]), probe=cells)
    steps = np.arange(got[0].v.shape[1]) * net.p.dt
    inside = (steps >= window[0]) & (steps < window[1])
    rest = lif.rules(run_circ.sub, net.p)["v_rest"][cells]
    rows, at = [], 0
    for name, sample in probe.items():
        sel = slice(at, at + sample.size)
        at += sample.size
        v = np.concatenate([s.v[sel][:, inside] for s in got], 1)
        spikes = sum(s.count(sample, origin + window[0], origin + window[1])
                     for s in got) / (sample.size * net.seeds)  # fmt: skip
        share = spikes * SPIKE_MS / (window[1] - window[0])  # of the window a spike holds
        mean = (1 - share) * ec50(v).mean() + share * ec50(SPIKE_MV)
        rows.append({"group": name, "kcs": sample.size, "rest_mv": float(rest[sel].mean()),
                     "mean_mv": float(v.mean()), "depolarised_mv": float((v.mean(1)
                     - rest[sel]).mean()), "spikes": spikes, "ec50_nm": float(mean)})  # fmt: skip
    got = pd.DataFrame(rows)
    learning.show(got, 3)
    ratio = got.set_index("group").ec50_nm
    shift = float(ratio["weak"] / ratio["called"])
    gate = shift <= GATE_SHIFT
    print(
        f"the weak responders' EC50 is {shift:.4f} of the called cells', where a gate needs "
        f"at most {GATE_SHIFT:g}; the voltage arm {'selects' if gate else 'is the constant arm'}"
    )
    return [(f"voltage: weak responders read mAChR-B's EC50 at {shift:.4f} of the called cells', "
             f"at most {GATE_SHIFT:g} for the voltage arm to be a gate", gate)], got  # fmt: skip


# The network instruments: one episode's write by group, the level at a rule's rest, the match.


def level_at(c: connectome.Connectome, net: Network, rule: dict) -> float:
    """19A's level block at `rule`'s rest: Fig 4H's CS+ solved on the line through LEVEL_SPAN."""
    hige = conditioning.circuit(c, sub=net.circ.sub, **learning.HIGE)
    run_circ = hige._replace(sub=loop.apl_graph(hige.sub, loop.APL_AT))
    panel, cue = loop.DEVELOPMENT
    target = float(loop.targets().loc[loop.DEVELOPMENT, "value"])
    grid = pd.concat([benchmark.hige_at_rest(c, run_circ, net.p, net.seeds, net.named,
                                             benchmark.REST_LEVEL * f, rule)
                      for f in LEVEL_SPAN])  # fmt: skip
    column = f"{loop.PIPETTE[panel]} at {loop.HOLDS[0]:g}"
    print(f"\nthe level grid at the rule's rest, {loop.HIGE_OUTPUT}'s charge in pC, Fig {panel}'s "
          f"{cue} {target:.1f}:")  # fmt: skip
    learning.show(grid.pivot_table(index="cue", columns="level", values=column), 1)
    return loop.solve(grid[grid.cue == cue], target, column)


def groups(net: Network) -> dict[str, np.ndarray]:
    """A's KCs by the trials of six they answered it on: called, weak and silent."""
    trials = net.code.trials[benchmark.A]
    called = trials >= np.ceil(representation.SEEDS / 2)
    picked = {"called": called, "weak": (trials > 0) & ~called, "silent": trials == 0}
    return {name: trials.index[m].to_numpy() for name, m in picked.items()}


def episode(c: connectome.Connectome, net: Network, rule: dict, level: float) -> pd.DataFrame:
    """A's reward episode against A alone from one state: each group's write per output."""
    # Two branches of one individual share the state and the raster stream, so the difference
    # is what the reward wrote; a readout type's write is over its outcome's compartments.
    run_circ = net.circ._replace(sub=loop.apl_graph(net.circ.sub, loop.APL_AT))
    comp = learning.comps(c, run_circ)
    table = run_circ.plastic
    pre, post = table.pre.to_numpy(), table.post.to_numpy()
    with operating.routes(loop.level_table(level)):
        start = benchmark.rule_at(comp, net.seeds, rule, frozen=False)
        presented = benchmark.cues(run_circ, net.named, net.code)
        runner = benchmark.individuals(run_circ, net.p, start, presented, net.seeds, 0, "episode")
        before = runner.brain.rule.w.copy()
        runner.fork(2)
        runner.dans = run_circ.sub.select(list(benchmark.OUTCOMES["reward"]))
        runner.trial(["reward", "alone"], "pairing", [conditioning.FORWARD_MS, None],
                     cells=net.code.cells[benchmark.A], fine=True, stream="episode")  # fmt: skip
    w = runner.brain.rule.w.reshape(2, net.seeds, *before.shape[1:])
    change = np.log(w[0] / before) - np.log(w[1] / before)
    rows = []
    for name, cells in groups(net).items():
        for output, cols in benchmark.WRITES.items():
            onto = np.isin(pre, cells) & np.isin(post, [run_circ.outputs[output],
                                                        run_circ.controls[output]])  # fmt: skip
            col = [plasticity.COMPARTMENTS.index(x) for x in cols]
            syn = table[list(cols)].to_numpy()[onto]
            per = (change[:, onto][..., col] * syn).sum((1, 2)) / syn.sum()
            rows.append({"group": name, "output": output, "kcs": cells.size,
                         "synapses": float(syn.sum()), "write": float(per.mean()),
                         "sd": float(per.std())})  # fmt: skip
    return pd.DataFrame(rows)


def cued(got: pd.DataFrame) -> float:
    """The called cells' MBON05 write, the reliable cue's acquisition every arm is matched on."""
    return float(got.set_index(["group", "output"]).write[("called", "MBON05")])


def matched(c: connectome.Connectome, net: Network, rule: dict, level: float,
            target: float) -> tuple[float, pd.DataFrame]:  # fmt: skip
    """The matching scalar and its episode, measured once per gain pair within this solve."""

    @cache
    def measured(eta_a: float, eta_e: float) -> pd.DataFrame:
        return episode(c, net, {**rule, "eta_a": eta_a, "eta_e": eta_e}, level)

    def gap(log_s: float) -> float:
        got = measured(rule["eta_a"] * np.exp(log_s), rule["eta_e"] * np.exp(log_s))
        return cued(got) / target - 1.0

    scale = float(np.exp(optimize.brentq(gap, *np.log(MATCH_BRACKET), xtol=MATCH_TOL)))
    return scale, measured(rule["eta_a"] * scale, rule["eta_e"] * scale)


def stream_arm(c: connectome.Connectome, net: Network, name: str, rule: dict,
               m0: pd.DataFrame) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """`rule` and its twin on 19A's stream at its own level, matched to M0's cued write `m0`."""
    level = level_at(c, net, rule)
    scale, got = matched(c, net, rule, level, cued(m0))
    armed = {**rule, **{k: rule[k] * scale for k in ("eta_a", "eta_e")}}
    print(f"\n== {name} on the stream: the level {level:.4f} solves Fig 4H's CS+ at its rests "
          f"{causal.rests(rule)}; the scalar {scale:.4f} on both gains matches the called cells' "
          f"MBON05 write to M0's {cued(m0):+.4f}. One reward episode's write per group, "
          f"against A alone from the same state:")  # fmt: skip
    writes = pd.concat([m0.assign(learner="M0"), got.assign(learner=name)], ignore_index=True)
    learning.show(writes.pivot_table(index=["group", "output"], columns="learner", values="write",
                                     sort=False), 4)  # fmt: skip
    arm = benchmark.Arm(name, level, armed, benchmark.BOTH)
    rows, reads, _naive = benchmark.network(c, net.circ, net.p, net.seeds, arm, net.code,
                                            net.named, {})  # fmt: skip
    load, novel, _ = benchmark.draw()
    table = benchmark.summary(reads, load, novel)
    rows += benchmark.criteria(name, table, arm.sections)
    at = writes.set_index(["learner", "group", "output"]).write
    for output in benchmark.READOUT:
        weak = {k: abs(at[(k, "weak", output)] / at[(k, "called", output)]) for k in ("M0", name)}
        rows.append((f"{name}: A's weak responders write {weak[name]:.4f} of the called cells' "
                     f"{output} write at matched acquisition, under M0's {weak['M0']:.4f}",
                     weak[name] < weak["M0"]))  # fmt: skip
    return rows, table.assign(learner=name, level=level, scale=scale)


def stream_block(c: connectome.Connectome, net: Network) -> tuple[learning.Bounds, pd.DataFrame]:
    """M0, the selected M1 and each M2 on 19A's stream on one engine, beside M0's bundled arm."""
    # M0 reruns here so every learner shares the kernel's fixed-point sums and its rule; the
    # bundle is 19A's host-path arm, kept as that engine's history (the GPU-resident plan).
    m0 = episode(c, net, plasticity.RULE, benchmark.REST_LEVEL)
    arm = benchmark.Arm("M0", benchmark.REST_LEVEL, plasticity.RULE, benchmark.BOTH)
    _, reads, _ = benchmark.network(c, net.circ, net.p, net.seeds, arm, net.code, net.named, {})
    load, novel, _ = benchmark.draw()
    tables = [
        benchmark.summary(reads, load, novel).assign(learner="M0", level=arm.level, scale=1.0)
    ]
    rows = []
    for name, rule in {"M1": M1, **m2_constants()}.items():
        got, table = stream_arm(c, net, name, rule, m0)
        rows += got
        tables.append(table)
    bundled = pd.read_parquet(M0_SUMMARY)
    both = pd.concat([bundled[bundled.learner == "candidate"].assign(learner="M0, 19A"), *tables])
    print("\nEvery learner's stream at matched acquisition, and M0's bundled 19A arm:")
    learning.show(both.pivot_table(index="metric", columns="learner", values="value",
                                   sort=False), 3)  # fmt: skip
    return rows, both


# M2 on the one-KC instrument: one rule carried across segments, each replicate its own record.


class Bench:
    """A rule on one KC and `dans` tiling cells, run segment by segment."""

    # A replicate is a condition times a draw, and every condition shares a draw's background.

    def __init__(self, rule: dict, conditions: int, draws: int, dans: int, w0: float) -> None:
        self.toy = OneKC(rule, dans)
        self.rule = plasticity.Rule.new(self.toy.comp, conditions * draws, "wt", rule)
        self.rule.w[:, 0, self.toy.col] = w0
        self.rule.refresh()
        self.conditions, self.draws, self.t = conditions, draws, 0.0

    @property
    def w(self) -> np.ndarray:
        """(conditions, draws) the strength now."""
        return self.rule.w[:, 0, self.toy.col].reshape(self.conditions, self.draws).copy()

    def run(self, ms: float, events: Sequence[Sequence[tuple[float, int]]] | None = None,
            dan_hz: Sequence[float] | None = None, seed: int = 0) -> np.ndarray:  # fmt: skip
        """`ms` of each condition's events on TONIC's background at its DAN rate; the strength."""
        comp, n = self.toy.comp, self.toy.dans + 1
        rates = [learning.TONIC["dan_hz"]] * self.conditions if dan_hz is None else dan_hz
        records = []
        for g in range(self.conditions):
            got = [] if events is None else events[g]
            for d in range(self.draws):
                bg = learning.poisson(comp, n, ms / 1000, seed * DRAW_STRIDE + d,
                                      learning.TONIC["kc_hz"], rates[g])  # fmt: skip
                t = np.concatenate([[e[0] for e in got], bg.t_ms]) + self.t
                cell = np.concatenate([[e[1] for e in got], bg.neuron]).astype(np.int32)
                records.append(lif.Spikes(t, cell, n))
        self.t += ms
        self.rule.observe(records, self.t)
        self.rule.apply()
        return self.w

    def pairing(self, at: float) -> list[tuple[float, int]]:
        """The record's forward pairing with its cue at `at` in the segment."""
        return self.toy.cue(at) + self.toy.pulses(at + conditioning.FORWARD_MS, learning.RECORD)

    def swap(self, a: int, b: int) -> None:
        """Conditions a and b exchange M2's state, every draw with its own."""
        for name in ("prot", "tag", "latent"):
            state = getattr(self.rule, name).reshape(self.conditions, self.draws, -1)
            state[[a, b]] = state[[b, a]]


def m2_constants() -> dict[str, dict]:
    """Each M2 on the selected M1, its state declared and its gains refit on Fig 6E's pins."""
    # The protection's lam is solved so the record's pairing raises p by Zhao's 0-min loss.
    base = {k: v for k, v in M1.items() if k not in ("eta_a", "eta_e")}
    start = (M1["eta_a"], M1["eta_e"])
    latent = OneKC({**base, **M2_LATENT}).solve(x0=start)
    protect = {**base, "tau_p": TAU_P, "lam": 1.0, "eta_a": start[0], "eta_e": start[1]}
    rest = causal.rests(M1)["g4"]
    for _ in range(PROTECT_ITERATIONS):  # lam and the gains, each at the other's value

        def jump(log_lam: float, rule: dict = protect) -> float:
            bench = Bench({**rule, "lam": float(np.exp(log_lam))}, 1, 1, learning.TILINGS[0], rest)
            bench.run(persistence.LEAD_MS + persistence.SETTLE_MS, [bench.pairing(0.0)], [0.0])
            return float(bench.rule.prot[0, 0, bench.toy.col]) - ZHAO_LOSS

        lam = float(np.exp(optimize.brentq(jump, *np.log(LAM_BRACKET), xtol=1e-12)))
        protect = OneKC({**protect, "lam": lam}).solve(x0=(protect["eta_a"], protect["eta_e"]))
    # Both declared states on one rule, added after the persistence rows showed each holding a
    # constraint the other misses: no new constant, and the gains refit at the protection's lam.
    both = OneKC({**protect, **M2_LATENT}).solve(x0=(protect["eta_a"], protect["eta_e"]))
    return {"M2-protect": protect, "M2-latent": latent, "M2-both": both}


def zhao_rows(name: str, rule: dict, draws: int) -> tuple[learning.Bounds, pd.DataFrame]:
    """B's write on a cell A shares, A trained at each age, over a never-trained cell's."""
    ages = (*persistence.AGES_MIN[:-1], ZHAO_FRESH_MIN)  # oldest first, the fresh A last
    b_at = persistence.LEAD_MS + max(ages) * persistence.MINUTE + persistence.SETTLE_MS
    rest = causal.rests(rule)["g4"]
    bench = Bench(rule, len(ages) + 1, draws, learning.TILINGS[0], rest)
    first = [bench.pairing(b_at - age * persistence.MINUTE) for age in ages] + [[]]
    before = bench.run(b_at, first)
    after = bench.run(persistence.SETTLE_MS, [bench.pairing(0.0)] * (len(ages) + 1))
    write = after - before
    r = (write[:-1] / write[-1]).mean(1)
    index = 2 / 3 + r / 3  # at Zhao's one-third overlap, B's other cells writing as if naive
    zhao = [persistence.ZHAO_PI[round(a) if a >= 1 else 0.0] / persistence.ZHAO_PI[np.inf]
            for a in ages]  # fmt: skip
    table = pd.DataFrame({"candidate": name, "age_min": ages, "shared_over_naive": r,
                          "index": index, "zhao": zhao})  # fmt: skip
    fell = 1 - (1 - index[0]) / (1 - index[-1])
    zhao_fell = 1 - (1 - zhao[0]) / (1 - zhao[-1])
    return [(f"{name}: Zhao, a fresh A lowers B's write on the cells they share, "
             f"{r[-1]:.4f} of a naive cell's", bool(r[-1] < 1)),
            (f"{name}: Zhao, the interference falls {fell:.4f} of itself by 20 min, at least "
             f"{persistence.ZHAO_FALL:g} of his {zhao_fell:.4f}",
             bool(fell >= persistence.ZHAO_FALL * zhao_fell))], table  # fmt: skip


def recovery_rows(name: str, rule: dict, draws: int) -> tuple[learning.Bounds, pd.DataFrame]:
    """Yang's reduced diagnostic at 1 s cues, the wrong cue, and dopamine blocked by phase."""
    # Each arm runs beside a mock-trained history on the same draws.
    cells, tonic = learning.TILING["gamma1pedc"], learning.TONIC["dan_hz"]
    rest = causal.rests(rule)["g1"]
    arms = ("reminders", "wrong cue", "blocked at acquisition", "blocked in the interval",
            "blocked at the reminders", "blocked at the test")  # fmt: skip
    conditions = [(arm, trained) for arm in arms for trained in (True, False)]
    bench = Bench(rule, len(conditions), draws, cells, rest)
    lead, cue = persistence.LEAD_MS, learning.RECORD.cue_ms

    def rates(phase: str) -> list[float]:
        return [0.0 if arm == f"blocked {phase}" else tonic for arm, _ in conditions]

    # Blocking dopamine at acquisition removes the pairing's pulses as well as the tonic rate.
    shot = [(bench.toy.cue(lead) if arm == "blocked at acquisition" else bench.pairing(lead))
            if trained else [] for arm, trained in conditions]  # fmt: skip
    acq = bench.run(lead + cue + persistence.SETTLE_MS, shot, rates("at acquisition"), seed=1)
    bench.run(persistence.YANG_AT_MS - bench.t, None, rates("in the interval"), seed=2)
    before = bench.w
    spacing = persistence.YANG_SPACING_MS
    reminders = [[(t + k * spacing, j) for k in range(persistence.YANG_REMINDERS)
                  for t, j in bench.toy.cue(0.0)] if arm != "wrong cue" else []
                 for arm, _ in conditions]  # fmt: skip
    bench.run(spacing * persistence.YANG_REMINDERS, reminders, rates("at the reminders"), seed=3)
    test = bench.run(persistence.RECOVERY[0].test_ms, None, rates("at the test"), seed=4)
    table, acquired = [], acq[1] - acq[0]  # every arm over the unblocked acquisition, by draw
    for k, arm in enumerate(arms):
        trained, mock = 2 * k, 2 * k + 1
        share = lambda w, t=trained, m=mock: ((w[m] - w[t]) / acquired).mean()  # noqa: E731 - a local alias
        table.append({"candidate": name, "arm": arm, "acquired": float(share(acq)),
                      "before": float(share(before)), "test": float(share(test))})  # fmt: skip
    got = pd.DataFrame(table).set_index("arm")
    rows = [
        (
            f"{name}: recovery, the reminders raise the contrast from "
            f"{got.before['reminders']:.4f} to {got.test['reminders']:.4f} of acquisition, past "
            f"the wrong cue's "
            f"{got.test['wrong cue']:.4f}",
            bool(got.test["reminders"] > got.test["wrong cue"] + RECOVERY_MARGIN),
        ),
        (
            f"{name}: recovery needs dopamine at the reminders, reduced: blocked "
            f"{got.test['blocked at the reminders']:.4f} under the reminders' "
            f"{got.test['reminders']:.4f}",
            bool(got.test["blocked at the reminders"] < got.test["reminders"] - RECOVERY_MARGIN),
        ),
    ]
    return rows, got.reset_index()


def swap_rows(name: str, rule: dict, draws: int) -> tuple[learning.Bounds, pd.DataFrame]:
    """Matched trained and mock histories trade M2's state: content, susceptibility or neither?"""
    arms = ("trained", "mock", "trained, mock's state", "mock, trained's state")
    rest = causal.rests(rule)["g4"]
    bench = Bench(rule, len(arms), draws, learning.TILINGS[0], rest)
    lead = persistence.LEAD_MS
    trained = [bench.pairing(lead) if "trained" in arm.split(",")[0] else [] for arm in arms]
    acquired = bench.run(lead + learning.RECORD.cue_ms + persistence.SETTLE_MS, trained)
    bench.run(SWAP_DELAY_MS)
    matched = bench.w[1]  # every condition takes the mock's strength, draw by draw
    bench.rule.w[:, 0, bench.toy.col] = np.tile(matched, len(arms))
    bench.rule.refresh()
    if isinstance(bench.rule, causal.CausalRule):
        bench.swap(2, 3)  # 2 holds the trained history and 3 the mock's: they trade state
    reads = [[(k * SWAP_READ_MS + t, j) for k in range(SWAP_READS) for t, j in bench.toy.cue(0.0)]
             ] * len(arms)  # fmt: skip
    end = bench.run(SWAP_READS * SWAP_READ_MS, reads)
    toward = (end - matched) / (acquired[0] - matched)  # of the trained content, by draw
    got = pd.DataFrame({"candidate": name, "arm": arms, "toward_trained": toward.mean(1),
                        "moved": np.abs(end - matched).mean(1)})  # fmt: skip
    follows = float(got.toward_trained.iloc[3] - got.toward_trained.iloc[1])
    moved = float(got.moved.iloc[3] / max(got.moved.iloc[1], 1e-300))
    kind = ("content" if follows > SWAP_CONTENT else "susceptibility"
            if abs(moved - 1) > SWAP_CONTENT else "neither")  # fmt: skip
    print(
        f"{name}: after matching, the mock with the trained state moves {follows:+.4f} of the "
        f"trained content beyond the mock, and {moved:.4f} of the mock's own move: {kind}"
    )
    return [(f"{name}: swap, the future follows {kind}", kind)], got


def interfering(bench: Bench, axis: str, level: int) -> list[tuple[float, int]]:
    """The events one axis puts in the span after acquisition."""
    # Cue-only reads, other cues' reward pulses with this cell uncued, or backward pairings.
    at = np.linspace(0.0, AXIS_SPAN_MS, max(level, OVERLAP_PAIRINGS if axis == "overlap" else 0),
                     endpoint=False) + AXIS_OFFSET_MS  # fmt: skip
    if axis == "reads":
        return [e for t in at for e in bench.toy.cue(t)]
    if axis == "distractors":
        return [e for t in at for e in bench.toy.pulses(t + conditioning.FORWARD_MS,
                                                          learning.RECORD)]  # fmt: skip
    if axis == "overlap":
        return sorted(
            e
            for k, t in enumerate(at)
            for e in bench.toy.pulses(t, learning.RECORD)
            + (bench.toy.cue(t - interference.REVERSAL_MS) if k < level else [])
        )
    return []


def axes_rows(name: str, rule: dict, draws: int) -> tuple[learning.Bounds, pd.DataFrame]:
    """One pairing's contrast kept against delay, reads, distractors and overlap, one at a time."""
    rest = causal.rests(rule)["g4"]
    lead, rows = persistence.LEAD_MS, []
    for axis, levels in AXES.items():
        for level in levels:
            bench = Bench(rule, 2, draws, learning.TILINGS[0], rest)
            acq = bench.run(lead + learning.RECORD.cue_ms + persistence.SETTLE_MS,
                            [bench.pairing(lead), []])  # fmt: skip
            later = interfering(bench, axis, level)
            span = level * persistence.MINUTE if axis == "delay" else AXIS_SPAN_MS
            end = bench.run(span, [later, later])
            kept = float(((end[1] - end[0]) / (acq[1] - acq[0])).mean())
            rows.append({"candidate": name, "axis": axis, "level": level, "kept": kept})
    return [], pd.DataFrame(rows)


# M3's module rows: a route from the alpha2 store to the readout, and a context input to its DAN.


def routes(g: connectome.Connectome, source: str, targets: Sequence[str]) -> pd.DataFrame:
    """Per target type, the share of its input synapses `source` supplies, direct and two-hop."""
    # Two-hop: each intermediate's input share from `source` times its share of the target's input.
    a = sparse.csr_matrix((np.abs(g.weight), g.post, g.ptr), shape=(g.n, g.n))
    into = np.maximum(g.in_synapses, 1e-300)
    src = g.select([source])
    first = np.asarray(a[src].sum(0)).ravel() / into  # each cell's input share from the source
    rows = []
    for t in targets:
        dst = g.select([t])
        onto = np.asarray(a[:, dst].sum(1)).ravel()
        total = float(into[dst].sum())
        rows.append({"source": source, "target": t, "cells": dst.size,
                     "direct": float(onto[src].sum() / total),
                     "two_hop": float((first * onto).sum() / total)})  # fmt: skip
    return pd.DataFrame(rows)


def anatomy_block(c: connectome.Connectome,
                  net: Network) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Whether M3 can be built: MBON18's routes to the readout, and a context's drive of PPL105."""
    table, run_circ = benchmark.configured(net.circ, benchmark.CANDIDATE)
    targets = (*M3_TEACHERS, *benchmark.READOUT)
    got = pd.concat([routes(run_circ.sub, M3_STORE, targets).assign(graph="stream"),
                     routes(c, M3_STORE, targets).assign(graph="MaleCNS")])  # fmt: skip
    print(f"\n== anatomy: {M3_STORE}'s input share of each target type on the stream's graph and "
          f"on the whole MaleCNS graph, direct and through one intermediate; a route reaches at "
          f"{ROUTE_SHARE:.0%}")  # fmt: skip
    print(
        "  " + got.to_string(index=False, float_format=lambda x: f"{x:.3g}").replace("\n", "\n  ")
    )  # the shares span decades, so three significant figures
    comp, n = learning.comps(c, run_circ), run_circ.sub.n
    _, _, context = benchmark.draw()
    odour = kenyon.odour_stimulus(
        run_circ.sub,
        net.named,
        context,
        kenyon.T0,
        representation.protocol("turner") + benchmark.CONTEXT_DECADES,
    )
    ms = kenyon.T0 + kenyon.ODOUR_MS + VOLTAGE_TAIL_MS
    with operating.routes(table):
        brain = session.Session(run_circ.sub, net.p, range(net.seeds))
        brain.run(learning.RUN_IN_MS, learning.tonic_stimuli(comp, n, learning.RUN_IN_MS))
        origin = brain.t_ms
        drawn = brain.run(ms, learning.tonic_stimuli(comp, n, ms, [odour]), key="context")
    span = kenyon.ODOUR_MS + VOLTAGE_TAIL_MS
    evoked = []
    for dan in (M3_DAN, *M3_TEACHERS[:1]):
        cells = run_circ.sub.select([dan])
        per = [(s.count(cells, origin + kenyon.T0, origin + kenyon.T0 + span)
                - s.count(cells, origin, origin + span)) / cells.size for s in drawn]  # fmt: skip
        evoked.append({"dan": dan, "context": context, "evoked": float(np.mean(per)),
                       "sd": float(np.std(per))})  # fmt: skip
    evoked = pd.DataFrame(evoked)
    print(
        f"the context odour {context} at {benchmark.CONTEXT_DECADES:+g} decade: evoked spikes "
        f"per cell over {span:g} ms against the {span:g} ms before, {net.seeds} individuals:"
    )
    learning.show(evoked, 3)
    reach = got[got.target.isin(M3_TEACHERS)][["direct", "two_hop"]].max().max()
    drive = evoked.set_index("dan").loc[M3_DAN]
    driven = bool(drive.evoked - 2 * drive.sd / np.sqrt(net.seeds) > 0)
    rows = [(f"M3: {M3_STORE} reaches the readout's teachers, the largest share {reach:.4f}, at "
             f"least {ROUTE_SHARE:g}", bool(reach >= ROUTE_SHARE)),
            (f"M3: the context odour drives {M3_DAN}, {drive.evoked:+.3f} evoked spikes per cell",
             driven)]  # fmt: skip
    return rows, pd.concat([got.assign(row="route"), evoked.assign(row="context")])


def coupled_block(c: connectome.Connectome,
                  net: Network) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Benna and Fusi's coupled store on 19A's schedule at each M2's independent account."""
    # Two stores of one chain per KC, beside the bundled comparators.
    load, novel, _ = benchmark.draw()
    steps = benchmark.schedule(load, novel)
    cells, kcs = benchmark.kc_code(net.circ, net.code)
    drivers = interference.drivers(learning.comps(c, net.circ))
    frames = []
    for name, per in COUPLED.items():  # M2's variables per driver
        depth = max(1, per * drivers // (2 * cells))
        learner = f"coupled store, {name}'s independent account ({depth} deep)"
        frames.append(benchmark.replay(benchmark.Store(cells, depth), steps, kcs)
                      .assign(learner=learner))  # fmt: skip
    table = pd.concat([benchmark.summary(f, load, novel).assign(learner=f.learner.iloc[0])
                       for f in frames])  # fmt: skip
    m0 = pd.read_parquet(M0_SUMMARY)
    both = pd.concat([m0[m0.learner.str.startswith("coupled")], table])
    print(
        f"\n== coupled: Benna and Fusi's store at M2's accounts, {drivers} drivers over {cells} "
        "KCs and two stores, beside 19A's two sizings:"
    )
    learning.show(both.pivot_table(index="metric", columns="learner", values="value",
                                   sort=False), 3)  # fmt: skip
    return [(f"coupled: the store ran at {len(COUPLED)} accounts", True)], both


def budget(c: connectome.Connectome, net: Network, name: str, rule: dict, wall: float) -> dict:
    """The three accounts on the stream's circuit: states and bytes, drivers, and rows' wall."""
    # Independent adaptive state is the strengths' drivers and M2's variable per driver.
    comp = learning.comps(c, net.circ)
    got = plasticity.Rule.new(comp, 1, "wt", rule)
    extra = sum(got.m2) if isinstance(got, causal.CausalRule) else 0
    return {
        "candidate": name,
        "allocated": got.states,
        "bytes": got.nbytes,
        "independent": interference.drivers(comp) * (1 + extra),
        "rows_wall_s": wall,
    }


def persistence_block(c: connectome.Connectome,
                      net: Network) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """M0, M1 and each M2 through every persistence row, and M2's induction rows."""
    m2 = m2_constants()
    for name, rule in m2.items():
        state = {k: rule[k] for k in causal.STATE if k in rule}
        print(f"\n== {name}: {state}; the gains refit on Fig 6E's pins, eta_a {rule['eta_a']:.6g} "
              f"and eta_e {rule['eta_e']:.6g}")  # fmt: skip
    rows, tables, budgets = [], [], []
    for name, rule in m2.items():
        got, measured = rows_of(name, rule)
        dev = counts(got, "development")
        rows.append((f"{name}: development rows hold, {dev[0]} of {dev[1]}", dev[0] == dev[1]))
        rows += [(f"{name}: {label}", ok) for label, ok in got if label.startswith("held out")]
        tables.append(pd.DataFrame([{"candidate": name, "row": "induction", **measured}]))
    candidates = {"M0": plasticity.RULE, "M1": M1, **m2}
    for name, rule in candidates.items():
        print(f"\n== {name}: the persistence rows")
        started = time.perf_counter()
        for instrument in (zhao_rows, recovery_rows, swap_rows, axes_rows):
            got, table = instrument(name, rule, SEEDS)
            rows += got
            learning.show(table, 4)
            tables.append(table.assign(row=instrument.__name__))
        got, table = persistence.forgetting_block(SEEDS, rule)
        rows += [(f"{name}: {label}", ok) for label, ok in got]
        tables.append(table.assign(candidate=name, row="berry"))
        budgets.append(budget(c, net, name, rule, time.perf_counter() - started))
    budgets = pd.DataFrame(budgets)
    print("\nthe three accounts, on the stream's circuit:")
    learning.show(budgets, 1)
    tables.append(budgets.assign(row="budget"))
    return rows, pd.concat(tables, ignore_index=True)


def main(only: Sequence[str] | None = None, seeds: int = benchmark.SEEDS) -> int:
    """Every block under its identity; nonzero on a miss or a failed block."""
    c, p = connectome.load(), reflexes.PARAMS
    one = conditioning.circuit(c)
    with loop.hige_preparation():  # the stream's KC frame and APL loading, for the network blocks
        sub = kenyon.mushroom_body(c)[0]
        circ = conditioning.circuit(c, outputs=tuple(benchmark.READOUT),
                                    dans=benchmark.OUTCOMES["reward"], sub=sub)  # fmt: skip
        wanted = set(BLOCKS if only is None else only) & {"voltage", "stream", "coupled"}
        code = benchmark.codes(circ.sub, p) if wanted else None
        net = Network(circ, p, code, kenyon.glomeruli(c), seeds)
        blocks = {"transduction": (transduction_block,),
                  "voltage": (lambda: voltage_block(c, net),),
                  "stream": (lambda: stream_block(c, net),),
                  "anatomy": (lambda: anatomy_block(c, net),),
                  "persistence": (lambda: persistence_block(c, net),),
                  "coupled": (lambda: coupled_block(c, net),)}  # fmt: skip
        return learning.report(
            blocks, only, f"data/selection-9r-{'-'.join(only or BLOCKS)}.parquet",
            lambda name: learning.identity(one if name == "transduction" else circ, p,
                                           plasticity.RULE, block=name, instrument="selection",
                                           variants=VARIANTS, tonic=learning.TONIC,
                                           start=learning.FIT_START, frame=kenyon.FRAME),
        )  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=BLOCKS, help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=benchmark.SEEDS, help="the network's individuals")
    args = ap.parse_args()
    raise SystemExit(main(args.blocks, args.seeds))
