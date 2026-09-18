"""Step 7's compartment bank: a fast gamma and a slow alpha store under one rule form."""

# The record is research/learning/bank.md, the plan docs/plans/2026-09-16-bank.md.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the entry condition, the arms, the state account and the cascade share one circuit

from __future__ import annotations

import argparse
import sys
import time
import traceback
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, parallel
from learn2fly.learning import conditioning, interference, learning, plasticity
from learn2fly.learning.plasticity import Rule
from learn2fly.mushroom_body import kenyon
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.lif import Params

SEEDS = learning.SEEDS
# The bank's circuit: one MBON per compartment, the two compartments' DANs, both KC classes.
BANK = {"outputs": ("MBON05", "MBON07"), "dans": ("PAM08", "PAM07", "PAM11"),
        "classes": ("g", "a/b")}  # fmt: skip
COLUMN = {"g4": "MBON05", "a1": "MBON07"}  # compartment -> the output cell that reads it
CLASS_OF = {"g4": "g", "a1": "a/b"}  # and the KC class that drives it
# The low-level clearance constant km / vmax in ms, the one constant that differs by
# compartment; the gains are refit on Handler's two pins at each value (bank.md).
FAST_MS, SLOW_MS = 100.0, 30.0  # the adopted rule's, and Berry's hours
GRID_MS = (30.0, 100.0, 300.0, 700.0, 1899.03)  # the declared search, `--grid`
ARMS = {"bank": {"g4": FAST_MS, "a1": SLOW_MS},
        "one fast": {"g4": FAST_MS, "a1": FAST_MS},
        "one slow": {"g4": SLOW_MS, "a1": SLOW_MS}}  # fmt: skip
# Each condition is B's overlap with A inside each class, the interval B is taught at, and its
# label. B forward adds to A's depression on the shared cells; B at the reversal's -1200 ms
# potentiates them, which is where A's memory can be erased (interference.md).
CONDITIONS = ((1 / 3, conditioning.FORWARD_MS, "0.33"),
              (0.0, conditioning.FORWARD_MS, "0.00"),
              (1 / 3, interference.REVERSAL_MS, "0.33 erase"))  # fmt: skip
READS_MIN = (10.0, 20.0, 40.0)  # after B's pairing, beside the 25 s read
ENTRY_MIN = (60.0, 90.0, 120.0, 180.0)  # the entry condition's hours, after its 25 s reads
ENTRY_READS = 96  # cue-only reads at ITI_MS: 40 min of them
RUN_IN_MS = 120000.0  # the tonic run-in, learning.tonic_runner's
# The one-KC prediction of the entry condition, this session's probe_entry.py.
PREDICTED = {40.0: 0.39, 60.0: 0.18, 90.0: 0.03, 120.0: -0.03}
ENTRY_TOL = 0.15  # the network within this of each predicted point
ENTRY_HOLDS = (0.25, 0.10)  # retains at least this at 40 min, at most this at 180 min
DRIFT = 0.05  # a column no cue drives moves less than this in strength over a run
# Step 4's candidate c, not the adopted rule: under a cooperative read the tiling count sets
# the resting point, the one per-compartment difference the anatomy pins (tonic-writing.md).
COOPERATIVE = {"n_hill": 2.0, "k_hill": 1.0}
TILINGS = {"g4": 31, "a1": 8, "gamma1pedc": 1}  # cells tiling each compartment on the cued side
CASCADE_DRAWS = 32  # background streams the cascade's signal and noise are measured over
CASCADE_STREAMS = ("random memories", "our reads")  # what one trial writes, both declared
READ_WRITE = 0.01  # of a pairing: one cue-only read's write back under TONIC (tonic-writing.md)


def circuit(c: connectome.Connectome, sub: connectome.Connectome | None = None
            ) -> conditioning.Circuit:  # fmt: skip
    if sub is None:
        sub, _, _ = kenyon.mushroom_body(c)
    return conditioning.circuit(c, sub=sub, **BANK)


# The per-compartment constants: one rule form, one constant, the gains refit on Handler's pins.


def refit(tau_low: float) -> dict:
    """The rule at `tau_low`, its two gains refit on Handler's pins by the one-KC instrument."""
    # learning.clearance pins vmax from Handler's 1.9 s train e-fold at the given low-level
    # constant; at the sensor's own constant the rule is the linear one, with no clearance.
    linear = {"km": 0.0, "vmax": 0.0}
    rule = {
        **plasticity.RULE,
        **(linear if tau_low >= plasticity.RULE["tau_d"] else learning.clearance(tau_low)),
    }
    return learning.OneKC(rule).solve()


def low_ms(rule: dict) -> float:
    """A rule's low-level clearance constant km / vmax, the sensor's decay where it has none."""
    return rule["km"] / rule["vmax"] if rule.get("vmax", 0.0) else rule["tau_d"]


def column_rule(tau_low: float) -> dict:
    """`refit` on the network's gain scale: the adopted rule where `tau_low` is its own."""
    # The one-KC toy's gains sit within 5% of the full-compartment fit (tonic-writing.md), so
    # the fast column is the adopted rule itself and the slow column takes the same correction.
    if tau_low == FAST_MS:
        return dict(plasticity.RULE)
    fast, slow = refit(FAST_MS), refit(tau_low)
    return {**slow, **{k: slow[k] * plasticity.RULE[k] / fast[k] for k in ("eta_a", "eta_e")}}


def scale() -> float:
    """The network's measured resting strength over the closed form's, at the adopted rule."""
    # The slow column's relaxation is 18 h, so no affordable run reaches its rest; the closed
    # form gives every column its fixed point and the measured run corrects the family by 3%.
    try:
        measured = learning.resting_measurement()
    except (ValueError, OSError) as exc:  # the rest measurement is the live rule's or nothing
        print(f"  no measured rest ({exc}); every column starts at the closed form")
        return 1.0
    return measured["w_star"] / measured["closed_w_star"]


def rest_of(rule: dict, correction: float) -> float:
    """A column's starting strength: its closed-form resting point on the network's scale."""
    star, _tau = learning.resting(rule, learning.TONIC["dan_hz"], learning.TONIC["kc_hz"])
    return star * correction


def teaching(correction: float) -> pd.DataFrame:
    """Each column's write from its own rest under dense, single-pulse and single-spike shots."""
    # The commanded pairing is dense, and the refit pins it, so the columns differ there by
    # construction. Step 4's Hige rows are the sparse-teaching cost of fast clearance
    # (tonic-writing.md); these are the same question on the one-KC instrument, a hypothesis.
    rows = []
    for ms in sorted({v for arm in ARMS.values() for v in arm.values()}):
        rule = column_rule(ms)
        rest = rest_of(rule, correction)
        row = {"km_vmax_ms": ms, "rest": rest}
        for name, geometry in (("5 pulses at 8 Hz", learning.HANDLER),
                               ("4 pulses at 2 Hz", learning.RECORD),
                               ("1 pulse", learning.ONE_PULSE)):  # fmt: skip
            got = learning.OneKC(rule).strength(conditioning.FORWARD_MS, geometry, w0=rest)
            row[name] = rest - got
        rows.append(row)
    return pd.DataFrame(rows)


def horizon(rule: dict, w0: float, dans: int, seeds: int = 8) -> tuple[float, list[float]]:
    """One KC: two pre reads, A's pairing, then A read at each horizon point; the write left."""
    kc = learning.OneKC(rule, dans=dans)
    at = [RUN_IN_MS + k * conditioning.ITI_MS for k in range(3)]  # two pre reads, then A
    at += [at[2] + m for m in (conditioning.ITI_MS, *(60000.0 * v for v in READS_MIN))]
    events = [e for t in at for e in kc.cue(t)]
    events += kc.pulses(at[2] + conditioning.FORWARD_MS, learning.RECORD)
    heads = [t + learning.WINDOW_MS + conditioning.TAIL_MS for t in at]
    w = kc.run(events, heads, w0=w0, tonic=True, seeds=seeds, seed=700).mean(0)
    pre, wrote = w[:2].mean(), w[3]
    return float(pre - wrote), [float((pre - v) / (pre - wrote)) for v in w[3:]]


def tiling(correction: float) -> pd.DataFrame:
    """Under a cooperative read the tiling count alone sets each compartment's resting point."""
    # The anatomy's own per-compartment difference, with no fitted constant: hypothesis 4 of
    # tonic-writing.md, which the linear read leaves inert. Candidate c is not the adopted rule.
    rows = []
    for name, cells in TILINGS.items():
        rule = learning.OneKC({**plasticity.RULE, **COOPERATIVE}, dans=cells).solve()
        rest, hours = learning.OneKC(rule, dans=cells).rest()
        wrote, left = horizon(rule, rest * correction, cells)
        rows.append({"compartment": name, "tiling cells": cells, "rest": rest * correction,
                     "settled_h": hours, "write": wrote,
                     **{f"{m:g} min": v for m, v in zip(READS_MIN, left[1:], strict=True)}})  # fmt: skip
    return pd.DataFrame(rows)


def grid() -> pd.DataFrame:
    """The declared search over the clearance constant, the one-KC instrument's rows."""
    rows = []
    for tau_low in GRID_MS:
        rule = refit(tau_low)
        star, tau = learning.resting(rule, learning.TONIC["dan_hz"], learning.TONIC["kc_hz"])
        rest, hours = learning.OneKC(rule).rest()
        rows.append({"tau_low_ms": tau_low, "eta_a": rule["eta_a"], "eta_e": rule["eta_e"],
                     "closed_w_star": star, "closed_tau_min": tau / 60, "one_kc_rest": rest,
                     "settled_h": hours,
                     "write": rest - learning.OneKC(rule).strength(
                         conditioning.FORWARD_MS, learning.RECORD, w0=rest)})  # fmt: skip
    return pd.DataFrame(rows)


# The protocol: one circuit, two compartments, the same code, under TONIC.


def patterns(circ: conditioning.Circuit, overlap: float,
             fraction: float = learning.FRACTION) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """A and B, each one pattern-seed prefix per KC class, sharing `overlap` inside each class."""
    # One odour identity reaches both compartments, so the same overlap holds in each class.
    a, b = [], []
    for name in BANK["classes"]:
        cells = circ.kcs[np.isin(circ.kcs, circ.sub.select(kenyon.CLASSES[name]))]
        plus = cells[: round(fraction * cells.size)]
        shared = round(overlap * plus.size)
        a.append(plus)
        b.append(np.concatenate((plus[:shared], cells[plus.size : 2 * plus.size - shared])))
    return np.concatenate(a), np.concatenate(b)


class Runner(interference.Runner):
    """interference.Runner with learning.TONIC on every KC and every tiling DAN."""

    def background(self, comp: plasticity.Compartments, n: int, ms: float,
                   stims: Sequence = ()) -> list:  # fmt: skip
        return learning.tonic_stimuli(comp, n, ms, stims)


def start_at(rule: Rule, rests: dict[str, float], common: float) -> None:
    """Every reachable labelled strength at `common`, each named column at its own rest."""
    comp = rule.comp
    reached = np.zeros((comp.kcs.size, len(plasticity.COMPARTMENTS)), bool)
    reached[comp.target, comp.label] = comp.dose > 0
    rule.w[:, (comp.share > 0) & reached[comp.kc_row]] = common
    for name, w in rests.items():
        col = plasticity.COMPARTMENTS.index(name)
        rule.w[:, (comp.share[:, col] > 0) & reached[comp.kc_row, col], col] = w
    rule.refresh()  # the strengths written directly: the kernel's factors follow


def prepared(  # noqa: PLR0913 - the circuit, the brains, the rule, the cues and the block
    circ: conditioning.Circuit, p: Params, seeds: int, rule: Rule,
    cues: Sequence[interference.Cue], block: str,
) -> Runner:  # fmt: skip
    """The tonic run-in, then `learning.PRE` cue-only reads of both cues."""
    # `Session.run` builds a device view whenever a launch length is given and the flag is
    # unset, and the device rule reads one constants vector, so every arm runs on the host:
    # a varied rule raises there, but a uniform one would silently take the other path.
    if parallel.RULE_ON_DEVICE is not False:
        msg = "the bank's arms are host-only: set parallel.RULE_ON_DEVICE = False"
        raise ValueError(msg)
    runner = Runner(circ, p, seeds, rule, cues[0].cells, circ.dans, learning.RECORD, block,
                    cues=cues, weak_hz=0.0, weak_cells=np.empty(0, np.int64))  # fmt: skip
    runner.tonic = True
    run = runner.brain.run(RUN_IN_MS, learning.tonic_stimuli(rule.comp, circ.sub.n, RUN_IN_MS))
    if any(s.censored for s in run):
        msg = f"{block}: the tonic run-in censored"
        raise ValueError(msg)
    for _ in range(learning.PRE):
        for cue in cues:
            runner.trial("pre", "pre", cells=cue.cells, pattern=cue.name)
    return runner


def written(rule: Rule, before: np.ndarray, circ: conditioning.Circuit, name: str,
            a: np.ndarray, b: np.ndarray, **key: object) -> pd.DataFrame:  # fmt: skip
    """`interference.written` on the edges onto the output cell that reads compartment `name`."""
    one = circ._replace(outputs={conditioning.PRIMARY: circ.outputs[COLUMN[name]]})
    return interference.written(rule, before, one, a, b, output=COLUMN[name], **key)


def wait(runner: Runner, paired_at: float, minute: float) -> None:
    """Tonic background until a trial starting now puts its cue `minute` after the pairing."""
    gap = paired_at + minute * 60000.0 - conditioning.CUE_AT_MS - runner.brain.t_ms
    if gap > 0:
        comp = runner.brain.rule.comp
        runner.brain.run(gap, learning.tonic_stimuli(comp, runner.circ.sub.n, gap))


def ratios(df: pd.DataFrame, cue: str) -> pd.DataFrame:
    """Per stage, each output's charge over its own pre reads, and the two summed per seed."""
    out = df[(df.role == "output") & (df.pattern == cue) & df.output.isin(COLUMN.values())]
    pre = out[out.phase == "pre"].pivot_table(index="seed", columns="output", values="charge_pc")
    rows = []
    for stage, g in out[out.phase == "post"].groupby("arm", sort=False):
        post = g.pivot_table(index="seed", columns="output", values="charge_pc")
        summed = post.sum(axis=1) / pre.sum(axis=1)
        rows.append({"cue": cue, "stage": stage,
                     **{cell: float((post[cell] / pre[cell]).mean()) for cell in COLUMN.values()},
                     "sum": float(summed.mean()), "sum_sd": float(summed.std())})  # fmt: skip
    return pd.DataFrame(rows)


def retained(table: pd.DataFrame, acquired: str) -> pd.DataFrame:
    """Of the change `acquired` left at each later stage, on the summed readout."""
    # The readout falls under an appetitive pairing, so the change is 1 - ratio throughout.
    base = 1 - float(table.set_index("stage").loc[acquired, "sum"])
    out = table.copy()
    out["retained"] = (1 - out["sum"]) / base if base else np.nan
    return out


KEY = ["output", "compartment", "group"]  # a compartment's rows repeat on both output cells


def trace_left(strengths: pd.DataFrame) -> pd.DataFrame:
    """Add `left`: each group and column's move as a share of what A's pairing wrote there."""
    # The readout cannot separate A's trace from B's write on the shared cells; this can.
    key = pd.MultiIndex.from_frame(strengths[KEY])
    wrote = strengths[strengths.stage == "learn_a"].set_index(KEY).change
    return strengths.assign(left=strengths.change.to_numpy() / wrote.reindex(key).to_numpy())


def own(strengths: pd.DataFrame) -> pd.DataFrame:
    """The rows where a compartment is read on the output cell that carries it."""
    return strengths[strengths.output == strengths.compartment.map(COLUMN)]


def arm_block(  # noqa: PLR0913 - the graph, the circuit, the brains, the arm and its overlap
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int, arm: str,
    overlap: float, isi_b: float, label: str, rules: dict[str, dict], rests: dict[str, float],
    common: float, isi_a: float = conditioning.FORWARD_MS,
) -> tuple[learning.Bounds, pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Learn A, learn B, then read both cues over the horizon; the reads and the strengths."""
    block = f"{arm} {label}"
    print(f"\n-- {block}: overlap {overlap:.4f}, B taught at {isi_b:+g} ms, " + ", ".join(
        f"{name} km/vmax {low_ms(rules[name]):g} ms, start {rests[name]:.4f}"
        for name in COLUMN))  # fmt: skip
    a, b = patterns(circ, overlap)
    cues = [interference.commanded("a", a, learning.RECORD),
            interference.commanded("b", b, learning.RECORD)]  # fmt: skip
    rule = Rule.new(learning.comps(c, circ), seeds)
    rule.per_compartment(rules)
    start_at(rule, rests, common)
    runner = prepared(circ, p, seeds, rule, cues, block)
    base, changes = rule.w.copy(), []  # every strength row is read against the pre-pairing state

    def record(stage: str) -> None:
        changes.extend(written(rule, base, circ, name, a, b, stage=stage) for name in COLUMN)

    for stage, cue, isi in (("learn_a", cues[0], isi_a), ("learn_b", cues[1], isi_b)):
        runner.trial(stage, "pairing", isi, cells=cue.cells, fine=True, pattern=cue.name)
        paired_at = runner.brain.t_ms - conditioning.ITI_MS + conditioning.CUE_AT_MS
        record(stage)
        for other in cues:
            runner.trial(stage, "post", cells=other.cells, pattern=other.name)
        if stage == "learn_b":
            record("0.4 min")
            for minute in READS_MIN:
                wait(runner, paired_at, minute)
                for other in cues:
                    runner.trial(f"{minute:g} min", "post", cells=other.cells,
                                 pattern=other.name)  # fmt: skip
                record(f"{minute:g} min")
    df = runner.frame()
    reads = pd.concat([retained(ratios(df, cue.name), "learn_a" if cue.name == "a" else "learn_b")
                       for cue in cues], ignore_index=True)  # fmt: skip
    strengths = trace_left(pd.concat(changes, ignore_index=True))
    for table in (reads, strengths):
        table["arm"], table["condition"] = arm, label
    print("the charge over pre, each output and the two summed, and the change left of the cue's"
          " own acquisition:")  # fmt: skip
    learning.show(reads.drop(columns=["arm", "condition"]), 4)
    print("each column's labelled strengths on its own output cell, against the pre-pairing state:")
    learning.show(own(strengths).pivot_table(index=["compartment", "group"], columns="stage",
                                             values="w_after", sort=False), 4)  # fmt: skip
    print("of what A's pairing wrote in each group and column, the share left:")
    learning.show(own(strengths).pivot_table(index=["compartment", "group"], columns="stage",
                                             values="left", sort=False), 4)  # fmt: skip
    rows = learning.frame_bounds(df, block)
    kept = own(strengths)
    drift = kept[(kept.stage == f"{READS_MIN[-1]:g} min") & (kept.group == "untouched")]
    rows.append((f"{block}: the untouched cells' banked columns move under {DRIFT} over the run",
                 bool((drift.change.abs() < DRIFT).all())))  # fmt: skip
    return rows, reads, strengths.assign(block=block), df


def bank_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params,
               seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Every arm at every overlap, and the matched-state account each of them runs on."""
    correction = scale()
    rules = {ms: column_rule(ms) for ms in {v for arm in ARMS.values() for v in arm.values()}}
    rests = {ms: rest_of(rule, correction) for ms, rule in rules.items()}
    common = rest_of(dict(plasticity.RULE), correction)
    print(f"\n== the bank: closed-form rests scaled by {correction:.6f} to the network's measured "
          f"one, every other column at the adopted rule's {common:.4f}")  # fmt: skip
    for ms, rule in rules.items():
        print(f"  km/vmax {ms:g} ms: eta_a {rule['eta_a']:.6e}, eta_e {rule['eta_e']:.6f}, "
              f"start {rests[ms]:.4f}, rule {plasticity.rule_hash(rule)}")  # fmt: skip
    print("each column's write from its own rest, by how dense the teaching is (one KC):")
    learning.show(teaching(correction), 4)
    rows, reads, strengths, frames = [], [], [], []
    for overlap, isi_b, label in CONDITIONS:  # a cut run still holds every arm of a condition
        for arm, columns in ARMS.items():
            try:  # one arm's defect must not cost the hours the others ran for
                got, read, strength, df = arm_block(
                    c,
                    circ,
                    p,
                    seeds,
                    arm,
                    overlap,
                    isi_b,
                    label,
                    {k: rules[v] for k, v in columns.items()},
                    {k: rests[v] for k, v in columns.items()},
                    common,
                )
            except Exception:  # noqa: BLE001 - the verdict records the arm as a miss
                traceback.print_exc(file=sys.stdout)
                rows.append((f"{arm} {label}: the arm ran", False))
                continue
            rows += got
            reads.append(read)
            strengths.append(strength)
            frames.append(df.assign(arm_name=arm, condition=label))
    table = pd.concat(reads, ignore_index=True)
    moved = pd.concat(strengths, ignore_index=True)
    print("\nA's retention while learning B, of A's own acquisition, summed readout:")
    learning.show(table[table.cue == "a"].pivot_table(index=["condition", "arm"], columns="stage",
                                                      values="retained", sort=False), 4)  # fmt: skip
    print("the same on the strengths A's pairing wrote in the cells B never drives:")
    kept = own(moved)
    learning.show(kept[kept.group == "a_only"]
                  .pivot_table(index=["condition", "arm", "compartment"], columns="stage",
                               values="left", sort=False), 4)  # fmt: skip
    print(
        "acquisition, reported apart from retention: the summed charge over pre at the read "
        "after each pairing:"
    )
    learning.show(table[table.stage.isin(("learn_a", "learn_b"))]
                  .pivot_table(index=["condition", "arm"], columns=["cue", "stage"],
                               values="sum", sort=False), 4)  # fmt: skip
    moved.to_parquet("data/bank-step7-changes.parquet", index=False)
    pd.concat(frames, ignore_index=True).to_parquet("data/bank-step7-reads.parquet", index=False)
    return rows + branch_rows(table), table


def branch_rows(table: pd.DataFrame) -> learning.Bounds:
    """The roadmap's branch: the bank against each single arm at the longest matched horizon."""
    rows = []
    at = table[(table.cue == "a") & (table.stage == f"{READS_MIN[-1]:g} min")]
    got = at.set_index(["condition", "arm"]).retained
    for _overlap, _isi, label in CONDITIONS:
        for other in ("one fast", "one slow"):
            gap = float(got[(label, "bank")] - got[(label, other)])
            rows.append((f"bank over {other} at condition {label}: A's retention at "
                         f"{READS_MIN[-1]:g} min {got[(label, 'bank')]:+.4f} against "
                         f"{got[(label, other)]:+.4f}, gap {gap:+.4f} above 0", gap > 0))  # fmt: skip
    return rows


def trial_drive(stream: str, phi: dict[str, np.ndarray], k: int, steps: int,  # noqa: PLR0913
                rng: np.random.Generator, cells: int, size: int) -> np.ndarray:  # fmt: skip
    """What one 25 s step writes in the cascade's currency, under the declared stream."""
    # Two mappings, both declared. Their own benchmark stores a fresh random memory every step.
    # Ours stores nothing new: the protocol's only writes in an interval are the two cue-only
    # reads that end it, each worth about READ_WRITE of a pairing back towards the resting
    # strength (tonic-writing.md), and the tonic background has no analogue in their currency.
    if stream == "our reads":
        if k < steps - 2:
            return np.zeros(cells)
        return READ_WRITE * phi["a" if k == steps - 2 else "b"]
    drive = np.zeros(cells)
    drive[rng.choice(cells, size, replace=False)] = -1.0
    return drive


class Cascade:
    """Benna and Fusi 2016's coupled multiscale store, their equations, one chain per unit."""

    # Preprint arXiv:1507.07580v1, M.3: eq (9) `u_i(t+1) = u_i + n^(-2i+2) a (u_(i-1) - u_i)
    # - n^(-2i+1) a (u_i - u_(i+1))`, eq (10) `u_1(t+1) = u_1 + I(t) - n^(-1) a (u_1 - u_2)`,
    # with n 2 and a 1/4, which is `C_k = 2^(k-1)`, `g_(k,k+1) = 2^(-k-2)`; the last variable
    # leaks by `u_(m+1) = 0`; the efficacy is `u_1`. One time step is one stored memory. Their
    # stochastic discretization of each variable is not applied, which favours the cascade.
    N, ALPHA = 2.0, 0.25

    def __init__(self, units: int, depth: int) -> None:
        self.u = np.zeros((units, depth))
        k = np.arange(1, depth + 1)
        self.into = self.ALPHA * self.N ** (-2 * k + 2)
        self.into[0] = 0.0  # u_1 has no upstream variable: eq (10) carries the input instead
        self.out = self.ALPHA * self.N ** (-2 * k + 1)

    @property
    def state(self) -> int:
        return self.u.size

    def step(self, drive: np.ndarray) -> None:
        """One stored memory: `drive` into u_1, then every variable's two neighbour terms."""
        u = self.u
        prev = np.concatenate((np.zeros((u.shape[0], 1)), u[:, :-1]), axis=1)
        nxt = np.concatenate((u[:, 1:], np.zeros((u.shape[0], 1))), axis=1)
        self.u = u + self.into * (prev - u) - self.out * (u - nxt)
        self.u[:, 0] += drive

    def read(self, phi: np.ndarray) -> float:
        """The pattern's efficacy, their readout: the first variable alone."""
        return float(phi @ self.u[:, 0])


def sizings(rule: Rule, units: int) -> dict[str, int]:
    """The cascade's depth per unit at each account of the rule's state, one chain per unit."""
    # A KC's two compartments would carry two chains taking one drive, so one is simulated and
    # the allocated account counts it twice; the independent account counts what takes a
    # distinct update, the rule's drivers (research-review-2026-09-17.md, three budgets).
    return {"allocated": rule.states // (2 * units),
            "independent": interference.drivers(rule.comp) // units}  # fmt: skip


def cascade_block(c: connectome.Connectome,
                  circ: conditioning.Circuit) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """The cascade on the same codes at each account's sizing, one time step per writing trial."""
    # Our reads are writes under TONIC, so each trial is one of their stored memories: A, then
    # B, then a random pattern per read. The background's size is our own cue's, an assumption.
    rule = Rule.new(learning.comps(c, circ), 1)
    kcs = np.unique(circ.plastic.pre.to_numpy())
    index = {int(cell): q for q, cell in enumerate(kcs)}
    depths, independent = sizings(rule, kcs.size), interference.drivers(rule.comp)
    accounts = pd.DataFrame([
        {"account": "allocated states", "rule": rule.states,
         **{f"cascade at {k}": 2 * kcs.size * d for k, d in depths.items()}},
        {"account": "independent adaptive variables", "rule": independent,
         **{f"cascade at {k}": kcs.size * d for k, d in depths.items()}},
        {"account": "bytes per replicate", "rule": rule.nbytes,
         **{f"cascade at {k}": 2 * kcs.size * d * 8 for k, d in depths.items()}},
    ])  # fmt: skip
    print(f"\n== the cascade: Benna and Fusi 2016 at {kcs.size:,} KCs, one chain per KC counted "
          f"for two compartments, {depths['allocated']} variables at the rule's allocated state "
          f"and {depths['independent']} at its independent state; the signal and the noise over "
          f"{CASCADE_DRAWS} background streams; the wall is the fourth account")  # fmt: skip
    learning.show(accounts)
    rows = []
    for sizing, depth in depths.items():
        for overlap, isi_b, label in CONDITIONS:
            a, b = patterns(circ, overlap)
            phi = {}
            for name, cells in (("a", a), ("b", b)):
                phi[name] = np.zeros(kcs.size)
                phi[name][[index[int(cell)] for cell in cells if int(cell) in index]] = 1.0
            control = np.zeros(kcs.size)  # a cue of A's size that is never stored: their noise
            control[np.random.default_rng(1).choice(kcs.size, a.size, replace=False)] = 1.0
            for stream in CASCADE_STREAMS:
                got = {"a": [], "control": []}
                for draw in range(CASCADE_DRAWS):
                    rng = np.random.default_rng(draw)
                    fly = Cascade(kcs.size, depth)
                    fly.step(-phi["a"])  # an appetitive pairing depresses the cue's synapses
                    fly.step(-phi["b"] if isi_b > 0 else phi["b"])  # the erase arm potentiates B's
                    reads, done = [], 0
                    for minute in (0.0, *READS_MIN):
                        steps = int(minute * 60000 / conditioning.ITI_MS) - done
                        for k in range(steps):  # a trial under TONIC writes: one memory each
                            fly.step(trial_drive(stream, phi, k, steps, rng, kcs.size, a.size))
                        done += steps
                        reads.append((fly.read(phi["a"]), fly.read(control)))
                    got["a"].append([x for x, _ in reads])
                    got["control"].append([y for _, y in reads])
                signal = np.mean(got["a"], 0) - np.mean(got["control"], 0)
                noise = np.std(got["control"], 0)
                rows += [{"sizing": sizing, "depth": depth, "condition": label, "arm": "cascade",
                          "stream": stream, "cue": "a", "stage": f"{minute:g} min",
                          "retained": signal[q] / signal[0],
                          "snr": abs(signal[q]) / noise[q] if noise[q] > 1e-9 else np.nan,
                          "state": 2 * kcs.size * depth}
                         for q, minute in enumerate((0.0, *READS_MIN))]  # fmt: skip
    table = pd.DataFrame(rows)
    for value in ("retained", "snr"):
        print(f"  the cascade's {value}; its noise is the never-stored cue's read:")
        learning.show(table.pivot_table(index=["sizing", "stream", "condition"], columns="stage",
                                        values=value, sort=False), 4)  # fmt: skip
    allocated = 2 * kcs.size * depths["allocated"]
    return [(f"cascade: at the allocated match its {allocated:,} states are at most the rule's "
             f"{rule.states:,}; at the independent match it holds {depths['independent']} "
             f"variable(s) per unit against the rule's {independent:,} drivers",
             allocated <= rule.states)], table  # fmt: skip


def state_block(c: connectome.Connectome, circ: conditioning.Circuit) -> learning.Bounds:
    """The matched-state account, measured this run and printed, not asserted."""
    print("\n== matched state: every arm runs one circuit, so both accounts are one row")
    kcs = int(np.unique(circ.plastic.pre.to_numpy()).size)
    learning.show(interference.budget(c, circ, interference.Fly(kcs)))
    comp = learning.comps(c, circ)
    counts, hashes = {}, {}
    for arm, columns in ARMS.items():
        rule = Rule.new(comp, 1)
        rule.per_compartment({k: column_rule(v) for k, v in columns.items()})
        counts[arm] = (rule.states, int(np.count_nonzero(comp.share)), rule.w.shape,
                       rule.dop.shape, rule.k.shape, int(rule.varied))  # fmt: skip
        hashes[arm] = {k: plasticity.rule_hash(column_rule(v)) for k, v in columns.items()}
    for arm, got in counts.items():
        print(f"  {arm}: {got[0]:,} states, {got[1]:,} labelled strengths, w {got[2]}, "
              f"traces {got[3]}, KC {got[4]}, varied {bool(got[5])}, {hashes[arm]}")  # fmt: skip
    return [
        (
            "matched state: every arm's state count and array shapes are identical",
            len(set(v[:5] for v in counts.values())) == 1,
        )
    ]  # noqa: C401 - a set of tuples


def entry_block(c: connectome.Connectome, sub: connectome.Connectome, p: Params,
                seeds: int) -> learning.Bounds:  # fmt: skip
    """The roadmap's entry condition: one gamma-4 compartment, 40 min of reads, then hours."""
    circ = conditioning.circuit(c, sub=sub)
    measured = learning.resting_measurement()
    print(f"\n== the entry condition: one compartment at 4's transduction, TONIC {learning.TONIC},"
          f" measured rest {measured}")  # fmt: skip
    runner = learning.tonic_runner(c, circ, p, seeds, learning.RECORD, "entry")
    for _ in range(5):
        runner.trial("pre", "pre")
    runner.trial("paired", "pairing", conditioning.FORWARD_MS, fine=True)
    paired_at = runner.brain.t_ms - conditioning.ITI_MS + conditioning.CUE_AT_MS
    for k in range(ENTRY_READS):
        runner.trial(f"{(k + 1) * conditioning.ITI_MS / 60000:g} min", "post")
    for minute in ENTRY_MIN:
        wait(runner, paired_at, minute)
        runner.trial(f"{minute:g} min", "post")
    df = runner.frame()
    df.to_parquet("data/bank-step7-entry.parquet", index=False)
    out = df.query("role == 'output' and output == 'MBON05'")
    pre = out[out.phase == "pre"]
    post = out[out.phase == "post"].groupby("arm", sort=False)[["roi", "charge_pc"]].mean()
    post["minute"] = [float(name.split()[0]) for name in post.index]
    first, base = post.roi.iloc[0], pre.roi.mean()
    post["retained"] = (base - post.roi) / (base - first)
    post["charge_ratio"] = post.charge_pc / pre.charge_pc.mean()
    print(f"the cued g4 strength: pre {base:.4f}, the pairing "
          f"{float(out[out.phase == 'pairing'].roi.mean()):.4f}, the first read {first:.4f}; "
          "of that write, what each read leaves:")  # fmt: skip
    learning.show(post[post.minute.isin([2.5, 5, 10, 20, 30, *PREDICTED, *ENTRY_MIN])]
                  .set_index("minute"), 4)  # fmt: skip
    got = post.set_index("minute").retained
    rows = [(f"entry: {m:g} min retention {got[m]:+.3f} within {ENTRY_TOL} of the one-KC "
             f"prediction {want:+.2f}", abs(got[m] - want) <= ENTRY_TOL)
            for m, want in PREDICTED.items() if m in got.index]  # fmt: skip
    return learning.frame_bounds(df, "entry") + rows + [
        (f"entry: one compartment retains at least {ENTRY_HOLDS[0]} at 40 min",
         got[40.0] >= ENTRY_HOLDS[0]),
        (f"entry: and at most {ENTRY_HOLDS[1]} at {ENTRY_MIN[-1]:g} min, so not hours",
         got[ENTRY_MIN[-1]] <= ENTRY_HOLDS[1]),
    ]  # fmt: skip


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    was, parallel.RULE_ON_DEVICE = parallel.RULE_ON_DEVICE, False  # the table is host-only
    c = connectome.load()
    p = reflexes.PARAMS
    sub, _, _ = kenyon.mushroom_body(c)
    circ = circuit(c, sub)
    rows: learning.Bounds = []
    tables: list[pd.DataFrame] = []
    onto = {name: circ.plastic[circ.plastic.post == circ.outputs[COLUMN[name]]]
            for name in COLUMN}  # fmt: skip
    print("the bank's circuit: " + "; ".join(
        f"{name} on {COLUMN[name]} cell {circ.outputs[COLUMN[name]]}, {int(onto[name][name].sum()):,}"
        f" labelled synapses on {len(onto[name])} edges, class {CLASS_OF[name]}"
        for name in COLUMN))  # fmt: skip
    blocks = {
        "entry": lambda: entry_block(c, sub, p, seeds),
        "state": lambda: state_block(c, circ),
        "bank": lambda: collect(bank_block(c, circ, p, seeds)),
        "cascade": lambda: collect(cascade_block(c, circ)),
    }

    def collect(got: tuple[learning.Bounds, pd.DataFrame]) -> learning.Bounds:
        tables.append(got[1])
        return got[0]

    for name, block in blocks.items():
        if only is not None and name not in only:
            continue
        learning.identity(circ, p, plasticity.RULE, block=name, bank=ARMS)
        started = time.perf_counter()
        try:
            rows += [(f"{name}: block ran", True), *block()]
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    if tables:
        pd.concat(tables, ignore_index=True).to_parquet("data/bank-step7.parquet", index=False)
    parallel.RULE_ON_DEVICE = was
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", action="store_true", help="the clearance grid, no card")
    ap.add_argument("--tiling", action="store_true", help="the cooperative read's tiling, no card")
    ap.add_argument("--blocks", nargs="+", help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    if args.grid:
        print(f"the declared search over km / vmax, gains refit on Handler's pins, "
              f"TONIC {learning.TONIC}:")  # fmt: skip
        learning.show(grid(), 6)
        raise SystemExit(0)
    if args.tiling:
        print(f"the cooperative read {COOPERATIVE} on the adopted rule's clearance, the gains "
              "refit at each tiling count; of A's write, the share left:")  # fmt: skip
        learning.show(tiling(scale()), 4)
        raise SystemExit(0)
    raise SystemExit(main(args.seeds, args.blocks))
