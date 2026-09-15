"""Step 2: the timing rule fit on Handler 2019's rasters, then measured on the frozen circuit."""

# The record is research/learning/timing-rule.md: the rule, the fit, every block and its bounds.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the fit, the protocol runner and the report's blocks share one home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
import traceback
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

import build_handler
import conditioning
import connectome
import lif
import model_identity
import plasticity
import reflexes
import session
from conditioning import CUE_AT_MS, FROZEN, ITI_MS, WINDOW_MS
from plasticity import Rule

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from lif import Params, Spikes, Stimulus

# Intervals in Handler's convention: the first DAN pulse's onset minus the cue's, ms.
ISIS = (-6000.0, -1200.0, -600.0, 0.0, 500.0, 6000.0)
PINNED = (500.0, -1200.0)  # Fig 6E's wild-type points, the gains' development data
RECORD_ISI = {"paired": conditioning.FORWARD_MS,
              "unpaired": conditioning.CUE_MS + conditioning.UNPAIRED_MS}  # fmt: skip
# Hige's backward arm: the cue 500 ms after the last of four pulses at 2 Hz, so the first
# pulse leads the cue by three intervals, a pulse and the gap: -2,001 ms.
HIGE_BACKWARD = -(1500.0 + conditioning.PULSE_MS + conditioning.BACKWARD_MS)
HIGE_ONE_PULSE_MS = 800.0  # Hige S6F: a single 1 ms pulse 0.8 s after odour onset
IN_VIVO = {"forward": 9000.0, "backward": -2000.0}  # Fig 4: the LED in the odour's last
# second; the LED, a 1 s gap, then the odour
SEEDS = 6
PRE, POST = 2, 2  # reads before and after one pairing, Handler's two and two
FRACTION = 0.05  # of the pattern side's KCs, the frozen cue's and the Hige cues'
OVERLAP = 1 / 3  # the CS- shares this of the CS+'s cells
FINE_MS = 50.0  # the launch length through a pairing trial, where the observables are sampled
SAMPLE_MS = 50.0  # the fit's sampling of the observables on the rasters
FIT_WINDOW_MS = (-7000.0, 10000.0)  # the fit's raster window around the cue onset
# The KC trace's grid stops at 3 s, a declared prior on what a 0.5 s cue identifies; the score
# is flat above 1 s and an extended grid preferred 5 s by 0.02 (timing-rule.md "The constants").
GRID = {"tau_k": (200.0, 300.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0),
        "tau_i": (250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0)}  # fmt: skip
# The declared bounds (docs/plans/2026-09-15-local-learning-rule.md)
EDGE_SHARE = 0.15  # the change at -6 and +6 s, of the largest magnitude, at most
SPEARMAN = 0.8  # over the six intervals against Fig 2E, at least
CROSSING = (-1200.0, 0.0)  # the zero crossing lies in here
ARM_MARGIN = 0.05  # a receptor arm's change beyond this reads as a depression or potentiation
HIGE_BOUNDS = {"forward": 0.60, "cs_minus": (0.10, 0.45), "backward": 0.30}
GAMMA5_DANS = ("PAM01",)
HIGE = {"outputs": ("MBON11",), "dans": ("PPL101",), "classes": ("g", "a/b", "a'/b'")}
ALPHA2 = {"outputs": ("MBON18",), "dans": ("PPL105",), "classes": ("a/b",)}
MINUTE_MS, MINUTE_PULSES = 60000.0, 120  # Hige's 1 min pairing: 120 pulses at 2 Hz


class Geometry(NamedTuple):
    """A cue's length and rate and the DAN pulse onsets from the first, one spike per pulse."""

    cue_ms: float
    hz: float
    pulses: tuple[float, ...]
    read_ms: float | None = None  # the read trials' cue when it differs from the pairing's


RECORD = Geometry(1000.0, 20.0, (0.0, 500.0, 1000.0, 1500.0))  # the record's shot
HANDLER = Geometry(500.0, 20.0, (0.0, 120.0, 240.0, 360.0, 480.0))  # five 100 ms ATP pulses
ONE_PULSE = Geometry(1000.0, 20.0, (0.0,))
LED = Geometry(10000.0, 20.0, (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0),
               1000.0)  # fmt: skip


def minute() -> Geometry:
    return Geometry(MINUTE_MS, 20.0, tuple(500.0 * k for k in range(MINUTE_PULSES)), 1000.0)


def handler() -> pd.DataFrame:
    return pd.read_parquet(build_handler.OUT)


def normalized(values: np.ndarray) -> np.ndarray:
    """The two 6 s levels' mean subtracted, the largest magnitude set to 1."""
    values = values - values[[0, -1]].mean()
    top = np.abs(values).max()
    return values / top if top > 0 else values


def messenger(df: pd.DataFrame, series: str) -> np.ndarray:
    rows = df[(df.panel == "5E") & (df.series == series)].set_index("isi_s").value
    return normalized(np.array([rows[isi / 1000] for isi in ISIS]))


def cue_cells(circ: conditioning.Circuit, fraction: float = FRACTION) -> np.ndarray:
    return conditioning.pattern(circ, fraction)


def cs_minus(circ: conditioning.Circuit, plus: np.ndarray) -> np.ndarray:
    """A second pattern of the same size sharing OVERLAP of its cells with `plus`."""
    shared = round(OVERLAP * plus.size)
    return np.concatenate((plus[:shared], circ.kcs[plus.size : 2 * plus.size - shared]))


def stimuli(  # noqa: PLR0913 - the cue, the shot, the interval and the clock
    cells: np.ndarray, dans: np.ndarray, geometry: Geometry, cue_at: float, isi: float | None,
    p: Params, cue_ms: float | None = None,
) -> list[Stimulus]:  # fmt: skip
    """The cue at `cue_at` and, with an interval, one forced DAN spike per pulse, on one clock."""
    out = [conditioning.commanded(cells, geometry.hz, cue_at, cue_ms or geometry.cue_ms)]
    if isi is not None:
        out += [lif.Stimulus(dans, p.force_rate(), t, t + p.dt, driven=True)
                for t in cue_at + isi + np.array(geometry.pulses)]  # fmt: skip
    return out


def dan_timing(
    records: Sequence[Spikes], dans: np.ndarray, onsets: np.ndarray, cue: float
) -> dict[str, float]:
    """Per pulse the set's spikes per cell, the first four named and the mean; the others."""
    # `conditioning.dan` for any shot: spikes within PULSE_WINDOW_MS of a pulse are the pulse's

    def count(t0: float, t1: float) -> int:
        return sum(s.count(dans, t0, t1) for s in records)

    per = [count(t, t + conditioning.PULSE_WINDOW_MS) / dans.size for t in onsets]
    end = cue + WINDOW_MS
    inside = sum(count(t, min(t + conditioning.PULSE_WINDOW_MS, end)) for t in onsets
                 if cue <= t < end)  # fmt: skip
    return {**{f"pulse{k + 1}": v for k, v in enumerate(per[:4])},
            "per_pulse": float(np.mean(per)) if per else np.nan,
            "dan_outside": count(cue, end) - inside}  # fmt: skip


def head_ms(geometry: Geometry, isi: float | None, cue_ms: float) -> float:
    """A probed trial's length: the cue, the read window and the train, whichever is last."""
    train = 0.0 if isi is None else isi + geometry.pulses[-1] + conditioning.PULSE_MS
    return CUE_AT_MS + max(WINDOW_MS, cue_ms, train) + conditioning.TAIL_MS


class Runner:
    """One session on a circuit with its rule, and the trial reads it accumulates."""

    def __init__(  # noqa: PLR0913 - the circuit, the brains, the rule, the cue and the shot
        self, circ: conditioning.Circuit, p: Params, seeds: int, rule: Rule | None,
        cells: np.ndarray, dans: np.ndarray, geometry: Geometry, block: str,
    ) -> None:  # fmt: skip
        self.circ, self.p, self.seeds = circ, p, seeds
        self.cells, self.dans, self.geometry, self.block = cells, dans, geometry, block
        self.brain = session.Session(circ.sub, p, range(seeds), rule)
        self.rows: list[dict] = []
        self.trials = 0
        self.snapshot: tuple | None = None
        self.pre_trials = 0

    def trial(  # noqa: PLR0913 - the trial's phase, its interval, its cue and its resolution
        self, arm: str, phase: str, isi: float | None = None, cells: np.ndarray | None = None,
        cue_ms: float | None = None, *, fine: bool = False, **key: object,
    ) -> None:  # fmt: skip
        """A lead where early pulses land, the probed head with the cue, the rest of the ITI."""
        brain, p, geometry = self.brain, self.p, self.geometry
        cells = self.cells if cells is None else cells
        cue_ms = cue_ms or geometry.cue_ms
        lead = 0.0 if isi is None else max(0.0, -isi - CUE_AT_MS + conditioning.TAIL_MS)
        cue = brain.t_ms + lead + CUE_AT_MS
        head = head_ms(geometry, isi, cue_ms)
        stims = stimuli(cells, self.dans, geometry, cue, isi, p, cue_ms)
        records, head_origin, head_record = [], 0.0, None
        for ms in (lead, head, ITI_MS - head):
            if ms <= 0:
                continue
            origin = brain.t_ms
            piece = conditioning.within(
                [replace(s, t0_ms=s.t0_ms - origin, t1_ms=s.t1_ms - origin) for s in stims], 0.0, ms
            )
            probed = conditioning.probe(self.circ) if origin <= cue < origin + ms else ()
            got = brain.run(ms, piece, probe=probed, launch_ms=FINE_MS if fine else None)
            records.append(got)
            if probed:
                head_origin, head_record = origin, got
            if got[0].censored:
                break
        rule = brain.rule
        onsets = np.empty(0) if isi is None else cue + isi + np.array(geometry.pulses)
        for seed in range(self.seeds):
            record = [got[seed] for got in records]
            timing = dan_timing(record, self.dans, onsets, cue)
            rows = conditioning.read(self.circ, head_record[seed], cue, head_origin, p, arm=arm,
                                     phase=phase, seed=seed, trial=self.trials, block=self.block,
                                     isi_ms=np.nan if isi is None else isi,
                                     censored=any(r.censored for r in record), **key,
                                     **timing)  # fmt: skip
            for row in rows:
                row.update(self.factors(rule, seed, row["output"], row["role"], cells))
            self.rows += rows
        self.trials += 1

    def factors(
        self, rule: Rule | None, seed: int, output: str, role: str, cells: np.ndarray
    ) -> dict[str, float]:  # fmt: skip
        """The cued edges' synapse-weighted efficacy on that cell, and the rule's extremes."""
        if rule is None:
            return {"factor": 1.0}
        table = self.circ.plastic
        cell = (self.circ.outputs if role == "output" else self.circ.controls)[output]
        onto = (table.post.to_numpy() == cell) & np.isin(table.pre.to_numpy(), cells)
        f = np.exp(rule.u[seed])
        factor = float(np.average(f[onto], weights=table.synapses.to_numpy()[onto])) \
            if onto.any() else 1.0  # fmt: skip
        return {"factor": factor, "factor_min": float(f.min()), "factor_max": float(f.max()),
                "flagged": rule.out_of_range()}  # fmt: skip

    def mark(self) -> None:
        """The snapshot the branches restore, after the pre reads."""
        self.snapshot, self.pre_trials = self.brain.snapshot(), self.trials

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def branch(runner: Runner, isi: float, arm: str, post: int = POST, **key: object) -> None:
    """From the runner's snapshot: the pairing trial at `isi`, finely launched, then the reads."""
    runner.brain.restore(runner.snapshot)
    runner.trials = runner.pre_trials
    if runner.brain.rule is not None:
        runner.brain.rule.samples.clear()  # the branch's own observables from here
    runner.trial(arm, "pairing", isi, fine=True, **key)
    for _ in range(post):
        runner.trial(arm, "post", cue_ms=runner.geometry.read_ms, **key)


def prepared(  # noqa: PLR0913 - the block's circuit, rule, cue, shot and its pre reads
    circ: conditioning.Circuit, p: Params, seeds: int, rule: Rule | None, cells: np.ndarray,
    dans: np.ndarray, geometry: Geometry, block: str, pre: int = PRE,
) -> Runner:  # fmt: skip
    """A runner after `pre` cue-only reads, its snapshot taken for the branches."""
    runner = Runner(circ, p, seeds, rule, cells, dans, geometry, block)
    for _ in range(pre):
        runner.trial("pre", "pre", cue_ms=geometry.read_ms)
    runner.mark()
    return runner


def change(df: pd.DataFrame, output: str = conditioning.PRIMARY) -> pd.DataFrame:
    """Per arm: the post reads' charge over the pre reads', per seed then averaged; the factor."""
    out = df[(df.role == "output") & (df.output == output)]
    pre = out[out.phase == "pre"].groupby("seed").charge_pc.mean()
    rows = []
    for arm, g in out[out.phase != "pre"].groupby("arm", sort=False):
        post = g[g.phase == "post"]
        ratio = post.groupby("seed").charge_pc.mean() / pre
        rows.append({"arm": arm, "isi_ms": g.isi_ms.dropna().iloc[0] if g.isi_ms.notna().any()
                     else np.nan, "pre_pc": pre.mean(), "post_pc": post.charge_pc.mean(),
                     "ratio": ratio.mean(), "ratio_sd": ratio.std(), "factor": post.factor.mean(),
                     "spikes_pre": out[out.phase == "pre"].spikes.mean(),
                     "spikes_post": post.spikes.mean(), "dan_outside": g.dan_outside.sum(),
                     "flagged": g.flagged.max() if "flagged" in g else 0,
                     "censored": int(g.censored.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def show(df: pd.DataFrame, decimals: int = 3) -> None:
    pd.set_option("display.width", 220)
    keyed = isinstance(df.index, pd.MultiIndex) or df.index.name is not None
    print("  " + df.round(decimals).to_string(index=keyed).replace("\n", "\n  "))


def identity(circ: conditioning.Circuit, p: Params, rule: dict, **settings: object) -> None:
    model_identity.print_identity(circ.sub, p, settings={**FROZEN, "rule": rule, **settings})
    print(f"rule: {plasticity.rule_hash(rule)} {rule}")


# The fit: rasters through the rule alone, no network run and no held-out row.


def rasters(  # noqa: PLR0913 - the circuit, the shot, the interval, the brains and the cue
    circ: conditioning.Circuit, p: Params, geometry: Geometry, isi: float, seeds: int,
    cells: np.ndarray,
) -> list[Spikes]:  # fmt: skip
    """The cue and the shot as the session would draw them, one raster per seed, cue at 0."""
    t0, t1 = FIT_WINDOW_MS
    stims = stimuli(cells, circ.dans, geometry, -t0, isi, p)
    steps = p.steps(t1 - t0)
    out = []
    for seed in range(seeds):
        ptr, nrn, _ = lif._raster(circ.sub.n, stims, steps, p.dt, seed)  # noqa: SLF001 - the session's draw
        step = np.repeat(np.arange(steps), np.diff(ptr))
        out.append(lif.Spikes(step * p.dt + t0, nrn, circ.sub.n))
    return out


def observe(rule: Rule, spikes: list[Spikes], watch: tuple[np.ndarray, int]) -> tuple[float, float]:
    """The rasters through the rule in SAMPLE_MS pieces: the peak mean cAMP and ER release."""
    rule.watch, rule.samples = watch, []
    t0, t1 = FIT_WINDOW_MS
    for a in np.arange(t0, t1, SAMPLE_MS):
        b = min(a + SAMPLE_MS, t1)
        inside = [(s.t_ms >= a) & (s.t_ms < b) for s in spikes]
        piece = [replace(s, t_ms=s.t_ms[keep], neuron=s.neuron[keep])
                 for s, keep in zip(spikes, inside, strict=True)]  # fmt: skip
        rule.observe(piece, b)
    camp = max(s[1].mean() for s in rule.samples)
    er = max(s[2].mean() for s in rule.samples)
    rule.apply()
    return camp, er


def cued_edges(circ: conditioning.Circuit) -> np.ndarray:
    """Bool per plastic edge: from a cued KC onto the primary, the edges the read sees."""
    table = circ.plastic
    return np.isin(table.pre, cue_cells(circ)) & (table.post == circ.outputs[conditioning.PRIMARY])


def fit(c: connectome.Connectome, seeds: int = SEEDS) -> dict:  # noqa: C901, PLR0915 - the fit's steps
    """TAU_D from Fig 5C, TAU_K and TAU_I on the Fig 5E shapes, the gains on Fig 6E."""
    df = handler()
    p, circ = reflexes.PARAMS, conditioning.circuit(c)
    # The full circuit's compartments, so every DAN's side and the dose's N are the report's:
    # a reduction to the cued KCs made every tiling DAN right-sided and halved the dose.
    comp = plasticity.compartments(c, circ)
    cells = cue_cells(circ)
    watch = (comp.kc_of[cells], plasticity.COMPARTMENTS.index(conditioning.GAMMA4))
    full_pulse = sum(comp.dose[comp.ptr[comp.dan_of[j]] : comp.ptr[comp.dan_of[j] + 1]].max()
                     for j in circ.dans)  # fmt: skip
    print(f"the frozen {circ.dans.size} DANs once dose a right gamma-4 KC {full_pulse:.4f} "
          "(one full pulse is 1)")  # fmt: skip
    traces = df[df.series == "trace"].set_index(["panel", "x"]).value
    tau_d = 1000 * traces[[("5C forward", "tau_s"), ("5C backward", "tau_s")]].mean()
    tau_a = 1000 * traces[("5D cAMP 0 s", "tau_s")]
    tau_e = 1000 * traces[("5D ER -1.2 s", "tau_s")]
    print(f"tau_d {tau_d:.0f} ms from Fig 5C's two GRAB decays; the observables' tau_a "
          f"{tau_a:.0f} and tau_e {tau_e:.0f} ms from Fig 5D's returns")  # fmt: skip
    read = cued_edges(circ)
    print(f"the fit reads {read.sum()} edges from the {cells.size} cued KCs onto "
          f"{conditioning.PRIMARY} of the rule's {comp.edges.size}, {comp.dans.size} tiling "
          f"DANs; the six Handler-geometry rasters per seed, {seeds} seeds, sampled every "
          f"{SAMPLE_MS:g} ms")  # fmt: skip
    drawn = {isi: rasters(circ, p, HANDLER, isi, seeds, cells) for isi in ISIS}
    want = {"camp": messenger(df, "KC cAMP dR/R"), "er": -messenger(df, "KC ER calcium dF/F")}
    print("Fig 5E normalized (the 6 s levels' mean subtracted, the largest magnitude 1): cAMP "
          + ", ".join(f"{v:.2f}" for v in want["camp"]) + "; ER release "
          + ", ".join(f"{v:.2f}" for v in want["er"]))  # fmt: skip
    base = {**plasticity.RULE, "tau_d": float(tau_d), "tau_a": float(tau_a),
            "tau_e": float(tau_e), "beta": 0.0, "eta_a": 0.0, "eta_e": 0.0}  # fmt: skip

    def peaks(constants: dict, isis: Sequence[float]) -> np.ndarray:
        """(interval, cAMP or ER) peaks, the seed mean, on the rasters."""
        return np.array([[observe(Rule.new(comp, 1, rule=constants), [drawn[isi][seed]], watch)
                          for seed in range(seeds)] for isi in isis]).mean(1)  # fmt: skip

    scores = []
    for tau_k in GRID["tau_k"]:
        for tau_i in GRID["tau_i"]:
            got = peaks({**base, "tau_k": tau_k, "tau_i": tau_i}, ISIS)
            camp, er = normalized(got[:, 0]), normalized(got[:, 1])
            score = float(((camp - want["camp"]) ** 2).sum() + ((er - want["er"]) ** 2).sum())
            shapes = {f"camp{isi / 1000:g}": v for isi, v in zip(ISIS, camp, strict=True)}
            shapes |= {f"er{isi / 1000:g}": v for isi, v in zip(ISIS, er, strict=True)}
            scores.append({"tau_k": tau_k, "tau_i": tau_i, "score": score, **shapes})
    grid = pd.DataFrame(scores).sort_values("score")
    print(f"\nthe (tau_k, tau_i) grid, {len(grid)} points, by the two shapes' squared error:")
    show(grid.head(8), 2)
    best = grid.iloc[0]
    constants = {**base, "tau_k": float(best.tau_k), "tau_i": float(best.tau_i)}
    # beta: the DAN-alone cAMP peak at 6 s over the coincident peak at 0 s, Fig 5E's levels
    rows = df[(df.panel == "5E") & (df.series == "KC cAMP dR/R")].set_index("isi_s").value
    ratio = rows[[-6.0, 6.0]].mean() / rows[0.0]

    def level(beta: float) -> float:
        six, zero = peaks({**constants, "beta": beta}, (6000.0, 0.0))[:, 0]
        return six / zero - ratio

    constants["beta"] = float(optimize.brentq(level, 1e-6, 1e2))
    print(f"\nbeta {constants['beta']:.4g}: the DAN-alone cAMP peak at 6 s is {ratio:.3f} of the "
          "peak at 0 s, Fig 5E's levels")  # fmt: skip
    # The gains: Acc and Pot per cued edge at the two pinned intervals, per seed, then the two
    # Fig 6E ratios under the linear observation model, charge in efficacy.
    weights = circ.plastic.synapses.to_numpy()[read]
    drives = {}
    for isi in PINNED:
        acc, pot = [], []
        for seed in range(seeds):
            for gain, sign, store in (("eta_a", -1.0, acc), ("eta_e", 1.0, pot)):
                rule = Rule.new(comp, 1, rule={**constants, gain: 1.0})
                observe(rule, [drawn[isi][seed]], watch)
                store.append(sign * rule.u[0][read])
        drives[isi] = np.array(acc), np.array(pot)
    e = df[df.panel == "6E"].set_index("x").value
    target = {500.0: e["forward post"] / e["forward pre"],
              -1200.0: e["backward post"] / e["backward pre"]}  # fmt: skip

    def predicted(log_eta: np.ndarray, isi: float) -> float:
        eta_a, eta_e = np.exp(log_eta)
        acc, pot = drives[isi]
        return float(np.mean([np.average(np.exp(row), weights=weights)
                              for row in eta_e * pot - eta_a * acc]))  # fmt: skip

    def residual(log_eta: np.ndarray) -> list[float]:
        return [np.log(predicted(log_eta, isi)) - np.log(target[isi]) for isi in PINNED]

    guess = np.log([1 / drives[500.0][0].mean(), 1 / drives[-1200.0][1].mean()])
    solved = optimize.least_squares(residual, guess)
    constants["eta_a"], constants["eta_e"] = (float(v) for v in np.exp(solved.x))
    print(f"\nthe gains on Fig 6E's ratios, forward {target[500.0]:.3f} and backward "
          f"{target[-1200.0]:.3f}: eta_a {constants['eta_a']:.4g}, eta_e {constants['eta_e']:.4g}; "
          f"predicted {predicted(solved.x, 500.0):.3f} and {predicted(solved.x, -1200.0):.3f}; "
          f"mean Acc per cued edge {drives[500.0][0].mean():.4g} and "
          f"{drives[-1200.0][0].mean():.4g}, Pot {drives[500.0][1].mean():.4g} and "
          f"{drives[-1200.0][1].mean():.4g}")  # fmt: skip
    got = peaks(constants, ISIS)
    print("the fitted observables' peaks per interval: cAMP "
          + ", ".join(f"{v:.4g}" for v in got[:, 0]) + "; ER release "
          + ", ".join(f"{v:.4g}" for v in got[:, 1]))  # fmt: skip
    constants = {k: float(f"{v:.6g}") for k, v in constants.items()}  # as frozen and hashed
    print("\nRULE = {")
    for k, v in constants.items():
        print(f'    "{k}": {v:g},')
    print("}")
    print(f"rule hash {plasticity.rule_hash(constants)}"
          + ("" if constants != plasticity.RULE else ", the frozen RULE"))  # fmt: skip
    return constants


# The report: every block through the real pipeline, the predictions committed in the plan.


def frozen_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> None:
    """The record's protocol with the rule: five cue-only trials, then paired and unpaired."""
    print(f"\n== the frozen protocol with the rule: {conditioning.TRIALS} cue-only trials, the "
          f"snapshot, paired and unpaired, {POST} reads after each")  # fmt: skip
    rule = Rule.new(plasticity.compartments(c, circ), seeds)
    print(f"states per replicate {rule.states:,}: {rule.k.shape[1]} KC traces and "
          f"{rule.dop.shape[1]} x {rule.dop.shape[2]} dopamine, G and IP3 traces; "
          f"{rule.u.shape[1]} efficacies")  # fmt: skip
    runner = prepared(circ, p, seeds, rule, cue_cells(circ), circ.dans, RECORD, "frozen",
                      pre=conditioning.TRIALS)  # fmt: skip
    cue_only = runner.frame()
    out = cue_only[(cue_only.role == "output") & (cue_only.output == conditioning.PRIMARY)]
    print(f"cue-only trials: factor {out.factor.min():.6f} to {out.factor.max():.6f} (exactly 1 "
          f"predicted), charge {out.charge_pc.mean():.2f} +- {out.charge_pc.std():.2f} pC, "
          f"censored {int(cue_only.censored.sum())}")  # fmt: skip
    for arm, isi in RECORD_ISI.items():
        branch(runner, isi, arm)
    df = runner.frame()
    show(df[(df.role == "output") & (df.output == conditioning.PRIMARY)].groupby(["arm", "trial"])
         [["charge_pc", "factor", "dan_outside", "censored"]].mean())  # fmt: skip
    print("post over pre:")
    show(change(df))
    unpaired = df[(df.arm == "unpaired") & (df.role == "output")]
    moved = np.abs(np.log(unpaired.factor)).max()
    print(f"the unpaired arm's largest log-factor change {moved:.2e} (under 1e-3 predicted)")


def scan_block(  # noqa: PLR0913 - the block's circuit, rule, cue, shot, arm and intervals
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    geometry: Geometry, block: str, arm: str = "wt", isis: Sequence[float] = ISIS,
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Intervals from one snapshot: the pairing, the observables' peaks, the post reads."""
    print(f"\n== {block}: {geometry.cue_ms:g} ms cue, {len(geometry.pulses)} pulses, arm {arm}")
    rule = Rule.new(plasticity.compartments(c, circ), seeds, arm)
    cells = cue_cells(circ)
    rows = rule.comp.kc_of[cells]
    rule.watch = (rows[rows >= 0], plasticity.COMPARTMENTS.index(conditioning.GAMMA4))
    runner = prepared(circ, p, seeds, rule, cells, circ.dans, geometry, block)
    peaks = []
    for isi in isis:
        branch(runner, isi, f"isi{isi:g}")
        samples = runner.brain.rule.samples
        peaks.append({"arm": f"isi{isi:g}", "camp": max(s[1].mean() for s in samples),
                      "er": max(s[2].mean() for s in samples)})  # fmt: skip
    df = runner.frame()
    table = change(df).merge(pd.DataFrame(peaks), on="arm")
    table["change"] = table.ratio - 1
    show(table)
    return table, df


def bounds(table: pd.DataFrame) -> bool:
    """The withheld intervals' bounds on the Handler-geometry scan, evaluated row by row."""
    e = handler().query("panel == '2E'").set_index("isi_s").value
    recorded = np.array([e[isi / 1000] for isi in ISIS])
    got = table.set_index("isi_ms").loc[list(ISIS), "change"].to_numpy()
    top = np.abs(got).max()
    crossing = [ISIS[k] for k in range(len(ISIS) - 1) if got[k] > 0 >= got[k + 1]]
    rho = stats.spearmanr(got, recorded).statistic
    rows = [("the sign at 0 s: depression", got[3] < 0),
            (f"-6 s within {EDGE_SHARE:.0%} of the largest", abs(got[0]) <= EDGE_SHARE * top),
            (f"+6 s within {EDGE_SHARE:.0%} of the largest", abs(got[-1]) <= EDGE_SHARE * top),
            ("the zero crossing between -1.2 and 0 s",
             bool(crossing) and CROSSING[0] <= crossing[0] < CROSSING[1]),
            (f"Spearman over the six {rho:.2f} at least {SPEARMAN}", rho >= SPEARMAN)]  # fmt: skip
    print("bounds:")
    for name, ok in rows:
        print(f"  {name}: {'holds' if ok else 'MISS'}")
    print("  the model's changes " + ", ".join(f"{isi / 1000:g} s {v:+.3f}" for isi, v in
                                                zip(ISIS, got, strict=True))
          + "; Fig 2E's " + ", ".join(f"{v:+.2f}" for v in recorded))  # fmt: skip
    return all(ok for _, ok in rows)


def arms_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int) -> None:
    """DopR1, DopR2 and the Gq inhibitor at the two pinned intervals, the frozen constants."""
    reads = {}
    for arm in ("dopr1", "dopr2", "gq"):
        table, _ = scan_block(c, circ, p, seeds, HANDLER, f"receptor {arm}", arm, PINNED)
        reads[arm] = table.set_index("isi_ms").change
    checks = [("DopR1: no depression at +0.5 s", reads["dopr1"][500.0] > -ARM_MARGIN),
              ("DopR1: potentiation at -1.2 s", reads["dopr1"][-1200.0] > ARM_MARGIN),
              ("DopR2: depression at +0.5 s", reads["dopr2"][500.0] < -ARM_MARGIN),
              ("DopR2: depression at -1.2 s", reads["dopr2"][-1200.0] < -ARM_MARGIN),
              ("Gq: no potentiation at -1.2 s", reads["gq"][-1200.0] < ARM_MARGIN)]  # fmt: skip
    print(f"receptor arms, {sum(ok for _, ok in checks)} of 5 held (four required):")
    for name, ok in checks:
        print(f"  {name}: {'holds' if ok else 'MISS'}")


def reversal_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> None:
    """Forward then backward on one session, and the in vivo 10 s odour with the 1 s LED."""
    print("\n== reversal: forward +500 then backward -1200 on one session, Handler geometry")
    rule = Rule.new(plasticity.compartments(c, circ), seeds)
    runner = prepared(circ, p, seeds, rule, cue_cells(circ), circ.dans, HANDLER, "reversal")
    for arm, isi in (("forward", 500.0), ("backward", -1200.0)):
        runner.trial(arm, "pairing", isi, fine=True)
        for _ in range(POST):
            runner.trial(arm, "post")
    show(change(runner.frame()))
    print("\n== in vivo geometry: a 10 s odour at 20 Hz, ten LED spikes at 100 ms; the reads a 1 s "
          "cue")  # fmt: skip
    for arm, isi in IN_VIVO.items():
        rule = Rule.new(plasticity.compartments(c, circ), seeds)
        runner = prepared(circ, p, seeds, rule, cue_cells(circ), circ.dans, LED, f"in vivo {arm}")
        branch(runner, isi, arm)
        show(change(runner.frame()))


def mismatch_block(
    c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int
) -> None:
    """PAM01, gamma-5, pulsed at +500 instead: MBON05 through its border, MBON21 and MBON29."""
    circ = conditioning.circuit(c, dans=GAMMA5_DANS, sub=sub)
    n = circ.sub.neurons
    somas = dict(n.somaSide.iloc[circ.dans].value_counts())
    print(f"\n== mismatch: {circ.dans.size} right-projecting {GAMMA5_DANS} cells pulsed at +500 "
          f"ms, Handler geometry; somas {somas}")  # fmt: skip
    _, df = scan_block(c, circ, p, seeds, HANDLER, "mismatch gamma5", "wt", (500.0,))
    for output in conditioning.OUTPUTS:
        print(f"{output}:")
        show(change(df, output))


@contextlib.contextmanager
def no_threshold(mbon: str) -> Iterator[None]:
    """`lif.FAMILIES` with the type's threshold beyond reach for the block."""
    kept = lif.FAMILIES
    lif.FAMILIES = kept | {("type", mbon): (None, 1000.0, None, None)}
    try:
        yield
    finally:
        lif.FAMILIES = kept


def hige_runner(  # noqa: PLR0913 - the circuit, the rule, the two patterns, the shot and its name
    circ: conditioning.Circuit, p: Params, seeds: int, rule: Rule, plus: np.ndarray,
    minus: np.ndarray, geometry: Geometry, block: str,
) -> Runner:  # fmt: skip
    """Pre reads of the CS+ and one of the CS-, then the snapshot."""
    runner = prepared(circ, p, seeds, rule, plus, circ.dans, geometry, block)
    runner.trial("pre", "pre", cells=minus, pattern="cs-")
    runner.mark()
    return runner


def by_pattern(df: pd.DataFrame, pattern: str) -> pd.DataFrame:
    labels = df.pattern.fillna("cs+") if "pattern" in df else pd.Series("cs+", index=df.index)
    return df[labels == pattern]


def hige_block(c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int) -> None:
    """MBON11 under PPL101 with the frozen constants: forward, backward, one pulse, the CS-."""
    circ = conditioning.circuit(c, sub=sub, **HIGE)
    n, cell = circ.sub.neurons, circ.outputs["MBON11"]
    plus = cue_cells(circ)
    minus = cs_minus(circ, plus)
    onto = circ.plastic[circ.plastic.post == cell]
    print(f"\n== Hige gamma1pedc: MBON11 cell {cell} (soma {n.somaSide.iloc[cell]}, "
          f"{lif.resistance(circ.sub)[cell]:.2f} GOhm), {onto.synapses.sum():,} KC synapses on "
          f"{len(onto)} edges: g1 {onto.g1.sum():,}, pedc {onto.pedc.sum():,}, a1 "
          f"{onto.a1.sum():,}, a2 {onto.a2.sum():,}, a3 {onto.a3.sum():,}, gL {onto.gl.sum():,}; "
          f"{circ.dans.size} PPL101 cell(s) pulsed; the cue {plus.size} of the {circ.kcs.size} "
          f"right KCs at {RECORD.hz:g} Hz for {RECORD.cue_ms:g} ms; the CS- {minus.size} cells "
          f"sharing {np.isin(minus, plus).sum()}")  # fmt: skip
    forward_u = {}
    for dose in plasticity.DOSES:
        comp = plasticity.compartments(c, circ, dose)
        runner = hige_runner(circ, p, seeds, Rule.new(comp, seeds), plus, minus, RECORD,
                             f"hige {dose}")  # fmt: skip
        branch(runner, conditioning.FORWARD_MS, "forward")
        runner.trial("forward", "post", cells=minus, pattern="cs-")
        forward_u[dose] = runner.brain.rule.u.copy()
        branch(runner, HIGE_BACKWARD, "backward")
        df = runner.frame()
        print(f"dose {dose}, MBON11 post over pre:")
        for pattern in ("cs+", "cs-"):
            print(f" {pattern.upper()} reads:")
            show(change(by_pattern(df, pattern), "MBON11"))
        out = df[(df.role == "output") & (df.output == "MBON11")]
        usable = out.spikes.mean() >= conditioning.USABLE_SPIKES
        print(f" MBON11 spikes per read {out.spikes.mean():.2f}: the spike row is "
              f"{'read' if usable else 'unavailable'}")  # fmt: skip
        show(df[(df.role == "output") & (df.output == "MBON11")].groupby(["arm", "phase"])
             [["spikes", "charge_pc", "peak_mv", "gi_ns"]].mean())  # fmt: skip
    comp = plasticity.compartments(c, circ)
    runner = hige_runner(circ, p, seeds, Rule.new(comp, seeds), plus, minus, ONE_PULSE,
                         "hige one pulse")  # fmt: skip
    branch(runner, HIGE_ONE_PULSE_MS, "one pulse")
    print("one pulse at +800 ms, MBON11 post over pre:")
    show(change(runner.frame(), "MBON11"))
    with no_threshold("MBON11"):
        runner = hige_runner(circ, p, seeds, Rule.new(comp, seeds), plus, minus, RECORD,
                             "hige no threshold")  # fmt: skip
        branch(runner, conditioning.FORWARD_MS, "forward")
        runner.trial("forward", "post", cells=minus, pattern="cs-")
    out = runner.frame().query("role == 'output' and output == 'MBON11'")
    print(f"MBON11 with its threshold removed: spikes per read {out.spikes.mean():.2f}, peak "
          f"{out.peak_mv.max():.1f} mV; the forward efficacy bit-identical to the uniform run's: "
          f"{np.array_equal(runner.brain.rule.u, forward_u['uniform'])}")  # fmt: skip


def alpha_block(
    c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int
) -> None:
    """MBON18 under PPL105: four pulses at +200, and the 1 min cue with 120 pulses."""
    circ = conditioning.circuit(c, sub=sub, **ALPHA2)
    cell = circ.outputs["MBON18"]
    onto = circ.plastic[circ.plastic.post == cell]
    comp = plasticity.compartments(c, circ)
    # Each PPL105 cell puts about half its synapses on each side, so step 1's partner rule
    # keeps neither; the pulsed cell is the one the rule's hemisphere rule sides with the cue.
    sided = [int(j) for j in circ.sub.select(list(ALPHA2["dans"])) if comp.dan_of[j] >= 0
             and sub.neurons.somaSide.iloc[comp.kcs[comp.target[comp.ptr[comp.dan_of[j]]]]]
             == conditioning.SIDE]  # fmt: skip
    if circ.dans.size == 0:
        circ = circ._replace(dans=np.array(sided, np.int32))
    print(f"\n== Hige alpha2sc: MBON18 cell {cell}, {onto.synapses.sum():,} KC synapses on "
          f"{len(onto)} edges: a2 {onto.a2.sum():,}, a1 {onto.a1.sum():,}, a3 {onto.a3.sum():,}; "
          f"PPL105 cell(s) pulsed {circ.dans.tolist()}, the one the rule sides with "
          f"{conditioning.SIDE} (each is bilateral, so the partner rule keeps neither); the cue "
          f"{cue_cells(circ).size} of the {circ.kcs.size} right a/b KCs")  # fmt: skip
    for geometry, label in ((RECORD, "four pulses"), (minute(), "1 min, 120 pulses")):
        runner = prepared(circ, p, seeds, Rule.new(comp, seeds), cue_cells(circ), circ.dans,
                          geometry, f"alpha2sc {label}")  # fmt: skip
        branch(runner, conditioning.FORWARD_MS, label)
        print(f"{label}, MBON18 post over pre:")
        show(change(runner.frame(), "MBON18"))


def handler_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> bool:
    table, _ = scan_block(c, circ, p, seeds, HANDLER, "Handler geometry")
    return bounds(table)


def main(seeds: int = SEEDS) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    # A failed block prints its traceback and the rest still runs: one defect, one lost block.
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    conditioning.print_census(circ)
    blocks = (("frozen", frozen_block, circ), ("handler", handler_block, circ),
              ("record", lambda *a: scan_block(*a, RECORD, "record geometry"), circ),
              ("arms", arms_block, circ), ("reversal", reversal_block, circ),
              ("mismatch", mismatch_block, circ.sub), ("hige", hige_block, circ.sub),
              ("alpha2sc", alpha_block, circ.sub))  # fmt: skip
    ok = True
    for name, block, graph in blocks:
        identity(circ, p, plasticity.RULE, block=name)
        try:
            ok &= block(c, graph, p, seeds) is not False
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            ok = False
        sys.stdout.flush()
    verdict = "every block ran, the bounds hold" if ok else "a block FAILED or the bounds MISS"
    print(f"\n{time.perf_counter() - t0:.0f}s; {verdict}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", action="store_true", help="fit the constants on the rasters alone")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    if args.fit:
        fit(connectome.load(), args.seeds)
        sys.exit(0)
    sys.exit(main(args.seeds))
