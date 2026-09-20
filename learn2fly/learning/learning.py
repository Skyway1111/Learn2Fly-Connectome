"""Bounded timing rule: Handler refit, resting point, kinetic scan, and network report."""

# The record is research/learning/bounded-rule.md.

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

from learn2fly.build import build_handler, build_hige
from learn2fly.core import connectome, gpu, lif, model_identity, parallel, session
from learn2fly.learning import conditioning, plasticity
from learn2fly.learning.conditioning import CUE_AT_MS, FROZEN, ITI_MS, WINDOW_MS
from learn2fly.learning.plasticity import Rule
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from learn2fly.core.lif import Params, Spikes, Stimulus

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
# The probed head's launch length where the host advances the rule, and the resolution of its
# efficacy there: one delay block, `lif.Params.delay`, the kernel's own. A host launch longer than
# the block delivers the spikes of its first steps with the launch's starting efficacy, where a
# launch of at most one block, like the kernel, delivers every spike with the efficacy through its
# own block; at 2 ms that moved MBON05's charge 0.23% and a spike on step 20's loop (14R).
FINE_MS = 1.8
FIT_WINDOW_MS = (-7000.0, 10000.0)  # the fit's raster window around the cue onset
# The declared bounds (docs/plans/2026-09-15-local-learning-rule.md)
EDGE_SHARE = 0.15  # the change at -6 and +6 s, of the largest magnitude, at most
SPEARMAN = 0.8  # over the six intervals against Fig 2E, at least
CROSSING = (-1200.0, 0.0)  # the zero crossing lies in here
ARM_MARGIN = 0.05  # a receptor arm's change beyond this reads as a depression or potentiation
HIGE_BOUNDS = {"forward": 0.60, "cs_minus": (0.10, 0.45)}
GAMMA5_DANS = ("PAM01",)
HIGE = {"outputs": ("MBON11",), "dans": ("PPL101",), "classes": ("g", "a/b", "a'/b'")}
ALPHA2 = {"outputs": ("MBON18",), "dans": ("PPL105",), "classes": ("a/b",)}
MINUTE_MS, MINUTE_PULSES = 60000.0, 120  # Hige's 1 min pairing: 120 pulses at 2 Hz
# Hige supplement p5, S4C: approximate bar heights on its normalized spike-count axis.
HIGE_S4 = {"cs+": (0.18, 0.19, 0.21, 0.35), "cs-": (0.71, 0.75, 0.85, 0.98)}
# Step 4 (docs/plans/2026-09-15-tonic-phasic.md): a commanded pulse is Hige S2D's burst per
# cell in both preparations, an assumption for Handler's ATP pulses (build_hige.py).
PULSE_SPIKES, BURST_MS = 16, 240.0
DELIVERED = 0.5  # spikes per cell per pulse the kernel may add or drop against PULSE_SPIKES
DOSED_SHARE = 0.78  # of MBON11's KC contacts under PPL101: the one-KC rows' whole-cell read
READ_CV = 0.0155  # MBON05's trial CV of charge at 2 ms launches: a read moves the strength less
RETAINED = 0.5  # of a pairing's depression left at the first post read; S4's CS+ at 40 min
ONE_PULSE_CS = (0.07, 0.33)  # Hige S6I: the CS- falls 20 +/- 6.3% under one pulse
SCAN_K = 1000.0  # the step 3 scan's calcium trace: the only tau_k with unpaired under 1e-3
# The step 3 rule every candidate starts from: linear clearance, the frozen calcium trace and
# the bounded refit's gains (bounded-rule.md, f2b7d5b8990682a9), one spike per pulse.
STEP3 = {**plasticity.RULE, "tau_k": 3000.0, "eta_a": 2.15428e-05, "eta_e": 0.0277321,
         "km": 0.0, "vmax": 0.0, "n_hill": 0.0, "k_hill": 0.0}  # fmt: skip
TILINGS = (31, 1)  # gamma4's PAM cells on the cued side, and gamma1pedc's one PPL1 cell
# The graph's own counts by compartment, `--blocks alpha2sc` printing PPL105 cell 1292. A count
# divides the dose per spike, so only the background's granularity moves with it.
TILING = {"gamma4": TILINGS[0], "gamma1pedc": TILINGS[1], "alpha2sc": 1}
# The one-KC rest runs until a 40 min window moves the mean under REST_TOL, at most
# REST_HOURS; the tonic rows average TONIC_SEEDS draws where the network averages its cells.
REST_HOURS, REST_TOL, TONIC_SEEDS = 16, 0.01, 24


class Geometry(NamedTuple):
    """A cue's length and rate and the DAN pulse onsets from the first, each a burst."""

    cue_ms: float
    hz: float
    pulses: tuple[float, ...]
    read_ms: float | None = None  # the read trials' cue when it differs from the pairing's
    burst_ms: float = BURST_MS  # PULSE_SPIKES spikes per cell spread over this from each onset


RECORD = Geometry(1000.0, 20.0, (0.0, 500.0, 1000.0, 1500.0))  # the record's shot
HANDLER = Geometry(500.0, 20.0, (0.0, 120.0, 240.0, 360.0, 480.0), burst_ms=100.0)  # ATP pulses
ONE_PULSE = Geometry(1000.0, 20.0, (0.0,))
LED = Geometry(10000.0, 20.0, (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0),
               1000.0, 100.0)  # fmt: skip


def minute() -> Geometry:
    return Geometry(MINUTE_MS, 20.0, tuple(500.0 * k for k in range(MINUTE_PULSES)), 1000.0)


def burst(geometry: Geometry, spikes: int = PULSE_SPIKES) -> np.ndarray:
    """A pulse's spike times from its onset: `spikes` evenly over the geometry's burst."""
    return np.arange(spikes) * geometry.burst_ms / spikes


def comps(
    c: connectome.Connectome, circ: conditioning.Circuit, dose: str = "uniform"
) -> plasticity.Compartments:
    return plasticity.compartments(c, circ, dose, PULSE_SPIKES)


def handler() -> pd.DataFrame:
    return pd.read_parquet(build_handler.OUT)


def cue_cells(circ: conditioning.Circuit, fraction: float = FRACTION) -> np.ndarray:
    return conditioning.pattern(circ, fraction)


def cs_minus(circ: conditioning.Circuit, plus: np.ndarray,
             overlap: float = OVERLAP) -> np.ndarray:  # fmt: skip
    """A second pattern of the same size sharing `overlap` of its cells with `plus`."""
    shared = round(overlap * plus.size)
    return np.concatenate((plus[:shared], circ.kcs[plus.size : 2 * plus.size - shared]))


def stimuli(  # noqa: PLR0913 - the cue, the shot, the interval and the clock
    cells: np.ndarray, dans: np.ndarray, geometry: Geometry, cue_at: float, isi: float | None,
    p: Params, cue_ms: float | None = None,
) -> list[Stimulus]:  # fmt: skip
    """The cue at `cue_at` and, with an interval, a forced DAN burst per pulse, on one clock."""
    out = [conditioning.commanded(cells, geometry.hz, cue_at, cue_ms or geometry.cue_ms)]
    if isi is not None:
        at = cue_at + isi + np.add.outer(np.array(geometry.pulses), burst(geometry)).ravel()
        # On the step grid: a one-step window off it rounds to zero or two steps
        # (numerical-findings.md), and the kernel then records 12 of the burst's 16 spikes.
        at = np.round(at / p.dt) * p.dt
        out += [lif.Stimulus(dans, p.force_rate(), t, t + p.dt, driven=True) for t in at]
    return out


def dan_timing(
    records: Sequence[Spikes], dans: np.ndarray, onsets: np.ndarray, cue: float, window: float
) -> dict[str, float]:
    """Per pulse the set's spikes per cell, the first four named and the mean; the others."""
    # `conditioning.dan` for any shot: spikes within `window` of a pulse's onset are the
    # pulse's, the burst's last spike and PULSE_WINDOW_MS after it

    def count(t0: float, t1: float) -> int:
        return sum(s.count(dans, t0, t1) for s in records)

    per = [count(t, t + window) / dans.size for t in onsets]
    end = cue + WINDOW_MS
    inside = sum(count(t, min(t + window, end)) for t in onsets if cue <= t < end)
    return {**{f"pulse{k + 1}": v for k, v in enumerate(per[:4])},
            "per_pulse": float(np.mean(per)) if per else np.nan,
            "dan_outside": count(cue, end) - inside}  # fmt: skip


def lead_ms(isi: float | None) -> float:
    """The run-in before a trial's cue, long enough for an early pulse train to land in it."""
    return 0.0 if isi is None else max(0.0, -isi - CUE_AT_MS + conditioning.TAIL_MS)


def head_ms(geometry: Geometry, isi: float | None, cue_ms: float) -> float:
    """A probed trial's length: the cue, the read window and the train, whichever is last."""
    train = (
        0.0
        if isi is None
        else (isi + geometry.pulses[-1] + burst(geometry)[-1] + conditioning.PULSE_MS)
    )
    return CUE_AT_MS + max(WINDOW_MS, cue_ms, train) + conditioning.TAIL_MS


class Runner:
    """One session on a circuit with its rule, and the trial reads it accumulates."""

    def __init__(  # noqa: PLR0913 - the circuit, the brains, the rule, the cue and the shot
        self, circ: conditioning.Circuit, p: Params, seeds: int, rule: Rule | None,
        cells: np.ndarray, dans: np.ndarray, geometry: Geometry, block: str,
    ) -> None:  # fmt: skip
        self.circ, self.p, self.seeds = circ, p, seeds
        self.cells, self.dans, self.geometry, self.block = cells, dans, geometry, block
        self.branches = 1  # runs are branch-major; `fork` gives each its own arm and interval
        self.brain = session.Session(circ.sub, p, range(seeds), rule)
        self.rows: list[dict] = []
        self.trials = 0
        self.snapshot: tuple | None = None
        self.pre_trials = 0
        self.tonic = False

    def fork(self, branches: int) -> None:
        """Run `branches` side by side from here, each at the batch's longest lead and head."""
        # A continued state carries one block phase for all its rows (gpu-design.md).
        self.brain = self.brain.fork(branches)
        self.branches = branches

    def each(self, given: object) -> list:
        """One value per branch: a list is taken as given, anything else is shared."""
        return list(given) if isinstance(given, (list, tuple)) else [given] * self.branches

    def cue_stimuli(  # noqa: PLR0913 - the cue, the shot, the interval and the clock
        self,
        cells: np.ndarray,
        dans: np.ndarray,
        geometry: Geometry,
        cue_at: float,
        isi: float | None,
        p: Params,
        cue_ms: float | None = None,
    ) -> list[Stimulus]:
        """A trial's cue and shot; a subclass delivers another kind of cue by overriding this."""
        return stimuli(cells, dans, geometry, cue_at, isi, p, cue_ms)

    def background(
        self,
        comp: plasticity.Compartments,
        n: int,
        ms: float,
        stims: Sequence[Stimulus] = (),
    ) -> list[Stimulus]:
        """A segment's background under `tonic`; a subclass may draw a different one."""
        return tonic_stimuli(comp, n, ms, stims)

    def trial(  # noqa: PLR0913 - the trial's phase, its interval, its cue and its resolution
        self, arm: str, phase: str, isi: float | None = None, cells: np.ndarray | None = None,
        cue_ms: float | None = None, *, fine: bool = False, launch_ms: float | None = None,
        stream: str | None = None, whole: bool = True, **key: object,
    ) -> None:  # fmt: skip
        """A lead where early pulses land, the probed head with the cue, the rest of the ITI.

        `stream` names the trial's rasters, one per segment, so two trials under one name draw
        the same inputs at any experience count (`Session.run(key=...)`); None, the experience's.
        `whole` False ends the trial with its head, for a snapshot probe whose fork is discarded.
        """
        brain, p, geometry = self.brain, self.p, self.geometry
        arms, isis = self.each(arm), self.each(isi)
        patterns = self.each(self.cells if cells is None else cells)
        cue_ms = cue_ms or geometry.cue_ms
        lead = max(lead_ms(i) for i in isis)
        cue = brain.t_ms + lead + CUE_AT_MS
        head = max(self.head(i, cue_ms) for i in isis)
        per = [self.cue_stimuli(cs, self.dans, geometry, cue, i, p, cue_ms)
               for i, cs in zip(isis, patterns, strict=True)]  # fmt: skip
        records, head_origin, head_record, read_rule, before_rule = [], 0.0, None, None, None
        for segment, ms in enumerate((lead, head, ITI_MS - head if whole else 0.0)):
            if ms <= 0:
                continue
            raster = None if stream is None else f"{stream}/{segment}"
            origin = brain.t_ms
            cut = [
                conditioning.within(
                    [replace(s, t0_ms=s.t0_ms - origin, t1_ms=s.t1_ms - origin) for s in stims],
                    0.0,
                    ms,
                )  # fmt: skip
                for stims in per
            ]
            probed = self.probe() if origin <= cue < origin + ms else ()
            if probed:  # the strengths before the head: what its cue then writes
                before_rule = None if brain.rule is None else brain.rule.copy()
            if self.tonic:
                cut = [self.background(brain.rule.comp, self.circ.sub.n, ms, c) for c in cut]
            piece = cut if self.branches > 1 else cut[0]
            resolution = (
                (None if launch_ms == 0 else launch_ms)
                if launch_ms is not None
                else FINE_MS
                if fine or self.tonic or BOUNDARY is not None
                else None
            )
            if self.block == "launch" and probed:
                baseline = lif.baseline_ms(self.circ.sub, p) if brain.state is None else 0.0
                forced, total = lif.forced(self.circ.sub, cut[0], ms, baseline)
                commanded = []
                for seed in range(self.seeds):
                    ptr, nrn, _ = lif._raster(
                        self.circ.sub.n,
                        forced,
                        p.steps(total),
                        p.dt,
                        session.experience_seed(seed, brain.experiences, raster),
                    )
                    at = np.repeat(np.arange(p.steps(total)), np.diff(ptr)) - p.steps(baseline)
                    commanded.append(
                        set(
                            zip(
                                at[np.isin(nrn, self.dans)].tolist(),
                                nrn[np.isin(nrn, self.dans)].tolist(),
                                strict=True,
                            )
                        )
                    )
            got = brain.run(ms, piece, probe=probed, key=raster,
                            launch_ms=resolution if segment < 2 or BOUNDARY is not None else None)  # fmt: skip
            records.append(got)
            if probed:
                head_origin, head_record = origin, got
                read_rule = None if brain.rule is None else brain.rule.copy()
                if self.block == "launch":
                    head_endogenous = []
                    for b, rec in enumerate(got):
                        keep = (
                            np.isin(rec.neuron, self.dans)
                            & (rec.t_ms >= cue)
                            & (rec.t_ms < cue + WINDOW_MS)
                        )
                        pairs = zip(
                            np.rint((rec.t_ms[keep] - origin) / p.dt).astype(int),
                            rec.neuron[keep],
                            strict=True,
                        )
                        head_endogenous.append(sum(pair not in commanded[b] for pair in pairs))
            if got[0].censored:
                break
        rule = brain.rule
        window = self.pulse_window()
        # The whole rule's extremes and bounds, once per trial: they are the same for every row.
        whole = None if read_rule is None else self.extremes(read_rule)
        bounded = (
            None
            if rule is None
            else bool(
                np.isfinite(rule.w).all() and (rule.w >= 0).all() and (rule.w <= rule.ceiling).all()
            )
        )
        for run in range(self.branches * self.seeds):
            g, seed = divmod(run, self.seeds)
            isi_g, cells_g = isis[g], patterns[g]
            onsets = np.empty(0) if isi_g is None else cue + isi_g + np.array(geometry.pulses)
            record = [got[run] for got in records]
            timing = dan_timing(record, self.dans, onsets, cue, window)
            self.dan_reads(record, run, cue, onsets, window, arm=arms[g], phase=phase, seed=seed,
                           trial=self.trials, **key)  # fmt: skip
            if self.block == "launch":
                timing["dan_endogenous"] = head_endogenous[run]
            rows = conditioning.read(self.circ, head_record[run], cue, head_origin, p,
                                     arm=arms[g], phase=phase, seed=seed, trial=self.trials,
                                     block=self.block,
                                     isi_ms=np.nan if isi_g is None else isi_g,
                                     censored=any(r.censored for r in record), **key,
                                     **timing)  # fmt: skip
            for row in rows:
                row["spikes_evoked"] = row["spikes"]
                row["spikes"] = row["spikes_raw"]
                row.update(self.factors(read_rule, run, row["output"], row["role"], cells_g,
                                        whole))  # fmt: skip
                row["roi_before"] = self.roi(before_rule, run, row["output"], row["role"],
                                             cells_g)  # fmt: skip
                row["kc_hz"] = head_record[run].rate(cells_g, cue, cue + cue_ms)  # as delivered
                if rule is not None:
                    row["bounded"] = bounded
            self.rows += rows
        self.trials += 1

    def pulse_window(self) -> float:
        """How long after a pulse's onset a DAN spike is the pulse's: the burst and its tail."""
        return burst(self.geometry)[-1] + conditioning.PULSE_WINDOW_MS

    def probe(self) -> list[int]:
        """The head's probed cells: the outputs and controls first, as `conditioning.read`
        indexes them; a subclass appends cells whose membranes it reads itself."""
        return conditioning.probe(self.circ)

    def head(self, isi: float | None, cue_ms: float) -> float:
        """A probed trial's length, `head_ms`; a subclass extends it over a window it reads."""
        return head_ms(self.geometry, isi, cue_ms)

    def dan_reads(  # noqa: PLR0913 - the trial's records and the labels its rows carry
        self, record: Sequence[Spikes], run: int, cue: float, onsets: np.ndarray, window: float,
        **key: object,
    ) -> None:  # fmt: skip
        """A subclass reads the DANs of one run from the trial's records; the base reads none."""

    def onto(self, output: str, role: str, cells: np.ndarray) -> np.ndarray:
        """Bool per plastic edge: from `cells` onto that output's or control's cell."""
        table = self.circ.plastic
        cell = (self.circ.outputs if role == "output" else self.circ.controls)[output]
        return (table.post.to_numpy() == cell) & np.isin(table.pre.to_numpy(), cells)

    def roi(self, rule: Rule | None, run: int, output: str, role: str,
            cells: np.ndarray) -> float:  # fmt: skip
        """The cued edges' gamma-4-weighted strength on that cell, NaN with no rule or no synapse."""
        if rule is None:
            return np.nan
        onto = self.onto(output, role, cells)
        col = plasticity.COMPARTMENTS.index(conditioning.GAMMA4)
        weights = self.circ.plastic.g4.to_numpy()[onto]
        return float(np.average(rule.w[run, onto, col], weights=weights)) if weights.sum() \
            else np.nan  # fmt: skip

    @staticmethod
    def extremes(rule: Rule) -> dict[str, float]:
        """The whole rule's saturated count and strength extremes, one set per trial."""
        return {"saturated": rule.saturated(), "strength_min": float(rule.w.min()),
                "strength_max": float(rule.w.max())}  # fmt: skip

    def factors(  # noqa: PLR0913 - the rule, the run, the cell, the cue and the trial's extremes
        self, rule: Rule | None, run: int, output: str, role: str, cells: np.ndarray,
        whole: dict[str, float] | None = None,
    ) -> dict[str, float]:  # fmt: skip
        """The cued edges' synapse-weighted efficacy on that cell, and the rule's extremes."""
        if rule is None:
            return {"factor": 1.0}
        onto = self.onto(output, role, cells)
        f = rule.factor(run)
        factor = float(np.average(f[onto], weights=self.circ.plastic.synapses.to_numpy()[onto])) \
            if onto.any() else 1.0  # fmt: skip
        return {"factor": factor, "roi": self.roi(rule, run, output, role, cells),
                "factor_min": float(f.min()), "factor_max": float(f.max()),
                **(self.extremes(rule) if whole is None else whole)}  # fmt: skip

    def mark(self) -> None:
        """The snapshot the branches restore, after the pre reads."""
        self.snapshot, self.pre_trials = self.brain.snapshot(), self.trials

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def branches(
    runner: Runner, isis: Sequence[float | None], arms: Sequence[str], post: int = POST,
    **key: object,
) -> list[list]:  # fmt: skip
    """Every interval from the runner's state; one batch where their timelines agree."""
    # Unequal leads or heads would pad every row to the longest, costing more than the batch
    # saves, so they stay sequential (benchmarks.md, milestone 6). One sample list per branch.
    geometry = runner.geometry
    shapes = {(lead_ms(i), head_ms(geometry, i, geometry.cue_ms)) for i in isis}
    if len(shapes) > 1:
        out = []
        for isi, arm in zip(isis, arms, strict=True):
            branch(runner, isi, arm, post, **key)
            out.append(list(runner.brain.rule.samples))
        return out
    runner.brain.restore(runner.snapshot)
    runner.trials = runner.pre_trials
    runner.fork(len(isis))
    if runner.brain.rule is not None:
        runner.brain.rule.samples.clear()  # the branches' own observables from here
    runner.trial(list(arms), "pairing", list(isis), fine=True, **key)
    for _ in range(post):
        runner.trial(list(arms), "post", cue_ms=runner.geometry.read_ms, **key)
    seeds = len(runner.brain.seeds)
    return [
        [
            (t, camp[g * seeds : (g + 1) * seeds], er[g * seeds : (g + 1) * seeds])
            for t, camp, er in runner.brain.rule.samples
        ]  # fmt: skip
        for g in range(len(isis))
    ]


def branch(  # noqa: PLR0913 - the runner, the shot, its arm, the reads, the pairing's stream
    runner: Runner, isi: float, arm: str, post: int = POST, stream: str | None = None,
    **key: object,
) -> None:  # fmt: skip
    """From the runner's snapshot: the pairing at `isi`, finely launched, on `stream`; the reads."""
    runner.brain.restore(runner.snapshot)
    runner.trials = runner.pre_trials
    if runner.brain.rule is not None:
        runner.brain.rule.samples.clear()  # the branch's own observables from here
    runner.trial(arm, "pairing", isi, fine=True, stream=stream, **key)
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
                     "roi": post.roi.mean(),
                     "spikes_pre": out[out.phase == "pre"].spikes.mean(),
                     "spikes_post": post.spikes.mean(), "dan_outside": g.dan_outside.sum(),
                     "saturated": g.saturated.max() if "saturated" in g else 0,
                     "censored": int(g.censored.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def show(df: pd.DataFrame, decimals: int = 3) -> None:
    pd.set_option("display.width", 220)
    df = df.rename(columns={"roi": "g4_strength"})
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


def cued_edges(circ: conditioning.Circuit) -> np.ndarray:
    """Bool per plastic edge: from a cued KC onto the primary, the edges the read sees."""
    table = circ.plastic
    return np.isin(table.pre, cue_cells(circ)) & (table.post == circ.outputs[conditioning.PRIMARY])


FROZEN_GAINS = {"eta_a": 3.15117e-5, "eta_e": 0.0836971}
FIT_START = plasticity.W_START  # the silent fits' start (transduction-audit.md, item 5)
TONIC = {
    "kc_hz": 0.1,
    "dan_hz": 0.888657,
    "kc_source": "Turner 2008: 0.1 +/- 0.4 Hz, n=71, held at -58 mV",
    "dan_source": "Vrontou 2021 Fig 4Q CS- before training, -1 to 0 s; build_vrontou.py",
    "assumption": "gamma1pedc rate applied per cell to every tiling DAN, including PAM",
}
BOUNDARY: dict | None = None  # None keeps the forced reference; constants name the membrane drive
NORMALIZE_REST = False
REST_FILE = "data/learning-rest.json"
REST_CONTEXT: dict | None = None


def tonic_identity() -> dict:
    return TONIC if BOUNDARY is None else {k: v for k, v in TONIC.items() if k.startswith("kc_")}


SCAN = {"tau_d": (700.0, 1000.0, 1400.0, 1899.0), "tau_k": (1000.0, 1500.0, 2000.0, 3000.0, 5000.0)}
# Step 4's audit (docs/plans/2026-09-16-step4-audit.md). Each item is one change from candidate
# b, read at its frozen gains and after the two-gain refit; the record is transduction-audit.md.
AUDIT_KEYS = ("spikes", "counts", "rates", "start", "map", "gains")  # not rule constants
AUDIT_COUNTS = (12, 16, 19)  # S2D's 12.4, 16.2 and 18.5 spikes per 1 ms pulse, rounded
AUDIT_TRAIN = (13, 11, 11, 10)  # S2A's 13.3, 11.2, 10.6 and 9.9 across the train, rounded
AUDIT_RATES = ((0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0),
               (0.0, 0.0, 4.0))  # DAN spread, DAN shared modulation, KC spread  # fmt: skip
SENSOR_OFF = 700.0  # ms: Sun 2018's DA1m off constant in cultured cells
SENSOR_K = (0.05, 10.0)  # its half-saturating dopamine in pulse units: saturated, then linear
SENSOR_MS = 1.0  # the sensor's forward integration step
AUDIT_GAIN_GRID = (1e-6, 3e-3, 5e-3, 50.0, 30)  # eta_a low and high, eta_e low and high, points
# A row's verdict: True holds, False misses, UNSUPPORTED names an experiment whose operations the
# model lacks, so no number of its own can pass or fail it (research/methods/evidence.md).
UNSUPPORTED = "unsupported"
Bounds = list[tuple[str, bool | str]]


def resting(rule: dict, dan_hz: float, kc_hz: float,
            spikes: int = PULSE_SPIKES) -> tuple[float, float]:  # fmt: skip
    """Steady-D isolated-event approximation: post-KC fixed point and Poisson tau in seconds."""
    # Under saturable clearance the tonic level sits in the low-level regime, km / vmax; a
    # cooperative read has no linear form and the one-KC instrument measures the rest instead.
    tau = rule["km"] / rule["vmax"] if rule.get("km", 0.0) > 0 else rule["tau_d"]
    d = dan_hz * tau / (1000 * spikes)
    loss = -np.expm1(-(rule["eta_e"] + rule["eta_a"] * rule["tau_k"]) * d)
    return (float(rule["w_max"] * -np.expm1(-rule["eta_e"] * d) / loss), float(1 / (kc_hz * loss)))


def targets() -> dict[float, float]:
    e = handler().query("panel == '6E'").set_index("x").value
    return {
        500.0: e["forward post"] / e["forward pre"],
        -1200.0: e["backward post"] / e["backward pre"],
    }


GAINS = ("eta_a", "eta_e", "w_max")  # the constants a stored replay solves in closed form


class Stored(NamedTuple):
    """One kinetics' replay on the read pairs: what the gains act on, recorded once."""

    # Both quantities carry the mAChR-B gate already, since it scales `eta_e` per spike and the
    # coincidence at every node, so a gated kinetics replays under one gain pair (plasticity).
    coin: np.ndarray  # (B, P) each pair's coincidence integral over the record
    ip3_sum: np.ndarray  # (B, P) the gated IP3 its KC read, summed over the KC's spikes
    rep: np.ndarray  # per logged read: its replicate, its pair, the gated IP3 read, the pair's
    pos: np.ndarray  # coincidence at the read, and the pair's gated IP3 reads after this one
    ip3: np.ndarray
    at: np.ndarray
    after: np.ndarray


def store(rule: Rule, pairs: np.ndarray) -> Stored:
    """`rule` after `observe(reads=True)`: the log kept on `pairs` (KC row x C + column)."""
    coin = rule.coin.reshape(rule.coin.shape[0], -1)[:, pairs]
    rep, pos, ip3, at = [], [], [], []
    for b, log in enumerate(rule.reads):
        keep = np.isin(log[:, 0].astype(np.int64), pairs)
        rep.append(np.full(int(keep.sum()), b))
        pos.append(np.searchsorted(pairs, log[keep, 0].astype(np.int64)))
        ip3.append(log[keep, 1])
        at.append(log[keep, 2])
    rep, pos, ip3, at = (np.concatenate(x) for x in (rep, pos, ip3, at))
    # Each pair's reads stay in time order; the reads after each one are its group's reverse
    # running sum shifted by one, a sum and never a difference, so the last read's is zero.
    key = pd.Series(rep * pairs.size + pos)
    backward = pd.Series(ip3[::-1]).groupby(key[::-1].to_numpy()).cumsum().to_numpy()[::-1]
    after = pd.Series(backward).groupby(key.to_numpy()).shift(-1).fillna(0.0).to_numpy()
    ip3_sum = np.zeros_like(coin)
    np.add.at(ip3_sum, (rep, pos), ip3)
    return Stored(coin, ip3_sum, rep, pos, ip3, at, after)


def replayed(stored: Stored, eta_a: float, eta_e: float, w_max: float) -> np.ndarray:
    """The strengths (B, P) the event loop leaves from one, under the gains, in closed form."""
    # Depression multiplies the map by exp(-eta_a acc) per advance and a read by exp(-eta_e I),
    # so alpha is exp of the sums; each read's w_max (1 - exp(-eta_e I)) is scaled by what follows.
    alpha = np.exp(-eta_a * stored.coin - eta_e * stored.ip3_sum)
    later_a = stored.coin[stored.rep, stored.pos] - stored.at
    term = -np.expm1(-eta_e * stored.ip3) * np.exp(-eta_a * later_a - eta_e * stored.after)
    beta = np.zeros_like(alpha)
    np.add.at(beta, (stored.rep, stored.pos), term)
    return np.clip(alpha + w_max * beta, 0.0, w_max)


def kinetics(constants: dict) -> tuple:
    """Every constant but the gains: the key a stored replay is valid for."""
    return tuple(sorted((k, float(v)) for k, v in constants.items() if k not in GAINS))


class Replay:
    """One draw per interval on full compartments; every gain solve replays that same draw."""

    def __init__(self, c: connectome.Connectome, seeds: int):
        self.circ = conditioning.circuit(c)
        self.comp = comps(c, self.circ)
        self.read = cued_edges(self.circ).to_numpy()
        self.col = plasticity.COMPARTMENTS.index(conditioning.GAMMA4)
        self.weights = self.circ.plastic.g4.to_numpy()[self.read]
        self.drawn = {
            isi: rasters(self.circ, reflexes.PARAMS, HANDLER, isi, seeds, cue_cells(self.circ))
            for isi in ISIS
        }
        # The unpaired train extends past FIT_WINDOW_MS; draw the complete record window.
        self.drawn[11000.0] = []
        for seed in range(seeds):
            stims = stimuli(
                cue_cells(self.circ), self.circ.dans, RECORD, 7000.0, 11000.0, reflexes.PARAMS
            )
            ptr, nrn, _ = lif._raster(self.circ.sub.n, stims, 400000, 0.1, seed)
            ts = np.repeat(np.arange(400000), np.diff(ptr)) * 0.1 - 7000
            self.drawn[11000.0].append(lif.Spikes(ts, nrn, self.circ.sub.n))
        # The read edges' pairs, and the stored replay per kinetics and interval: the traces
        # never depend on the gains, so one event loop serves every solve (gpu-design.md).
        n_c = len(plasticity.COMPARTMENTS)
        self.pair_of = self.comp.kc_row[self.read] * n_c + self.col
        self.pairs = np.unique(self.pair_of)
        self.pos_of = np.searchsorted(self.pairs, self.pair_of)
        self.labelled = self.comp.share[self.read, self.col] > 0
        self.stored: dict[tuple, dict[float, Stored]] = {}

    def end(self, isi: float) -> float:
        return 33000.0 if isi == 11000 else FIT_WINDOW_MS[1]

    def run(self, constants: dict, isi: float) -> Rule:
        """The exact event loop under `constants`: the oracle the stored replay is checked on."""
        rule = Rule.new(self.comp, len(self.drawn[isi]), rule=constants)
        rule.observe(self.drawn[isi], self.end(isi))
        rule.apply()
        return rule

    def record(self, constants: dict, isi: float) -> Stored:
        by_isi = self.stored.setdefault(kinetics(constants), {})
        if isi not in by_isi:
            rule = Rule.new(self.comp, len(self.drawn[isi]), rule=constants)
            rule.observe(self.drawn[isi], self.end(isi), reads=True)
            by_isi[isi] = store(rule, self.pairs)
        return by_isi[isi]

    def strengths(self, constants: dict, isi: float) -> np.ndarray:
        """(B, read edges) the g4 strength on the read edges, the stored replay under the gains."""
        w = replayed(self.record(constants, isi), *(float(constants[k]) for k in GAINS))
        return np.where(self.labelled, w[:, self.pos_of], 1.0)

    def readout(self, constants: dict, isi: float, *, exact: bool = False) -> float:
        w = (
            self.run(constants, isi).w[:, self.read, self.col]
            if exact
            else self.strengths(constants, isi)
        )
        return float(np.average(w, axis=1, weights=self.weights).mean())

    def solve(self, constants: dict) -> dict:
        want = targets()

        def residual(log_eta: np.ndarray) -> list[float]:
            trial = constants | dict(zip(("eta_a", "eta_e"), np.exp(log_eta), strict=True))
            return [np.log(self.readout(trial, isi) / want[isi]) for isi in PINNED]

        solved = optimize.least_squares(
            residual, np.log([2.2e-5, 0.03]), xtol=1e-10, ftol=1e-10, gtol=1e-10
        )
        assert solved.success and np.max(np.abs(solved.fun)) < 1e-7, solved.message
        return constants | dict(zip(("eta_a", "eta_e"), map(float, np.exp(solved.x)), strict=True))


def fit(c: connectome.Connectome, seeds: int = SEEDS) -> dict:
    """Refit only the gains on the pinned compartment ratios; print the ceiling's floor."""
    t0 = time.perf_counter()
    replay = Replay(c, seeds)
    constants = replay.solve(plasticity.RULE)
    saturated = constants | {"eta_e": 1e6}
    floor = optimize.brentq(
        lambda w: replay.readout(saturated | {"w_max": w}, -1200.0) - targets()[-1200.0], 1.0, 100.0
    )
    print(
        f"floor {floor:.6f}; W_MAX {constants['w_max']:g}; 1.5 x floor {1.5 * floor:.6f}; "
        f"ceiling check {constants['w_max'] >= 1.5 * floor}"
    )
    assert constants["w_max"] >= 1.5 * floor, "ceiling fails its declared margin"
    rows = []
    for ceiling in (6.0, constants["w_max"], 16.0, 32.0):
        trial = (
            constants
            if ceiling == constants["w_max"]
            else replay.solve(constants | {"w_max": ceiling})
        )
        w, tau = resting(trial, TONIC["dan_hz"], TONIC["kc_hz"])
        rows.append(
            {
                "ceiling": ceiling,
                **{k: trial[k] for k in FROZEN_GAINS},
                "eta_a/frozen": trial["eta_a"] / FROZEN_GAINS["eta_a"],
                "eta_e/frozen": trial["eta_e"] / FROZEN_GAINS["eta_e"],
                "w_star": w,
                "tau_min": tau / 60,
            }
        )
    print(f"frozen gains {FROZEN_GAINS}; new gains { {k: constants[k] for k in FROZEN_GAINS} }")
    show(pd.DataFrame(rows), 7)
    constants = {k: float(f"{v:.6g}") for k, v in constants.items()}
    print(f"RULE = {constants}")
    identity(replay.circ, reflexes.PARAMS, constants, instrument="fit", start=FIT_START,
             tonic=TONIC)  # fmt: skip
    print(f"pinned g4 ratios { {isi: replay.readout(constants, isi) for isi in PINNED} }")
    gap = max(abs(replay.readout(constants, isi, exact=True) - replay.readout(constants, isi))
              for isi in PINNED)  # fmt: skip
    print(f"stored replay against the exact event loop at the solved constants: {gap:.3g}")
    print(
        f"fit constants equal RULE: {constants == plasticity.RULE}; wall {time.perf_counter() - t0:.1f}s"
    )
    return constants


def scan(c: connectome.Connectome, seeds: int = SEEDS) -> None:
    """Step 3's kinetic scan: gains refit across linear dopamine and calcium constants."""
    # Clearance is linear here by construction, so `tau_d` is the axis it names; under `RULE`'s
    # saturable clearance `km / vmax` sets the timescale and `tau_d` is inert.
    t0 = time.perf_counter()
    replay = Replay(c, seeds)
    rows = []
    for td in SCAN["tau_d"]:
        for tk in SCAN["tau_k"]:
            constants = replay.solve(
                plasticity.RULE | {"tau_d": td, "tau_k": tk, "km": 0.0, "vmax": 0.0}
            )
            changes = [replay.readout(constants, isi) - 1 for isi in ISIS]
            checks = bounds(pd.DataFrame({"isi_ms": ISIS, "change": changes}))
            w, tau = resting(constants, TONIC["dan_hz"], TONIC["kc_hz"])
            unpaired = abs(np.log(replay.readout(constants, 11000.0)))
            rows.append(
                {
                    "tau_d": td,
                    "tau_k": tk,
                    "eta_a": constants["eta_a"],
                    "eta_e": constants["eta_e"],
                    "hash": plasticity.rule_hash(constants),
                    **{f"change_{isi / 1000:g}": v for isi, v in zip(ISIS, changes, strict=True)},
                    **{name: ok for name, ok in checks},
                    "unpaired_log": unpaired,
                    "w_star": w,
                    "tau_min": tau / 60,
                }
            )
            show(pd.DataFrame([rows[-1]]), 6)
    df = pd.DataFrame(rows)
    df.to_parquet("data/learning-scan.parquet", index=False)
    print("reported candidates for step 10, unpaired log < 1e-3; none adopted:")
    show(df[df.unpaired_log < 1e-3][["tau_d", "tau_k", "unpaired_log", "w_star", "tau_min"]])
    print(f"scan wall {time.perf_counter() - t0:.1f}s")


def gamma_rates(
    rng: np.random.Generator, hz: float, n: int, cv: float, shared: float
) -> np.ndarray:
    """Per-cell rates at mean `hz`: a shared gamma factor times a per-cell one, both mean 1."""
    # Audit item 2: cv spreads the pool, shared modulates it together (transduction-audit.md).
    draw = [rng.gamma(1 / c**2, c**2, size) if c > 0 else np.ones(size)
            for c, size in ((shared, 1), (cv, n))]  # fmt: skip
    return hz * draw[0] * draw[1]


def poisson(  # noqa: PLR0913 - the compartments, the cells, the clock, the seed and the rates
    comp: plasticity.Compartments, n: int, seconds: float, seed: int, kc_hz: float,
    dan_hz: float, rates: tuple = (),
) -> Spikes:  # fmt: skip
    """Independent Poisson cells via exponential gaps of their superposition, rates as drawn."""
    rng = np.random.default_rng(seed)
    dan_cv, shared, kc_cv = rates or (0.0, 0.0, 0.0)
    times, cells = [], []
    for ids, hz, cv, common in ((comp.kcs, kc_hz, kc_cv, 0.0), (comp.dans, dan_hz, dan_cv, shared)):
        # An explicit uniform `p` draws a different stream than `p=None`, so an unperturbed
        # pool must keep taking None: a DAN-only spread leaves the KC draw bit-identical.
        spread = bool(cv or common)
        per_cell = gamma_rates(rng, hz, len(ids), cv, common) if spread else np.full(len(ids), hz)
        total_rate = float(per_cell.sum())
        share = per_cell / total_rate if spread and total_rate > 0 else None
        end = 0.0
        while end < seconds and total_rate > 0:
            gaps = rng.exponential(
                1 / total_rate, max(1024, int((seconds - end) * total_rate * 1.05))
            )
            at = end + gaps.cumsum()
            keep = at < seconds
            times.append(at[keep] * 1000)
            cells.append(rng.choice(ids, int(keep.sum()), p=share))
            end = at[-1]
    if not times:
        return lif.Spikes(np.empty(0), np.empty(0, np.int32), n)
    t, neuron = np.concatenate(times), np.concatenate(cells).astype(np.int32)
    order = np.argsort(t, kind="stable")
    return lif.Spikes(t[order], neuron[order], n)


def relaxation(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """One asymptote and tau across starts, each start with its own fitted amplitude."""
    y = np.atleast_2d(y)
    if not np.isfinite(y).all() or np.ptp(y, axis=1).max() < 1e-8:
        raise ValueError("relaxation is unidentifiable on a flat or nonfinite trace")

    def residual(x: np.ndarray) -> np.ndarray:
        return (x[0] + x[2:, None] * np.exp(-t / np.exp(x[1])) - y).ravel()

    solved = optimize.least_squares(
        residual,
        [y[:, -1].mean(), np.log(60), *(y[:, 0] - y[:, -1].mean())],
        bounds=(
            [0, np.log(0.1), *([-np.inf] * len(y))],
            [plasticity.W_MAX, np.log(1e7), *([np.inf] * len(y))],
        ),
    )
    if not solved.success or np.linalg.matrix_rank(solved.jac) < len(solved.x):
        raise ValueError("relaxation fit did not identify every parameter")
    return float(solved.x[0]), float(np.exp(solved.x[1]))


def compose_affine(old: tuple, step: tuple) -> tuple:
    """Compose a later map after the accumulated map, without clipping."""
    a, b = old
    x, y = step
    return x * a, x * b + y


def affine_rest(alpha, beta):
    """Fixed point of a contracting affine map; undosed edges have no identifiable rest."""
    alpha, beta = np.broadcast_arrays(alpha, beta)
    return np.divide(beta, 1-alpha, out=np.full(alpha.shape, np.nan), where=alpha < 1)


def rest(c: connectome.Connectome, seeds: int = SEEDS, *, exact: bool = False,
         raster: Sequence[Spikes] | None = None, circuit: conditioning.Circuit | None = None,
         params: Params | None = None) -> dict:
    """Sixty minutes on full compartments, one Poisson draw shared by three initial strengths."""
    t0 = time.perf_counter()
    circ = conditioning.circuit(c) if circuit is None else circuit
    comp = comps(c, circ)
    p = reflexes.PARAMS if params is None else params
    depressed = plasticity.W_MAX / 2
    if not exact:
        read, col = cued_edges(circ).to_numpy(), plasticity.COMPARTMENTS.index(conditioning.GAMMA4)
        drawn = rasters(circ, p, RECORD, conditioning.FORWARD_MS, seeds, cue_cells(circ))
        paired = Rule.new(comp, seeds)
        paired.observe(drawn, FIT_WINDOW_MS[1])
        paired.apply()
        depressed = float(np.average(paired.w[:, read, col], axis=1,
                                      weights=circ.plastic.g4.to_numpy()[read]).mean())
    starts = np.array([1.0, depressed, plasticity.W_MAX])
    rule = Rule.new(comp, seeds)
    labelled = comp.share > 0
    # The map is independent of w: the same event loop advances all three initial states.
    strengths = np.where(labelled, starts[:, None, None, None], 1.0)
    strengths = np.broadcast_to(strengths, (3, *rule.w.shape)).copy()
    ras = raster if raster is not None else [
        poisson(comp, circ.sub.n, 3600, seed, TONIC["kc_hz"], TONIC["dan_hz"])
        for seed in range(seeds)
    ]
    print(f"TONIC {tonic_identity()}; recorded events {[len(s.t_ms) for s in ras]}; starts {starts}")
    identity(circ, p, plasticity.RULE, instrument="rest", tonic=tonic_identity(), boundary=BOUNDARY)
    history = [strengths[:, :, labelled].mean(axis=(1, 2))]
    alpha, beta = np.ones_like(rule.alpha), np.zeros_like(rule.beta)
    clipped = 0
    ts = np.arange(0, 3600 + 25, 25, dtype=float)
    for a, b in zip(ts[:-1], ts[1:], strict=True):
        pieces = []
        for r in ras:
            lo, hi = np.searchsorted(r.t_ms, [a * 1000, b * 1000])
            pieces.append(replace(r, t_ms=r.t_ms[lo:hi], neuron=r.neuron[lo:hi]))
        rule.observe(pieces, b * 1000)
        alpha, beta = compose_affine((alpha, beta), (rule.alpha, rule.beta))
        strengths = np.where(
            labelled, rule.alpha[:, comp.kc_row] * strengths + rule.beta[:, comp.kc_row], 1.0
        )
        clipped += int(((strengths < 0) | (strengths > plasticity.W_MAX)).sum())
        np.clip(strengths, 0, plasticity.W_MAX, out=strengths)
        rule.apply()
        history.append(strengths[:, :, labelled].mean(axis=(1, 2)))
    y = np.array(history).T
    fits = [] if exact else [relaxation(ts, curve) for curve in y]
    w, tau = fits[0] if fits else (np.nan, np.nan)
    fixed = affine_rest(alpha[:, comp.kc_row], beta[:, comp.kc_row])
    weight = circ.plastic[list(plasticity.COMPARTMENTS)].to_numpy(float)
    valid = np.isfinite(fixed) & (weight > 0)
    exact_w = float(np.sum(np.where(valid, fixed, 0) * weight) / np.sum(valid * weight))
    by_compartment = {}
    for column, name in enumerate(plasticity.COMPARTMENTS):
        selected = valid[:, :, column]
        if selected.any():
            weights = np.broadcast_to(weight[:, column], selected.shape)[selected]
            values = fixed[:, :, column][selected]
            by_compartment[name] = {"mean": float(np.average(values, weights=weights)),
                                    "min": float(values.min()), "max": float(values.max())}
    predicted = alpha[:, comp.kc_row] * np.where(labelled, starts[:, None, None, None], 1.) \
        + beta[:, comp.kc_row]
    residual = float(np.max(np.abs(predicted[:, :, labelled] - strengths[:, :, labelled])))
    print(f"exact affine rest {exact_w:.9f}; three-start map residual {residual:.3g}; "
          f"clipped values {clipped}; undosed labelled pairs {int((~valid & (weight > 0)).sum())}")
    print(f"fixed points by compartment: {by_compartment}")
    if exact:
        w = exact_w
        a = alpha[:, comp.kc_row][valid]
        # A full-hour product can underflow: its unresolved float64 clock is below five seconds.
        with np.errstate(divide="ignore"):
            tau = float(np.average(-3600 / np.log(a), weights=np.broadcast_to(weight, valid.shape)[valid]))
        for start, final in zip(starts, strengths, strict=True):
            inferred = affine_rest(alpha[:, comp.kc_row], final - alpha[:, comp.kc_row] * start)
            sw = float(np.sum(np.where(valid, inferred, 0) * weight) / np.sum(valid * weight))
            fits.append((sw, tau))
        if not np.isfinite(w) or clipped or residual > 1e-6:
            raise ValueError("the raster has no verified unclipped affine fixed point")
    closed_w, closed_tau = resting(plasticity.RULE, TONIC["dan_hz"], TONIC["kc_hz"])
    reached = np.zeros((len(comp.kcs), len(plasticity.COMPARTMENTS)), bool)
    reached[comp.target, comp.label] = comp.dose > 0
    coverage = labelled & reached[comp.kc_row]
    print(
        f"labelled strengths {labelled.sum()}, zero-dose strengths {(labelled & ~coverage).sum()}; "
        "their initial values persist, so a shared resting point is not identifiable"
    )
    print(
        f"anatomy-start measured w* {w:.6f}, tau {tau:.3f} s ({tau / 60:.3f} min); "
        f"steady-D post-KC approximation w* {closed_w:.6f}, tau {closed_tau:.3f} s"
    )
    for start, (sw, st) in zip(starts, fits, strict=True):
        print(f"start {start:.6f}: {'exact-map' if exact else 'fitted'} w* {sw:.6f}, tau {st:.3f} s")
    grid = []
    for dan in (0.1, 0.3, 1.0, 3.0):
        for kc in (0.01, 0.03, 0.1, 0.3):
            sw, st = resting(plasticity.RULE, dan, kc)
            grid.append(
                {
                    "dan_hz": dan,
                    "kc_hz": kc,
                    "product_hz2": dan * kc,
                    "w_star": sw,
                    "tau_min": st / 60,
                    "at_least_40_min": st >= 2400,
                }
            )
    show(pd.DataFrame(grid), 5)
    contour = []
    for dan in (0.1, 0.3, 1.0, 3.0):
        _, unit_tau = resting(plasticity.RULE, dan, 1.0)
        contour.append(
            {
                "dan_hz": dan,
                "kc_hz_at_40_min": unit_tau / 2400,
                "product_at_40_min": dan * unit_tau / 2400,
            }
        )
    print("40 min e-fold contour, a relaxation criterion, not complete retention:")
    show(pd.DataFrame(contour), 6)
    out = {
        "rule_hash": plasticity.rule_hash(),
        "tonic": tonic_identity(),
        "w_star": w,
        "exact_w_star": exact_w,
        "by_compartment": by_compartment,
        "map_residual": residual,
        "start_fixed_point_gap": max(abs(sw-w) for sw, _ in fits),
        "clipped": clipped,
        "tau_s": tau,
        "starts": starts.tolist(),
        "equilibria": [
            {"start": float(start), "w_star": sw, "tau_s": st}
            for start, (sw, st) in zip(starts, fits, strict=True)
        ],
        "closed_w_star": closed_w,
        "closed_tau_s": closed_tau,
    }
    import json
    from pathlib import Path

    if BOUNDARY is not None:
        out["boundary"] = BOUNDARY
    if REST_CONTEXT is not None:
        out["context"] = REST_CONTEXT
    Path(REST_FILE).write_text(json.dumps(out, indent=2) + "\n")
    pd.DataFrame(
        {"time_s": ts, **{f"start_{v:g}": curve for v, curve in zip(starts, y, strict=True)}}
    ).to_parquet(Path(REST_FILE).with_suffix(".parquet"), index=False)
    print(f"rest wall {time.perf_counter() - t0:.1f}s")
    return out


def resting_measurement() -> dict:
    import json
    from pathlib import Path

    result = json.loads(Path(REST_FILE).read_text())
    if (result["rule_hash"] != plasticity.rule_hash() or result["tonic"] != tonic_identity()
            or result.get("boundary") != BOUNDARY or result.get("context") != REST_CONTEXT):
        raise ValueError("rest measurement is stale; run learning.py --rest")
    return result


def scored(rows: Bounds) -> list[bool]:
    """The rows a model can pass or fail: every one but the unsupported."""
    return [bool(ok) for _, ok in rows if ok != UNSUPPORTED]


def tally(rows: Bounds) -> str:
    """The line every report ends on: the rows that hold, of those scored, and the unsupported."""
    kept = scored(rows)
    out = f"{sum(kept)}/{len(kept)} declared bounds hold"
    if len(kept) < len(rows):
        out += f", {len(rows) - len(kept)} unsupported"
    return out


def verdict(rows: Bounds) -> int:
    """Print each row's status; nonzero unless at least one row is scored and every one holds."""
    print("\nDeclared bounds:")
    for name, ok in rows:
        print(f"  {'n/a  ' if ok == UNSUPPORTED else 'holds' if ok else 'MISS '}: {name}")
    kept = scored(rows)
    return 0 if kept and all(kept) else 1


def report(groups: dict, only: Sequence[str] | None, parquet: str,
           identity_of: Callable[[str], None]) -> int:  # fmt: skip
    """Run each named group of blocks under its identity, write their tables, print the verdict."""
    # A failed block costs its own rows and no others, and a schema clash costs the parquet
    # alone. `identity_of(name)` prints the line, since a block's settings are the caller's.
    t0 = time.perf_counter()
    rows: Bounds = []
    tables: list[pd.DataFrame] = []
    for name, blocks in groups.items():
        if only is not None and name not in only:
            continue
        identity_of(name)
        started = time.perf_counter()
        for block in blocks:
            try:
                got, table = block()
                rows += [(f"{name}: block ran", True), *got]
                tables.append(table.assign(block=name))
            except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
                traceback.print_exc(file=sys.stdout)
                rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    if tables:  # a schema clash must cost the parquet and not the verdict the blocks earned
        try:
            pd.concat(tables, ignore_index=True).to_parquet(parquet, index=False)
        except Exception:  # noqa: BLE001 - reported as its own failed bound
            traceback.print_exc(file=sys.stdout)
            rows.append((f"the tables wrote to {parquet}", False))
    result = verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {tally(rows)}")
    return result


# The one-KC instrument: the kernel on one KC and N tiling cells, every candidate's rows.


def clearance(tau_low: float) -> dict[str, float]:
    """Saturable clearance at the low-level constant, vmax from the train's Fig 5C e-fold."""
    pulses = np.array(HANDLER.pulses)

    def efold(vmax: float) -> float:
        km, d = tau_low * vmax, 0.0
        for gap in np.diff(pulses, prepend=pulses[0]):
            d = plasticity._cleared(d, gap, km, vmax) + 1.0  # noqa: SLF001 - the kernel's solver
        return (d * -np.expm1(-1.0) + km) / vmax - plasticity.RULE["tau_d"]

    vmax = optimize.brentq(efold, 1e-9, 10.0, xtol=1e-15)
    return {"km": tau_low * vmax, "vmax": vmax}


def candidates_declared() -> dict[str, dict]:
    """Step 4's candidates in order of cost: `spikes` per pulse, the rest overriding RULE."""
    fast, slow = clearance(100.0), clearance(700.0)
    return {
        "step 3 rule, one spike per pulse": {"spikes": 1},
        "a: the burst on the step 3 rule": {},
        "a: the burst, tau_k 1 s": {"tau_k": SCAN_K},
        "b: clearance 0.1 s, tau_k 1 s": {"tau_k": SCAN_K, **fast},
        "b: clearance 0.7 s, tau_k 1 s": {"tau_k": SCAN_K, **slow},
        "b: clearance 0.1 s, one spike per pulse": {"spikes": 1, "tau_k": SCAN_K, **fast},
        "c: clearance 0.1 s, read n 2 K 0.5": {
            "tau_k": SCAN_K,
            **fast,
            "n_hill": 2.0,
            "k_hill": 0.5,
        },
        "c: clearance 0.1 s, read n 2 K 1": {"tau_k": SCAN_K, **fast, "n_hill": 2.0, "k_hill": 1.0},
        "c: clearance 0.1 s, read n 3 K 1.5": {
            "tau_k": SCAN_K,
            **fast,
            "n_hill": 3.0,
            "k_hill": 1.5,
        },
    }


def one_kc(dans: int, spikes: int) -> plasticity.Compartments:
    """One KC on one g4 edge and `dans` tiling cells, each spike 1 / (dans spikes) of a pulse."""
    col, c = plasticity.COMPARTMENTS.index(conditioning.GAMMA4), len(plasticity.COMPARTMENTS)
    kc_of, dan_of = np.full(dans + 1, -1, np.int32), np.full(dans + 1, -1, np.int32)
    kc_of[0], dan_of[1:] = 0, np.arange(dans)
    return plasticity.Compartments(
        np.array([0]), np.array([0]), np.array([0]), np.eye(c)[[col]], np.arange(1, dans + 1),
        np.arange(dans + 1, dtype=np.int64), np.zeros(dans, np.int64), np.full(dans, col),
        np.full(dans, 1.0 / (dans * spikes)), kc_of, dan_of,
    )  # fmt: skip


def whole_cell(strength_ratio: float, rest: float = 1.0) -> float:
    """MBON11's whole-cell ratio for a dosed strength ratio: the undosed share stays at one."""
    # Rest 1 weighs anatomy, the dosed rest weighs baseline current (transduction-audit.md).
    undosed, dosed = 1 - DOSED_SHARE, DOSED_SHARE * rest
    return (undosed + dosed * strength_ratio) / (undosed + dosed)


def sensor(tau_low: float, k: float, tau_off: float = SENSOR_OFF) -> dict[str, float]:
    """Clearance pinned so the GRAB-DA1m read of the train, not dopamine, e-folds at Fig 5C."""
    # s follows ds/dt = k_on D (1 - s) - k_off s with k_on = k_off / k, so k is the sensor's
    # half-saturating dopamine in pulse units (audit item 3).
    pulses, k_off = np.array(HANDLER.pulses), 1.0 / tau_off
    grid = np.arange(0.0, pulses[-1] + 8 * plasticity.RULE["tau_d"], SENSOR_MS)

    def efold(vmax: float) -> float:
        km, d, s, trace = tau_low * vmax, 0.0, 0.0, []
        for t in grid:
            d = plasticity._cleared(d, SENSOR_MS, km, vmax) + (t in pulses)  # noqa: SLF001 - the kernel's solver
            rate = k_off * d / k + k_off
            decay = np.exp(-rate * SENSOR_MS)
            s = s * decay + (k_off * d / k / rate) * (1 - decay)
            trace.append(s)
        trace = np.array(trace)
        peak = int(trace.argmax())
        after = np.flatnonzero(trace[peak:] < trace[peak] * np.exp(-1.0))
        return grid[peak + after[0]] - grid[peak] - plasticity.RULE["tau_d"] if after.size else 1e6

    vmax = optimize.brentq(efold, 1e-9, 10.0, xtol=1e-12)
    return {"km": tau_low * vmax, "vmax": vmax}


class OneKC:
    """The kernel on one KC and `dans` tiling cells: regular trains, Poisson background."""

    def __init__(self, rule: dict, dans: int = TILINGS[0], spikes: int = PULSE_SPIKES,
                 counts: tuple[int, ...] = (), rates: tuple = (),
                 background: dict | None = None) -> None:  # fmt: skip
        self.rule, self.dans, self.spikes = rule, dans, spikes
        self.counts, self.rates = counts, rates
        self.tonic_rates = background or TONIC  # the rates a tonic run draws, TONIC's by default
        self.last: Rule | None = None  # the rule the last `run` advanced, for a block reading it
        self.comp = one_kc(dans, spikes)
        self.col = plasticity.COMPARTMENTS.index(conditioning.GAMMA4)

    def cue(self, t0: float, geometry: Geometry = RECORD) -> list[tuple[float, int]]:
        return [(t0 + t, 0) for t in np.arange(0.0, geometry.cue_ms, 1000.0 / geometry.hz)]

    def count(self, k: int) -> int:
        """Pulse k's spikes per cell: the declared schedule, whose last count then repeats."""
        return self.counts[min(k, len(self.counts) - 1)] if self.counts else self.spikes

    def pulses(self, t0: float, geometry: Geometry) -> list[tuple[float, int]]:
        at = [t0 + (onset + t) for k, onset in enumerate(geometry.pulses)
              for t in burst(geometry, self.count(k))]  # fmt: skip
        return [(t, j) for t in at for j in range(1, self.dans + 1)]

    def run(  # noqa: PLR0913 - the record, its reads, the start, the arm and the background
        self, events: list[tuple[float, int]], reads: Sequence[float], w0: float = 1.0,
        arm: str = "wt", tonic: bool = False, seeds: int = 1, seed: int = 0,
        watch: bool = False,
    ) -> np.ndarray:  # fmt: skip
        """Strengths (seeds, reads) at each read time; `tonic` draws the background rates."""
        # `watch` samples cAMP and ER on the pair per read, `self.last` keeps the rule advanced.
        rule = Rule.new(self.comp, seeds, arm, self.rule)
        self.last = rule
        if watch:
            rule.watch = (np.zeros(1, np.int64), self.col)
        rule.w[:, 0, self.col] = w0
        t = np.array([t for t, _ in events], float)
        cell = np.array([j for _, j in events], np.int32)
        records = []
        for b in range(seeds):
            tb, nb = t, cell
            if tonic:
                bg = poisson(
                    self.comp,
                    self.dans + 1,
                    reads[-1] / 1000,
                    seed + b,
                    self.tonic_rates["kc_hz"],
                    self.tonic_rates["dan_hz"],
                    self.rates,
                )
                tb, nb = np.concatenate((t, bg.t_ms)), np.concatenate((cell, bg.neuron))
            records.append(lif.Spikes(tb, nb, self.dans + 1))
        out = np.empty((seeds, len(reads)))
        last = -np.inf
        for q, at in enumerate(reads):
            rule.observe([replace(s, t_ms=s.t_ms[(s.t_ms >= last) & (s.t_ms < at)],
                                  neuron=s.neuron[(s.t_ms >= last) & (s.t_ms < at)])
                          for s in records], at)  # fmt: skip
            rule.apply()
            out[:, q] = rule.w[:, 0, self.col]
            last = at
        return out

    def strength(self, isi: float | None, geometry: Geometry = HANDLER, arm: str = "wt",
                 read: float = 10000.0, w0: float = 1.0) -> float:  # fmt: skip
        """The strength `read` ms after a cue at 7 s with the train at `isi`, silent background."""
        lead = 7000.0
        events = self.cue(lead, geometry)
        if isi is not None:
            events += self.pulses(lead + isi, geometry)
        return float(self.run(events, [lead + read], w0=w0, arm=arm)[0, 0])

    def solve(self, w0: float = 1.0, x0: tuple[float, float] = (2.2e-5, 0.03)) -> dict:
        """Refit the two gains on Handler's pinned ratios from `x0`; the rest as given."""
        want = targets()

        def residual(log_eta: np.ndarray) -> list[float]:
            self.rule = self.rule | dict(zip(("eta_a", "eta_e"), np.exp(log_eta), strict=True))
            return [np.log(self.strength(isi, w0=w0) / (w0 * want[isi])) for isi in PINNED]

        solved = optimize.least_squares(residual, np.log(x0), xtol=1e-10, ftol=1e-10,
                                        gtol=1e-10)  # fmt: skip
        if not solved.success or np.max(np.abs(solved.fun)) >= 1e-7:  # noqa: PLR2004 - the pins' tolerance
            msg = (f"the two-gain refit failed at residual {np.max(np.abs(solved.fun)):.3g} in log "
               f"strength: {solved.message}")  # fmt: skip
            raise ValueError(msg)
        self.rule = self.rule | dict(zip(("eta_a", "eta_e"), map(float, np.exp(solved.x)),
                                         strict=True))  # fmt: skip
        return self.rule

    def rest(self, seeds: int = SEEDS) -> tuple[float, float]:
        """The resting strength from the anatomy start and the hours until a window settled."""
        window = 40 * 60000.0
        reads = np.arange(window, REST_HOURS * 3600000.0 + 1, window)
        curve = self.run([], reads, w0=1.0, tonic=True, seeds=seeds, seed=100).mean(0)
        settled = np.flatnonzero(np.abs(np.diff(curve)) < REST_TOL * curve[1:])
        q = settled[0] + 1 if settled.size else curve.size - 1
        return float(curve[q]), float(reads[q] / 3600000.0)

    def read_moves(self, rest: float, seeds: int = TONIC_SEEDS) -> float:
        """One cue-only read at rest against the same background without it, at the read."""
        lead, read = 120000.0, 120000.0 + WINDOW_MS + conditioning.TAIL_MS
        cued = self.run(self.cue(lead), [read], w0=rest, tonic=True, seeds=seeds, seed=200)
        alone = self.run([], [read], w0=rest, tonic=True, seeds=seeds, seed=200)
        return float(np.abs(cued - alone).mean() / rest)

    def background(self, rest: float, seeds: int = TONIC_SEEDS) -> float:
        """Five pre reads, a pairing, post reads at 25 s: the depression left at the first."""
        lead = 120000.0
        cues = [lead + ITI_MS * k for k in range(7)]
        events = [e for t in cues for e in self.cue(t)]
        events += self.pulses(cues[5] + conditioning.FORWARD_MS, RECORD)
        heads = [t + (head_ms(RECORD, conditioning.FORWARD_MS if k == 5 else None, RECORD.cue_ms)
                      - CUE_AT_MS) for k, t in enumerate(cues)]  # fmt: skip
        w = self.run(events, heads, w0=rest, tonic=True, seeds=seeds, seed=300).mean(0)
        pre, paired, post = w[:5].mean(), w[5], w[6]
        return float((pre - post) / (pre - paired))

    def s4(self, rest: float, seeds: int = TONIC_SEEDS) -> np.ndarray:
        """A pre read, a pairing, then cumulative CS+ reads at 10 to 40 min: each over pre."""
        lead = 120000.0
        cues = [lead, lead + ITI_MS, *(lead + ITI_MS + m * 60000.0 for m in (10, 20, 30, 40))]
        events = [e for t in cues for e in self.cue(t)]
        events += self.pulses(cues[1] + conditioning.FORWARD_MS, RECORD)
        reads = [t + WINDOW_MS + conditioning.TAIL_MS for t in cues]
        w = self.run(events, reads, w0=rest, tonic=True, seeds=seeds, seed=400).mean(0)
        return w[2:] / w[0]


def arm_checks(reads: dict[str, pd.Series]) -> Bounds:
    """The five receptor signs on the pinned intervals, each required."""
    return [("DopR1: no depression at +0.5 s", reads["dopr1"][500.0] > -ARM_MARGIN),
            ("DopR1: potentiation at -1.2 s", reads["dopr1"][-1200.0] > ARM_MARGIN),
            ("DopR2: depression at +0.5 s", reads["dopr2"][500.0] < -ARM_MARGIN),
            ("DopR2: depression at -1.2 s", reads["dopr2"][-1200.0] < -ARM_MARGIN),
            ("Gq: no potentiation at -1.2 s", reads["gq"][-1200.0] < ARM_MARGIN)]  # fmt: skip


def candidate_rows(name: str, spec: dict) -> tuple[Bounds, dict]:
    """One candidate's declared rows on the instrument, and what it measured."""
    spikes, counts = spec.get("spikes", PULSE_SPIKES), spec.get("counts", ())
    rates, conditional = spec.get("rates", ()), spec.get("map") == "conditional"
    toy = OneKC({**STEP3, **{k: v for k, v in spec.items() if k not in AUDIT_KEYS}},
                spikes=spikes, counts=counts, rates=rates)  # fmt: skip
    from_rest, frozen = spec.get("start") == "rest", spec.get("gains") == "frozen"
    # The rest is a fixed point of the gains: refit at the declared start, measure the rest
    # those gains give, then refit from it. One pass, as the plan declares.
    rule = toy.rule if frozen else toy.solve()
    start = toy.rest()[0] if from_rest else FIT_START
    if from_rest and not frozen:
        rule = toy.solve(start)
    toy.rule = rule
    print(
        f"\n== candidate {name}: {spikes} spikes per pulse; rule {plasticity.rule_hash(rule)} "
        f"{ {k: rule[k] for k in ('tau_k', 'eta_a', 'eta_e', *plasticity.TRANSDUCTION)} }"
    )
    changes = [toy.strength(isi, w0=start) / start - 1 for isi in ISIS]
    rows = bounds(pd.DataFrame({"isi_ms": ISIS, "change": changes}))
    unpaired = abs(np.log(toy.strength(RECORD_ISI["unpaired"], RECORD, read=33000.0, w0=start)
                          / start))  # fmt: skip
    rows.append((f"unpaired: log change {unpaired:.2e} under 1e-3", unpaired < 1e-3))  # noqa: PLR2004 - the declared bound
    arms = {arm: pd.Series({isi: toy.strength(isi, arm=arm, w0=start) / start - 1
                            for isi in PINNED}) for arm in ("dopr1", "dopr2", "gq")}  # fmt: skip
    rows += arm_checks(arms)
    g1 = OneKC(rule, TILINGS[1], spikes, counts, rates)  # gamma1pedc's one tiling cell
    g1_rest = g1.rest()[0] if conditional or from_rest else FIT_START
    g1_start = g1_rest if from_rest else FIT_START  # item 5 moves the start, item 4 the map
    base = g1_rest if conditional else 1.0
    forward = 1 - whole_cell(g1.strength(conditioning.FORWARD_MS, RECORD, w0=g1_start) / g1_start,
                             base)  # fmt: skip
    minus = OVERLAP * forward
    one_ratio = g1.strength(HIGE_ONE_PULSE_MS, ONE_PULSE, w0=g1_start) / g1_start
    one = OVERLAP * (1 - whole_cell(one_ratio, base))
    rows += [(f"Hige forward: whole-cell reduction {forward:.1%} at least 60%",
              forward >= HIGE_BOUNDS["forward"]),
             (f"Hige CS-: reduction {minus:.1%} in 10 to 45%",
              HIGE_BOUNDS["cs_minus"][0] <= minus <= HIGE_BOUNDS["cs_minus"][1]),
             (f"one pulse CS-: reduction {one:.1%} in 7 to 33%",
              ONE_PULSE_CS[0] <= one <= ONE_PULSE_CS[1])]  # fmt: skip
    measured = {"candidate": name, "spikes": spikes, "rule": plasticity.rule_hash(rule),
                **{k: rule[k] for k in ("eta_a", "eta_e")}, "start": start,
                "unpaired": unpaired, "hige_forward": forward, "one_pulse_cs": one}  # fmt: skip
    linear = rule["n_hill"] == 0 and "form" not in rule  # the closed form is M0's alone
    closed = resting(rule, TONIC["dan_hz"], TONIC["kc_hz"], spikes) if linear else None
    for dans in TILINGS:
        t = OneKC(rule, dans, spikes, counts, rates)
        rest, hours = t.rest()
        moved, retained, s4 = t.read_moves(rest), t.background(rest), t.s4(rest)
        cell = whole_cell(s4[-1], rest if conditional else 1.0)
        tag = f"{dans} tiling cell{'s' if dans > 1 else ''}"
        print(f"  {tag}: rest {rest:.3f} after {hours:g} h"
              + (f" (steady-D closed form w* {closed[0]:.3f}, tau {closed[1] / 60:.1f} min)"
                 if closed else " (no closed form under this form)")
              + f"; a read at rest moves the strength {moved:.4f}; first post read retains "
              f"{retained:.3f}; S4 strength over pre at 10 to 40 min {np.round(s4, 3).tolist()}"
              f", whole-cell at 40 min {cell:.3f}")  # fmt: skip
        measured |= {
            f"rest_{dans}": rest,
            f"rest_h_{dans}": hours,
            f"moved_{dans}": moved,
            f"retained_{dans}": retained,
            f"s4_40_{dans}": cell,
        }
        if dans == TILINGS[0]:  # gamma4's rows: the read and the background block
            rows += [(f"{tag}: a read at rest moves the strength {moved:.4f}, under the trial "
                      f"CV {READ_CV}", moved < READ_CV),
                     (f"{tag}: half the pairing's depression at the first post read, "
                      f"{retained:.3f}", retained >= RETAINED)]  # fmt: skip
        else:  # gamma1pedc's: Hige's S4
            rows.append((f"{tag}: S4 CS+ whole-cell {cell:.3f} of pre at 40 min, at most "
                         f"{RETAINED}", cell <= RETAINED))  # fmt: skip
    return rows, measured


def candidates() -> pd.DataFrame:
    """Every declared candidate through the instrument; the summary table and its parquet."""
    t0 = time.perf_counter()
    print(
        f"burst: {PULSE_SPIKES} spikes over {BURST_MS:g} ms (Hige S2D and S2A, "
        f"data/build-hige.log); TONIC {TONIC}; Handler pins {targets()}"
    )
    summary = []
    for name, spec in candidates_declared().items():
        rows, measured = candidate_rows(name, spec)
        for row, ok in rows:
            print(f"  {'holds' if ok else 'MISS '}: {row}")
        misses = [row for row, ok in rows if not ok]
        summary.append({**measured, "held": len(rows) - len(misses), "rows": len(rows),
                        "misses": "; ".join(misses)})  # fmt: skip
    df = pd.DataFrame(summary)
    df.to_parquet("data/learning-candidates.parquet", index=False)
    print("\ncandidates on the one-KC instrument, rows held of declared:")
    show(df.drop(columns=["misses", "rule"]), 4)
    print(f"candidates wall {time.perf_counter() - t0:.1f}s")
    return df


# Step 4's audit: each item one change from candidate b, read frozen and refit.


def audit_declared() -> dict[str, dict]:
    """The audit's variants by item (docs/plans/2026-09-16-step4-audit.md)."""
    b = {"tau_k": SCAN_K, **clearance(100.0)}
    pinned = OneKC({**STEP3, **b}).solve()  # candidate b's own gains: the frozen control
    frozen = {"gains": "frozen", **{k: pinned[k] for k in ("eta_a", "eta_e")}}
    out = {"b: the audit's baseline": b}
    for n in AUDIT_COUNTS:
        out[f"1: per-spike release, {n} spikes per pulse"] = {**b, "counts": (n,)}
    out["1: per-spike release, S2A's declining train"] = {**b, "counts": AUDIT_TRAIN}
    for n in (AUDIT_COUNTS[0], AUDIT_COUNTS[-1]):
        out[f"1: per-pulse release, {n} spikes per pulse"] = {**b, "spikes": n}
    for n in (AUDIT_COUNTS[0], AUDIT_COUNTS[-1]):
        out[f"1: per-spike release, {n} spikes, frozen gains"] = {**b, "counts": (n,), **frozen}
    out["1: per-spike release, S2A's train, frozen gains"] = {**b, "counts": AUDIT_TRAIN, **frozen}
    for rates in AUDIT_RATES:
        dan_cv, shared, kc_cv = rates
        out[f"2: DAN cv {dan_cv:g}, shared {shared:g}, KC cv {kc_cv:g}"] = {**b, "rates": rates}
    for k in SENSOR_K:
        pins = {**b, **sensor(100.0, k)}
        out[f"3: forward sensor, K {k:g} pulse units"] = pins
        out[f"3: forward sensor, K {k:g}, frozen gains"] = {**pins, **frozen}
    out["4: the conditional whole-cell map"] = {**b, "map": "conditional"}
    out["5: refit from the tonic rest"] = {**b, "start": "rest"}
    out["5: read from the tonic rest, frozen gains"] = {**b, "start": "rest", **frozen}
    out["4 and 5: the conditional map from the rest"] = {**b, "start": "rest", "map": "conditional"}
    return out


def audit() -> pd.DataFrame:
    """Every audit variant through the instrument; the summary table and its parquet."""
    t0 = time.perf_counter()
    df = pd.read_parquet(build_hige.OUT)
    fitted = {odour: build_hige.threshold(df, odour) for odour in ("cs+", "cs-")}
    for odour, (spikes, charge, t) in fitted.items():
        print(f"item 6, Hige Fig 4 {odour}: spikes fall {1 - spikes:.1%} and charge "
              f"{1 - charge:.1%} in the same six cells; spike threshold {t:.3f} of the "
              f"pre-pairing charge")  # fmt: skip
    threshold = float(np.mean([t for *_, t in fitted.values()]))
    print(f"item 6, the declared bounds restated on charge: {restated(threshold)}")
    reachable()
    summary = []
    for name, spec in audit_declared().items():
        try:
            rows, measured = candidate_rows(name, spec)
        except ValueError as unreachable:  # a refit that cannot reach Handler's pins is a result
            print(f"\n== candidate {name}: {unreachable}")
            summary.append({"candidate": name, "held": 0, "rows": 0, "misses": str(unreachable)})
            continue
        for row, ok in rows:
            print(f"  {'holds' if ok else 'MISS '}: {row}")
        misses = [row for row, ok in rows if not ok]
        summary.append({**measured, "held": len(rows) - len(misses), "rows": len(rows),
                        "misses": "; ".join(misses)})  # fmt: skip
    table = pd.DataFrame(summary)
    table.to_parquet("data/learning-audit.parquet", index=False)
    print("\naudit variants on the one-KC instrument, rows held of declared:")
    show(table.drop(columns=["misses", "rule"]), 4)
    print(f"audit wall {time.perf_counter() - t0:.1f}s")
    return table


def reachable() -> dict[float, float]:
    """Item 5: the best joint residual on Handler's two pins over a gain grid, from each start."""
    toy = OneKC({**STEP3, "tau_k": SCAN_K, **clearance(100.0)})
    toy.solve()
    want, rest = targets(), toy.rest()[0]
    lo_a, hi_a, lo_e, hi_e, n = AUDIT_GAIN_GRID
    best = {}
    for start in (FIT_START, rest):
        residual = np.inf
        for eta_a in np.geomspace(lo_a, hi_a, n):
            for eta_e in np.geomspace(lo_e, hi_e, n):
                toy.rule = toy.rule | {"eta_a": float(eta_a), "eta_e": float(eta_e)}
                got = [toy.strength(isi, w0=start) / (start * want[isi]) for isi in PINNED]
                residual = min(residual, max(abs(np.log(r)) for r in got))
        best[start] = residual
        print(f"item 5, reachability from start {start:.3f}: best joint residual {residual:.4f} "
              f"in log strength over {n * n} gain pairs; the backward pin needs "
              f"{start * want[-1200.0]:.2f} of W_MAX {plasticity.W_MAX:g}")  # fmt: skip
    return best


def restated(t: float) -> dict[str, str]:
    """Hige's spike bounds on the charge axis the model's strength ratio predicts."""
    charge = lambda s: t + (1 - t) * s  # noqa: E731 - the inverse of (c - t) / (1 - t)
    return {
        "threshold": f"{t:.3f}",
        "forward": f"{1 - charge(1 - 0.80):.1%} charge for Hige's 80% spike fall, "
        f"declared {HIGE_BOUNDS['forward']:.0%}",
        "cs_minus": f"{1 - charge(1 - HIGE_BOUNDS['cs_minus'][0]):.1%} to "
        f"{1 - charge(1 - HIGE_BOUNDS['cs_minus'][1]):.1%}",
        "one_pulse": f"{1 - charge(1 - ONE_PULSE_CS[0]):.1%} to "
        f"{1 - charge(1 - ONE_PULSE_CS[1]):.1%}",
        "s4": f"{charge(HIGE_S4['cs+'][0]):.3f} to {charge(HIGE_S4['cs+'][-1]):.3f} of pre, "
        f"bound {charge(RETAINED):.3f}",
    }


# The report: every block through the real pipeline, the predictions committed in the plan.


def frame_bounds(df: pd.DataFrame, name: str) -> Bounds:
    """Structural bounds from every trial, including pairing and both output sides."""
    rows = [
        (f"{name}: no run censored", not bool(df.censored.any())),
        (
            f"{name}: every strength finite in [0, W_MAX]",
            bool(df.bounded.all())
            and bool((df.strength_min >= 0).all())
            and bool((df.strength_max <= plasticity.W_MAX).all()),
        ),
    ]
    paired = df[df.phase == "pairing"] if "per_pulse" in df else df.iloc[:0]
    if len(paired):  # the burst as the kernel delivered it, beside its endogenous extras
        per = float(paired.per_pulse.mean())
        rows.append(
            (
                f"{name}: pairings deliver {per:.2f} of {PULSE_SPIKES} spikes per cell "
                f"per pulse, within {DELIVERED}",
                abs(per - PULSE_SPIKES) <= DELIVERED,
            )
        )
    return rows


def tonic_stimuli(
    comp: plasticity.Compartments, n: int, ms: float, stims: Sequence[Stimulus] = ()
) -> list[Stimulus]:
    rates = np.zeros(n)
    rates[comp.kcs] = TONIC["kc_hz"]
    rates[comp.dans] = TONIC["dan_hz"] if BOUNDARY is None else 0.
    return [replace(s, driven=True) for s in lif.background(rates, stims, ms)] + list(stims)


def frozen_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    """The record's protocol with the rule: five cue-only trials, then paired and unpaired."""
    print(f"\n== the frozen protocol with the rule: {conditioning.TRIALS} cue-only trials, the "
          f"snapshot, paired and unpaired, {POST} reads after each")  # fmt: skip
    rule = Rule.new(comps(c, circ), seeds)
    print(f"states per replicate {rule.states:,}: {rule.k.shape[1]} KC traces and "
          f"{rule.dop.shape[1]} x {rule.dop.shape[2]} dopamine, G and IP3 traces; "
          f"{np.count_nonzero(rule.comp.share)} labelled strengths on {rule.w.shape[1]} "
          "edges")  # fmt: skip
    runner = prepared(circ, p, seeds, rule, cue_cells(circ), circ.dans, RECORD, "frozen",
                      pre=conditioning.TRIALS)  # fmt: skip
    cue_only = runner.frame()
    out = cue_only[(cue_only.role == "output") & (cue_only.output == conditioning.PRIMARY)]
    print(f"cue-only trials: factor {out.factor.min():.6f} to {out.factor.max():.6f} (exactly 1 "
          f"predicted), charge {out.charge_pc.mean():.2f} +- {out.charge_pc.std():.2f} pC, "
          f"censored {int(cue_only.censored.sum())}")  # fmt: skip
    silent = bool((runner.brain.rule.w == 1).all())
    for arm, isi in RECORD_ISI.items():
        branch(runner, isi, arm)
    df = runner.frame()
    show(df[(df.role == "output") & (df.output == conditioning.PRIMARY)].groupby(["arm", "trial"])
         [["charge_pc", "factor", "dan_outside", "censored"]].mean())  # fmt: skip
    print("post over pre:")
    show(change(df))
    unpaired = df[(df.arm == "unpaired") & (df.role == "output")]
    moved = np.abs(np.log(unpaired.factor)).max()
    return frame_bounds(df, "frozen") + [
        ("cue-only strengths exactly one", silent),
        (f"unpaired arm: largest log-factor change {moved:.2e} under 1e-3", moved < 1e-3),
    ]


def scan_trials(  # noqa: PLR0913 - the block's circuit, rule, cue, shot, arm and intervals
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    geometry: Geometry, block: str, arm: str = "wt", isis: Sequence[float] = ISIS,
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Intervals from one snapshot: the pairing, the observables' peaks, the post reads."""
    print(f"\n== {block}: {geometry.cue_ms:g} ms cue, {len(geometry.pulses)} pulses, arm {arm}")
    rule = Rule.new(comps(c, circ), seeds, arm)
    cells = cue_cells(circ)
    rows = rule.comp.kc_of[cells]
    rule.watch = (rows[rows >= 0], plasticity.COMPARTMENTS.index(conditioning.GAMMA4))
    runner = prepared(circ, p, seeds, rule, cells, circ.dans, geometry, block)
    names = [f"isi{isi:g}" for isi in isis]
    peaks = [
        {
            "arm": name,
            "camp": max(s[1].mean() for s in samples),
            "er": max(s[2].mean() for s in samples),
        }  # fmt: skip
        for name, samples in zip(names, branches(runner, list(isis), names), strict=True)
    ]
    df = runner.frame()
    table = change(df).merge(pd.DataFrame(peaks), on="arm")
    table["change"] = table.roi - 1
    show(table)
    print(
        "the pairing trials as delivered: the cue's rate per cell, DAN spikes per cell per pulse:"
    )
    show(df[df.phase == "pairing"].groupby("arm")[["kc_hz", "per_pulse", "dan_outside"]].mean())
    return table, df


def bounds(table: pd.DataFrame) -> Bounds:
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
    return rows


def arms_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    """DopR1, DopR2 and the Gq inhibitor at the two pinned intervals, the frozen constants."""
    reads, rows = {}, []
    for arm in ("dopr1", "dopr2", "gq"):
        table, df = scan_trials(c, circ, p, seeds, HANDLER, f"receptor {arm}", arm, PINNED)
        rows += frame_bounds(df, f"receptor {arm}")
        reads[arm] = table.set_index("isi_ms").change
    checks = arm_checks(reads)
    print(f"receptor arms, {sum(ok for _, ok in checks)} of 5 held (each required):")
    return rows + checks


def reversal_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    """Forward then backward on one session, and the in vivo 10 s odour with the 1 s LED."""
    print("\n== reversal: forward +500 then backward -1200 on one session, Handler geometry")
    rule = Rule.new(comps(c, circ), seeds)
    runner = prepared(circ, p, seeds, rule, cue_cells(circ), circ.dans, HANDLER, "reversal")
    for arm, isi in (("forward", 500.0), ("backward", -1200.0)):
        runner.trial(arm, "pairing", isi, fine=True)
        for _ in range(POST):
            runner.trial(arm, "post")
    show(change(runner.frame()))
    rows = frame_bounds(runner.frame(), "reversal")
    print("\n== in vivo geometry: a 10 s odour at 20 Hz, ten LED spikes at 100 ms; the reads a 1 s "
          "cue")  # fmt: skip
    for arm, isi in IN_VIVO.items():
        rule = Rule.new(comps(c, circ), seeds)
        runner = prepared(circ, p, seeds, rule, cue_cells(circ), circ.dans, LED, f"in vivo {arm}")
        branch(runner, isi, arm)
        show(change(runner.frame()))
        df = runner.frame()
        rows += frame_bounds(df, f"10 s odour {arm}")
        rows.append(
            (
                f"10 s odour {arm}: no output spikes at post read",
                bool((df.query("phase == 'post' and role == 'output'").spikes == 0).all()),
            )
        )
    return rows


def mismatch_block(
    c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int
) -> Bounds:
    """PAM01, gamma-5, pulsed at +500 instead: MBON05 through its border, MBON21 and MBON29."""
    circ = conditioning.circuit(c, dans=GAMMA5_DANS, sub=sub)
    n = circ.sub.neurons
    somas = dict(n.somaSide.iloc[circ.dans].value_counts())
    print(f"\n== mismatch: {circ.dans.size} right-projecting {GAMMA5_DANS} cells pulsed at +500 "
          f"ms, Handler geometry; somas {somas}")  # fmt: skip
    _, df = scan_trials(c, circ, p, seeds, HANDLER, "mismatch gamma5", "wt", (500.0,))
    for output in conditioning.OUTPUTS:
        print(f"{output}:")
        show(change(df, output))
    comp = comps(c, circ)
    r = Rule.new(comp, seeds)
    r.observe(rasters(circ, p, HANDLER, 500.0, seeds, cue_cells(circ)), FIT_WINDOW_MS[1])
    r.apply()
    g5 = plasticity.COMPARTMENTS.index("g5")
    primary = circ.plastic.post.to_numpy() == circ.outputs[conditioning.PRIMARY]
    other = np.arange(len(plasticity.COMPARTMENTS)) != g5
    local = bool((r.w[:, primary][:, :, other] == 1).all()) and bool(
        (r.w[:, primary, g5] != 1).any()
    )
    return frame_bounds(df, "mismatch") + [("gamma5 pulse changes only MBON05 g5 contacts", local)]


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


def hige_block(
    c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int
) -> Bounds:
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
    forward_w, rows = {}, []
    for dose in plasticity.DOSES:
        comp = comps(c, circ, dose)
        runner = hige_runner(circ, p, seeds, Rule.new(comp, seeds), plus, minus, RECORD,
                             f"hige {dose}")  # fmt: skip
        branch(runner, conditioning.FORWARD_MS, "forward")
        runner.trial("forward", "post", cells=minus, pattern="cs-")
        forward_w[dose] = runner.brain.rule.w.copy()
        branch(runner, HIGE_BACKWARD, "backward")
        df = runner.frame()
        rows += frame_bounds(df, f"hige {dose}")
        if dose == "uniform":
            plus_read = change(by_pattern(df, "cs+"), "MBON11").set_index("arm")
            minus_read = change(by_pattern(df, "cs-"), "MBON11").set_index("arm")
            rows += [
                (
                    "Hige forward: whole-cell reduction at least 60%",
                    1 - plus_read.loc["forward", "ratio"] >= HIGE_BOUNDS["forward"],
                ),
                (
                    "Hige CS-: reduction 10 to 45%",
                    HIGE_BOUNDS["cs_minus"][0]
                    <= 1 - minus_read.loc["forward", "ratio"]
                    <= HIGE_BOUNDS["cs_minus"][1],
                ),
            ]
        else:
            rows.append(
                (
                    "anatomical dose: no output spikes at post read",
                    bool((df.query("phase == 'post' and role == 'output'").spikes == 0).all()),
                )
            )
        print(f"dose {dose}, MBON11 post over pre, backward reported beside step 2's 6.0-fold:")
        for pattern in ("cs+", "cs-"):
            print(f" {pattern.upper()} reads:")
            show(change(by_pattern(df, pattern), "MBON11"))
        out = df[(df.role == "output") & (df.output == "MBON11")]
        usable = out.spikes.mean() >= conditioning.USABLE_SPIKES
        print(f" MBON11 spikes per read {out.spikes.mean():.2f}: the spike row is "
              f"{'read' if usable else 'unavailable'}")  # fmt: skip
        show(df[(df.role == "output") & (df.output == "MBON11")].groupby(["arm", "phase"])
             [["spikes", "charge_pc", "peak_mv", "gi_ns"]].mean())  # fmt: skip
    comp = comps(c, circ)
    runner = hige_runner(circ, p, seeds, Rule.new(comp, seeds), plus, minus, ONE_PULSE,
                         "hige one pulse")  # fmt: skip
    branch(runner, HIGE_ONE_PULSE_MS, "one pulse")
    runner.trial("one pulse", "post", cells=minus, pattern="cs-")
    df = runner.frame()
    print("one pulse at +800 ms, MBON11 post over pre, the CS+ then the CS-:")
    for pattern in ("cs+", "cs-"):
        show(change(by_pattern(df, pattern), "MBON11"))
    one = 1 - change(by_pattern(df, "cs-"), "MBON11").set_index("arm").loc["one pulse", "ratio"]
    rows += frame_bounds(df, "hige one pulse") + [
        (f"one pulse CS-: whole-cell reduction {one:.1%} in 7 to 33%",
         ONE_PULSE_CS[0] <= one <= ONE_PULSE_CS[1])]  # fmt: skip
    with no_threshold("MBON11"):
        runner = hige_runner(circ, p, seeds, Rule.new(comp, seeds), plus, minus, RECORD,
                             "hige no threshold")  # fmt: skip
        branch(runner, conditioning.FORWARD_MS, "forward")
        runner.trial("forward", "post", cells=minus, pattern="cs-")
    out = runner.frame().query("role == 'output' and output == 'MBON11'")
    print(f"MBON11 with its threshold removed: spikes per read {out.spikes.mean():.2f}, peak "
          f"{out.peak_mv.max():.1f} mV; the forward efficacy bit-identical to the uniform run's: "
          f"{np.array_equal(runner.brain.rule.w, forward_w['uniform'])}")  # fmt: skip
    return (
        rows
        + frame_bounds(runner.frame(), "hige no threshold")
        + [
            (
                "Hige efficacy bit-identical without MBON11 threshold",
                np.array_equal(runner.brain.rule.w, forward_w["uniform"]),
            )
        ]
    )


def alpha_block(
    c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int
) -> Bounds:
    """MBON18 under PPL105: four pulses at +200, and the 1 min cue with 120 pulses."""
    circ = conditioning.circuit(c, sub=sub, **ALPHA2)
    cell = circ.outputs["MBON18"]
    onto = circ.plastic[circ.plastic.post == cell]
    comp = comps(c, circ)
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
    rows = []
    for geometry, label in ((RECORD, "four pulses"), (minute(), "1 min, 120 pulses")):
        runner = prepared(circ, p, seeds, Rule.new(comp, seeds), cue_cells(circ), circ.dans,
                          geometry, f"alpha2sc {label}")  # fmt: skip
        branch(runner, conditioning.FORWARD_MS, label)
        print(f"{label}, MBON18 post over pre:")
        show(change(runner.frame(), "MBON18"))
        rows += frame_bounds(runner.frame(), f"alpha2sc {label}")
    return rows


def handler_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    table, df = scan_trials(c, circ, p, seeds, HANDLER, "Handler geometry")
    pinned = table.set_index("isi_ms").roi
    return (
        bounds(table)
        + frame_bounds(df, "handler")
        + [
            (
                f"Handler pinned {isi:g} ms: g4 read within 10% of {target:.3f}",
                abs(pinned[isi] / target - 1) <= 0.10,
            )
            for isi, target in targets().items()
        ]
    )


def record_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    _, df = scan_trials(c, circ, p, seeds, RECORD, "record geometry")
    return frame_bounds(df, "record")


RUN_IN_MS = 120000.0  # of background before any tonic block's first trial


def at_rest(comp: plasticity.Compartments, seeds: int) -> Rule:
    """A rule whose dosed labelled strengths start at the measured tonic resting point."""
    rule = Rule.new(comp, seeds)
    reached = np.zeros((len(comp.kcs), len(plasticity.COMPARTMENTS)), bool)
    reached[comp.target, comp.label] = comp.dose > 0
    w = resting_measurement()["w_star"]
    if NORMALIZE_REST:
        rule.normalizer = w
        rule.w[:, comp.share > 0] = w
    else:
        rule.w[:, (comp.share > 0) & reached[comp.kc_row]] = w
    rule.refresh()  # the strengths written directly: the kernel's factors follow
    return rule


def tonic_runner(
    c: connectome.Connectome,
    circ: conditioning.Circuit,
    p: Params,
    seeds: int,
    geometry: Geometry,
    name: str,
) -> Runner:
    comp = comps(c, circ)
    runner = Runner(circ, p, seeds, at_rest(comp, seeds), cue_cells(circ), circ.dans, geometry,
                    name)  # fmt: skip
    runner.tonic = True
    run = runner.brain.run(RUN_IN_MS, runner.background(comp, circ.sub.n, RUN_IN_MS))
    if any(s.censored for s in run):
        raise ValueError(f"{name} run-in censored")
    return runner


def background_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    measured = resting_measurement()
    print(f"\n== background: TONIC {TONIC}, measured resting point {measured}")
    runner = tonic_runner(c, circ, p, seeds, RECORD, "background")
    for _ in range(5):
        runner.trial("pre", "pre")
    runner.trial("paired", "pairing", conditioning.FORWARD_MS, fine=True)
    for _ in range(24):
        runner.trial("paired", "post")
    df = runner.frame()
    out = df.query("role == 'output' and output == 'MBON05'")
    pre = out[out.phase == "pre"]
    trials = pre.groupby("trial").charge_pc.mean()
    trend = float(stats.linregress(np.arange(5), trials).slope * 4)
    trial_sd = float(pre.groupby("seed").charge_pc.std().mean())
    post = (
        out[out.phase == "post"]
        .groupby("trial")[["charge_pc", "roi", "factor", "dan_outside"]]
        .mean()
    )
    post["time_s"] = np.arange(1, 25) * 25
    df.to_parquet("data/learning-background.parquet", index=False)
    print("resting cues, every output; raw spike counts and rate over the read window:")
    census = (
        df.query("phase == 'pre' and role == 'output'")
        .groupby("output")[["spikes", "charge_pc", "roi"]]
        .mean()
    )
    census["spike_hz"] = census.spikes * 1000 / WINDOW_MS
    show(census)
    show(
        out.groupby(["phase", "trial"])[
            ["charge_pc", "factor", "roi", "dan_outside", "spikes"]
        ].mean()
    )
    try:
        w, tau = relaxation(
            post.time_s.to_numpy(), post.charge_pc.to_numpy() / pre.charge_pc.mean()
        )
        roi_w, roi_tau = relaxation(post.time_s.to_numpy(), post.roi.to_numpy())
    except ValueError as exc:
        print(f"background relaxation unavailable: {exc}")
        w = tau = roi_w = roi_tau = np.nan
    signal = abs(post.charge_pc.iloc[0] - post.charge_pc.iloc[-6:].mean())
    print(
        f"cue-only trend {trend:.4f} pC; two trial SDs {2 * trial_sd:.4f} pC; "
        f"charge relaxation tau {tau:.4f} s, asymptote/pre {w:.4f}; "
        f"g4 tau {roi_tau:.4f} s, w* {roi_w:.4f}; rule-alone tau {measured['tau_s']:.4f} s"
    )
    print(f"first post deviation {signal:.4f} pC; two trial SDs {2 * trial_sd:.4f} pC")
    # Step 4's rows: a read at rest moves the cued g4 strength less than the charge's trial
    # CV, and the first post read keeps half the pairing's depression of that strength.
    cv = trial_sd / pre.charge_pc.mean()
    moved = float((pre.roi / pre.roi_before - 1).abs().mean())
    paired = float(out[out.phase == "pairing"].roi.mean())
    retained = float((pre.roi.mean() - post.roi.iloc[0]) / (pre.roi.mean() - paired))
    print(f"a cue-only read at rest moves the cued g4 strength {moved:.5f}; the trial CV {cv:.5f}; "
          f"the pairing's g4 strength {paired:.4f} against pre {pre.roi.mean():.4f}, first post "
          f"read {post.roi.iloc[0]:.4f}: retained {retained:.4f}")  # fmt: skip
    return frame_bounds(df, "background") + [
        ("background: cue-only trend within two trial SDs", abs(trend) <= 2 * trial_sd),
        (
            "background: network tau within 1.5 times rule-alone tau",
            signal > 2 * trial_sd and 1 / 1.5 <= tau / measured["tau_s"] <= 1.5,
        ),
        (
            "background: no output cell spikes at resting cue",
            bool((df.query("role == 'output' and phase == 'pre'").spikes == 0).all()),
        ),
        (
            "background: a cue-only read moves the cued g4 strength less than the trial CV",
            moved < cv,
        ),
        (
            "background: half the pairing's depression retained at the first post read",
            retained >= RETAINED,
        ),
    ]


def s4_block(c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int) -> Bounds:
    circ = conditioning.circuit(c, sub=sub, **HIGE)
    print(f"\n== S4: one pairing under TONIC {TONIC}; Hige S4C CS+ remains depressed at 40 min")
    runner = tonic_runner(c, circ, p, seeds, RECORD, "s4")
    minus = cs_minus(circ, runner.cells)
    for cells, pattern in ((runner.cells, "cs+"), (minus, "cs-")):
        runner.trial("pre", "pre", cells=cells, pattern=pattern)
    runner.trial("forward", "pairing", conditioning.FORWARD_MS, fine=True, pattern="cs+")
    paired_at = runner.brain.t_ms - ITI_MS + CUE_AT_MS
    # Hige presented both odours at each time point in vivo, so every read stays in the
    # session: the CS+ read at the time point, the CS- one interval later.
    for minute in (10, 20, 30, 40):
        gap = paired_at + minute * 60000 - CUE_AT_MS - runner.brain.t_ms
        if gap > 0:
            runner.brain.run(gap, tonic_stimuli(runner.brain.rule.comp, circ.sub.n, gap))
        for cells, pattern in ((runner.cells, "cs+"), (minus, "cs-")):
            runner.trial(f"{minute} min", "post", cells=cells, pattern=pattern)
    df = runner.frame()
    for pattern in ("cs+", "cs-"):
        print(f"reported {pattern}: model normalized charge beside Hige S4C normalized spikes")
        table = change(by_pattern(df, pattern), "MBON11")
        table["Hige_S4C_spikes_approx"] = (
            [np.nan, *HIGE_S4[pattern]] if len(table) == 5 else HIGE_S4[pattern]
        )
        show(table)
    df.to_parquet("data/learning-s4.parquet", index=False)
    last = change(by_pattern(df, "cs+"), "MBON11").set_index("arm").loc["40 min", "ratio"]
    return frame_bounds(df, "S4") + [
        (
            f"S4: CS+ whole-cell charge {last:.3f} of pre at 40 min, at most {RETAINED}",
            bool(np.isfinite(last) and last <= RETAINED),
        )
    ]


def launch_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> Bounds:
    print(f"\n== launch: 5% KC cue at 100 Hz, TONIC {TONIC}, one shared raster")
    print(f"selected FINE_MS {FINE_MS:g} ms; the declared 50 ms bounds remain in the verdict")
    # The launch lengths compare the host rule against itself, so those arms run on that path;
    # `block` is the kernel advancing the rule at its own 1.8 ms block (gpu-design.md).
    was, parallel.RULE_ON_DEVICE = parallel.RULE_ON_DEVICE, False
    on_card = was is not False and gpu.available()
    runner = tonic_runner(c, circ, p, seeds, RECORD._replace(hz=100.0), "launch")
    runner.mark()
    strengths = {}
    try:
        for label, ms, on_device in (("head", 0.0, False), ("50 ms", 50.0, False),
                                     ("10 ms", 10.0, False), ("2 ms", 2.0, False),
                                     ("block", 0.0, True)):  # fmt: skip
            parallel.RULE_ON_DEVICE = on_device and on_card
            runner.brain.restore(runner.snapshot)
            runner.trials = runner.pre_trials
            runner.trial(label, "pairing", conditioning.FORWARD_MS, launch_ms=ms)
            strengths[label] = runner.brain.rule.w.copy()
    finally:
        parallel.RULE_ON_DEVICE = was
    df = runner.frame()
    out = df.query("role == 'output' and output in ['MBON05', 'MBON21']")
    show(
        out.groupby(["arm", "output"])[
            ["charge_pc", "spikes", "dan_outside", "dan_endogenous", "factor", "roi"]
        ].mean()
    )
    rows = frame_bounds(df, "launch")
    for output in ("MBON05", "MBON21"):
        g = out[out.output == output]
        ref = g[g.arm == "2 ms"].charge_pc
        cv = float(ref.std() / ref.mean())
        for label in ("head", "50 ms", "10 ms", "block"):
            error = float(abs(g[g.arm == label].charge_pc.mean() / ref.mean() - 1))
            print(f"{output} {label} charge relative error {error:.6g}; trial CV {cv:.6g}")
            if label in ("50 ms", "block"):
                rows.append((f"launch {label}: {output} charge within trial CV of 2 ms",
                             error <= cv))  # fmt: skip
    mask = runner.brain.rule.comp.share > 0
    ref = np.log(np.maximum(strengths["2 ms"][:, mask], np.finfo(float).tiny)).mean()
    for label, strength in strengths.items():
        mean = np.log(np.maximum(strength[:, mask], np.finfo(float).tiny)).mean()
        delta = float(abs(mean - ref))
        print(f"launch {label}, final labelled mean log strength {mean:.9f}, delta {delta:.3g}")
        if label in ("50 ms", "block"):
            rows.append((f"launch {label}: mean log strength within 1e-3 of 2 ms",
                         delta <= 1e-3))  # fmt: skip
    df.to_parquet("data/learning-launch.parquet", index=False)
    return rows


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    # A failed block prints its traceback and the rest still runs: one defect, one lost block.
    # `only` names the blocks to run: the development loop; the full report is the gate.
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    conditioning.print_census(circ)
    blocks = (("frozen", frozen_block, circ), ("handler", handler_block, circ),
              ("record", record_block, circ),
              ("arms", arms_block, circ), ("reversal", reversal_block, circ),
              ("mismatch", mismatch_block, circ.sub), ("hige", hige_block, circ.sub),
              ("alpha2sc", alpha_block, circ.sub), ("background", background_block, circ),
              ("s4", s4_block, circ.sub), ("launch", launch_block, circ))  # fmt: skip
    rows = [("fit constants equal RULE", fit(c) == plasticity.RULE)]
    comp = comps(c, circ)
    raster = rasters(circ, p, HANDLER, 500.0, 1, cue_cells(circ))[0]
    whole, split = Rule.new(comp, 1), Rule.new(comp, 1)
    whole.observe([raster], FIT_WINDOW_MS[1])
    whole.apply()
    at = raster.t_ms[len(raster.t_ms) // 2]
    for mask, end in ((raster.t_ms < at, at), (raster.t_ms >= at, FIT_WINDOW_MS[1])):
        split.observe([replace(raster, t_ms=raster.t_ms[mask], neuron=raster.neuron[mask])], end)
        split.apply()
    error = float(np.abs(split.w - whole.w).max())
    # The closed forms split exactly; the transduction's quadrature splits to its tolerance.
    tol = 1e-9 if plasticity.RULE["km"] > 0 or plasticity.RULE["n_hill"] > 0 else 1e-12
    rows.append((f"split at spike: max strength error {error:.3g} <= {tol:g}", error <= tol))
    for name, block, graph in blocks:
        if only is not None and name not in only:
            continue
        identity(
            circ,
            p,
            plasticity.RULE,
            block=name,
            **({"tonic": TONIC} if name in ("background", "s4", "launch") else {}),
        )
        started = time.perf_counter()
        try:
            checks = block(c, graph, p, seeds)
            if not isinstance(checks, list) or not checks:
                raise ValueError(f"{name} returned no declared bounds")
            rows += [(f"{name}: block ran", True), *checks]
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    result = verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", action="store_true", help="fit the constants on the rasters alone")
    ap.add_argument(
        "--scan",
        action="store_true",
        help="refit gains across the linear-clearance kinetics grid, step 3's instrument",
    )
    ap.add_argument(
        "--rest", action="store_true", help="measure sixty minutes of tonic rule dynamics"
    )
    ap.add_argument(
        "--candidates",
        action="store_true",
        help="step 4's transduction candidates on the one-KC instrument",
    )
    ap.add_argument(
        "--audit",
        action="store_true",
        help="step 4's audit: each item's variants on the one-KC instrument",
    )
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--blocks", help="comma-separated block names to run instead of all eleven")
    args = ap.parse_args()
    if args.candidates or args.audit:
        (audit if args.audit else candidates)()
        sys.exit(0)
    if args.fit:
        sys.exit(0 if fit(connectome.load(), args.seeds) == plasticity.RULE else 1)
    if args.scan or args.rest:
        (scan if args.scan else rest)(connectome.load(), args.seeds)
        sys.exit(0)
    sys.exit(main(args.seeds, args.blocks.split(",") if args.blocks else None))
