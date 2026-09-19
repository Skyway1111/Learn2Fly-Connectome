"""Step 9's rows 4 to 6: the postsynaptic side, state sufficiency, storage against expression."""

# The record is research/learning/persistence.md, the plan docs/plans/2026-09-16-persistence.md.
# The network rows run through retention.py's tonic runner; the long horizons run on learning.OneKC.

# A one-KC history declares the geometry of every cue, shot and reminder, and its block prints
# what the event list delivered before the run (research/methods/evidence.md, "Learning").

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the five rows share the tonic runner, the one-KC horizons and one verdict

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize

from learn2fly.build import build_handler
from learn2fly.core import connectome
from learn2fly.learning import conditioning, interference, learning, plasticity, retention
from learn2fly.learning.conditioning import FORWARD_MS, GAMMA4, ITI_MS, PRIMARY
from learn2fly.learning.learning import RECORD, OneKC
from learn2fly.learning.retention import WEAK_HZ
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.lif import Params

SEEDS = learning.SEEDS
DRAW_STRIDE = 1000  # between one seed's background seeds and the next's, so no draw repeats
LEAD_MS = 7000.0  # of background before the first cue of a one-KC history
READ_MS = 2000.0  # after a cue's onset: the strength the trial leaves
# A pairing's tail runs past that read, so an acquisition read waits an inter-trial interval,
# as Handler's Fig S3A and Hige's Fig S4C do: no row reads a write that is still settling.
SETTLE_MS = ITI_MS
MINUTE, HOUR, DAY = 60000.0, 3600000.0, 86400000.0
# Row 5's matched histories. The two differ by one shot, then take the same pairing until their
# strengths agree: the rule's own contraction is the matching instrument.
MATCH_SHOT = interference.REVERSAL_MS
MATCH_PAIRINGS, MATCH_TOL = 14, 1e-6
# Row 5's proactive interference, Zhao 2023 Fig 2B: his index falls from 75.0 with no first task
# to 48.8 at 0 min and recovers to 64.4 by 20 min, the one interval he reads as not significant.
AGES_MIN = (20.0, 15.0, 10.0, 5.0, 0.0)
ZHAO_PI = {0.0: 48.8, 5.0: 50.4, 10.0: 54.5, 15.0: 59.2, 20.0: 64.4, np.inf: 75.0}
ZHAO_FALL = 0.5  # of the share Zhao's own interference loses by 20 min, the least this may lose
NEAR = 1 / 3  # B's overlap with A, the overlap step 7's rows ran at
# Row 5's recovery, a reduced diagnostic at two declared protocols. Yang 2026 Methods: a 1 min
# odour with 12 shocks at 5 s intervals, then at 24 h three 1 min reminders 15 min apart in the
# training chamber, the test about 1 h after the last; Fig 1b and 1c read -0.048 of a -0.408
# acquisition before the reminders and -0.219 after. A shock is one DAN pulse, Hige's burst, an
# assumption. The recorded diagnostic ran RECORD's 1 s cues throughout and read its test 30 min
# after the third reminder's onset (research/validation/research-review-2026-09-17.md).
YANG_REMINDERS, YANG_SPACING_MS, YANG_AT_MS = 3, 15 * MINUTE, DAY
YANG_TRAINING = learning.Geometry(learning.MINUTE_MS, 20.0, tuple(5000.0 * k for k in range(12)))
YANG_REMINDER = learning.Geometry(learning.MINUTE_MS, 20.0, ())
YANG_RECOVERED = 0.219 / 0.408  # of acquisition, after the reminders
YANG_FORGOTTEN = 0.048 / 0.408  # of acquisition, before them
# Row 6. Berry 2012 blocks dopamine-neuron output for 40 or 80 min after training, which raises
# the 3 h score, and stimulates for 5 or 20 min, which lowers it; 20 min brings it to zero.
BERRY_TEST_MS = 3 * HOUR
BERRY_BLOCKS_MIN = (40.0, 80.0)
BERRY_DRIVES_MIN = (5.0, 20.0)
DRIVE_TIMES = 10.0  # the tonic rate a driven window runs at, an assumption: Berry gives no rate
# Berry Fig 6A: damb mutants keep more memory at 3, 6 and 24 h. Handler Fig 6G's DopR2 explant
# reads 1.013 against wild type's 1.225 before any pairing, so the mutant's baseline is intact.
DOPR2_DAYS = (1, 2, 4)
HANDLER_6G_PRE = 1.013054 / 1.225105
BASELINE_TOL = 0.25  # the share the arm's baseline may sit from that ratio
# Handler Fig S3A: the explant's ten KC stimulations at 0.5 min after one forward pairing.
EXPLANT_READS, EXPLANT_GAP_MS = 10, 30000.0
EXPLANT_BRACKET_HZ = 200.0  # the rate the explant's own recovery is solved for, at most
# Row 4. The operations Pribbenow's interventions distinguish, and which this model has: a
# molecular name never selects a gain (research/methods/evidence.md, "Interventions").
OPERATIONS = {
    "stop KC spikes": "yes: no cue is commanded",
    "block KC release": "yes, on the network: `Connectome.silenced` zeroes a KC's out-weights "
                        "while it spikes and the rule reads it",
    "apply acetylcholine": "no: the model has no transmitter input apart from a presynaptic spike",
    "release dopamine": "yes: a commanded DAN train",
    "change postsynaptic receptors": "no: a scale on the output's input is a gain, not the "
                                     "named mechanism",
}  # fmt: skip
PRIBBENOW = (
    ("KC output blocked in training, appetitive memory abolished (Fig 1b)", "block KC release",
     "the rule reads spikes, so it predicts the write unchanged: a miss, not run", True),
    ("KC output blocked in training, aversive memory intact (Fig 1a)", "block KC release",
     "the same prediction, which holds this row, not run", True),
    ("acetylcholine and dopamine with no KC spike raise the M6 response (Fig 3h)",
     "stop KC spikes, apply acetylcholine, release dopamine", "no acetylcholine operation", False),
    ("postsynaptic nAChR alpha5 knocked down, appetitive induction lost (Fig 2a)",
     "change postsynaptic receptors", "no postsynaptic state", False),
    ("postsynaptic alpha2 or Dlg knocked down, 3 h expression lost (Fig 2b)",
     "change postsynaptic receptors", "an output gain would stand in for the mechanism", False),
    ("alpha2 receptor turnover changes after odour and dopamine (Fig 6)",
     "change postsynaptic receptors", "no receptor pool", False),
)  # fmt: skip
BLOCKS = ("postsynaptic", "sufficiency", "recovery", "forgetting", "silencing")


def toy_at_rest(compartment: str = "gamma1pedc", seeds: int = SEEDS,
                rule: dict = plasticity.RULE) -> tuple[OneKC, float]:  # fmt: skip
    """That compartment's instrument and its measured tonic resting strength over `seeds` draws."""
    toy = OneKC(rule, learning.TILING[compartment])
    return toy, toy.rest(seeds)[0]


def background_events(toy: OneKC, spans: Sequence[tuple[float, float, float]],
                      seed: int) -> list[tuple[float, int]]:  # fmt: skip
    """Poisson background over `(start, end, dan_hz)` spans, the KC rate `TONIC`'s throughout."""
    # Berry's operations are rates: a blocked window is 0 Hz and a driven window a multiple.
    out = []
    for k, (start, end, dan_hz) in enumerate(spans):
        if end <= start:
            continue
        drawn = learning.poisson(toy.comp, toy.dans + 1, (end - start) / 1000, seed + 97 * k,
                                 learning.TONIC["kc_hz"], dan_hz)  # fmt: skip
        out += [(float(t) + start, int(n)) for t, n in zip(drawn.t_ms, drawn.neuron, strict=True)]
    return sorted(out)


class History(NamedTuple):
    """One history: its cues, the cues a shot follows, its background, its start, its arm, and
    the geometries its cues, shots and reminders are delivered at."""

    cues: Sequence[float]
    shots: Sequence[float]
    spans: Sequence[tuple[float, float, float]]
    start: float
    arm: str = "wt"
    geometry: learning.Geometry = RECORD  # the cues' and the shots' train
    reminders: Sequence[float] = ()  # cue-only presentations at their own geometry
    reminder: learning.Geometry = RECORD


class Recovery(NamedTuple):
    """A reminder protocol: the pairing's geometry, each reminder's, and the test's delay."""

    name: str
    training: learning.Geometry  # the one pairing: its cue, and the DAN train from +FORWARD_MS
    reminder: learning.Geometry  # each cue-only reminder
    test_ms: float  # from the last reminder's onset to the test read


RECOVERY = (
    Recovery("RECORD's 1 s cues, the recorded diagnostic", RECORD, RECORD, 30 * MINUTE),
    Recovery("Yang's durations", YANG_TRAINING, YANG_REMINDER, learning.MINUTE_MS + HOUR),
)


def events(toy: OneKC, plan: History) -> list[tuple[float, int]]:
    """The history's commanded events, every cue, reminder and DAN train, before any background."""
    out = [e for t in plan.cues for e in toy.cue(t, plan.geometry)]
    out += [e for t in plan.reminders for e in toy.cue(t, plan.reminder)]
    out += [e for t in plan.shots for e in toy.pulses(t + FORWARD_MS, plan.geometry)]
    return sorted(out)


def delivered(toy: OneKC, plan: History) -> dict[str, float]:
    """What the event list carries, read off the events and not the constants: a cue's spikes
    and span, a reminder's, and the DAN train's pulses and span, the check a run's log prints."""
    got = events(toy, plan)
    kc = np.array([t for t, j in got if j == 0])
    dan = np.array(sorted({t for t, j in got if j > 0}))
    out: dict[str, float] = {}
    for kind, onsets, geometry in (("cue", plan.cues, plan.geometry),
                                   ("reminder", plan.reminders, plan.reminder)):  # fmt: skip
        if len(onsets):
            inside = kc[(kc >= onsets[0]) & (kc < onsets[0] + geometry.cue_ms)]
            out[f"{kind}s"], out[f"{kind}_spikes"] = len(onsets), inside.size
            out[f"{kind}_ms"] = float(inside.max() - inside.min()) + 1000.0 / geometry.hz
    if len(plan.shots) and dan.size:
        t0 = plan.shots[0] + FORWARD_MS
        train = dan[(dan >= t0) & (dan < t0 + plan.geometry.pulses[-1] + plan.geometry.burst_ms)]
        out["pulses"] = int((np.diff(train) > plan.geometry.burst_ms).sum()) + 1
        out["train_ms"] = float(train.max() - train.min())
    return out


def history(toy: OneKC, plan: History, reads: Sequence[float], seeds: int = SEEDS,
            seed: int = 0) -> np.ndarray:  # fmt: skip
    """(seeds, reads): that history's strengths, one background draw per seed."""
    # The events carry their own background, so each seed needs its own draw; `OneKC.run` would
    # replicate one event list instead. A history with no span is silent and every seed agrees.
    commanded = events(toy, plan)
    out = []
    for k in range(seeds):
        drawn = commanded + background_events(toy, plan.spans, seed + DRAW_STRIDE * k)
        out.append(toy.run(sorted(drawn), reads, w0=plan.start, arm=plan.arm)[0])
    return np.array(out)


# Row 4: the postsynaptic side.


def postsynaptic_block(seeds: int = SEEDS,
                       rule: dict = plasticity.RULE) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 4: the single-input controls, then each Pribbenow intervention as the operations it
    needs; the Fig 3h comparison is unsupported until the model can apply acetylcholine."""
    toy, rest = toy_at_rest(seeds=seeds, rule=rule)
    print(
        f"\n== the postsynaptic side: one KC at gamma1pedc's tiling, from its rest {rest:.4f}; "
        "the single-input controls, then Pribbenow 2022's interventions as operations"
    )
    arms = {"dopamine alone, no KC spike": ([LEAD_MS], []),
            "KC spikes alone, no dopamine": ([], [LEAD_MS]),
            "the frozen pairing": ([LEAD_MS], [LEAD_MS])}  # fmt: skip
    rows, table = [], []
    for name, (shots, cues) in arms.items():
        read = LEAD_MS + RECORD.cue_ms + READ_MS + RECORD.pulses[-1]
        # These arms are silent, so one draw is every draw: the rows below run `seeds` of them.
        w = float(history(toy, History(cues, shots, [], rest), [read], seeds=1)[0, 0])
        table.append({"arm": name, "start": rest, "strength": w, "write": (w - rest) / rest})
    got = pd.DataFrame(table)
    learning.show(got, 6)
    wrote = float(got.set_index("arm").write["dopamine alone, no KC spike"])
    print("\nthe operations Pribbenow's interventions distinguish, and which this model has:")
    for operation, has in OPERATIONS.items():
        print(f"  {operation}: {has}")
    mapped = pd.DataFrame(PRIBBENOW, columns=["intervention", "needs", "in this model",
                                              "expressible"])  # fmt: skip
    learning.show(mapped)
    # A dopamine-only write would pass a `!= 0` test for the wrong reason: the experiment pairs
    # exogenous acetylcholine with dopamine, and that operation does not exist here.
    rows.append((f"postsynaptic: Fig 3h pairs exogenous acetylcholine with dopamine under TTX, an "
                 f"operation the model lacks, so its dopamine-alone write, {wrote:.2e}, is not "
                 "scored against the rise", learning.UNSUPPORTED))  # fmt: skip
    rows.append((f"postsynaptic: every Pribbenow intervention maps to an operation the rule can "
                 f"express, {int(mapped.expressible.sum())} of {len(mapped)}",
                 bool(mapped.expressible.all())))  # fmt: skip
    return rows, got


# Row 5: state sufficiency.


def fast_gap(rule: plasticity.Rule, branches: int) -> float:
    """The largest gap between the branches' fast variables: what the strengths do not carry."""
    # A trial ends an interval after its cue, so a zero here says the histories are matched in
    # every state the rule holds. It is not a claim about the traces during a pairing.
    worst = 0.0
    for name in ("k", "dop", "g", "ip3"):
        state = getattr(rule, name)
        per = state.reshape(branches, -1, *state.shape[1:])
        worst = max(worst, float(np.abs(per - per[0]).max()))
    return worst


def read_charge(runner: retention.Runner, cue: interference.Cue,
                arms: list[str]) -> np.ndarray:  # fmt: skip
    """One cue-only read per branch from a snapshot: (branches, seeds) MBON05 charge in pC."""
    # A read is itself a write, so it runs on a snapshot branch and never enters the history
    # it measures (research/methods/evidence.md). `retention.read_charge` names step 7's arms.
    snapshot, first = runner.brain.snapshot(), len(runner.rows)
    runner.trial(arms, "read", cells=cue.cells, pattern=cue.name)
    runner.brain.restore(snapshot)
    read = pd.DataFrame(runner.rows[first:])
    got = read[(read.role == "output") & (read.output == PRIMARY)]
    return got.charge_pc.to_numpy().reshape(runner.branches, -1)


def matched_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params,
                  seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 5: two histories matched by repeated pairings, then one subsequent input."""
    a, near = interference.patterns(circ, NEAR)
    cues = [interference.commanded("a", a, RECORD), interference.commanded("near", near, RECORD)]
    arms = ("depressed", "potentiated", "unmodified")
    shots = (FORWARD_MS, retention.BACKWARD_MS, None)
    print(
        f"\n== matched histories: {arms} on cue A, then the same {MATCH_SHOT:g} ms pairing "
        f"until their strengths agree within {MATCH_TOL:g}"
    )
    runner = retention.tonic_runner(c, circ, p, seeds, cues, WEAK_HZ, "matched")
    edges = retention.cued(circ, a)
    weight = circ.plastic[GAMMA4].to_numpy()[edges]
    for _ in range(learning.PRE):
        runner.trial("pre", "pre", cells=a, pattern="a")
    runner.fork(len(arms))
    runner.trial(list(arms), "pairing", list(shots), cells=a, fine=True, pattern="a")
    table = []
    for step in range(MATCH_PAIRINGS + 1):
        w = retention.strengths(runner.brain.rule, edges, runner.branches)
        gap = float(np.abs(w - w[0]).max())
        table.append({"pairings": step, "strength_gap": gap,
                      "fast_gap": fast_gap(runner.brain.rule, runner.branches),
                      "w": retention.weighted(w[0], weight)})  # fmt: skip
        if gap <= MATCH_TOL or step == MATCH_PAIRINGS:
            break
        runner.trial(list(arms), "pairing", [MATCH_SHOT] * len(arms), cells=a, fine=True,
                     pattern="a")  # fmt: skip
    matched = table[-1]
    print(
        f"after {matched['pairings']} matching pairings the strengths differ by "
        f"{matched['strength_gap']:.3g} and the fast variables by {matched['fast_gap']:.3g}"
    )
    before = retention.strengths(runner.brain.rule, edges, runner.branches)
    runner.trial(list(arms), "pairing", [FORWARD_MS] * len(arms), cells=near, fine=True,
                 pattern="near")  # fmt: skip
    after = retention.strengths(runner.brain.rule, edges, runner.branches)
    future = float(np.abs((after - before) - (after - before)[0]).max())
    charge = read_charge(runner, cues[0], list(arms))
    spread = float(np.abs(charge - charge[0]).max())
    print(
        f"one subsequent pairing later the futures differ by {future:.3g} in strength and "
        f"{spread:.4g} pC in MBON05 charge"
    )
    got = pd.DataFrame(table)
    learning.show(got, 8)
    return [
        *learning.frame_bounds(runner.frame(), "matched"),
        (f"matched: the histories' fast variables agree exactly, gap "
         f"{matched['fast_gap']:.3g}", matched["fast_gap"] == 0.0),
        (f"matched: {matched['pairings']} pairings bring the strengths within {MATCH_TOL:g}, gap "
         f"{matched['strength_gap']:.3g}", matched["strength_gap"] <= MATCH_TOL),
        (f"matched: the futures differ by {future:.3g}, within the "
         f"{max(matched['strength_gap'], MATCH_TOL):.3g} the states differ by",
         future <= max(matched["strength_gap"], MATCH_TOL)),
        (f"matched: the histories' read differs by {spread:.4g} pC, under MBON05's trial CV of "
         f"{learning.READ_CV * float(charge.mean()):.4g} pC",
         spread < learning.READ_CV * float(charge.mean())),
    ], got  # fmt: skip


def interference_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params,
                       seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 5: B's acquisition against the age of A, beside a branch that never learned A."""
    a, b = interference.patterns(circ, NEAR)
    cues = [interference.commanded("a", a, RECORD), interference.commanded("b", b, RECORD)]
    arms = [f"a at {age:g} min" for age in AGES_MIN] + ["never"]
    print(
        f"\n== proactive interference: A trained {AGES_MIN} min before B, and a branch that "
        f"never learns A; B shares {NEAR:.3f} of A's cells"
    )
    runner = retention.tonic_runner(c, circ, p, seeds, cues, WEAK_HZ, "interference")
    edges = retention.cued(circ, b)
    weight = circ.plastic[GAMMA4].to_numpy()[edges]
    for cue in cues:
        runner.trial("pre", "pre", cells=cue.cells, pattern=cue.name)
    runner.fork(len(arms))
    for k, age in enumerate(AGES_MIN):
        runner.trial(arms, "pairing", [FORWARD_MS if j == k else None for j in range(len(arms))],
                     cells=a, fine=True, pattern="a", age=age)  # fmt: skip
        gap = (age - AGES_MIN[k + 1] if k + 1 < len(AGES_MIN) else 0.0) * MINUTE - ITI_MS
        if gap > 0:
            comp, n = runner.brain.rule.comp, circ.sub.n
            runner.brain.run(gap, [runner.background(comp, n, gap)] * runner.branches)
    before = retention.strengths(runner.brain.rule, edges, runner.branches)
    runner.trial(arms, "pairing", [FORWARD_MS] * len(arms), cells=b, fine=True, pattern="b")
    after = retention.strengths(runner.brain.rule, edges, runner.branches)
    writes = [retention.weighted(after[g] - before[g], weight) for g in range(runner.branches)]
    starts = [retention.weighted(before[g], weight) for g in range(runner.branches)]
    never = writes[-1]
    table = pd.DataFrame({"arm": arms, "age_min": [*AGES_MIN, np.inf], "b_start": starts,
                          "b_write": writes, "of_never": [w / never for w in writes],
                          "zhao_pi": [ZHAO_PI[age] for age in [*AGES_MIN, np.inf]]})  # fmt: skip
    # Zhao's proactive interference is a loss: his index falls from 75.0 with no first task.
    # The model's own quantity is B's write over the write of a branch that never learned A.
    table["zhao_of_never"] = table.zhao_pi / ZHAO_PI[np.inf]
    learning.show(table, 5)
    fresh, old = float(table.of_never.iloc[-2]), float(table.of_never.iloc[0])
    zhao = [float(table.zhao_of_never.iloc[-2]), float(table.zhao_of_never.iloc[0])]
    # The interference is what B's write loses to A. Zhao's own falls by 0.60 of itself over
    # the same 20 min, from 0.349 of his untrained index to 0.141.
    fell, zhao_fell = 1 - (1 - old) / (1 - fresh), 1 - (1 - zhao[1]) / (1 - zhao[0])
    print(
        f"B's write is {fresh:.4f} of the never-trained branch's at 0 min and {old:.4f} at "
        f"20 min, where Zhao reads {zhao[0]:.4f} rising to {zhao[1]:.4f}; the interference "
        f"falls {fell:.4f} of itself against his {zhao_fell:.4f}"
    )
    return [
        *learning.frame_bounds(runner.frame(), "interference"),
        (
            f"interference: B's write after A is smaller than after no A, {fresh:.4f} of it at "
            f"0 min, as Zhao's {zhao[0]:.4f} is",
            fresh < 1.0,
        ),
        (
            f"interference: the interference falls {fell:.4f} of itself by 20 min, at least "
            f"{ZHAO_FALL:g} of Zhao's {zhao_fell:.4f}",
            fell >= ZHAO_FALL * zhao_fell,
        ),
    ], table


def recovery_schedule(protocol: Recovery) -> tuple[list[float], list[float]]:
    """The reminders' onsets and the reads: the pairing settled, before the reminders, each
    reminder settled, and the test."""
    reminders = [YANG_AT_MS + k * YANG_SPACING_MS for k in range(YANG_REMINDERS)]
    reads = [LEAD_MS + protocol.training.cue_ms + SETTLE_MS, YANG_AT_MS - MINUTE,
             *[t + protocol.reminder.cue_ms + SETTLE_MS for t in reminders],
             reminders[-1] + protocol.test_ms]  # fmt: skip
    return reminders, reads


def recovery_block(seeds: int = SEEDS,
                   rule: dict = plasticity.RULE) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 5, a reduced diagnostic at two declared protocols: does any recoverable information
    survive the background, read by cue-only reminders on the one-KC instrument?"""
    toy, rest = toy_at_rest(seeds=seeds, rule=rule)
    print(
        f"\n== recovery, a reduced diagnostic: one pairing, {YANG_AT_MS / HOUR:g} h of "
        f"background, {YANG_REMINDERS} cue-only reminders {YANG_SPACING_MS / MINUTE:g} min "
        f"apart, at gamma1pedc's tiling from its rest {rest:.4f}. Yang 2026 reads "
        f"{YANG_FORGOTTEN:.3f} of acquisition before the reminders and {YANG_RECOVERED:.3f} "
        "after, in the training context with PPL1-alpha'2alpha2 live, neither of which this "
        "instrument carries"
    )
    rows, tables = [], []
    for protocol in RECOVERY:
        reminders, reads = recovery_schedule(protocol)
        spans = [(0.0, reads[-1] + MINUTE, learning.TONIC["dan_hz"])]
        plans = {label: History([LEAD_MS], shots, spans, rest, geometry=protocol.training,
                                reminders=reminders, reminder=protocol.reminder)
                 for label, shots in (("trained", [LEAD_MS]), ("mock", []))}  # fmt: skip
        got = ", ".join(f"{k} {v:g}" for k, v in delivered(toy, plans["trained"]).items())
        print(f"\n-- {protocol.name}; delivered: {got}; the test "
              f"{protocol.test_ms / MINUTE:g} min after the last reminder's onset")  # fmt: skip
        trained, mock = (history(toy, plans[label], reads, seeds) for label in ("trained", "mock"))
        contrast = mock - trained  # (seeds, reads), the trained and mock draws paired by seed
        share = contrast / contrast[:, :1]
        labels = ["acquisition", "before the reminders",
                  *[f"reminder {k + 1}" for k in range(YANG_REMINDERS)], "the test"]  # fmt: skip
        table = pd.DataFrame({"protocol": protocol.name, "read": labels,
                              "trained": trained.mean(0), "mock": mock.mean(0),
                              "contrast": contrast.mean(0), "of_acquisition": share.mean(0),
                              "sd_of_acquisition": share.std(0)})  # fmt: skip
        table["yang_of_acquisition"] = [1.0, YANG_FORGOTTEN, *[np.nan] * YANG_REMINDERS,
                                        YANG_RECOVERED]  # fmt: skip
        learning.show(table.drop(columns=["protocol"]), 5)
        before, after = float(table.of_acquisition.iloc[1]), float(table.of_acquisition.iloc[-1])
        print(f"the reminders move the contrast from {before:.5f} to {after:.5f} of acquisition "
              f"over {seeds} draws; it falls on {int((share[:, -1] < share[:, 1]).sum())} of "
              f"{seeds}")  # fmt: skip
        rows.append((f"recovery, {protocol.name}: the reminders raise the contrast, {after:.5f} "
                     f"against {before:.5f} of acquisition", after > before))  # fmt: skip
        tables.append(table)
    rows.append((f"recovery: Yang's {YANG_RECOVERED:.3f} of acquisition after the reminders needs "
                 "the training context and the PPL1-alpha'2alpha2 pathway, which this one-KC "
                 "instrument lacks", learning.UNSUPPORTED))  # fmt: skip
    s4 = toy.s4(rest)
    print(
        f"Hige's four reads to 40 min leave the CS+ at {np.round(s4, 3).tolist()} of pre, "
        f"where Fig S4C reads {learning.HIGE_S4['cs+']}"
    )
    return rows, pd.concat(tables, ignore_index=True)


# Row 6: storage against expression.


def dopr2_block(seeds: int = SEEDS,
                rule: dict = plasticity.RULE) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 6: the DopR2 arm's lifetime baseline and its forgetting, Berry's receptor row."""
    toy, rest = toy_at_rest(seeds=seeds, rule=rule)
    print(
        f"\n== DopR2: the arm's baseline over {DOPR2_DAYS[-1]} days of background from the "
        f"wild-type rest {rest:.4f}, {seeds} draws; Handler Fig 6G's DopR2 explant reads "
        f"{HANDLER_6G_PRE:.3f} of his wild type before any pairing"
    )
    reads = [day * DAY for day in DOPR2_DAYS]
    spans = [(0.0, reads[-1] + MINUTE, learning.TONIC["dan_hz"])]
    # Handler's number is one genotype over the other, so the arms share their draws and the
    # row divides the arm by the wild type rather than by the rest it started from.
    drawn = {arm: history(toy, History([], [], spans, rest, arm), reads, seeds, seed=11)
             for arm in ("wt", "dopr2")}  # fmt: skip
    share = drawn["dopr2"] / drawn["wt"]
    table = [{"arm": arm, **{f"day_{d}": float(v) for d, v in
                             zip(DOPR2_DAYS, w.mean(0) / rest, strict=True)}}
             for arm, w in drawn.items()]  # fmt: skip
    table.append({"arm": "dopr2 of wt",
                  **{f"day_{d}": float(v) for d, v in zip(DOPR2_DAYS, share.mean(0),
                                                          strict=True)}})  # fmt: skip
    got = pd.DataFrame(table).set_index("arm")
    learning.show(got, 5)
    worst = float(share.mean(0).min())
    return [
        (
            f"DopR2: the arm keeps {worst:.4f} of wild type over {DOPR2_DAYS[-1]} days, at least "
            f"Handler's {HANDLER_6G_PRE:.3f} less {BASELINE_TOL:.0%}",
            worst >= (1 - BASELINE_TOL) * HANDLER_6G_PRE,
        ),
    ], got.reset_index()


def forgetting_block(seeds: int = SEEDS,
                     rule: dict = plasticity.RULE) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 6: Berry's blocked and driven windows, and the same contrast under the DopR2 arm."""
    toy, rest = toy_at_rest(seeds=seeds, rule=rule)
    tonic = learning.TONIC["dan_hz"]
    print(
        f"\n== forgetting: one pairing, then {BERRY_TEST_MS / HOUR:g} h of background; Berry "
        f"blocks dopamine output for {BERRY_BLOCKS_MIN} min and drives it for "
        f"{BERRY_DRIVES_MIN} min"
    )
    start, reads = LEAD_MS, [LEAD_MS + SETTLE_MS, LEAD_MS + BERRY_TEST_MS]
    arms: list[tuple[str, list, str]] = [("tonic", [(0.0, reads[-1] + MINUTE, tonic)], "wt")]
    for minutes in BERRY_BLOCKS_MIN:
        window = (start + RECORD.cue_ms, start + RECORD.cue_ms + minutes * MINUTE)
        arms.append((f"blocked {minutes:g} min",
                     [(0.0, window[0], tonic), (*window, 0.0), (window[1], reads[-1] + MINUTE,
                                                                tonic)], "wt"))  # fmt: skip
    for minutes in BERRY_DRIVES_MIN:
        window = (start + RECORD.cue_ms, start + RECORD.cue_ms + minutes * MINUTE)
        arms.append((f"driven {minutes:g} min at {DRIVE_TIMES:g} times",
                     [(0.0, window[0], tonic), (*window, DRIVE_TIMES * tonic),
                      (window[1], reads[-1] + MINUTE, tonic)], "wt"))  # fmt: skip
    arms.append(("tonic, DopR2", [(0.0, reads[-1] + MINUTE, tonic)], "dopr2"))
    table = []
    for name, spans, arm in arms:
        trained, mock = (history(toy, History([start], shots, spans, rest, arm), reads, seeds,
                                 seed=23) for shots in ([start], []))  # fmt: skip
        contrast = mock - trained
        kept = contrast[:, 1] / contrast[:, 0]
        table.append({"arm": name, "receptor": arm, "acquired": float(contrast[:, 0].mean()),
                      "at_3h": float(contrast[:, 1].mean()), "kept": float(kept.mean()),
                      "sd": float(kept.std()),
                      "baseline_3h": float(mock[:, 1].mean() / rest)})  # fmt: skip
    got = pd.DataFrame(table)
    learning.show(got, 5)
    kept = got.set_index("arm").kept
    blocks = [kept[f"blocked {m:g} min"] for m in BERRY_BLOCKS_MIN]
    drives = [kept[f"driven {m:g} min at {DRIVE_TIMES:g} times"] for m in BERRY_DRIVES_MIN]
    return [
        (
            f"forgetting: a blocked window keeps more than plain background and a longer block "
            f"more still, {blocks[1]:.4f} > {blocks[0]:.4f} > {kept['tonic']:.4f}, as Berry Figs "
            f"1A and 1B read",
            blocks[1] > blocks[0] > kept["tonic"],
        ),
        (
            f"forgetting: a driven window keeps less and a longer drive less still, "
            f"{drives[1]:.4f} < {drives[0]:.4f} < {kept['tonic']:.4f}, as Berry Figs 1C and 1D "
            f"read",
            drives[1] < drives[0] < kept["tonic"],
        ),
        (
            f"forgetting: the DopR2 arm keeps more than wild type, {kept['tonic, DopR2']:.4f} "
            f"against {kept['tonic']:.4f}, as Berry Fig 6A reads",
            kept["tonic, DopR2"] > kept["tonic"],
        ),
    ], got


def explant_kept(toy: OneKC, plan: tuple[Sequence[float], Sequence[float]], dan_hz: float,
                 start: float, seeds: int = SEEDS) -> float:  # fmt: skip
    """Of the pairing's contrast, the share left after Fig S3A's ten reads at that DAN rate."""
    cues, reads = plan
    spans = [(0.0, reads[-1] + MINUTE, dan_hz)]
    trained = history(toy, History(cues, [cues[0]], spans, start), reads, seeds)
    mock = history(toy, History(cues, [], spans, start), reads, seeds)
    contrast = mock - trained
    return float((contrast[:, -1] / contrast[:, 0]).mean())


def explant_block(seeds: int = SEEDS,
                  rule: dict = plasticity.RULE) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 6: Handler Fig S3A's ten explant reads at 0.5 min, on a silent and a tonic background."""
    toy, rest = toy_at_rest("gamma4", seeds, rule)
    cues = [LEAD_MS + k * EXPLANT_GAP_MS for k in range(EXPLANT_READS + 1)]
    reads = [t + RECORD.cue_ms + READ_MS for t in cues[1:]]  # the ten reads after the pairing
    read = learning.handler()
    panel = read[read.panel == "S3A"].set_index("x").value
    baseline = np.mean([panel[label] for label in build_handler.S3A_LABELS[:2]])
    after = np.array([panel[label] for label in build_handler.S3A_LABELS[2:]]) / baseline
    measured = float((1 - after[-1]) / (1 - after[0]))
    print(
        f"\n== the explant: {EXPLANT_READS} reads {EXPLANT_GAP_MS / 1000:g} s apart after one "
        f"forward pairing, Handler Fig S3A's schedule, at gamma4's tiling; his own reads rise "
        f"from {after[0]:.3f} to {after[-1]:.3f} of baseline, keeping {measured:.3f} of the "
        "depression"
    )
    plan, table = (cues, reads), []
    for name, dan_hz, start in (("silent, no tonic dopamine", 0.0, plasticity.W_START),
                                ("tonic", learning.TONIC["dan_hz"], rest)):  # fmt: skip
        table.append({"background": name, "dan_hz": dan_hz, "start": start,
                      "kept": explant_kept(toy, plan, dan_hz, start, seeds),
                      "handler_s3a": measured})  # fmt: skip
    got = pd.DataFrame(table)
    learning.show(got, 5)
    # A silent explant keeps the contrast and the rate only erases it, so bracketing from 0 Hz
    # leaves a root wherever Fig S3A falls; from TONIC the row below would have to miss first.
    rate = optimize.brentq(
        lambda hz: explant_kept(toy, plan, hz, rest, seeds) - measured,
        0.0, EXPLANT_BRACKET_HZ, xtol=1e-3,
    )  # fmt: skip
    print(
        f"the DAN rate that reproduces Fig S3A's recovery over those ten reads is {rate:.3f} Hz, "
        f"{rate / learning.TONIC['dan_hz']:.2f} times TONIC's"
    )
    got["explant_hz"] = rate
    silent, tonic = float(got.kept.iloc[0]), float(got.kept.iloc[1])
    return [
        (
            f"explant: the reads leave the pairing's contrast under a silent background, kept "
            f"{silent:.5f}",
            abs(silent - 1.0) < MATCH_TOL,
        ),
        (
            f"explant: Fig S3A's {measured:.3f} sits between the silent arm's {silent:.3f} and the "
            f"tonic arm's {tonic:.3f}",
            tonic <= measured <= silent,
        ),
    ], got


def silencing_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params,
                    seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Row 6: the outputs silenced during acquisition and during a retention window."""
    a, _ = interference.patterns(circ, NEAR)
    cues = [interference.commanded("a", a, RECORD)]
    quiet = circ.sub.silenced(np.array([circ.outputs[t] for t in conditioning.OUTPUTS]))
    print(
        f"\n== silencing: {conditioning.OUTPUTS} silenced through one pairing and through the "
        f"{ITI_MS / 1000:g} s that follow, against the same rasters with them live"
    )
    edges = retention.cued(circ, a)
    weight = circ.plastic[GAMMA4].to_numpy()[edges]
    rows: learning.Bounds = []
    table, states = [], {}
    for name, graph in (("live", circ.sub), ("outputs silenced", quiet)):
        runner = retention.tonic_runner(c, circ._replace(sub=graph), p, seeds, cues, WEAK_HZ, name)
        runner.trial("pre", "pre", cells=a, pattern="a")
        runner.trial(name, "pairing", FORWARD_MS, cells=a, fine=True, pattern="a")
        runner.trial(name, "post", cells=a, pattern="a")
        w = retention.strengths(runner.brain.rule, edges, 1)
        states[name] = runner.brain.rule.w.copy()
        read = runner.frame()
        # A censored run freezes its own strengths, which is what "bit identical" would read as.
        rows += learning.frame_bounds(read, f"silencing, {name}")
        post = read[(read.role == "output") & (read.output == PRIMARY) & (read.phase == "post")]
        table.append({"arm": name, "w": retention.weighted(w[0], weight),
                      "charge_pc": float(post.charge_pc.mean())})  # fmt: skip
    same = bool(np.array_equal(states["live"], states["outputs silenced"]))
    learning.show(pd.DataFrame(table), 5)
    print(f"the rule's strengths are bit identical with the outputs silenced: {same}")
    return [
        *rows,
        (
            "silencing: the rule's state is bit identical with every output silenced, so "
            "expression drives no write and the model encodes in parallel",
            same,
        ),
    ], pd.DataFrame(table)


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    groups = {
        "postsynaptic": (lambda: postsynaptic_block(seeds),),
        "sufficiency": (
            lambda: matched_block(c, circ, p, seeds),
            lambda: interference_block(c, circ, p, seeds),
        ),
        "recovery": (lambda: recovery_block(seeds),),
        "forgetting": (
            lambda: dopr2_block(seeds),
            lambda: forgetting_block(seeds),
            lambda: explant_block(seeds),
        ),
        "silencing": (lambda: silencing_block(c, circ, p, seeds),),
    }
    return learning.report(
        groups,
        only,
        "data/persistence-step9.parquet",
        lambda name: learning.identity(
            circ,
            p,
            plasticity.RULE,
            block=name,
            instrument="persistence",
            tonic=learning.TONIC,
            weak_hz=WEAK_HZ,
            seeds=seeds,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=BLOCKS, help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    raise SystemExit(main(args.seeds, args.blocks))
