"""The learning battery: what adult flies learn, one row per phenomenon, any learner scored.

A row is a protocol on fresh individuals per arm and a criterion over the values read at the
arms' ends. A learner trains on cues (odour names presented together), with a reinforcer
(+1 reward, -1 punishment, 0 none) at an onset relative to the cue's, rests, and reads a cue's
learned approach without writing. Criteria are scale-free: each effect is measured against the
same learner's own acquisition, so a lookup table, a delta rule and the fly face one bar.
"""

# ruff: noqa: T201 - the printed matrix is the report

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

import numpy as np

FORWARD_S = 0.2  # reinforcer onset after cue onset in an ordinary pairing (conditioning.FORWARD_MS)
EFFECT = 0.25  # an effect counts at a quarter of the learner's own reference memory
SEEDS = 12
GAP_S = 60.0  # between steps unless a protocol says otherwise


class Step(NamedTuple):
    """One episode: cues together for `cue_s`, the reinforcer's `us` over each (start, end) of
    `pulses` on the cue's clock, then `after_s` before the next step. No cues and no pulses is
    a rest of `after_s`."""

    cues: tuple[str, ...] = ()
    cue_s: float = 0.0
    us: int = 0
    pulses: tuple[tuple[float, float], ...] = ()
    after_s: float = GAP_S


def train(n: int, every: float, on: float = 1.25, start: float = 0.0) -> tuple:
    return tuple((start + k * every, start + k * every + on) for k in range(n))


def sugar(*cues: str, s: float = 120.0, after_s: float = GAP_S) -> list[Step]:
    """Krashes and Waddell 2008: the CS+ for 2 min on dried sucrose."""
    return [Step(cues, s, 1, ((0.0, s),), after_s)]


def shock(*cues: str, s: float = 60.0, after_s: float = GAP_S) -> list[Step]:
    """Tully and Quinn 1985's standard: the CS+ for 1 min with 12 1.25 s shocks every 5 s."""
    return [Step(cues, s, -1, train(12, 5.0), after_s)]


def odour(*cues: str, s: float = 60.0, after_s: float = GAP_S, times: int = 1) -> list[Step]:
    return [Step(cues, s, 0, (), after_s)] * times


def rest(s: float) -> list[Step]:
    return [Step(after_s=s)]


Reads = dict[str, np.ndarray]  # read name -> one value per individual


class Row(NamedTuple):
    name: str
    source: str
    arms: dict[str, list[Step]]
    reads: dict[str, tuple[str, str]]  # read name -> (arm, cue)
    criterion: Callable[[Reads], tuple[bool, str]]
    weak: bool = False  # the literature is thin or split: reported, not counted


class Learner(Protocol):
    def run(self, row: Row, seeds: int) -> Reads: ...


def m(x: np.ndarray) -> float:
    return float(np.mean(x))


def above(effect: float, scale: float) -> bool:
    return scale > 0 and effect > EFFECT * scale


# The rows. A is trained, B and C are other odours, L is A's similar lure; values are approach.

ACQ = {"acquired": ("acq", "A"), "naive": ("acq", "B")}
AVERSIVE = {"avoided": ("shocked", "A"), "untrained": ("shocked", "B")}


def scale(r: Reads) -> float:
    return m(r["acquired"] - r["naive"])


def fear(r: Reads) -> float:
    return m(r["untrained"] - r["avoided"])


def acquisition(r: Reads) -> tuple[bool, str]:
    d, a = scale(r), fear(r)
    return (
        d > 0 and a > 0,
        f"sugar: A over an untrained odour {d:+.3f}; shock: A avoided by {a:+.3f}",
    )


def generalization(r: Reads) -> tuple[bool, str]:
    a, lure, s = m(r["acquired"]), m(r["lure"]), scale(r)
    ok = above(lure - m(r["naive"]), s) and lure < a
    return ok, f"the lure reads {(lure - m(r['naive'])) / s:.2f} of A's learning"


def sharpening(r: Reads) -> tuple[bool, str]:
    """Reciprocal groups averaged: A shocked with L safe, and L shocked with A safe."""
    absolute = (m(r["abs L"] - r["abs A"]) + m(r["abs' A"] - r["abs' L"])) / 2
    differential = (m(r["diff L"] - r["diff A"]) + m(r["diff' A"] - r["diff' L"])) / 2
    return above(differential - absolute, fear(r)), (
        f"L over the shocked A: differential {differential:+.3f}, absolute {absolute:+.3f}"
    )


def extinction(r: Reads) -> tuple[bool, str]:
    """CS+ re-exposure extinguishes; the paper's control, CS- re-exposure, does not."""
    kept = m(r["control A"] - r["control B"])
    drop = m(r["extinguished A"] - r["extinguished B"]) - kept
    other = m(r["cs- A"] - r["cs- B"]) - kept
    ok = kept < 0 and above(drop, -kept) and not above(other, -kept)
    return (
        ok,
        f"CS+ re-exposure undoes {drop / -kept:.2f} of the fear, CS- re-exposure {other / -kept:.2f}",
    )


def reversal(r: Reads) -> tuple[bool, str]:
    """Reciprocal groups averaged, as every T-maze index is (Tully and Quinn 1985)."""
    d = (m(r["rev A"] - r["rev B"]) + m(r["swap B"] - r["swap A"])) / 2
    return above(d, fear(r)), (
        f"after reversal the now-safe odour over the now-shocked one {d / fear(r):+.2f} of the fear"
    )


def trace(r: Reads) -> tuple[bool, str]:
    delay, gap = m(r["delay B"] - r["delay A"]), m(r["trace B"] - r["trace A"])
    return delay > 0 and above(gap, delay) and gap < delay, (
        f"a 5 s gap keeps {gap / delay if delay else np.nan:.2f} of delay learning"
    )


def relief(r: Reads) -> tuple[bool, str]:
    fwd, bwd = m(r["forward A"] - r["forward B"]), m(r["backward A"] - r["backward B"])
    return fwd < 0 < bwd, f"odour 20 s after shock onset {bwd:+.3f}, during shock {fwd:+.3f}"


def latent_inhibition(r: Reads) -> tuple[bool, str]:
    d = m(r["control A"] - r["preexposed A"])
    s = m(r["control A"] - r["control B"])
    return above(d, s), f"pre-exposure costs {d / s if s else np.nan:+.2f} of the sugar memory"


def second_order(r: Reads) -> tuple[bool, str]:
    d = m(r["paired B"] - r["unpaired B"])
    return above(d, scale(r)), f"B over its unpaired control {d / scale(r):+.2f} of acquisition"


def preconditioning(r: Reads) -> tuple[bool, str]:
    d = m(r["separate B"] - r["paired B"])
    return above(d, fear(r)), f"B avoided past its unpaired control {d / fear(r):+.2f} of the fear"


def no_blocking(r: Reads) -> tuple[bool, str]:
    control, blocked = m(r["untrained"] - r["control B"]), m(r["untrained"] - r["blocked B"])
    ok = above(control, fear(r)) and blocked >= 0.5 * control
    return (
        ok,
        f"B avoided after AB {control / fear(r):+.2f}; after A then AB {blocked / fear(r):+.2f}",
    )


GALILI = train(4, 5.0)  # Galili 2011: a 10 s odour, four 1.25 s shocks every 5 s from the ISI
ROWS = (
    Row("acquisition", "Krashes and Waddell 2008 (sugar); Tully and Quinn 1985 (shock)",
        {"acq": sugar("A"), "shocked": shock("A")}, {**ACQ, **AVERSIVE}, acquisition),
    Row("generalization", "Campbell et al. 2013: generalization tracks KC overlap",
        {"acq": sugar("A")}, {**ACQ, "lure": ("acq", "L")}, generalization),
    Row("sharpening", "Barth et al. 2014: CS+ 1 min with 12 shocks, 1 min break, CS- 1 min; "
        "differential training generalizes less than absolute",
        {"shocked": shock("A"), "abs": shock("A"), "diff": [*shock("A"), *odour("L")],
         "abs'": shock("L"), "diff'": [*shock("L"), *odour("A")]},
        {**AVERSIVE, "abs A": ("abs", "A"), "abs L": ("abs", "L"), "diff A": ("diff", "A"),
         "diff L": ("diff", "L"), "abs' A": ("abs'", "A"), "abs' L": ("abs'", "L"),
         "diff' A": ("diff'", "A"), "diff' L": ("diff'", "L")}, sharpening),
    Row("extinction", "Felsenberg et al. 2018: 30 min after shock training, 5 massed CS+ "
        "re-exposures extinguish about half",
        {"ext": [*shock("A", after_s=1800.0), *odour("A", times=5)],
         "cs-": [*shock("A", after_s=1800.0), *odour("C", times=5)],
         "control": [*shock("A", after_s=1800.0), *rest(600.0)]},
        {"extinguished A": ("ext", "A"), "extinguished B": ("ext", "B"), "cs- A": ("cs-", "A"),
         "cs- B": ("cs-", "B"),
         "control A": ("control", "A"), "control B": ("control", "B")}, extinction),
    Row(
        "reversal",
        "Wu et al. 2012; McCurdy et al. 2021: one odour shocked with the other safe, then reversed; "
        "reciprocal groups",
        {"shocked": shock("A"), "rev": [*shock("A"), *odour("B"), *shock("B"), *odour("A")],
         "swap": [*shock("B"), *odour("A"), *shock("A"), *odour("B")]},
        {**AVERSIVE, "rev A": ("rev", "A"), "rev B": ("rev", "B"), "swap A": ("swap", "A"),
         "swap B": ("swap", "B")},
        reversal,
    ),
    Row("trace", "Galili et al. 2011: a 10 s odour, shocks from 5 s (delay) or 15 s (a 5 s gap), "
        "two trials 210 s apart; learning falls with the gap but holds",
        {"delay": [Step(("A",), 10.0, -1, GALILI)] * 2,
         "trace": [Step(("A",), 10.0, -1, tuple((a + 10.0, b + 10.0) for a, b in GALILI))] * 2},
        {"delay A": ("delay", "A"), "delay B": ("delay", "B"), "trace A": ("trace", "A"),
         "trace B": ("trace", "B")}, trace),
    Row("relief", "Tanimoto et al. 2004; Yarali et al. 2012: an odour 20 s after shock onset is "
        "approached",
        {"fwd": [Step(("A",), 10.0, -1, tuple((a + 5.0, b + 5.0) for a, b in GALILI))],
         "bwd": [Step(("A",), 10.0, -1, tuple((a - 20.0, b - 20.0) for a, b in GALILI))]},
        {"forward A": ("fwd", "A"), "forward B": ("fwd", "B"), "backward A": ("bwd", "A"),
         "backward B": ("bwd", "B")}, relief),
    Row("latent inhibition", "Jacob et al. 2021: two 2 min CS pre-exposures 15 min apart impair "
        "appetitive learning",
        {"pre": [*odour("A", s=120.0, after_s=900.0, times=2), *sugar("A")],
         "control": [*rest(2 * 120.0 + 1800.0), *sugar("A")]},
        {"preexposed A": ("pre", "A"), "control A": ("control", "A"),
         "control B": ("control", "B")}, latent_inhibition),
    Row("second-order", "Yamada et al. 2023: S1 with sugar 5 min, then 5 x (S2 20 s then S1 10 s); "
        "present, weak",
        {"acq": sugar("A"),
         "paired": [*sugar("A", s=300.0), *[x for _ in range(5) for x in
                                            (*odour("B", s=20.0, after_s=0.0), *odour("A", s=10.0))]],
         "unpaired": [*sugar("A", s=300.0), *odour("B", s=20.0, times=5), *odour("A", s=10.0, times=5)]},
        {**ACQ, "paired B": ("paired", "B"), "unpaired B": ("unpaired", "B")}, second_order,
        weak=True),
    Row("sensory preconditioning", "Martinez-Cervantes et al. 2022: 10 x (S1 5 s, 1 s gap, S2 5 s), "
        "then S1 shocked; absent appetitively (Yamada et al. 2023)",
        {"shocked": shock("A"),
         "paired": [*[x for _ in range(10) for x in (*odour("A", s=5.0, after_s=1.0),
                                                       *odour("B", s=5.0, after_s=30.0))],
                    *shock("A")],
         "separate": [*[x for _ in range(10) for x in (*odour("A", s=5.0, after_s=30.0),
                                                         *odour("B", s=5.0, after_s=1.0))],
                      *shock("A")]},
        {**AVERSIVE, "paired B": ("paired", "B"), "separate B": ("separate", "B")},
        preconditioning, weak=True),
    Row("no blocking", "Young et al. 2011; Brembs and Heisenberg 2001 (vision)",
        {"shocked": shock("A"), "blocked": [*shock("A"), *shock("A"), *shock("A", "B")],
         "control": [*rest(2 * (60.0 + GAP_S)), *shock("A", "B")]},
        {**AVERSIVE, "blocked B": ("blocked", "B"), "control B": ("control", "B")}, no_blocking,
        weak=True),
)  # fmt: skip


# The comparators: one individual per arm, its steps in order, then the reads.


class Simple:
    """A learner whose individuals are independent objects: `new`, `train`, `rest`, `value`."""

    def new(self, seed: int) -> object:
        raise NotImplementedError

    def run(self, row: Row, seeds: int) -> Reads:
        out: dict[str, list[float]] = {k: [] for k in row.reads}
        for seed in range(seeds):
            for arm, steps in row.arms.items():
                ind = self.new(seed)
                for s in steps:
                    if s.cues:
                        ind.train(s.cues, s.us, 0.0)
                    ind.rest(s.after_s)
                for k, (a, cue) in row.reads.items():
                    if a == arm:
                        out[k].append(ind.value(cue))
        return {k: np.array(v) for k, v in out.items()}


class Table:
    """A lookup table: one value per exact stimulus, the delta rule on it, no timing."""

    def __init__(self, rate: float = 0.5) -> None:
        self.v: dict[frozenset[str], float] = {}
        self.rate = rate

    def train(self, cues: tuple[str, ...], us: int, isi_s: float) -> None:
        if cues:
            k = frozenset(cues)
            self.v[k] = self.v.get(k, 0.0) + self.rate * (us - self.v.get(k, 0.0))

    def rest(self, s: float) -> None:
        pass

    def value(self, cue: str) -> float:
        return self.v.get(frozenset((cue,)), 0.0)


class Delta:
    """Rescorla and Wagner: per element, one shared error over the compound, no timing."""

    def __init__(self, rate: float = 0.5) -> None:
        self.v: dict[str, float] = {}
        self.rate = rate

    def train(self, cues: tuple[str, ...], us: int, isi_s: float) -> None:
        err = us - sum(self.v.get(c, 0.0) for c in cues)
        for c in cues:
            self.v[c] = self.v.get(c, 0.0) + self.rate * err

    def rest(self, s: float) -> None:
        pass

    def value(self, cue: str) -> float:
        return self.v.get(cue, 0.0)


def synthetic_codes(seed: int, kcs: int = 2000, active: int = 100,
                    lure_shared: float = 0.6) -> dict[str, np.ndarray]:  # fmt: skip
    """Sparse binary KC codes: A, B, C random, L sharing `lure_shared` of A's cells."""
    rng = np.random.default_rng(seed)
    codes = {c: np.isin(np.arange(kcs), rng.choice(kcs, active, replace=False)).astype(float)
             for c in ("A", "B", "C")}  # fmt: skip
    a = np.flatnonzero(codes["A"])
    keep = rng.choice(a, int(lure_shared * active), replace=False)
    rest_ = rng.choice(np.setdiff1d(np.arange(kcs), a), active - keep.size, replace=False)
    codes["L"] = np.isin(np.arange(kcs), np.concatenate([keep, rest_])).astype(float)
    return codes


class Sparse:
    """Shen 2023's fly: a reinforced cue raises its active KCs' weight onto the outcome's
    output; approach reads reward less punishment. Codes add under a compound, capped at 1."""

    def __init__(self, codes: dict[str, np.ndarray], beta: float = 0.01) -> None:
        self.codes, self.beta = codes, beta
        self.w = np.zeros((next(iter(codes.values())).size, 2))

    def phi(self, cues: Sequence[str]) -> np.ndarray:
        return np.minimum(sum(self.codes[c] for c in cues), 1.0)

    def train(self, cues: tuple[str, ...], us: int, isi_s: float) -> None:
        if cues and us:
            self.w[:, 0 if us > 0 else 1] += self.beta * self.phi(cues)
            np.clip(self.w, 0.0, 1.0, out=self.w)

    def rest(self, s: float) -> None:
        pass

    def value(self, cue: str) -> float:
        r = self.phi((cue,)) @ self.w
        return float(r[0] - r[1])


class Comparator(Simple):
    def __init__(self, make: Callable[[int], object]) -> None:
        self.make = make

    def new(self, seed: int) -> object:
        return self.make(seed)


COMPARATORS: dict[str, Learner] = {
    "lookup table": Comparator(lambda _: Table()),
    "Rescorla-Wagner": Comparator(lambda _: Delta()),
    "sparse KC (Shen 2023)": Comparator(lambda s: Sparse(synthetic_codes(s))),
}


# The fly: the connectome model, as the whole mushroom body's rates or 19A's spiking circuit.

ODOURS = {"A": "4O:1M", "L": "1O:4M", "B": "pentyl acetate", "C": "ethyl acetate"}


def stimuli(rows: Sequence[Row]) -> dict[str, str]:
    """Every presented stimulus and single odour: key (sorted names joined by +) to its blend
    label, each compound registered in `kenyon.MIXTURES` at every part's full dose."""
    from learn2fly.mushroom_body import kenyon  # noqa: PLC0415

    shown = {s.cues for row in rows for arm in row.arms.values() for s in arm if s.cues}
    shown |= {(x,) for x in ODOURS}
    out = {}
    for cues in shown:
        key = "+".join(sorted(cues))
        out[key] = "+".join(ODOURS[x] for x in sorted(cues))
        if len(cues) > 1:
            parts: dict[str, float] = {}
            for x in cues:
                for part, share in kenyon.MIXTURES.get(ODOURS[x], {ODOURS[x]: 1.0}).items():
                    parts[part] = parts.get(part, 0.0) + share
            kenyon.MIXTURES[out[key]] = parts
    return out


def timeline(steps: Sequence[Step]) -> list:
    """An arm's steps as `mbrate.Event`s on its own clock, ending GAP_S after its last step."""
    from learn2fly.learning.mbrate import Event  # noqa: PLC0415

    out, t = [], 0.0
    for s in steps:
        if s.cues:
            out.append(Event(t, t + s.cue_s, "+".join(sorted(s.cues))))
        out += [Event(t + a, t + b, us=s.us) for a, b in s.pulses]
        t += max([s.cue_s, *(b for _, b in s.pulses)]) + s.after_s
    return [*out, Event(0.0, t)]


class RateFly:
    """`mbrate`'s whole mushroom body: deterministic, so one individual stands for the cohort.
    Every arm of every row runs in one batch; a value is the cue's approach less the naive
    network's."""

    def __init__(self, **params: float) -> None:
        self.params, self.arms = params, None

    def setup(self, rows: Sequence[Row]) -> None:
        from learn2fly.learning import mbrate  # noqa: PLC0415

        g = mbrate.graph()
        code = mbrate.codes(stimuli(rows), g)
        self.p = p = mbrate.calibrate(g, code, mbrate.Params(**self.params))
        arms = list(dict.fromkeys(tuple(a) for row in rows for a in row.arms.values()))
        naive = mbrate.Net(g, p, code)
        net = mbrate.Net(g, p, code, len(arms))
        net.run([timeline(a) for a in arms])
        values = {c: net.approach(c) - naive.approach(c)[0] for c in ODOURS}
        self.arms = {a: {c: float(values[c][i]) for c in ODOURS} for i, a in enumerate(arms)}

    def run(self, row: Row, seeds: int) -> Reads:
        del seeds
        if self.arms is None:
            self.setup(ROWS)
        return {
            k: np.array([self.arms[tuple(row.arms[a])][cue]]) for k, (a, cue) in row.reads.items()
        }


class FlyModel:
    """19A's circuit, rule, commanded reinforcers and readout. An arm is a cohort after the
    tonic run-in, each individual beside its frozen twin, every arm on the same seeds so arms
    compare paired; a read is a snapshot probe at the arm's end, the individual's approach d
    less its twin's (`benchmark.learned`). Arms with equal steps run once."""

    ODOURS = ODOURS
    OUTCOME = {1: "reward", -1: "punishment"}

    def __init__(self) -> None:
        self.arms: dict[tuple[Step, ...], dict[str, np.ndarray]] = {}
        self.env = None

    def setup(self, rows: Sequence[Row], seeds: int) -> None:
        import contextlib  # noqa: PLC0415 - the model's imports load the graph stack

        from learn2fly.core import connectome, lif  # noqa: PLC0415
        from learn2fly.learning import benchmark, conditioning, interference, learning, loop  # noqa: PLC0415
        from learn2fly.learning import plasticity  # noqa: PLC0415
        from learn2fly.mushroom_body import kenyon, representation  # noqa: PLC0415
        from learn2fly.olfaction import operating  # noqa: PLC0415
        from learn2fly.validation import reflexes  # noqa: PLC0415

        self.stack = contextlib.ExitStack()
        self.stack.enter_context(loop.hige_preparation())
        c, p = connectome.load(), reflexes.PARAMS
        sub, _, _ = kenyon.mushroom_body(c)
        circ = conditioning.circuit(c, outputs=tuple(benchmark.READOUT),
                                    dans=benchmark.OUTCOMES["reward"], sub=sub)  # fmt: skip
        table, circ = benchmark.configured(circ, benchmark.CANDIDATE)
        self.stack.enter_context(operating.routes(table))
        comp = learning.comps(c, circ)
        dans = {k: circ.sub.select(list(v)) for k, v in benchmark.OUTCOMES.items()}
        named = kenyon.glomeruli(c)
        self.odours = stimuli(rows)
        keys = {tuple(k.split("+")): k for k in self.odours}
        at = representation.protocol("turner")
        labels = tuple(self.label(k) for k in keys.values())
        got = representation.run_bank(circ.sub, p, labels, representation.SEEDS, "independent", at)
        kc = np.concatenate(list(kenyon.kcs(circ.sub).values()))
        trials, called = representation.turner_code(got, kc, labels, representation.SEEDS,
                                                    lif.baseline_ms(circ.sub, p))  # fmt: skip
        cells = {k: kc[called[self.label(k)].to_numpy()] for k in keys.values()}
        code = benchmark.Codes({k: self.label(k) for k in cells}, dict.fromkeys(cells, at), cells,
                               {k: trials[self.label(k)] for k in cells})  # fmt: skip

        def cue(key: str) -> interference.Cue:
            def build(t0: float, _p: object, _ms: float | None) -> list:
                return [kenyon.odour_stimulus(circ.sub, named, self.label(key), t0, at)]

            return interference.Cue(key, cells[key], build)

        presented = {k: cue(k) for k in cells}
        singles = tuple(self.ODOURS)
        cohort = benchmark.individuals(circ, p, benchmark.rule_at(comp, seeds, plasticity.RULE),
                                       presented, seeds, benchmark.CALIBRATION, "readout")  # fmt: skip
        naive = benchmark.responses(benchmark.run(
            cohort, [benchmark.Step("probe", singles, "naive")], code, dans, None))  # fmt: skip
        self.env = dict(c=c, p=p, circ=circ, comp=comp, dans=dans, code=code, keys=keys,
                        presented=presented, readout=benchmark.calibrate(naive), seeds=seeds,
                        benchmark=benchmark, plasticity=plasticity)  # fmt: skip

    def label(self, key: str) -> str:
        return self.odours[key]

    def arm(self, steps: tuple[Step, ...]) -> dict[str, np.ndarray]:
        """Per single cue, each individual's Delta d after `steps`."""
        if steps in self.arms:
            return self.arms[steps]
        e, bm = self.env, self.env["benchmark"]
        seeds, comp, code = e["seeds"], e["comp"], e["code"]
        rule = bm.rule_at(comp, seeds, e["plasticity"].RULE, twin=True)
        runner = bm.individuals(e["circ"], e["p"], rule, e["presented"], seeds, 0, "arm")
        n = e["circ"].sub.n
        for k, s in enumerate(steps):
            if not s.cues:
                ms = 1000.0 * s.after_s
                runner.brain.run(ms, runner.background(comp, n, ms),
                                 launch_ms=runner.background_resolution)  # fmt: skip
                continue
            key = "+".join(sorted(s.cues))
            if s.us:
                runner.dans = e["dans"][self.OUTCOME[s.us]]
            isi = 1000.0 * s.pulses[0][0] if s.pulses else None
            runner.trial(key, "pairing" if s.us else "test", isi if s.us else None,
                         cells=code.cells[key], fine=True, launch_ms=runner.launch_ms,
                         label=f"step {k}", outcome=self.OUTCOME.get(s.us, "none"))  # fmt: skip
        frame = bm.run(runner, [bm.Step("probe", tuple(self.ODOURS), "end")], code, e["dans"], None)
        frame = frame[frame.phase == "probe"]
        twin = frame.seed >= seeds
        live = bm.responses(frame[~twin])
        frozen = bm.responses(frame[twin].assign(seed=frame.seed[twin] - seeds))
        reads = bm.learned(live, frozen, e["readout"])
        self.arms[steps] = {cue: reads[reads.cue == cue].sort_values("seed").value.to_numpy()
                            for cue in self.ODOURS}  # fmt: skip
        return self.arms[steps]

    def run(self, row: Row, seeds: int) -> Reads:
        if self.env is None or self.env["seeds"] != seeds:
            self.setup(ROWS, seeds)
        return {k: self.arm(tuple(row.arms[a]))[cue] for k, (a, cue) in row.reads.items()}


class Scored(NamedTuple):
    row: Row
    ok: bool
    detail: str
    means: dict[str, float]


def score(learner: Learner, rows: Sequence[Row] = ROWS, seeds: int = SEEDS) -> list[Scored]:
    out = []
    for row in rows:
        reads = learner.run(row, seeds)
        ok, detail = row.criterion(reads)
        out.append(Scored(row, bool(ok), detail, {k: m(v) for k, v in reads.items()}))
    return out


def main(names: Sequence[str] | None = None, rows: Sequence[str] | None = None,
         seeds: int = SEEDS, *, verbose: bool = False) -> int:  # fmt: skip
    import time  # noqa: PLC0415

    every = {**COMPARATORS, "fly": RateFly(), "fly spiking": FlyModel()}
    learners = {
        k: v
        for k, v in every.items()
        if (names is None and not k.startswith("fly")) or (names and k in names)
    }
    chosen = [r for r in ROWS if rows is None or r.name in rows]
    for name, learner in learners.items():
        t0 = time.perf_counter()
        got = score(learner, chosen, seeds)
        core = [g for g in got if not g.row.weak]
        print(f"\n{name}: {sum(g.ok for g in core)}/{len(core)} core, "
              f"{sum(g.ok for g in got if g.row.weak)}/{len(got) - len(core)} weak "
              f"({time.perf_counter() - t0:.0f} s)")  # fmt: skip
        for g in got:
            mark = ("pass" if g.ok else "FAIL") + ("?" if g.row.weak else " ")
            print(f"  {mark} {g.row.name:24s} {g.detail}")
            if verbose:
                print("        " + ", ".join(f"{k} {v:+.3f}" for k, v in g.means.items()))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--learners", nargs="+", help="by name; 'fly' is the connectome model")
    ap.add_argument("--rows", nargs="+")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("-v", "--verbose", action="store_true", help="every read's mean")
    a = ap.parse_args()
    raise SystemExit(main(a.learners, a.rows, a.seeds, verbose=a.verbose))
