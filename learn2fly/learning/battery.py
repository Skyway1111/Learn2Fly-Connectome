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


def odour(*cues: str, s: float = 60.0, after_s: float = GAP_S, times: int = 1) -> list[Step]:
    return [Step(cues, s, 0, (), after_s)] * times


def rest(s: float) -> list[Step]:
    return [Step(after_s=s)]


def tully(plus: str, minus: str, *, on: float = 1.25, after_s: float = GAP_S) -> list[Step]:
    """Tully and Quinn 1985 as Felsenberg 2018 runs it: the CS+ 1 min with 12 shocks every 5 s,
    45 s of air, the CS- 1 min. A compound is its odours joined by +."""
    cs = tuple(plus.split("+"))
    return [Step(cs, 60.0, -1, train(12, 5.0, on), 45.0), *odour(minus, after_s=after_s)]


def krashes(plus: str, minus: str, after_s: float = GAP_S) -> list[Step]:
    """Krashes and Waddell 2008: the CS- 2 min, 30 s of air, the CS+ 2 min on dried sucrose."""
    return [*odour(minus, s=120.0, after_s=30.0), Step((plus,), 120.0, 1, ((0.0, 120.0),), after_s)]


def swap(steps: list[Step], a: str, b: str) -> list[Step]:
    other = {a: b, b: a}
    return [s._replace(cues=tuple(other.get(c, c) for c in s.cues)) for s in steps]


def recip(name: str, steps: list[Step], a: str = "A", b: str = "B") -> dict[str, list[Step]]:
    """An arm and its reciprocal group, the odours' roles swapped (Tully and Quinn 1985)."""
    return {name: steps, f"{name}'": swap(steps, a, b)}


def both(name: str, a: str = "A", b: str = "B") -> dict[str, tuple[str, str]]:
    return {f"{n} {c}": (n, c) for n in (name, f"{name}'") for c in (a, b)}


Reads = dict[str, np.ndarray]  # read name -> one value per individual


class Row(NamedTuple):
    name: str
    source: str
    arms: dict[str, list[Step]]
    reads: dict[str, tuple[str, str]]  # read name -> (arm, cue)
    criterion: Callable[[Reads], tuple[float, str]]  # margin (passes above 0), report
    weak: bool = False  # the literature is thin or split: reported, not counted


class Learner(Protocol):
    def run(self, row: Row, seeds: int) -> Reads: ...


def m(x: np.ndarray) -> float:
    return float(np.mean(x))


def above(effect: float, scale: float) -> bool:
    return scale > 0 and effect > EFFECT * scale


def pi(r: Reads, name: str, plus: str = "A", minus: str = "B") -> float:
    """A T-maze index over reciprocal groups: the CS- chosen over the CS+, as approach."""
    return (
        m(r[f"{name} {minus}"] - r[f"{name} {plus}"])
        + m(r[f"{name}' {plus}"] - r[f"{name}' {minus}"])
    ) / 2


# The rows. A and B are a CS+ and CS- (swapped in each reciprocal group), C another odour, L
# A's similar lure; a value is learned approach.

SUGAR, SHOCK = recip("sugar", krashes("A", "B")), recip("shock", tully("A", "B"))
SCALE, FEAR = both("sugar"), both("shock")


def scale(r: Reads) -> float:
    return -pi(r, "sugar")


def fear(r: Reads) -> float:
    return pi(r, "shock")


# Each criterion returns its margin, positive exactly when it passes, in units of the learner's
# own reference memory (so a search can climb it), and a line for the report.


def of(x: float, ref: float) -> float:
    return x / ref if ref > 0 else -np.inf


def acquisition(r: Reads) -> tuple[float, str]:
    d, a = scale(r), fear(r)
    return min(d, a) / max(abs(d), abs(a), 1e-12), (
        f"sugar: the CS+ over the CS- {d:+.3f}; shock: avoided by {a:+.3f}"
    )


def generalization(r: Reads) -> tuple[float, str]:
    a, lure, b = m(r["sugar A"]), m(r["lure"]), m(r["sugar B"])
    k = of(lure - b, a - b)
    return min(k - EFFECT, 1.0 - k), f"the lure keeps {k:.2f} of A's"


def sharpening(r: Reads) -> tuple[float, str]:
    """Each order of CS+ and CS- averaged, each over reciprocal groups."""
    diff = (pi(r, "diff", "A", "L") + pi(r, "diff-", "A", "L")) / 2
    absolute = (pi(r, "abs", "A", "L") + pi(r, "abs-", "A", "L")) / 2
    f = fear(r)
    return of(diff - absolute, f) - EFFECT, (
        f"A over L: differential {of(diff, f):+.2f}, absolute {of(absolute, f):+.2f} of the fear"
    )


def extinction(r: Reads) -> tuple[float, str]:
    """Two spaced CS+ re-exposures extinguish; two massed do not, nor two CS- (the paper's
    controls)."""
    kept = pi(r, "kept", "a", "b")
    spaced, massed, other = (of(kept - pi(r, k, "a", "b"), kept) for k in ("ext", "massed", "cs-"))
    return min(spaced - EFFECT, EFFECT - massed, EFFECT - other), (
        f"of the fear, two spaced CS+ undo {spaced:.2f}, two massed {massed:.2f}, "
        f"two CS- {other:.2f}"
    )


def reversal(r: Reads) -> tuple[float, str]:
    d = of(pi(r, "rev", "B", "A"), fear(r))
    return d - EFFECT, f"after reversal the new CS+ is avoided by {d:+.2f} of the fear"


def trace(r: Reads) -> tuple[float, str]:
    """Galili's index: avoidance of A against the explicitly unpaired group's."""
    delay, gap = (m(r["unpaired"] - r[k]) for k in ("delay", "trace"))
    k = of(gap, delay)
    return min(k - EFFECT, 1.0 - k), f"a 5 s gap keeps {k:.2f} of delay learning"


def relief(r: Reads) -> tuple[float, str]:
    fwd, bwd = -pi(r, "fwd"), -pi(r, "bwd")
    return min(-fwd, bwd) / max(abs(fwd) + abs(bwd), 1e-12), (
        f"odour 40 s after shock onset {bwd:+.3f}, 15 s before {fwd:+.3f}"
    )


def latent_inhibition(r: Reads) -> tuple[float, str]:
    """Two spaced pre-exposures inhibit; one continuous 4 min does not (Jacob 2021 Fig 2A: it
    forms no aversion, the memory that inhibits)."""
    control = -pi(r, "oil")
    spaced, cont = (of(control + pi(r, k), control) for k in ("pre", "cont"))
    return min(spaced - EFFECT, EFFECT - cont), (
        f"two spaced pre-exposures cost {spaced:+.2f} of the sugar memory, one 4 min {cont:+.2f}"
    )


def second_order(r: Reads) -> tuple[float, str]:
    d = of(m(r["paired C"] - r["unpaired C"]), scale(r))
    return d - EFFECT, f"C over its unpaired control {d:+.2f} of acquisition"


def preconditioning(r: Reads) -> tuple[float, str]:
    d = of(m(r["separate C"] - r["paired C"]), fear(r))
    return d - EFFECT, f"C avoided past its unpaired control {d:+.2f} of the fear"


def no_blocking(r: Reads) -> tuple[float, str]:
    control, blocked = (of(m(r[f"{k} B"] - r[f"{k} C"]), fear(r)) for k in ("control", "blocked"))
    return min(control - EFFECT, blocked - 0.5 * control), (
        f"C avoided after AC {control:+.2f}; after A then AC {blocked:+.2f}"
    )


def galili(isi: float, trials: int = 2) -> list[Step]:
    """Galili 2011: a 10 s odour, four 1.25 s shocks every 5 s from `isi` after odour onset,
    trials 210 s apart; one odour, tested against solvent."""
    pulses = train(4, 5.0, start=isi)
    return [Step(("A",), 10.0, -1, pulses, 210.0 - max(10.0, pulses[-1][1]))] * trials


def yarali(isi: float, trials: int = 6) -> list[Step]:
    """Yarali and Gerber 2010: the control odour 15 s at 210 s before shock onset, the trained
    odour 15 s at `isi` from shock onset, four 1.2 s pulses every 5 s; trials 16 min apart,
    tested after 5 min."""
    pulses = train(4, 5.0, 1.2, start=-isi)
    a = Step(("A",), 15.0, -1, pulses, 0.0)
    span = max(15.0, pulses[-1][1])
    out = []
    for k in range(trials):
        out += [*odour("B", s=15.0, after_s=210.0 + isi - 15.0),
                a._replace(after_s=300.0 if k == trials - 1 else 960.0 - 210.0 - isi - span)]  # fmt: skip
    return out


BARTH = Step(("A",), 60.0, -1, train(12, 5.0), 60.0)  # each odour 1 min, 1 min apart
SHUAI = [*tully("A", "B", on=1.5, after_s=90.0), *tully("B", "A", on=1.5)]
JACOB = odour("A", s=120.0, after_s=900.0) + odour("A", s=120.0, after_s=30.0)
# Felsenberg 2018 used dilute odours throughout so that re-exposure alone writes nothing (Fig S1A)
FELSENBERG = tully("a", "b", after_s=1800.0)
ROWS = (
    Row("acquisition", "Krashes and Waddell 2008 (sugar); Tully and Quinn 1985 (shock)",
        {**SUGAR, **SHOCK}, {**SCALE, **FEAR}, acquisition),
    Row("generalization", "Campbell et al. 2013: generalization tracks KC overlap",
        SUGAR, {**SCALE, "lure": ("sugar", "L")}, generalization),
    Row("sharpening", "Barth et al. 2014: each odour 1 min, 1 min apart, the CS+ with 12 shocks; "
        "a diluent for the CS- in absolute training; differential training generalizes less",
        {**SHOCK, **recip("diff", [BARTH, *odour("L")], "A", "L"),
         **recip("diff-", [*odour("L"), BARTH], "A", "L"),
         **recip("abs", [BARTH, *rest(60.0 + GAP_S)], "A", "L"),
         **recip("abs-", [*rest(120.0), BARTH], "A", "L")},
        {**FEAR, **{k: v for n in ("diff", "diff-", "abs", "abs-") for k, v in both(n, "A", "L").items()}},
        sharpening),
    Row("extinction", "Felsenberg et al. 2018 Fig 1A, B: 30 min after training, two 1 min CS+ "
        "re-exposures 15 min apart extinguish; two 1 min apart do not, nor two CS-; every arm "
        "tested 60 min after training; dilute odours throughout",
        {**recip("kept", [*FELSENBERG, *rest(1800.0)], "a", "b"),
         **recip("ext", [*FELSENBERG, *odour("a", after_s=900.0), *odour("a", after_s=780.0)], "a", "b"),
         **recip("massed", [*FELSENBERG, *odour("a"), *odour("a", after_s=1620.0)], "a", "b"),
         **recip("cs-", [*FELSENBERG, *odour("b", after_s=900.0), *odour("b", after_s=780.0)], "a", "b")},
        {**both("kept", "a", "b"), **both("ext", "a", "b"), **both("massed", "a", "b"),
         **both("cs-", "a", "b")}, extinction),
    Row("reversal", "Shuai et al. 2010: A shocked with B safe, then B shocked with A safe, 90 s "
        "apart, tested at once; the reversed index about 0.7 of the first",
        {**SHOCK, **recip("rev", SHUAI)}, {**FEAR, **both("rev")}, reversal),
    Row("trace", "Galili et al. 2011: a 10 s odour, shocks from 5 s (delay) or 15 s (a 5 s gap), "
        "against an explicitly unpaired group (90 s); learning falls with the gap but holds",
        {"delay": galili(5.0), "trace": galili(15.0), "unpaired": galili(90.0)},
        {"delay": ("delay", "A"), "trace": ("trace", "A"), "unpaired": ("unpaired", "A")}, trace),
    Row("relief", "Tanimoto et al. 2004; Yarali and Gerber 2010: an odour 15 s before shock onset "
        "is avoided, one 40 s after is approached",
        {**recip("fwd", yarali(-15.0)), **recip("bwd", yarali(40.0))},
        {**both("fwd"), **both("bwd")}, relief),
    Row("latent inhibition", "Jacob et al. 2021: two 2 min CS+ pre-exposures 15 min apart, then "
        "sugar training at once, against mineral oil; one continuous 4 min exposure forms no "
        "aversion",
        {**recip("pre", [*JACOB, *krashes("A", "B")]),
         **recip("cont", [*rest(900.0), *odour("A", s=240.0, after_s=30.0), *krashes("A", "B")]),
         **recip("oil", [*rest(120.0 + 900.0 + 120.0 + 30.0), *krashes("A", "B")])},
        {**both("pre"), **both("cont"), **both("oil")}, latent_inhibition),
    Row("second-order", "Yamada et al. 2023: S1 with sugar 5 min, then 5 x (S2 20 s then S1 10 s); "
        "present, weak",
        {**SUGAR,
         "paired": [Step(("A",), 300.0, 1, ((0.0, 300.0),), GAP_S),
                    *[x for _ in range(5) for x in (*odour("C", s=20.0, after_s=0.0), *odour("A", s=10.0))]],
         "unpaired": [Step(("A",), 300.0, 1, ((0.0, 300.0),), GAP_S), *odour("C", s=20.0, times=5),
                      *odour("A", s=10.0, times=5)]},
        {**SCALE, "paired C": ("paired", "C"), "unpaired C": ("unpaired", "C")}, second_order,
        weak=True),
    Row("sensory preconditioning", "Martinez-Cervantes et al. 2022: 10 x (S1 5 s, 1 s gap, S2 5 s), "
        "then S1 shocked; absent appetitively (Yamada et al. 2023)",
        {**SHOCK,
         "paired": [*[x for _ in range(10) for x in (*odour("A", s=5.0, after_s=1.0),
                                                       *odour("C", s=5.0, after_s=30.0))],
                    *tully("A", "B")],
         "separate": [*[x for _ in range(10) for x in (*odour("A", s=5.0, after_s=30.0),
                                                         *odour("C", s=5.0, after_s=1.0))],
                      *tully("A", "B")]},
        {**FEAR, "paired C": ("paired", "C"), "separate C": ("separate", "C")},
        preconditioning, weak=True),
    Row("no blocking", "Young et al. 2011; Brembs and Heisenberg 2001 (vision)",
        {**SHOCK, "blocked": [*tully("A", "B"), *tully("A", "B"), *tully("A+C", "B")],
         "control": [*rest(2 * (165.0 + GAP_S)), *tully("A+C", "B")]},
        {**FEAR, **{f"{k} {c}": (k, c) for k in ("blocked", "control") for c in "BC"}},
        no_blocking, weak=True),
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
    return {**codes, "a": codes["A"] / 2, "b": codes["B"] / 2}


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

# A, B and C trained and tested; L, A's lure; OCT, the odour Huang 2024 recorded (calibration);
# a and b, A and B dilute (DILUTE)
ODOURS = {
    "A": "4O:1M",
    "L": "1O:4M",
    "B": "pentyl acetate",
    "C": "ethyl acetate",
    "OCT": "3-octanol",
    "a": "4O:1M",
    "b": "pentyl acetate",
}
DILUTE = ("a", "b")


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


def evaluate(
    candidates: Sequence[dict[str, float]], rows: Sequence[Row] = ROWS, p: object = None
) -> list[dict[tuple[Step, ...], dict[str, float]]]:
    """Per candidate (values for `mbrate.RULE`'s per-individual parameters over `p`, the
    calibrated rate fly by default), each arm's value per single odour: every arm of every
    candidate in one batch, each individual on its own clock."""
    import torch  # noqa: PLC0415

    from learn2fly.learning import mbrate  # noqa: PLC0415

    g = mbrate.graph()
    code = mbrate.codes(stimuli(rows), g)
    p = p or mbrate.calibrate(g, code)
    arms = list(dict.fromkeys(tuple(a) for row in rows for a in row.arms.values()))
    net = mbrate.Net(g, p, code, len(arms) * len(candidates), dilute=DILUTE)
    for name in {k for c in candidates for k in c}:
        net.q[name] = torch.tensor(np.repeat([c.get(name, getattr(p, name)) for c in candidates],
                                             len(arms)), dtype=net.w.dtype, device=net.dev)[:, None]  # fmt: skip
    net.run([timeline(a) for a in arms] * len(candidates))
    naive = mbrate.Net(g, p, code, dilute=DILUTE)
    values = {c: net.approach(c) - naive.approach(c)[0] for c in ODOURS}
    return [{a: {c: float(values[c][k * len(arms) + i]) for c in ODOURS} for i, a in enumerate(arms)}
            for k in range(len(candidates))]  # fmt: skip


class RateFly:
    """`mbrate`'s whole mushroom body: deterministic, so one individual stands for the cohort;
    a value is the cue's approach less the naive network's."""

    def __init__(self, arms: dict | None = None) -> None:
        self.arms = arms

    def run(self, row: Row, seeds: int) -> Reads:
        del seeds
        if self.arms is None:
            self.arms = evaluate([{}])[0]
        return {
            k: np.array([self.arms[tuple(row.arms[a])][cue]]) for k, (a, cue) in row.reads.items()
        }


class Distilled:
    """`general.Learner`: the fly's design and rule distilled from `mbrate`, on the fly's
    odour codes; what the generalization keeps of the fly, scored on the same rows."""

    def __init__(self) -> None:
        self.arms = None

    def setup(self, rows: Sequence[Row]) -> None:
        from learn2fly.learning import general, mbrate  # noqa: PLC0415

        design, rule = general.distill()
        g = mbrate.graph()
        code = mbrate.codes(stimuli(rows), g)
        keys = list(code)
        codes = np.stack([mbrate.sparse(v, mbrate.Params().kc_fraction) for v in code.values()])
        arms = list(dict.fromkeys(tuple(a) for row in rows for a in row.arms.values()))
        net = general.Learner(
            design, rule, codes, len(arms), strong=[k not in DILUTE for k in keys]
        )
        net.run([[(e.start, e.end, keys.index(e.cue) if e.cue else -1, e.us)
                  for e in timeline(a)] for a in arms])  # fmt: skip
        values = {c: net.value(keys.index(c)) for c in ODOURS}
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
    margin: float
    detail: str
    means: dict[str, float]

    @property
    def ok(self) -> bool:
        return bool(self.margin > 0)


def score(learner: Learner, rows: Sequence[Row] = ROWS, seeds: int = SEEDS) -> list[Scored]:
    out = []
    for row in rows:
        reads = learner.run(row, seeds)
        margin, detail = row.criterion(reads)
        out.append(Scored(row, float(margin), detail, {k: m(v) for k, v in reads.items()}))
    return out


def main(names: Sequence[str] | None = None, rows: Sequence[str] | None = None,
         seeds: int = SEEDS, *, verbose: bool = False) -> int:  # fmt: skip
    import time  # noqa: PLC0415

    every = {**COMPARATORS, "fly": RateFly(), "fly distilled": Distilled(),
             "fly spiking": FlyModel()}  # fmt: skip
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
            print(f"  {mark} {g.row.name:24s} {g.margin:+6.2f}  {g.detail}")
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
