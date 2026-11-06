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
EFFECT = 0.25  # an effect counts at a quarter of the learner's own acquisition
SEEDS = 12


class Step(NamedTuple):
    cues: tuple[str, ...] = ()  # presented together; empty is the reinforcer alone
    us: int = 0
    isi_s: float = FORWARD_S
    rest_s: float = 0.0  # a rest step has no cues and no reinforcer


def pair(*cues: str, us: int = 1, isi_s: float = FORWARD_S, times: int = 1) -> list[Step]:
    return [Step(tuple(cues), us, isi_s)] * times


def expose(*cues: str, times: int = 1) -> list[Step]:
    return [Step(tuple(cues), 0)] * times


def rest(s: float) -> list[Step]:
    return [Step(rest_s=s)]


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


def acquisition(r: Reads) -> tuple[bool, str]:
    d = m(r["acquired"] - r["naive"])
    return d > 0, f"A over an untrained odour {d:+.3f}"


def scale(r: Reads) -> float:
    return m(r["acquired"] - r["naive"])


def generalization(r: Reads) -> tuple[bool, str]:
    a, lure, s = m(r["acquired"]), m(r["lure"]), scale(r)
    ok = above(lure - m(r["naive"]), s) and lure < a
    return ok, f"the lure reads {lure / a if a else np.nan:.2f} of A, partial generalization"


def sharpening(r: Reads) -> tuple[bool, str]:
    absolute, differential = m(r["abs L"] - r["abs A"]), m(r["diff L"] - r["diff A"])
    ok = above(differential - absolute, scale(r))
    return ok, f"L over the shocked A: differential {differential:+.3f}, absolute {absolute:+.3f}"


def extinction(r: Reads) -> tuple[bool, str]:
    drop = m(r["acquired"] - r["extinguished"])
    return above(drop, scale(r)), f"cue-alone exposures lower A by {drop / scale(r):.2f}"


def reversal(r: Reads) -> tuple[bool, str]:
    d = m(r["rev B"] - r["rev A"])
    return d > 0, f"after reversal B over A {d:+.3f}"


def second_order(r: Reads) -> tuple[bool, str]:
    d = m(r["paired B"] - r["unpaired B"])
    return above(d, scale(r)), f"B over its unpaired control {d / scale(r):+.2f} of acquisition"


def preconditioning(r: Reads) -> tuple[bool, str]:
    d = m(r["separate B"] - r["compound B"])
    return above(
        d, scale(r)
    ), f"B avoided past its separate control {d / scale(r):+.2f} of acquisition"


def no_blocking(r: Reads) -> tuple[bool, str]:
    control, blocked = m(r["control B"]), m(r["blocked B"])
    learned = above(control - m(r["naive"]), scale(r))
    ok = learned and blocked >= 0.5 * control
    return (
        ok,
        f"B learned in compound {control / scale(r):+.2f}; after A alone {blocked / scale(r):+.2f}",
    )


def relief(r: Reads) -> tuple[bool, str]:
    fwd, bwd = m(r["forward"] - r["naive"]), m(r["backward"] - r["naive"])
    return fwd < 0 < bwd, f"punishment before A {bwd:+.3f}, after A {fwd:+.3f}"


def trace(r: Reads) -> tuple[bool, str]:
    t, s_ = m(r["trace A"] - r["naive"]), scale(r)
    return above(t, s_) and t < s_, f"a 5 s trace keeps {t / s_:.2f} of delay learning"


def latent_inhibition(r: Reads) -> tuple[bool, str]:
    d = m(r["acquired"] - r["preexposed"])
    return above(d, scale(r)), f"pre-exposure costs {d / scale(r):+.2f} of acquisition"


ROWS = (
    Row("acquisition", "Krashes and Waddell 2008; Tully and Quinn 1985", {"acq": pair("A")}, ACQ,
        acquisition),
    Row("generalization", "Campbell et al. 2013: generalization tracks KC overlap",
        {"acq": pair("A")}, {**ACQ, "lure": ("acq", "L")}, generalization),
        Row(
        "sharpening",
        "Barth et al. 2014: shock, CS+ then CS- a minute later; differential training "
        "generalizes less than absolute",
        {"acq": pair("A"), "abs": pair("A", us=-1),
         "diff": [*pair("A", us=-1), *rest(35.0), *expose("L")]},
        {**ACQ, "abs A": ("abs", "A"), "abs L": ("abs", "L"), "diff A": ("diff", "A"),
         "diff L": ("diff", "L")},
        sharpening,
    ),
    Row("extinction", "Felsenberg et al. 2018: 5 massed CS+ re-exposures extinguish about half",
        {"acq": pair("A"), "ext": [*pair("A"), *expose("A", times=5)]},
        {**ACQ, "extinguished": ("ext", "A")}, extinction),
    Row("reversal", "Wu et al. 2012; McCurdy et al. 2021",
        {"acq": pair("A"), "rev": [*pair("A"), *pair("B", us=-1), *pair("A", us=-1), *pair("B")]},
        {**ACQ, "rev A": ("rev", "A"), "rev B": ("rev", "B")}, reversal),
    Row("trace", "Galili et al. 2011: learning falls with the gap but holds at 5 to 25 s",
        {"acq": pair("A"), "trace": pair("A", isi_s=5.0)},
        {**ACQ, "trace A": ("trace", "A")}, trace),
    Row("relief", "Tanimoto et al. 2004; Yarali et al. 2012: odour 20 to 40 s after shock onset "
        "is approached", {"acq": pair("A"), "fwd": pair("A", us=-1),
                          "bwd": pair("A", us=-1, isi_s=-20.0)},
        {**ACQ, "forward": ("fwd", "A"), "backward": ("bwd", "A")}, relief),
    Row("latent inhibition", "Jacob et al. 2021: two CS pre-exposures 15 min apart impair "
        "appetitive learning", {"acq": pair("A"),
                                "pre": [*expose("A"), *rest(900), *expose("A"), *rest(900),
                                        *pair("A")]},
        {**ACQ, "preexposed": ("pre", "A")}, latent_inhibition),
    Row("second-order", "Tabone and de Belle 2011; Yamada et al. 2023: present, weak",
        {"acq": pair("A"), "paired": [*pair("A"), *pair("B", "A", us=0, times=3)],
         "unpaired": [*pair("A"), *expose("B", times=3), *expose("A", times=3)]},
        {**ACQ, "paired B": ("paired", "B"), "unpaired B": ("unpaired", "B")}, second_order,
        weak=True),
    Row("sensory preconditioning", "Martinez-Cervantes et al. 2022, aversive, 10 pairings; "
        "absent appetitively (Yamada et al. 2023)",
        {"acq": pair("A"), "compound": [*expose("A", "B", times=10), *pair("A", us=-1)],
         "separate": [*expose("A", times=10), *expose("B", times=10), *pair("A", us=-1)]},
        {**ACQ, "compound B": ("compound", "B"), "separate B": ("separate", "B")},
        preconditioning, weak=True),
    Row("no blocking", "Young et al. 2011; Brembs and Heisenberg 2001 (vision)",
        {"acq": pair("A"), "blocked": [*pair("A", times=3), *pair("A", "B", times=3)],
         "control": pair("A", "B", times=3)},
        {**ACQ, "blocked B": ("blocked", "B"), "control B": ("control", "B")}, no_blocking,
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
                    ind.rest(s.rest_s) if s.rest_s else ind.train(s.cues, s.us, s.isi_s)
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


class RateFly:
    """`mbrate`'s whole mushroom body: deterministic, so one individual stands for the cohort;
    a value is the cue's approach less the naive network's."""

    def __init__(self, **params: float) -> None:
        self.params, self.arms, self.make = params, {}, None

    def setup(self) -> None:
        from learn2fly.learning import mbrate  # noqa: PLC0415

        g = mbrate.graph()
        code = mbrate.codes(stimuli(ROWS), g)
        p = mbrate.calibrate(g, code, mbrate.Params(**self.params))
        self.p = p
        print(f"rate model: g_kc {p.g_kc:.3g}, eta_dep {p.eta_dep:.3g}, eta_pot {p.eta_pot:.3g}; "
              f"Handler forward {mbrate.pairing_ratio(g, p, code, 0.5):.3f} (0.356), backward "
              f"{mbrate.pairing_ratio(g, p, code, -1.2):.3f} (2.350)")  # fmt: skip
        self.make = lambda: mbrate.Net(g, p, code)
        net = self.make()
        self.naive = {c: net.approach(c) for c in ODOURS}

    def arm(self, steps: tuple[Step, ...]) -> dict[str, float]:
        if steps not in self.arms:
            net = self.make()
            for s in steps:
                net.rest_s(s.rest_s) if s.rest_s else net.trial(s.cues, s.us, s.isi_s)
            self.arms[steps] = {c: net.approach(c) - self.naive[c] for c in ODOURS}
        return self.arms[steps]

    def run(self, row: Row, seeds: int) -> Reads:
        del seeds
        if self.make is None:
            self.setup()
        return {
            k: np.array([self.arm(tuple(row.arms[a]))[cue]]) for k, (a, cue) in row.reads.items()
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
            if s.rest_s:
                ms = 1000.0 * s.rest_s
                runner.brain.run(ms, runner.background(comp, n, ms),
                                 launch_ms=runner.background_resolution)  # fmt: skip
                continue
            key = "+".join(sorted(s.cues))
            if s.us:
                runner.dans = e["dans"][self.OUTCOME[s.us]]
            runner.trial(key, "pairing" if s.us else "test", 1000.0 * s.isi_s if s.us else None,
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
