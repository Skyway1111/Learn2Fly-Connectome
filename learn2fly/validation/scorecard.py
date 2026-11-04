"""Step 23's scorecard: every runnable row of research/validation/contract.md at one identity."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import re
import sys
import time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.learning import baseline, benchmark, conditioning, learning, loop, plasticity, teacher
from learn2fly.mushroom_body import kenyon
from learn2fly.validation import heldout, propagation, reflexes
from learn2fly.vision import waveform

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

CONTRACT = model_identity.ROOT / "research" / "validation" / "contract.md"
WITHHELD = model_identity.ROOT / "research" / "validation" / "withheld.json"
MODELS = ("reference", "native")
NATIVE_ARM = "offset-class"  # step 20's native candidate (operating-points.md)
SEEDS = 6
ACHE_R2 = 0.83  # Ache 2019's four silencing components summed, intact trace at r/v 40 (gf-results.md)
Z_WITHIN = 2.0  # within reproducibility, |z| at most 2 (gf-results.md)
SPRINGER = "Springer and Nawrot 2021"
# benchmark.criteria's rows in its order; learn.yang is the benchmark's unsupported row.
LEARNING = ("acquisition", "discrimination", "lure", "outcome", "sparing", "reversed", "return",
            "extinction", "recovery", "concentration", "context", "yang", "load_acquisition",
            "load_retention", "novel_lures")  # fmt: skip


class Row(NamedTuple):
    """One computed row: its value, how it reads, its bound's verdict and its comparison's."""

    value: float
    shown: str
    ok: bool | str | None  # the bound: True holds, False misses, None no bound, or UNSUPPORTED
    comparison: float | None = None
    vs: bool | None = None  # at or above the comparison; None where none is scored


class Model(NamedTuple):
    """A declared identity: the whole brain, and the learning circuit carved from `full`."""

    brain: connectome.Connectome
    p: lif.Params
    full: connectome.Connectome
    sub: connectome.Connectome
    code: connectome.Connectome  # the graph the KC code is read on
    level: float
    light: str  # the solved light per DAN type, the outcome's declared entry
    preparation: Callable[[], contextlib.AbstractContextManager]  # the learning rows'
    inputs: tuple[str, ...]  # the solved files it reads, bundled beside the run


def declared() -> pd.DataFrame:
    """contract.md's row tables by ID; unsupported rows carry a `Missing operation`."""
    rows, header = [], None
    for line in CONTRACT.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "ID":
            header = cells
        elif header and not set(cells[0]) <= set("-: "):
            rows.append(dict(zip(header, cells, strict=True)))
    return pd.DataFrame(rows).assign(ID=lambda d: d.ID.str.strip("`")).set_index("ID")


def withheld_digest() -> tuple[str, str]:
    """withheld.json's canonical sha256 and the one contract.md declares."""
    got = hashlib.sha256(json.dumps(json.loads(WITHHELD.read_text(encoding="utf-8")),
                                    sort_keys=True).encode()).hexdigest()  # fmt: skip
    want = re.search(r"canonical sha256 `([0-9a-f]{64})`", CONTRACT.read_text(encoding="utf-8"))
    return got, want.group(1) if want else ""


def print_resistance(c: connectome.Connectome) -> None:
    """The input-resistance rule's calibration: R x N per recorded family, its mean, the error."""
    mean, rms, lines = lif.r_x_n(c)
    print(f"input resistance: {len(lines)} recorded families (lif.R_IN) read their recording; "
          f"every other cell R_X_N / input synapses at the geometric mean R x N {mean:.4f} "
          f"GOhm.syn ({lif.R_X_N} pinned), RMS log10 error {rms:.3f}")  # fmt: skip
    print("\n".join(lines))


@contextlib.contextmanager
def configured(c: connectome.Connectome, model: str) -> Iterator[Model]:
    """The reference, or step 20's result stage with its whole brain as baseline built it."""
    if model == "reference":
        sub, _, _ = kenyon.mushroom_body(c)
        yield Model(c, reflexes.PARAMS, c, sub, sub, benchmark.REST_LEVEL, teacher.NS_FILE,
                    loop.hige_preparation, (teacher.NS_FILE,))  # fmt: skip
        return
    with baseline.stage(c, "result", NATIVE_ARM) as (full, sub, p):
        constants = pd.DataFrame(baseline.load_boundary()["constants"])
        yield Model(loop.apl_graph(baseline.boundary(kenyon.apl_split(full), constants), loop.APL_AT),
                    p, full, sub, loop.apl_graph(sub, loop.APL_AT),
                    baseline.load_level()["level"], str(baseline.DIRECTORY / "20-ns.json"),
                    contextlib.nullcontext,
                    tuple(str(f) for f in sorted(baseline.DIRECTORY.glob("20-*.json"))
                          + sorted(baseline.DIRECTORY.glob(f"20-front-{NATIVE_ARM}-*.parquet"))))  # fmt: skip


def gate(m: Model, seeds: int | range) -> dict[str, Row]:
    """Each reflex check on every seed; a row holds when every seed is inside its interval."""
    seeds = range(seeds) if isinstance(seeds, int) else seeds
    measured = []
    for seed in seeds:
        try:
            measured.append(reflexes.measure(m.brain, m.p, seed))
        except OverflowError:  # a saturated run fails every check
            measured.append({})
    # Shiu's model on MaleCNS holds or misses each row (contract.md, matched-arms.md): a row
    # stands at or above it wherever he misses or the model holds.
    shiu = declared().Comparison.str.extract(r"Shiu 2024 on MaleCNS, (holds|misses)")[0]
    out, failed = {}, 0
    for key, _, (low, high) in reflexes.CHECKS:
        values = np.array([got.get(key, np.nan) for got in measured], float)
        inside = int(((values >= low) & (values <= high)).sum())
        failed += len(seeds) - inside
        median = float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan
        his = shiu.get(f"gate.{key}")
        out[f"gate.{key}"] = Row(median, f"median {median:.3g}, {inside}/{len(seeds)} seeds in "
                                 f"[{low:g}, {high:g}]", inside == len(seeds),
                                 vs=None if pd.isna(his) else inside == len(seeds) or his == "misses")  # fmt: skip
    print(f"gate: {failed} check failures summed over {len(seeds)} seeds {seeds.start} to {seeds.stop - 1}")
    return out


def held_out(m: Model, seeds: int | range) -> dict[str, Row]:
    """Balanced accuracy per assay over seeds, against Shiu's model on MaleCNS (`heldout.criterion`)."""
    scores = []
    for seed in range(seeds) if isinstance(seeds, int) else seeds:
        try:
            df = heldout.score(m.brain, m.p, seed)
        except OverflowError:
            print(f"held-out seed {seed}: censored")
            continue
        scores.append(heldout.summary(df))
        print(f"  held-out seed {seed} wrong: {heldout.misses(df)}")
    shiu = heldout.criterion()
    out = {}
    for assay, theirs in shiu.items():
        got = float(np.mean([s[assay] for s in scores])) if scores else np.nan
        out[f"heldout.{assay}"] = Row(got, f"{got:.3f} over {len(scores)} seeds", None,
                                      float(theirs), bool(got >= theirs - 1e-12))  # fmt: skip
    return out


def loom(m: Model) -> dict[str, Row]:
    """The GF waveform's shape at r/v 40 and the LC4 decay at r/v 20 against Ache's traces."""
    try:
        at = waveform.score(waveform.predict(m.brain, m.p), waveform.targets())
    except OverflowError:
        return {"loom.gf_r2": Row(np.nan, "censored", None, ACHE_R2, False),
                "loom.lc4_decay": Row(np.nan, "censored", False)}  # fmt: skip
    at = at.set_index(["condition", "r_v", "observable"])
    r2 = float(at.loc[("intact", 40, "r2"), "sim"])
    decay = at.loc[("lc4", 20, "decay_ms")]
    z = (decay.sim - decay.recorded) / np.hypot(decay.sim_sd, np.nan_to_num(decay["sem"]))
    return {
        "loom.gf_r2": Row(r2, f"{r2:.3f}", None, ACHE_R2, bool(r2 >= ACHE_R2)),
        "loom.lc4_decay": Row(float(decay.sim), f"{decay.sim:.1f} ms against {decay.recorded:.1f} "
                              f"recorded, z {z:+.1f}", bool(abs(z) <= Z_WITHIN)),
    }  # fmt: skip


def causal(m: Model, seeds: int | range) -> dict[str, Row]:
    """Franconville's withheld pairs against the synapse-count model, the drug, ignition."""
    got = propagation.evaluate(m.brain, m.p, propagation.targets(), seeds)
    return {
        "prop.ba": Row(got["ba"], f"{got['ba']:.3f}", None, got["syn_ba"],
                       bool(got["ba"] >= got["syn_ba"])),
        "prop.rho": Row(got["rho"], f"{got['rho']:.3f}", None, got["syn_rho"],
                        bool(got["rho"] >= got["syn_rho"])),
        "prop.is_p": Row(got["is_p_misses"], f"{got['is_p_misses']:.0f} missed",
                         got["is_p_misses"] == 0),
        "pharm.picrotoxin": Row(got["picrotoxin_censored"],
                                f"{got['picrotoxin_censored']:.0f} recorded pairs censored",
                                got["picrotoxin_censored"] == 0),
        "prop.ignite_epg": Row(got["ignite_epg"], f"{got['ignite_epg']:.0%} of runs",
                               got["ignite_epg"] == 0),
        "prop.ignite_pen2": Row(got["ignite_pen2"], f"{got['ignite_pen2']:.0%} of runs",
                                got["ignite_pen2"] == 0),
    }  # fmt: skip


def learned(m: Model, individuals: int) -> tuple[dict[str, Row], learning.Bounds]:
    """19A's stream under the light against its twins, and Springer and Nawrot on the schedule."""
    with m.preparation():
        circ = conditioning.circuit(m.full, sub=m.sub, outputs=tuple(benchmark.READOUT),
                                    dans=teacher.TEACHERS)  # fmt: skip
        code = benchmark.codes(m.code, m.p)
        named = kenyon.glomeruli(m.full)
        saved = baseline.load_light(m.light, m.level)
        arm = benchmark.Arm("light", m.level, plasticity.RULE, benchmark.BOTH,
                            teacher=saved["ns"]["inhibitory"])  # fmt: skip
        kept = parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS
        if saved.get("host", False):
            parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = False, benchmark.LAUNCH[0][1]
        try:
            checks, _, dans, summary, _ = teacher.stream_arm(m.full, circ, m.p, individuals, code,
                                                             named, arm, {})  # fmt: skip
        finally:
            parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = kept
        others, _ = benchmark.comparators(m.full, circ, code, named, individuals)
    reward = dans[(dans.cell < 0) & ~dans.twin & (dans.phase == "pairing")
                  & dans.type.isin(benchmark.OUTCOMES["reward"])]  # fmt: skip
    print("the light as delivered on the reward's pairings, live individuals, spikes per cell: "
          + ", ".join(f"{t} first pulse {g.pulse1.mean():.2f}, per pulse "
                      f"{g[[f'pulse{k}' for k in range(1, 5)]].to_numpy().mean():.2f}"
                      for t, g in reward.groupby("type"))
          + f"; calibrated to {teacher.TARGET:g} on the first pulse")  # fmt: skip
    load, novel, _ = benchmark.draw()
    theirs = benchmark.summary(others[others.learner == SPRINGER], load, novel)
    ours = benchmark.criteria("light", summary, benchmark.BOTH)
    springer = benchmark.criteria(SPRINGER, theirs, benchmark.BOTH)
    s, t = summary.set_index("metric"), theirs.set_index("metric")
    out = {}
    for key, (_, ok), (_, their_ok) in zip(LEARNING, ours, springer, strict=True):
        metric = key.replace("_", " ")
        if ok == learning.UNSUPPORTED:
            out[f"learn.{key}"] = Row(np.nan, "n/a", ok)
            continue
        v, c = s.loc[metric], t.value.get(metric, np.nan)
        out[f"learn.{key}"] = Row(float(v.value), f"{v.value:+.3f} [{v.lo:+.3f}, {v.hi:+.3f}]",
                                  bool(ok), float(c), bool(ok or not their_ok))  # fmt: skip
    return out, checks[: len(checks) - len(ours)]


def whole_brain(m: Model, seeds: int | range) -> dict[str, Row]:
    """The rows the whole brain answers: the gate, the held-out assays, the loom, propagation; an int
    counts seeds from 0."""
    rows: dict[str, Row] = {}
    for block in (lambda: gate(m, seeds), lambda: held_out(m, seeds), lambda: loom(m),
                  lambda: causal(m, seeds)):  # fmt: skip
        rows |= block()
        parallel.release_gpu_cache()
    return rows


def verdict(r: Row) -> str:
    """Holds when the bound holds and the row stands at or above its comparison, where scored."""
    if isinstance(r.ok, str):
        return "n/a"
    return "holds" if (r.ok is None or bool(r.ok)) and (r.vs is None or bool(r.vs)) else "MISS"


def table(got: dict[str, Row], decl: pd.DataFrame) -> pd.DataFrame:
    """The computed rows against the contract's: every scored ID computed, every computed ID declared."""
    missing = decl.get("Missing operation", pd.Series(index=decl.index, dtype=object))
    unsupported = set(decl.index[missing.notna() & missing.ne("")])
    scored = set(decl.index) - unsupported
    ran = {k for k, r in got.items() if r.ok != learning.UNSUPPORTED}
    if ran != scored or not (set(got) - ran) <= unsupported:
        msg = (f"contract.md and the scorecard disagree: undeclared {sorted(ran - scored)}, "
               f"not computed {sorted(scored - ran)}, "
               f"unsupported not declared {sorted(set(got) - ran - unsupported)}")
        raise ValueError(msg)
    rows = pd.DataFrame([{"id": k, "value": r.value, "shown": r.shown,
                          "bound": {True: "holds", False: "misses", None: "none"}.get(r.ok, "n/a"),
                          "comparison": np.nan if r.comparison is None else float(r.comparison),
                          "vs": pd.NA if r.vs is None else bool(r.vs), "verdict": verdict(r)}
                         for k, r in got.items()]).set_index("id")  # fmt: skip
    return rows.reindex([i for i in decl.index if i in rows.index]).astype({"vs": "boolean"})


def show(rows: pd.DataFrame, decl: pd.DataFrame) -> None:
    print(f"\n  {'row':26s}{'verdict':>8s}  {'value':44s}{'comparison':>12s}  {'at or above':>11s}")
    for key, r in rows[rows.verdict != "n/a"].iterrows():
        cmp = "" if pd.isna(r.comparison) else f"{r.comparison:.3f}"
        vs = "" if pd.isna(r.vs) else ("yes" if r.vs else "no")
        print(f"  {key:26s}{r.verdict:>8s}  {r.shown:44s}{cmp:>12s}  {vs:>11s}")
    print("\n  rows the model cannot run, unsupported and never passed:")
    missing = decl.get("Missing operation", pd.Series(index=decl.index, dtype=object))
    for key, op in missing[missing.notna() & missing.ne("")].items():
        print(f"  {key:26s}     n/a  missing: {op}")


def main(model: str, seeds: int, individuals: int, label: str | None) -> int:  # noqa: C901 - one report
    t0 = time.perf_counter()
    log = None
    if label:
        log = open(f"{DATA}/{label}.log", "w", encoding="utf-8")  # noqa: SIM115 - the run's own log
        sys.stdout = Tee(sys.__stdout__, log)
    decl = declared()
    got_hash, want_hash = withheld_digest()
    print(f"contract: {len(decl)} rows declared; withheld set {got_hash[:16]}, "
          + ("intact" if got_hash == want_hash else f"CHANGED from {want_hash[:16] or 'none'}"))
    if got_hash != want_hash:
        return 2
    c = connectome.load()
    rows: dict[str, Row] = {}
    with configured(c, model) as m:
        brain = model_identity.identity(m.brain, m.p, settings={"scorecard": model})
        print("model: " + " ".join(f"{k}={v}" for k, v in brain.items()))
        print(f"PARAMS: {m.p}")
        print_resistance(m.brain)
        print(f"\n  {model}: gate, held-out and propagation on {seeds} seeds, waveform on "
              f"{waveform.SEEDS}, the stream on {individuals} individuals")  # fmt: skip
        rows |= whole_brain(m, seeds)
        m = m._replace(brain=None)  # the stream's rasters need the whole brain's memory
        gc.collect()
        parallel.release_gpu_cache()
        circuit = model_identity.identity(m.sub, m.p, settings={"level": m.level,
                                                                 "rule": plasticity.rule_hash()})
        got, integrity = learned(m, individuals)
        rows |= got
        inputs = m.inputs
    one = model_identity.digest({k: v for k, v in (brain | {"circuit": circuit}).items()
                                 if k != "revision"})  # fmt: skip
    print(f"\nmodel: scorecard={model} identity={one} brain graph={brain['graph']} "
          f"rules={brain['rules']} circuit graph={circuit['graph']} rules={circuit['rules']}")
    out = table(rows, decl)
    show(out, decl)
    print("\n  the stream's integrity, not contract rows:")
    for name, ok in integrity:
        print(f"  {'holds' if ok else 'MISS '}: {name}")
    scored = out[out.verdict != "n/a"]
    compared = out[out.vs.notna()]
    n_unsupported = len(decl) - len(scored)
    print(f"\n{model}: {(scored.verdict == 'holds').sum()}/{len(scored)} scored rows hold, "
          f"{n_unsupported} unsupported; at or above the comparison on "
          f"{int(compared.vs.sum())}/{len(compared)}; identity {one}")  # fmt: skip
    parquet = f"{DATA}/scorecard-{model}.parquet"
    out.assign(model=model, identity=one).reset_index().to_parquet(parquet, index=False)
    print(f"{time.perf_counter() - t0:.0f}s")
    integrity_ok = all(ok for _, ok in integrity)
    if log:
        sys.stdout = sys.__stdout__
        log.close()
        files = [model_identity.archived_name(f) for f in (log.name, parquet, *inputs)]
        print(model_identity.bundle(label, files, seeds).relative_to(model_identity.ROOT))
    return 0 if integrity_ok and (scored.verdict == "holds").all() else 1


class Tee:
    """Stdout to the terminal and the run's log at once."""

    def __init__(self, *streams: object) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def rows_only() -> int:
    """The contract's rows and the withheld digest, without a simulation."""
    decl = declared()
    got, want = withheld_digest()
    missing = decl["Missing operation"].fillna("")
    for key, r in decl.iterrows():
        print(f"  {key:26s}{r.Modality:20s}"
              + (f"unsupported: {missing[key]}" if missing[key] else f"{r.Observable}; {r.Comparison}"))
    print(f"\nwithheld set {got} {'intact' if got == want else 'CHANGED, contract declares ' + want}")
    print("Shiu 2024's predictions, called by heldout.score's rules:", heldout.summary(heldout.shiu()))
    return 0 if got == want else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODELS, default="reference")
    ap.add_argument("--seeds", type=int, default=SEEDS, help="whole-brain rows")
    ap.add_argument("--individuals", type=int, default=benchmark.SEEDS, help="the learning stream")
    ap.add_argument("--bundle", metavar="LABEL", help="log to data/LABEL.log and bundle the run")
    ap.add_argument("--rows", action="store_true", help="print the declared rows and stop")
    a = ap.parse_args()
    sys.exit(rows_only() if a.rows else main(a.model, a.seeds, a.individuals, a.bundle))
