"""Part B's tier-2 matrix: f32 record and probe hashes per workload, bit for bit against a reference."""

# Widths, windows, the whole brain, a capped grid, continued launches, and a 300-run fork under
# a cue, wider than the CTA's threads (gpu-findings.md). The reference is this matrix run from a
# worktree at the kernel compared against: `python -m learn2fly.validation.gpu_matrix TAG
# [--against REF]`, about 6 min.

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import connectome, gpu, lif, session
from learn2fly.learning import benchmark, learning, loop
from learn2fly.olfaction import operating
from learn2fly.validation import gpu_probe, reflexes

if TYPE_CHECKING:
    from collections.abc import Callable


def matrix(tag: str, against: str | None) -> int:
    """Every workload hashed and written to data/; compared against a reference when named."""
    c, p, got = connectome.load(), reflexes.PARAMS, {}

    def digest(runs: list, label: str) -> None:
        h, probes = hashlib.sha256(), []
        for s in runs:
            h.update(np.ascontiguousarray(s.t_ms).tobytes())
            h.update(np.ascontiguousarray(s.neuron).tobytes())
            h.update(bytes([s.censored]))
            for x in (s.v, s.g):
                if x is not None:
                    h.update(np.ascontiguousarray(x).tobytes())
                    probes.append(float(np.nansum(x)))
        got[label] = {"hash": h.hexdigest()[:16], "spikes": int(sum(s.neuron.size for s in runs)),
                      "probes": probes}  # fmt: skip
        print(f"{label:48s} {got[label]['hash']} {got[label]['spikes']:>9} spikes", flush=True)

    whole(c, p, digest)
    circuit(c, p, digest)
    Path(f"data/gpu-matrix-{tag}.json").write_text(json.dumps(got, indent=1) + "\n")
    if against is None:
        return 0
    ref, bad = json.loads(Path(f"data/gpu-matrix-{against}.json").read_text()), 0
    for k, v in got.items():
        if k in ref:
            same = ref[k]["hash"] == v["hash"] and ref[k]["probes"] == v["probes"]
            bad += not same
            print(f"{k:48s} {'identical' if same else 'DIFFER'} against {against}")
    return 1 if bad else 0


def whole(c: connectome.Connectome, p: lif.Params, digest: Callable) -> None:
    """The whole brain at rest and under sugar at 1 and 8 brains, each with a continued launch."""

    sugar = [lif.Stimulus(c.select(reflexes.SUGAR), 100.0, 0.0, 1000.0)]
    probe = [int(c.select(["APL"])[0]), int(reflexes.relays(c)["relay_exc_hz"][0])]
    for label, stims in (("rest", []), ("sugar", sugar)):
        for b in (1, 8):
            brain = session.Session(c, p, range(b))
            digest(brain.run(1000.0, stims, probe=probe), f"whole brain {label} B={b}")
            digest(brain.run(500.0, stims, probe=probe), f"whole brain {label} B={b}, continued")


def circuit(c: connectome.Connectome, p: lif.Params, digest: Callable) -> None:
    """The circuit at four widths, two launch windows, a capped grid, and a 300-run fork under a cue."""
    with loop.hige_preparation():
        circ = gpu_probe.benchmark_circuit(c)
        run_circ = circ._replace(sub=loop.apl_graph(circ.sub, loop.APL_AT))
        comp = learning.comps(c, run_circ)
        probe = [int(v) for v in list(run_circ.outputs.values())[:2]]
        probe.append(int(run_circ.sub.select(["APL"])[0]))
        with operating.routes(loop.level_table(benchmark.REST_LEVEL)):
            stims = learning.tonic_stimuli(comp, run_circ.sub.n, 2000.0, [])
            for b in (1, 12, 24, 33):
                brain = session.Session(run_circ.sub, p, range(b))
                digest(brain.run(2000.0, stims, probe=probe), f"circuit B={b}")
            for launch_ms, name in ((1.0, "1.0 ms launches"), (61.3, "mid-block launches")):
                brain = session.Session(run_circ.sub, p, range(12))
                brain.run(2000.0, stims, probe=probe, launch_ms=launch_ms)
                digest(brain.run(200.0, stims, probe=probe, launch_ms=launch_ms),
                       f"circuit B=12, {name}")  # fmt: skip
            os.environ["L2F_GRID"] = "42"
            brain = session.Session(run_circ.sub, p, range(12))
            digest(brain.run(2000.0, stims, probe=probe), "circuit B=12, grid 42")
            os.environ.pop("L2F_GRID")
            head = learning.stimuli(learning.cue_cells(circ), circ.dans, learning.RECORD, 300.0,
                                    None, p)  # fmt: skip
            cued = learning.tonic_stimuli(comp, run_circ.sub.n, 600.0, head)
            brain = session.Session(run_circ.sub, p, range(12))
            brain.run(600.0, stims)
            digest(brain.fork(25).run(600.0, [cued] * 25, probe=probe), "circuit B=300 fork, cued")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag", help="the matrix's name under data/")
    ap.add_argument("--against", metavar="TAG", help="the reference matrix to compare with")
    args = ap.parse_args()
    if not gpu.available():
        print("no CUDA device or toolkit: the matrix needs the GPU")
        return 1
    return matrix(args.tag, args.against)


if __name__ == "__main__":
    sys.exit(main())
