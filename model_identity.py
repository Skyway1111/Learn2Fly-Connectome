"""Content identity for benchmark reports, including live rule overrides and derived graphs."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import lif

if TYPE_CHECKING:
    from collections.abc import Sequence

    from connectome import Connectome

ROOT = Path(__file__).resolve().parent


def _canonical(value: object) -> object:
    if isinstance(value, dict):
        return sorted((repr(k), _canonical(v)) for k, v in value.items())
    if isinstance(value, set):
        return sorted(map(repr, value))
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        return a.dtype.str, a.shape, hashlib.blake2b(a.view(np.uint8), digest_size=8).hexdigest()
    return value


def digest(value: object) -> str:
    """Sixteen hex digits naming `value`'s content, dict order and numpy bytes included."""
    return hashlib.blake2b(repr(_canonical(value)).encode(), digest_size=8).hexdigest()


def identity(c: Connectome, p: lif.Params, *, settings: object = None) -> dict[str, str]:
    """Revision and content hashes of source, graph metadata, and declared and resolved rules."""
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "*.py", "gpu"],
        cwd=ROOT,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode
    files = sorted(
        [
            *ROOT.glob("*.py"),
            *ROOT.joinpath("gpu").glob("*.cu"),
            *ROOT.joinpath("gpu").glob("*.h"),
            *ROOT.joinpath("gpu").glob("*.cpp"),
        ]
    )
    code = digest(
        {str(f.relative_to(ROOT)): hashlib.blake2b(f.read_bytes()).hexdigest() for f in files}
    )
    graph = digest(
        (
            c.key,
            tuple(c.neurons.columns),
            pd.util.hash_pandas_object(c.neurons, index=False).to_numpy(),
            c.in_synapses,
            c.modulatory,
        )
    )
    tables = {
        k: v
        for k, v in vars(lif).items()
        if k.isupper() and not k.startswith("_") and k != "OPERATING"
    }
    rules = digest((asdict(p), tables, lif.rules(c, p), lif.spontaneous(c), settings))
    return {
        "revision": revision + ("+dirty" if dirty else ""),
        "code": code,
        "graph": graph,
        "rules": rules,
    }


def print_identity(c: Connectome, p: lif.Params, *, settings: object = None) -> None:
    fields = identity(c, p, settings=settings)
    print("model: " + " ".join(f"{k}={v}" for k, v in fields.items()))  # noqa: T201 - the identity line


BUNDLES = ROOT / "research" / "assets" / "bundles"
PACKAGES = ("numpy", "numba", "pandas", "torch", "brian2")


def bundle(label: str, paths: Sequence[str | Path], seeds: int | None = None) -> Path:
    """A headline result's manifest: file digests, the log's identity lines, the environment."""
    # The files stay under the ignored `data/` and the manifest is versioned, so the result is
    # reconstructible and a later file is caught by `check` (evidence.md "Identity").
    files = {str(Path(p).as_posix()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
             for p in paths}  # fmt: skip
    lines = sorted({
        line.strip()
        for p in paths if str(p).endswith(".log")
        for line in Path(p).read_text(errors="replace").splitlines()
        if line.startswith(("model: ", "rule: "))
    })  # fmt: skip
    environment = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in PACKAGES:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            environment[name] = importlib.metadata.version(name)
    manifest = {
        "label": label,
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "seeds": seeds,
        "files": files,
        "identity": lines,
        "environment": environment,
    }
    BUNDLES.mkdir(parents=True, exist_ok=True)
    out = BUNDLES / f"{label}.json"
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    return out


def check(label: str) -> list[str]:
    """The bundle's files whose digest differs or which are missing; empty means intact."""
    manifest = json.loads((BUNDLES / f"{label}.json").read_text())
    bad = []
    for path, digest in manifest["files"].items():
        file = ROOT / path
        if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            bad.append(path)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="bundle a headline result, or check one")
    ap.add_argument("--bundle", metavar="LABEL", help="write research/assets/bundles/LABEL.json")
    ap.add_argument("--check", metavar="LABEL", help="recompute LABEL's digests")
    ap.add_argument("--seeds", type=int, help="the seeds the result ran at, recorded as such")
    ap.add_argument("paths", nargs="*", help="the logs and tables under data/ the result rests on")
    args = ap.parse_args()
    if args.bundle:
        if not args.paths:
            ap.error("--bundle needs the result's files")
        written = bundle(args.bundle, args.paths, args.seeds)
        report = f"{written.relative_to(ROOT).as_posix()}: {len(args.paths)} files"
        print(report)  # noqa: T201 - the CLI's report
    if args.check:
        bad = check(args.check)
        state = "intact" if not bad else "changed or missing " + ", ".join(bad)
        print(f"{args.check}: {state}")  # noqa: T201 - the CLI's report
        raise SystemExit(1 if bad else 0)
