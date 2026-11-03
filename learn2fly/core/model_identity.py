"""Content identity for benchmark reports, including live rule overrides and derived graphs."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import lif

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

ROOT = Path(__file__).resolve().parents[2]
ROOT_POSIX = ROOT.as_posix() + "/"
SOURCE = ROOT / "learn2fly"
SUFFIXES = {".py", ".cu", ".cuh", ".h", ".cpp"}


def _canonical(value: object) -> object:
    if isinstance(value, str) and value.startswith(ROOT_POSIX):  # a checkout moves no identity
        return value[len(ROOT_POSIX):]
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
        ["git", "diff", "--quiet", "HEAD", "--", "learn2fly"],
        cwd=ROOT,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode
    files = sorted(f for f in SOURCE.rglob("*") if f.suffix in SUFFIXES)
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
ARCHIVE_MAX = 1 << 18  # bytes: a file at most this large is copied beside its manifest


def _digest(file: Path) -> str | None:
    return hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else None


def archived_name(path: str | Path) -> str:
    """Where a file lives under its bundle: its repository path, or its name from elsewhere."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def archive(label: str, paths: Sequence[str | Path]) -> dict[str, str]:
    """Copy each file at most ARCHIVE_MAX into the bundle's directory; the copies by source."""
    # A digest verifies a file someone has and reconstructs nothing, and `data/` is ignored, so
    # the small logs and tables ride with the manifest (research-review-2026-09-17.md).
    out = {}
    for p in paths:
        if Path(p).stat().st_size <= ARCHIVE_MAX:
            dst = BUNDLES / label / archived_name(p)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            out[str(Path(p).as_posix())] = archived_name(p)
    return out


def dirty_patch() -> str:
    """The sources' change since HEAD, the same set `identity` calls dirty."""
    return subprocess.run(["git", "diff", "HEAD", "--", "learn2fly"], cwd=ROOT,
                          capture_output=True, text=True, check=False).stdout  # fmt: skip


def bundle(label: str, paths: Sequence[str | Path], seeds: int | None = None) -> Path:
    """A headline result's manifest: file digests, the log's identity lines, the environment,
    the small files copied beside it, and the working tree's patch when the sources were dirty."""
    # The files stay under the ignored `data/`, the manifest and the copies are versioned, so
    # the result is reconstructible and a later file is caught by `check` (evidence.md "Identity").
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
        "archived": archive(label, paths),
    }
    patch = dirty_patch()
    if patch:
        (BUNDLES / label).mkdir(parents=True, exist_ok=True)
        (BUNDLES / label / "dirty.patch").write_bytes(patch.encode())
        manifest["dirty_patch"] = hashlib.sha256(patch.encode()).hexdigest()
    BUNDLES.mkdir(parents=True, exist_ok=True)
    out = BUNDLES / f"{label}.json"
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    return out


def retro_archive(label: str) -> tuple[dict[str, str], list[str]]:
    """Archive an existing bundle's files that still match their digests; the stale ones named."""
    out = BUNDLES / f"{label}.json"
    manifest = json.loads(out.read_text())
    intact = [p for p, digest in manifest["files"].items() if _digest(ROOT / p) == digest]
    manifest["archived"] = archive(label, intact)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest["archived"], [p for p in manifest["files"] if p not in intact]


def check(label: str) -> list[str]:
    """The bundle's files and archived copies whose digest differs or which are missing."""
    manifest = json.loads((BUNDLES / f"{label}.json").read_text())
    bad = []
    for path, digest in manifest["files"].items():
        if _digest(ROOT / path) != digest:
            bad.append(path)
        copy = manifest.get("archived", {}).get(path)
        if copy is not None and _digest(BUNDLES / label / copy) != digest:
            bad.append(f"{label}/{copy}")
    patch = manifest.get("dirty_patch")
    if patch and _digest(BUNDLES / label / "dirty.patch") != patch:
        bad.append(f"{label}/dirty.patch")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="bundle a headline result, or check one")
    ap.add_argument("--bundle", metavar="LABEL", help="write research/assets/bundles/LABEL.json")
    ap.add_argument("--check", metavar="LABEL", help="recompute LABEL's digests")
    ap.add_argument("--archive", metavar="LABEL", help="copy LABEL's intact files beside it")
    ap.add_argument("--seeds", type=int, help="the seeds the result ran at, recorded as such")
    ap.add_argument("paths", nargs="*", help="the logs and tables under data/ the result rests on")
    args = ap.parse_args()
    if args.bundle:
        if not args.paths:
            ap.error("--bundle needs the result's files")
        written = bundle(args.bundle, args.paths, args.seeds)
        report = f"{written.relative_to(ROOT).as_posix()}: {len(args.paths)} files"
        print(report)  # noqa: T201 - the CLI's report
    if args.archive:
        kept, stale = retro_archive(args.archive)
        state = f"archived {len(kept)}" + (f", stale {', '.join(stale)}" if stale else "")
        print(f"{args.archive}: {state}")  # noqa: T201 - the CLI's report
    if args.check:
        bad = check(args.check)
        state = "intact" if not bad else "changed or missing " + ", ".join(bad)
        print(f"{args.check}: {state}")  # noqa: T201 - the CLI's report
        raise SystemExit(1 if bad else 0)
