"""Content hashes naming a model: its graph, its rule tables and the code, for logs and cache keys."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict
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
