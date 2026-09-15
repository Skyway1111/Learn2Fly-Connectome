"""Content identity for benchmark reports, including live rule overrides and derived graphs."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import lif

if TYPE_CHECKING:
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
