"""The mushroom body's synapses with their neuropil, from the traced-only synapse feather."""

# ruff: noqa: T201 - the printed counts are the gate

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import ipc

import connectome

SOURCE = connectome.D + "syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather"
OUT = connectome.D + "mb-synapses.parquet"
MB_CLASSES = ["Kenyon_Cell", "MBON", "DAN"]
MB_TYPES = ["APL", "DPM"]
# The feather's `primary_post` names the lobes and the calyx, never a compartment: the MB
# neuropils it resolves. A KC-to-MBON compartment is read from the MBON type instead (10b).
NEUROPILS = ("CA", "PED", "aL", "a'L", "bL", "b'L", "gL")
ROWS = 3_918_378  # synapses with an endpoint in the mushroom body, 3.2% of the graph's


def mushroom_body_mask(c: connectome.Connectome) -> np.ndarray:
    n = c.neurons
    return (n["class"].isin(MB_CLASSES) | n.type.isin(MB_TYPES)).to_numpy()


def build(c: connectome.Connectome) -> pd.DataFrame:
    """(pre, post, neuropil) per synapse with an endpoint in the mushroom body, graph indices."""
    body = pd.Index(c.neurons.bodyId)
    keep_body = np.zeros(c.n, bool)
    keep_body[mushroom_body_mask(c)] = True
    reader = ipc.open_file(SOURCE)
    parts = []
    for k in range(reader.num_record_batches):
        b = reader.get_batch(k)
        pre = body.get_indexer(b.column("body_pre").to_numpy())
        post = body.get_indexer(b.column("body_post").to_numpy())
        hit = (keep_body[pre] | keep_body[post]) & (pre >= 0) & (post >= 0)
        if hit.any():
            roi = b.column("primary_post").to_pandas().astype(str).to_numpy()[hit]
            parts.append(pd.DataFrame({"pre": pre[hit], "post": post[hit], "neuropil": roi}))
    df = pd.concat(parts, ignore_index=True)
    df["neuropil"] = df.neuropil.str.replace(r"\((L|R)\)$", "", regex=True).astype("category")
    df["pre"], df["post"] = df.pre.astype(np.int32), df.post.astype(np.int32)
    return df


def main() -> int:
    """Nonzero unless the kept synapse count matches the pin and every MB neuropil is named."""
    t0 = time.perf_counter()
    c = connectome.load()
    df = build(c)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    n = c.neurons
    label = n["class"].fillna("").to_numpy()
    label[n.type.isin(MB_TYPES).to_numpy()] = n.type[n.type.isin(MB_TYPES)]
    inside = pd.DataFrame({
        "pre": label[df.pre], "post": label[df.post], "neuropil": df.neuropil,
    })  # fmt: skip
    print(f"{len(df):,} synapses with an endpoint in the mushroom body ({ROWS:,} pinned) -> {OUT}")
    print("\nby neuropil:")
    print(df.neuropil.value_counts().to_string())

    def by_neuropil(pre: str, post: str) -> str:
        sel = inside[(inside.pre == pre) & (inside.post == post)]
        return ", ".join(f"{k} {v:,}" for k, v in sel.neuropil.value_counts().items() if v)

    kc = by_neuropil("Kenyon_Cell", "Kenyon_Cell")
    print(f"\nKC-to-KC synapses by neuropil (9a's calyx split): {kc}")
    print(f"KC-to-APL synapses by neuropil (15c): {by_neuropil('Kenyon_Cell', 'APL')}")
    print(f"APL-to-KC synapses by neuropil (15c): {by_neuropil('APL', 'Kenyon_Cell')}")
    dan = df[(label[df.pre] == "DAN") & (label[df.post] == "MBON")]
    pair = pd.DataFrame({
        "dan": n.type.to_numpy()[dan.pre], "mbon": n.type.to_numpy()[dan.post],
        "neuropil": dan.neuropil.astype(str),
    })  # fmt: skip
    top = pair.value_counts().head(12)
    print("\nDAN-to-MBON synapses by type pair and neuropil (10b's compartment check), the top 12:")
    print(top.to_string())
    named = set(df.neuropil.cat.categories)
    ok = len(df) == ROWS and set(NEUROPILS) <= named
    print(f"\n{time.perf_counter() - t0:.0f}s: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
