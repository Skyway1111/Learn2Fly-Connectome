"""Mushroom-body synapses with their neuropil, position and gamma compartment, from the feather."""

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
# neuropils it resolves. The gamma lobe's compartments come from `compartments` below.
NEUROPILS = ("CA", "PED", "aL", "a'L", "bL", "b'L", "gL")
ROWS = 3_918_378  # synapses with an endpoint in the mushroom body, 3.2% of the graph's
# The gamma lobe's compartments by the DAN types whose axons tile them (Aso 2014's naming, the
# MaleCNS types): a synapse in gL takes the compartment of the nearest DAN-to-KC synapse.
GAMMA_DANS = {"PAM08": "g4", "PAM07": "g4", "PAM01": "g5", "PAM12": "g3", "PPL103": "g2",
              "PPL101": "g1"}  # fmt: skip
NM_PER_VOXEL = 8.0  # MaleCNS v1.0's voxel, the feather's coordinate unit
COMPARTMENT_UM = 5.0  # a gL synapse farther than this from every DAN-to-KC synapse reads `<none>`
NONE = "<none>"
# The rule's validation bar on MBON05's gL contacts, whose dendrite is gamma4 by type; the
# run reads 0.875 and 0.902, and research/mushroom-body/circuit.md records what replaces it.
MBON05_G4_SHARE = 0.95


def mushroom_body_mask(c: connectome.Connectome) -> np.ndarray:
    n = c.neurons
    return (n["class"].isin(MB_CLASSES) | n.type.isin(MB_TYPES)).to_numpy()


def build(c: connectome.Connectome) -> pd.DataFrame:
    """(pre, post, neuropil, x_post, y_post, z_post, compartment) per MB synapse, graph indices."""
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
            parts.append(pd.DataFrame({
                "pre": pre[hit], "post": post[hit], "neuropil": roi,
                **{f"{a}_post": b.column(f"{a}_post").to_numpy()[hit] for a in "xyz"},
            }))  # fmt: skip
    df = pd.concat(parts, ignore_index=True)
    df["neuropil"] = df.neuropil.str.replace(r"\((L|R)\)$", "", regex=True).astype("category")
    df["pre"], df["post"] = df.pre.astype(np.int32), df.post.astype(np.int32)
    df["compartment"] = compartments(df, c)
    return df


def compartments(df: pd.DataFrame, c: connectome.Connectome) -> pd.Series:
    """Per synapse, the nearest gL DAN-to-KC synapse's compartment (GAMMA_DANS), else NONE."""
    from scipy.spatial import cKDTree  # noqa: PLC0415 - one query

    kc = (c.neurons["class"] == "Kenyon_Cell").to_numpy()
    label = c.neurons.type.map(GAMMA_DANS).to_numpy()[df.pre]
    in_gl = (df.neuropil == "gL").to_numpy()
    ref = in_gl & kc[df.post] & pd.notna(label)
    xyz = df[["x_post", "y_post", "z_post"]].to_numpy(float) * (NM_PER_VOXEL / 1000)  # um
    dist, near = cKDTree(xyz[ref]).query(xyz[in_gl], distance_upper_bound=COMPARTMENT_UM)
    out = np.full(len(df), NONE, object)
    hit = np.isfinite(dist)
    out[np.flatnonzero(in_gl)[hit]] = label[ref][near[hit]]
    return pd.Series(out, dtype="category")


def main() -> int:
    """Nonzero unless the row pin holds and every MB neuropil is named."""
    # The compartment rule's MBON05 share is printed against its bar, never gated on: the
    # bar is a property of the rule, not of the source data (circuit.md).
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
    in_gl = (df.neuropil == "gL").to_numpy()
    extent = df[["x_post", "y_post", "z_post"]][in_gl].agg(np.ptp) * NM_PER_VOXEL / 1000
    dan_label = n.type.map(GAMMA_DANS).to_numpy()[df.pre]
    ref = in_gl & (label[df.post] == "Kenyon_Cell") & pd.notna(dan_label)
    by_compartment = df.compartment[in_gl].value_counts()
    print(f"\ngL spans {', '.join(f'{v:.0f}' for v in extent)} um at {NM_PER_VOXEL:g} nm per "
          f"voxel; {ref.sum():,} DAN-to-KC synapses of {sorted(GAMMA_DANS)} are the compartment "
          f"references; gL synapses by compartment (`{NONE}`: none within {COMPARTMENT_UM:g} "
          "um): " + ", ".join(f"{k} {v:,}" for k, v in by_compartment.items()))  # fmt: skip
    kc_pre = label[df.pre] == "Kenyon_Cell"
    shares = {}
    print("\nKC-to-MBON synapses by compartment (`<none>` outside gL or beyond the references):")
    for mbon in ("MBON05", "MBON21", "MBON29"):
        for cell in np.flatnonzero((n.type == mbon).to_numpy()):
            sel = kc_pre & (df.post.to_numpy() == cell)
            counts = df.compartment[sel].value_counts()
            gl = counts.drop(NONE, errors="ignore")
            share = gl.get("g4", 0) / max(gl.sum(), 1)
            shares[mbon] = min(shares.get(mbon, 1.0), share)
            print(f"  {mbon} {n.somaSide.iloc[cell]} soma, {sel.sum():,} synapses: "
                  + ", ".join(f"{k} {v:,}" for k, v in counts.items() if v)
                  + f"; g4 share of the gL contacts {share:.3f}")  # fmt: skip
    named = set(df.neuropil.cat.categories)
    print(f"\ncompartment rule: MBON05's worst gL g4 share {shares['MBON05']:.3f} against the "
          f"{MBON05_G4_SHARE} committed before the run, so the gL set is MBON05's plastic set "
          "and the g4/g5 split of MBON21 and MBON29 is unresolved (circuit.md)")  # fmt: skip
    ok = len(df) == ROWS and set(NEUROPILS) <= named
    print(f"{time.perf_counter() - t0:.0f}s: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
