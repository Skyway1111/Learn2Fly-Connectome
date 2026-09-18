"""Mushroom-body synapses with their neuropil, position and gamma compartment, from the feather."""

# ruff: noqa: T201 - the printed counts are the gate

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import ipc

from learn2fly.core import connectome

SOURCE = connectome.D + "syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather"
OUT = connectome.D + "mb-synapses.parquet"
MB_CLASSES = ["Kenyon_Cell", "MBON", "DAN"]
MB_TYPES = ["APL", "DPM"]
# The feather's `primary_post` names the lobes and the calyx, never a compartment: the MB
# neuropils it resolves. The gamma lobe's compartments come from `compartments` below.
NEUROPILS = ("CA", "PED", "aL", "a'L", "bL", "b'L", "gL")
ROWS = 3_918_378  # synapses with an endpoint in the mushroom body, 3.2% of the graph's
# Compartments by the DAN types tiling each neuropil (Aso 2014's names): a synapse takes its
# neuropil's nearest DAN-to-KC synapse's label, one tree per neuropil (circuit.md verifies each).
COMPARTMENT_DANS = {
    "gL": {"PAM08": "g4", "PAM07": "g4", "PAM01": "g5", "PAM12": "g3", "PPL103": "g2",
           "PPL101": "g1"},
    "PED": {"PPL101": "pedc"},
    "aL": {"PAM11": "a1", "PPL105": "a2", "PPL106": "a3"},
    "CRE": {"PAM08": "g4", "PAM07": "g4", "PAM01": "g5"},
}  # fmt: skip
COMPARTMENTS = ("g1", "g2", "g3", "g4", "g5", "pedc", "a1", "a2", "a3")  # the labels above
NM_PER_VOXEL = 8.0  # MaleCNS v1.0's voxel, the feather's coordinate unit
COMPARTMENT_UM = 5.0  # a synapse farther than this from every DAN-to-KC reference reads `<none>`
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
    """Per synapse, its neuropil's nearest DAN-to-KC reference's compartment, else NONE."""
    from scipy.spatial import cKDTree  # noqa: PLC0415 - one query per neuropil

    kc = (c.neurons["class"] == "Kenyon_Cell").to_numpy()
    xyz = df[["x_post", "y_post", "z_post"]].to_numpy(float) * (NM_PER_VOXEL / 1000)  # um
    neuropil = df.neuropil.to_numpy()
    out = np.full(len(df), NONE, object)
    for name, by_type in COMPARTMENT_DANS.items():
        label = c.neurons.type.map(by_type).to_numpy()[df.pre]
        inside = neuropil == name
        ref = inside & kc[df.post] & pd.notna(label)
        dist, near = cKDTree(xyz[ref]).query(xyz[inside], distance_upper_bound=COMPARTMENT_UM)
        hit = np.isfinite(dist)
        out[np.flatnonzero(inside)[hit]] = label[ref][near[hit]]
    return pd.Series(out, dtype="category")


def main() -> int:
    """Nonzero unless the row pin holds and every MB neuropil is named."""
    # The compartment rule's MBON05 share is printed against its bar, never gated on: the
    # bar is a property of the rule, not of the source data (circuit.md).
    t0 = time.perf_counter()
    c = connectome.load()
    df = build(c)
    if Path(OUT).exists():
        old = pd.read_parquet(OUT, columns=["pre", "post", "neuropil", "compartment"])
        gl = df.neuropil == "gL"
        pd.testing.assert_frame_equal(df.loc[gl, ["pre", "post"]], old.loc[gl, ["pre", "post"]])
        assert np.array_equal(df.compartment[gl].to_numpy(), old.compartment[gl].to_numpy())
        print(f"gL labels bit-identical on {gl.sum():,} synapses")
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
    print("\nCOMPARTMENT_DANS, each entry against the DAN type's top MBONs in its neuropil:")
    for name, by_type in COMPARTMENT_DANS.items():
        for dan_type, comp in by_type.items():
            sel = pair[(pair.dan == dan_type) & (pair.neuropil == name)].mbon.value_counts()
            print(f"  {name} {dan_type} -> {comp}: "
                  + ", ".join(f"{k} {v:,}" for k, v in sel.head(2).items()))  # fmt: skip
    for name, by_type in COMPARTMENT_DANS.items():
        inside = (df.neuropil == name).to_numpy()
        extent = df[["x_post", "y_post", "z_post"]][inside].agg(np.ptp) * NM_PER_VOXEL / 1000
        dan_label = n.type.map(by_type).to_numpy()[df.pre]
        ref = inside & (label[df.post] == "Kenyon_Cell") & pd.notna(dan_label)
        by_compartment = df.compartment[inside].value_counts()
        print(f"\n{name} spans {', '.join(f'{v:.0f}' for v in extent)} um at {NM_PER_VOXEL:g} nm "
              f"per voxel; {ref.sum():,} DAN-to-KC synapses of {sorted(by_type)} are its "
              f"references; its synapses by compartment (`{NONE}`: none within "
              f"{COMPARTMENT_UM:g} um): "
              + ", ".join(f"{k} {v:,}" for k, v in by_compartment.items() if v))  # fmt: skip
    kc_pre = label[df.pre] == "Kenyon_Cell"
    shares = {}
    mbon05_gl = []
    print("\nKC-to-MBON synapses by compartment (`<none>` outside the tiled neuropils or beyond "
          "the references):")  # fmt: skip
    for mbon in ("MBON05", "MBON21", "MBON29"):
        for cell in np.flatnonzero((n.type == mbon).to_numpy()):
            sel = kc_pre & (df.post.to_numpy() == cell)
            counts = df.compartment[sel].value_counts()
            gl = df.compartment[sel & (df.neuropil == "gL")].value_counts()
            share = gl.get("g4", 0) / max(gl.sum(), 1)
            shares[mbon] = min(shares.get(mbon, 1.0), share)
            print(f"  {mbon} {n.somaSide.iloc[cell]} soma, {sel.sum():,} synapses: "
                  + ", ".join(f"{k} {v:,}" for k, v in counts.items() if v)
                  + f"; g4 share of the gL contacts {share:.3f}")  # fmt: skip
            cre = df.compartment[sel & (df.neuropil == "CRE")].value_counts()
            print(
                "    CRE: "
                + ", ".join(f"{k} {v:,}" for k, v in cre.items() if v)
                + f"; whole-cell g4 share {counts.get('g4', 0) / max(sel.sum(), 1):.3f}"
            )
            if mbon == "MBON05":
                mbon05_gl.append(gl.get("g4", 0))
    assert 12213 in mbon05_gl  # the right-input cell has its soma on the left
    print("MBON05's selected gL g4 count 12,213 reproduced")
    named = set(df.neuropil.cat.categories)
    print(f"\ncompartment rule: MBON05's worst gL g4 share {shares['MBON05']:.3f} against the "
          f"{MBON05_G4_SHARE} committed before the run, so the gL set is MBON05's plastic set "
          "and the g4/g5 split of MBON21 and MBON29 is unresolved (circuit.md)")  # fmt: skip
    ok = len(df) == ROWS and set(NEUROPILS) <= named
    print(f"{time.perf_counter() - t0:.0f}s: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
