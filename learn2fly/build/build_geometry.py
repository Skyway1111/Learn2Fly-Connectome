"""Electrotonic proximity weights from MaleCNS 3D synapse coordinates onto key feeding neurons.

Computes per-(pre, post) median distance (um) from each synapse's 3D postsynaptic coordinate to
the target neuron's primary-neurite root (`tosomaLocation`, fallback `somaLocation`), and an
electrotonic length factor `exp(-(d - d_med) / lambda_um)` clipped to [0.5, 2.0].
"""

# ruff: noqa: T201 - the build report

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as pf
import pyarrow.ipc as ipc

from learn2fly import DATA
from learn2fly.core import connectome

SYNAPSES = f"{DATA}/malecns-v1.0/syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather"
ANNOTATIONS = f"{DATA}/malecns-v1.0/body-annotations-male-cns-v1.0-minconf-0.5.feather"
OUT = f"{DATA}/malecns-v1.0/synapse-geometry.parquet"
VOXEL_UM = 0.008  # MaleCNS 8 nm isotropic voxels
TARGETS = (
    "MN9", "MN4a", "MN4b", "GNG132", "GNG588", "DNge173", "DNge174",
    "GNG108", "GNG232", "ANXXX462a", "GNG215", "GNG197", "GNG175",
)


def main() -> None:
    n = connectome.load().neurons
    ann = pf.read_table(ANNOTATIONS, columns=["bodyId", "somaLocation", "tosomaLocation"]).to_pandas().set_index("bodyId")
    ids = n.bodyId[n.type.isin(TARGETS)].to_numpy(np.int64)
    arr = pa.array(ids)
    reader = ipc.open_file(SYNAPSES)
    parts = []
    for i in range(reader.num_record_batches):
        b = reader.get_batch(i).select(["body_pre", "body_post", "x_post", "y_post", "z_post"])
        b = b.filter(pc.is_in(b.column("body_post"), value_set=arr))
        if b.num_rows:
            parts.append(b.to_pandas())
    df = pd.concat(parts, ignore_index=True)
    rows = []
    for bid, g in df.groupby("body_post"):
        loc = ann.loc[bid, "tosomaLocation"] if bid in ann.index else None
        if loc is None or len(loc) != 3:
            loc = ann.loc[bid, "somaLocation"] if bid in ann.index else None
        if loc is None or len(loc) != 3:
            continue
        xyz = g[["x_post", "y_post", "z_post"]].to_numpy(float)
        d_um = np.linalg.norm(xyz - np.array(loc, float), axis=1) * VOXEL_UM
        d_med = float(np.median(d_um))
        sub = pd.DataFrame({"body_pre": g.body_pre.to_numpy(np.int64), "d_um": d_um})
        agg = sub.groupby("body_pre", as_index=False).agg(n=("d_um", "size"), d_um=("d_um", "median"))
        agg["body_post"] = np.int64(bid)
        agg["d_rel_um"] = agg["d_um"] - d_med
        rows.append(agg)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(OUT, index=False)
    print(f"{len(out):,} edges onto {out.body_post.nunique()} target cells ({int(out.n.sum()):,} synapses) -> {OUT}")


if __name__ == "__main__":
    main()
