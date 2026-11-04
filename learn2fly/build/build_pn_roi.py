"""Every synapse onto an antennal-lobe PN by sender, PN and postsynaptic neuropil, from the MaleCNS
synapse table (`primary_post`): the anatomy that tells a PN's dendritic inputs from its axonal ones."""

# ruff: noqa: T201 - the build report

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

from learn2fly import DATA
from learn2fly.core import connectome

SYNAPSES = f"{DATA}/malecns-v1.0/syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather"
OUT = f"{DATA}/malecns-v1.0/pn-inputs-by-roi.parquet"


def main() -> None:
    n = connectome.load().neurons
    pn = pa.array(n.bodyId[n["class"] == "ALPN"].to_numpy(np.int64))
    reader = ipc.open_file(SYNAPSES)
    parts = []
    for i in range(reader.num_record_batches):
        b = reader.get_batch(i).select(["body_pre", "body_post", "primary_post"])
        b = b.filter(pc.is_in(b.column("body_post"), value_set=pn))
        if b.num_rows:
            df = b.to_pandas().astype({"primary_post": str})
            parts.append(df.groupby(["body_pre", "body_post", "primary_post"]).size().rename("n").reset_index())
    out = pd.concat(parts).groupby(["body_pre", "body_post", "primary_post"]).n.sum().reset_index()
    out.to_parquet(OUT)
    in_al = out.primary_post.str.startswith("AL")
    print(f"{int(out.n.sum())} synapses onto {out.body_post.nunique()} PNs, {int(out.n[in_al].sum())} in the "
          f"antennal lobe -> {OUT}")


if __name__ == "__main__":
    main()
