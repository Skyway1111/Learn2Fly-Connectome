"""Every synapse from a modulatory sender (dopamine, serotonin, octopamine) by sender, target and
postsynaptic neuropil, from the MaleCNS synapse table (`primary_post`): the anatomy that scopes
modulation to a declared territory by where its synapses land, not by the sender's name."""

# ruff: noqa: T201 - the build report

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

from learn2fly import DATA
from learn2fly.build.build_pn_roi import SYNAPSES
from learn2fly.core import connectome

OUT = f"{DATA}/malecns-v1.0/modulatory-by-roi.parquet"


def main() -> None:
    n = connectome.load().neurons
    mod = pa.array(n.bodyId[n.nt.isin(connectome.MODULATORY)].to_numpy(np.int64))
    traced = pa.array(n.bodyId.to_numpy(np.int64))
    reader = ipc.open_file(SYNAPSES)
    parts = []
    for i in range(reader.num_record_batches):
        b = reader.get_batch(i).select(["body_pre", "body_post", "primary_post"])
        b = b.filter(pc.and_(pc.is_in(b.column("body_pre"), value_set=mod), pc.is_in(b.column("body_post"), value_set=traced)))
        if b.num_rows:
            df = b.to_pandas().astype({"primary_post": str})
            parts.append(df.groupby(["body_pre", "body_post", "primary_post"]).size().rename("n").reset_index())
    out = pd.concat(parts).groupby(["body_pre", "body_post", "primary_post"]).n.sum().reset_index()
    out.to_parquet(OUT)
    top = out.groupby("primary_post").n.sum().sort_values(ascending=False).head(12)
    print(f"{int(out.n.sum())} synapses from {out.body_pre.nunique()} modulatory senders -> {OUT}\n{top.to_string()}")


if __name__ == "__main__":
    main()
