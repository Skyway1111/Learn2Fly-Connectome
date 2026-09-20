"""19A's candidate arm on the network under per-KC threshold offsets (or none).

`python net.py <tag> [level]`: tag `none` runs the declared code; any other tag loads
offsets_<tag>.npy and codes_<tag>.pkl. Without a level, the level is re-solved at the rule's
rest on Hige's development bar exactly as benchmark.level_block does.
"""
import pickle
import sys
import time
from pathlib import Path

REPO = r"C:\Users\skywa\Desktop\claude-code\Learn2Fly"
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from learn2fly.core import connectome, gpu, lif  # noqa: E402
from learn2fly.learning import benchmark as bm, conditioning, learning, loop, plasticity  # noqa: E402
from learn2fly.mushroom_body import kenyon  # noqa: E402
from learn2fly.validation import reflexes  # noqa: E402

TMP = Path(r"C:\Users\skywa\AppData\Local\Temp\l2f-review")
tag = sys.argv[1]
fixed = float(sys.argv[2]) if len(sys.argv) > 2 else None
assert gpu.available()
t0 = time.perf_counter()
c = connectome.load()
p = reflexes.PARAMS
sub, _, _ = kenyon.mushroom_body(c)
with loop.hige_preparation():
    circ = conditioning.circuit(c, outputs=tuple(bm.READOUT), dans=bm.OUTCOMES["reward"], sub=sub)
    g = circ.sub
    kc = np.concatenate(list(kenyon.kcs(g).values()))
    off = np.zeros(kc.size) if tag == "none" else np.load(TMP / f"offsets_{tag}.npy")
    plain = lif.rules
    patched = {"calls": 0}

    def rules(cc, pp):  # noqa: ANN001, ANN202
        r = plain(cc, pp)
        if cc.n == g.n and off.any():  # derived graphs (APL weight, receptor route) keep n
            patched["calls"] += 1
            r = dict(r)
            v = r["v_th"].copy()
            v[kc] += off
            r["v_th"] = v
        return r

    lif.rules = rules
    named = kenyon.glomeruli(c)
    if fixed is None:
        want = loop.targets()
        hige = conditioning.circuit(c, sub=g, **learning.HIGE)
        run_circ = hige._replace(sub=loop.apl_graph(hige.sub, loop.APL_AT))
        panel, cue = loop.DEVELOPMENT
        column = f"{loop.PIPETTE[panel]} at {loop.HOLDS[0]:g}"
        target = float(want.loc[loop.DEVELOPMENT, "value"])
        grid = pd.concat([bm.hige_at_rest(c, run_circ, p, 6, named, lv) for lv in bm.LEVEL_GRID])
        level = loop.solve(grid[grid.cue == cue], target, column)
        print(f"[{tag}] level grid {bm.LEVEL_GRID}: "
              f"{grid[grid.cue == cue].groupby('level')[column].mean().round(1).to_dict()} pC; "
              f"solved {level:.4f} against Hige's {target:.1f} pC; {time.perf_counter() - t0:.0f}s")
    else:
        level = fixed
    code = bm.codes(g, p) if tag == "none" else pickle.load(open(TMP / f"codes_{tag}.pkl", "rb"))["code"]
    arm = bm.Arm("candidate", level, plasticity.RULE, bm.BOTH)
    rows, reads, naive, dans = bm.network(c, circ, p, bm.SEEDS, arm, code, named, {})
    load, novel, _ = bm.draw()
    s = bm.summary(reads, load, novel).assign(tag=tag, level=level)
    s.to_parquet(TMP / f"summary_{tag}.parquet")
    reads.to_parquet(TMP / f"reads_{tag}.parquet")
    print(f"[{tag}] level {level:.4f}; offsets applied in {patched['calls']} rule tables; "
          f"failed bounds {sum(not ok for _, ok in rows)} of {len(rows)}; "
          f"wall {time.perf_counter() - t0:.0f}s")
    print(s[["metric", "value", "lo", "hi"]].to_string(index=False, float_format="%.3f"))
