"""Per-KC threshold offsets toward one response probability (homeostatic set point).

`calib`: one pass on the calibration ensemble (disjoint from 19A's bank), update the offsets.
`eval`: 19A's code block under the offsets, pickled like codes_at.py.
"""
import json
import pickle
import sys
import time
from pathlib import Path

REPO = r"C:\Users\skywa\Desktop\claude-code\Learn2Fly"
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402

from learn2fly.core import connectome, gpu, lif  # noqa: E402
from learn2fly.learning import benchmark as bm, conditioning, loop  # noqa: E402
from learn2fly.mushroom_body import kenyon, representation  # noqa: E402
from learn2fly.validation import reflexes  # noqa: E402

TMP = Path(r"C:\Users\skywa\AppData\Local\Temp\l2f-review")
mode, tag = sys.argv[1], sys.argv[2]
TARGET = float(sys.argv[3]) if len(sys.argv) > 3 else 0.06
ETA, LO, HI = 20.0, -15.0, 40.0  # mV per unit of response probability; offset bounds, mV
OFF = TMP / f"offsets_{tag}.npy"
assert gpu.available()
t0 = time.perf_counter()
c = connectome.load()
p = reflexes.PARAMS
sub, _, _ = kenyon.mushroom_body(c)
with loop.hige_preparation():
    circ = conditioning.circuit(c, outputs=tuple(bm.READOUT), dans=bm.OUTCOMES["reward"], sub=sub)
    g = circ.sub
    classes = {k: np.asarray(v) for k, v in kenyon.kcs(g).items()}
    kc = np.concatenate(list(classes.values()))
    cls = np.concatenate([[k] * len(v) for k, v in classes.items()])
    off = np.load(OFF) if OFF.exists() else np.zeros(kc.size)
    plain = lif.rules

    def rules(cc, pp):  # noqa: ANN001, ANN202
        r = plain(cc, pp)
        if cc is g:
            r = dict(r)
            v = r["v_th"].copy()
            v[kc] += off
            r["v_th"] = v
        return r

    lif.rules = rules
    turner = representation.protocol("turner")
    if mode == "calib":
        labels = tuple(json.load(open(TMP / "ensemble.json")))
        got = representation.run_bank(g, p, labels, 2, "independent", turner)
        base = lif.baseline_ms(g, p)
        resp = np.mean([representation.responded(got[x, s], kc, base)
                        for x in labels for s in range(2)], 0)
        np.save(TMP / f"resp_{tag}.npy", resp)
        new = np.clip(off + ETA * (resp - TARGET), LO, HI)
        np.save(OFF, new)
        per = {k: round(float(resp[cls == k].mean()), 4) for k in classes}
        print(f"pass: {time.perf_counter() - t0:.0f}s; response per trial mean {resp.mean():.4f} "
              f"(target {TARGET}), by class {per}; KCs never responding {np.mean(resp == 0):.3f}, "
              f"above 0.25 {np.mean(resp > 0.25):.3f}; mean |err| {np.abs(resp - TARGET).mean():.4f}"
              f"; offsets now mean {new.mean():+.2f} SD {new.std():.2f} mV, "
              f"at the bounds {np.mean((new <= LO) | (new >= HI)):.3f}")
    else:
        code = bm.codes(g, p)
        load, novel, _ = bm.draw()
        keys = [bm.A, bm.LURE, bm.B, *load, *novel]
        table = bm.population(circ, code, keys)
        chance = {t: bm.shared(circ, code.cells[bm.A], kc, t) for t in bm.READOUT}
        pickle.dump({"v": tag, "code": code, "classes": classes, "table": table,
                     "chance": chance}, open(TMP / f"codes_{tag}.pkl", "wb"))
        print(f"eval {time.perf_counter() - t0:.0f}s; chance {chance}")
        print(table[["cue", "called", "called_share", "MBON05 share with A",
                     "MBON11 share with A"]].to_string(index=False, float_format="%.3f"))
