import numpy as np
import pandas as pd

from learn2fly.mushroom_body import kenyon, representation, setpoint

# A counterfactual observation model, not an alias correction or adopted input change.
whole_osn = {"Or35a": "ac3B", "Or47a": "ab5B", "Or85a": "ab2B"}
rows, vectors = [], []
with setpoint.frontend():
    dilution = representation.protocol("turner")
    for group, labels in (("ensemble", setpoint.ensemble().name), ("bank", representation.BANK)):
        for label in labels:
            raw = kenyon.odour_receptors(label, dilution)
            receptors = raw.reindex(kenyon.OLSEN_RECEPTORS)
            borrowed = receptors.copy()
            donors = []
            for receptor, osn in whole_osn.items():
                if pd.isna(receptors[receptor]) and pd.notna(raw[osn]):
                    borrowed[receptor] = raw[osn]
                    donors.append(f"{receptor}<-{osn}")
            sums = [float(x.fillna(kenyon.receptor_rest()).sum()) for x in (receptors, borrowed)]
            local = kenyon._by_glomerulus(raw).fillna(kenyon._by_glomerulus(kenyon.receptor_rest()))
            imputed_first = kenyon._by_glomerulus(raw.fillna(kenyon.receptor_rest()))
            local = local.drop("?", errors="ignore")
            imputed_first = imputed_first.reindex(local.index)
            pn, alternative = [kenyon.pn_rate(local.to_numpy(), r) for r in (receptors, borrowed)]
            rows.append({"group": group, "cue": label, "dilution": dilution,
                "donors": ",".join(donors), "sum_24_hz": sums[0], "sum_whole_osn_hz": sums[1],
                "delta_sum_hz": sums[1]-sums[0], "delta_s": (sums[1]-sums[0])*10.63/190,
                "local_glomeruli_changed": int((abs(local-imputed_first) > 1e-12).sum()),
                "vc3_local_hz": local.get("VC3"), "vc3_imputed_first_hz": imputed_first.get("VC3")})
            vectors.append(pd.DataFrame({"group": group, "cue": label, "glomerulus": local.index,
                "pn_hz": pn, "whole_osn_proxy_pn_hz": alternative}))
pd.DataFrame(rows).to_parquet("data/baseline-20-door-observation.parquet", index=False)
pd.concat(vectors, ignore_index=True).to_parquet("data/baseline-20-door-observation-vectors.parquet", index=False)
for group, frame in pd.DataFrame(rows).groupby("group"):
    print(group, "nonzero sum changes", int((abs(frame.delta_sum_hz) > 1e-12).sum()),
          "mean delta", frame.delta_sum_hz.mean(), "max delta", frame.delta_sum_hz.max())
    print(frame[frame.local_glomeruli_changed > 0][["cue", "vc3_local_hz", "vc3_imputed_first_hz"]].to_string(index=False))
print(pd.DataFrame(rows).query("group == 'bank' and abs(delta_sum_hz) > 1e-12").to_string(index=False))
