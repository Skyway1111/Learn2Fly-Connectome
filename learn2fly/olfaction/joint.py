"""The ORN synapse fitted jointly on every VM2 protocol at once, residuals reported per protocol.

Step 11 fitted Kazama's normalized trains (`synapse`) and step 12 Fig 9B's currents (`traces`),
each scoring the other's data afterwards. Here one objective holds them all, each set weighted
once: the 7 Hz trains, the 20 Hz test train, recovery after a pause and during continuing tests,
Fig 9C and 9D's charge, Fig 9B's four currents in pA, Fig 2A's rested charge over peak and
Nagel's curare share. DM4's 4 Hz train is reported, never fitted: it cannot identify the rest.
"""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize

from learn2fly.olfaction import synapse, traces

OUT = synapse.D + "synapse-joint.parquet"
# The amplitude is profiled, not searched: only Fig 9B's currents read it, they share one scale
# (one experiment group, four cells averaged), and the current is linear in it.
OBS = tuple(n for n in traces.OBSERVATION if n != "amplitude")
FORMS = {
    "K": OBS,  # the kernel's synapse, its observation alone freed
    "S1": (*OBS, "u", "tau"),  # one depleting resource
    "F1": (*OBS, "u", "tau", "delta", "tau_d"),  # depletion times a second factor (S5's form)
    "F1s": (*OBS, "u", "tau", "delta", "tau_d", "u2", "tau2", "weight"),  # and the slow component freed
    "F1c": (*OBS, "u", "tau", "delta", "tau_d", "kappa", "tau_c"),  # and recovery sped by activity (S3)
}
# Recording groups (Astra's review): Fig 8D and 2A are example cells, Fig 9B a four-cell average,
# so no cross-cell amplitude bound; 9B's four rates share one scale; 9C and 9D count once.
TRACE_PA = 0.5  # pA: a 9B trace has no SEM; residuals in units of this
RATES = (20.0, 50.0, 100.0, 200.0)
STARTS, MAXITER = 6, 2500


def _fast(q: dict, times: np.ndarray) -> np.ndarray:
    return traces.impulses(q, np.asarray(times, float))[0]


def _panel(q: dict, name: str, panel: pd.DataFrame) -> np.ndarray:
    """`synapse.predict` read through the form's fast component."""
    x = panel.x.to_numpy()
    if name.startswith("8F train"):
        got = _fast(q, synapse.after(x))[synapse.CONDITION.size :]
        return got / got[0]
    if name in (*synapse.TRACES, *synapse.DM4):
        return _fast(q, x - x[0])
    if name == "S8D recovery after 7 Hz":
        return np.array([_fast(q, np.append(synapse.CONDITION, synapse.CONDITION[-1] + p))[-1] for p in x])
    if name == "S8B recovery after 50 to 200 Hz":
        got = _fast(q, synapse.after(np.append(synapse.train(synapse.S8B_HZ), synapse.TRAIN_MS + x)))[-x.size :]
        w = 1 / np.maximum(panel["sem"].to_numpy(), synapse.SEM_FLOOR) ** 2
        return got * (w * got * panel.value).sum() / (w * got * got).sum()
    raise KeyError(name)


def sets(q: dict, panels: dict, recorded: dict, nagel: pd.Series, *, dm4: bool = False) -> dict[str, np.ndarray]:
    """Every protocol's residuals in its own units: SEM, TRACE_PA, or step 11's bars."""
    out = {}
    for name in (*synapse.DEVELOPMENT, *synapse.HELD_OUT, *(synapse.DM4 if dm4 else ())):
        panel = panels[name]
        sem = synapse.TRACE_SD if name in synapse.TRACES else np.maximum(panel["sem"].to_numpy(), synapse.SEM_FLOOR)
        r = (_panel(q, name, panel) - panel.value.to_numpy()) / sem
        out[name] = r if name in synapse.UNNORMALIZED else r[1:]
    charge = []
    for name, ms in synapse.CHARGE.items():
        panel = panels[name]
        r = (traces.charges(q, ms, panel.x.to_numpy()) - panel.value) / np.maximum(panel["sem"], synapse.SEM_FLOOR)
        charge.append(r.to_numpy()[panel.x.to_numpy() != synapse.CHARGE_UNIT_HZ])
    out["9C and 9D charge"] = np.concatenate(charge)
    unit = q | {"amplitude": 1.0}
    model = {hz: traces.train_current(unit, hz, t.x.to_numpy())[0] for hz, t in recorded.items()}
    scale = sum((m * recorded[hz].value.to_numpy()).sum() for hz, m in model.items()) / sum((m * m).sum() for m in model.values())
    for hz, t in recorded.items():
        out[f"9B current {hz:.0f} Hz"] = (scale * model[hz] - t.value.to_numpy()) / TRACE_PA
    grid = np.arange(0.0, 400.0, 0.1)
    rested = traces.current(q, np.zeros(1), grid)[0]
    out["2A rested charge over peak"] = np.array(
        [(rested.sum() * 0.1 / rested.max() / traces.RESTED_MS - 1) / (traces.RESTED_BAR / synapse.HOLDS_SEM)])
    out["Nagel curare"] = np.array([(traces.curare(q, *synapse.NAGEL_TRAINS[k]) - nagel[k])
                                    / (synapse.NAGEL_BAR / synapse.HOLDS_SEM) for k in synapse.NAGEL_TRAINS])  # fmt: skip
    return out


def loss(q: dict, panels: dict, recorded: dict, nagel: pd.Series) -> float:
    """Each protocol once: the mean squared residual per set, summed over sets."""
    return float(sum((r**2).mean() for r in sets(q, panels, recorded, nagel).values()))


def fit(form: str, panels: dict, recorded: dict, nagel: pd.Series) -> dict:
    rng = np.random.default_rng(synapse.SEED)
    keep = traces.FORMS  # `traces.unpack` reads its own FORMS table by name
    traces.FORMS = {**keep, form: FORMS[form]}
    try:
        centre = traces.start(form)
        if "kappa" in FORMS[form]:  # PINNED's kappa is 0, whose log has no start
            centre[FORMS[form].index("kappa")] = np.log(1e-3)
        found = [optimize.minimize(lambda z: loss(traces.unpack(form, z), panels, recorded, nagel),
                                   centre + rng.normal(0, 1.0, centre.size) * (k > 0), method="Nelder-Mead",
                                   options={**synapse.SIMPLEX, "maxiter": MAXITER}) for k in range(STARTS)]  # fmt: skip
        return traces.unpack(form, min(found, key=lambda r: r.fun).x)
    finally:
        traces.FORMS = keep


def scale_9b(q: dict, recorded: dict) -> float:
    """Fig 9B's one amplitude for the form's kinetics, by least squares over its four currents."""
    unit = q | {"amplitude": 1.0}
    m = {hz: traces.train_current(unit, hz, t.x.to_numpy())[0] for hz, t in recorded.items()}
    return float(sum((v * recorded[hz].value.to_numpy()).sum() for hz, v in m.items()) / sum((v * v).sum() for v in m.values()))


def plateau(q: dict) -> list[float]:
    late = np.arange(*traces.PLATEAU_MS, traces.STEP_MS)
    return [float(traces.train_current(q, hz, late)[0].mean()) for hz in RATES]


def main() -> int:
    t0 = time.time()
    panels = synapse.load()
    recorded = {hz: panels[f"9B current {hz:.0f} Hz"] for hz in RATES}
    recorded = {hz: t[(t.x >= traces.SPAN_MS[0]) & (t.x <= traces.SPAN_MS[1])].iloc[::4] for hz, t in recorded.items()}
    nagel = pd.read_parquet(synapse.NAGEL)
    nagel = nagel[nagel.drug == "curare"].set_index("condition").remaining
    print("recorded plateau, mean pA over 300 to 500 ms:",
          [round(float(t.value[(t.x >= 300) & (t.x < 500)].mean()), 2) for t in recorded.values()])
    # The capability check: can each form's equations make the plateau fall with rate at all?
    probe = traces.PINNED | {"amplitude": 8.6, "u": 0.2, "tau": 300.0, "delta": 0.2, "tau_d": 100.0}
    print("capability, F1 at hand-set constants (u 0.2, tau 300, delta 0.2, tau_d 100): plateau",
          [round(v, 2) for v in plateau(probe)])
    print("capability, S1 at the same depletion, delta 0:", [round(v, 2) for v in plateau(probe | {"delta": 0.0})])
    rows = []
    for form in FORMS:
        t = time.time()
        q = fit(form, panels, recorded, nagel)
        r = sets(q, panels, recorded, nagel, dm4=True)
        print(f"\n{form} ({time.time() - t:.0f} s): " + ", ".join(f"{n} {q[n]:.4g}" for n in FORMS[form]))
        q = q | {"amplitude": scale_9b(q, recorded)}
        peak = float(traces.current(q, np.zeros(1), np.arange(0.0, 50.0, 0.1))[0].max())
        print(f"    9B's profiled scale: a rested event of {peak:.2f} pA; plateau {[round(v, 2) for v in plateau(q)]}; joint loss {loss(q, panels, recorded, nagel):.2f}")
        for name, v in r.items():
            ok, share, bias = synapse.holds(v)
            rows.append({"form": form, "set": name, "rms": float(np.sqrt((v**2).mean())), "share": share,
                         "bias": bias, "holds": ok})  # fmt: skip
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    cell = [f"{r.rms:5.2f} {'holds' if r.holds else 'MISS'}" for r in table.itertuples()]
    print("\nper protocol: rms residual in its units, step 11's verdict (2 SEM on 80% of rows, bias under 1)")
    print(table.assign(cell=cell).pivot_table("cell", "set", "form", aggfunc="first")[list(FORMS)].to_string())
    table.to_parquet(OUT, index=False)
    print(f"{OUT}\n{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
