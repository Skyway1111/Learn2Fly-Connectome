"""Step 12: the ORN synapse above 20 Hz, fitted on Fig 9B's currents, its peak and charge apart."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize

from learn2fly.core import lif
from learn2fly.olfaction import operating, synapse

OUT = synapse.D + "traces-step12.parquet"
STEP_MS, SPAN_MS = 0.5, (-20.0, 680.0)  # the model's grid, and the span of a trace it is read on
DEVELOPMENT, HELD_OUT = (20.0, 100.0), (50.0, 200.0)
PLATEAU_MS = (300.0, 500.0)  # a trace's plateau: its mean current over the train's late part
OBSERVATION = ("amplitude", "latency", "tau_r")  # what K frees: the recording alone
# A form's free constants over PINNED. F1 and F2 are the plan's: the fast component's receptors
# desensitize by `delta` per release and recover over `tau_d`; F2's slow current saturates.
FORMS = {  # sightline-ok: 26 - every form frees OBSERVATION beside the constants it lists
    "K": OBSERVATION,
    "F1": (*OBSERVATION, "u", "tau", "delta", "tau_d"),
    "F2": (*OBSERVATION, "u", "tau", "delta", "tau_d", "ceiling"),
    # Not in the plan: it entered after F1 and F2's first read, so the traces selected it. It
    # frees the slow component's own constants and a facilitation `phi` decaying over `tau_phi`.
    "T3": (*OBSERVATION, "u", "tau", "delta", "tau_d", "u2", "tau2", "weight", "tau_s", "phi",
           "tau_phi"),
}  # fmt: skip
DECLARED = ("F1", "F2")
PINNED = {
    "amplitude": 8.0, "latency": 2.0, "tau_r": 1.0, "u": lif.ORN_SYNAPSE["K"][0],
    "tau": lif.ORN_SYNAPSE["K"][1], "delta": 0.0, "tau_d": 100.0, "u2": synapse.SLOW[0],
    "tau2": synapse.SLOW[1], "weight": synapse.slow_weight(), "tau_s": synapse.TAU_SLOW,
    "phi": 0.0, "tau_phi": 200.0, "ceiling": np.inf, "tau_f": synapse.TAU_FAST,
    "kappa": 0.0, "tau_c": 100.0,  # step 11's S3: recovery sped by a spike-driven residual c
}  # fmt: skip
# A constant fitted on the logit of its interval, every other one on the log. Fig 2A bounds the
# rise under 3 ms and the latency under 5; unbounded, the rise ran to 34 ms and smeared the train.
BOUNDED = {"u": (0.0, 1.0), "u2": (0.0, 1.0), "delta": (0.0, 1.0), "latency": (0.0, 5.0),
           "tau_r": (0.3, 3.0)}  # fmt: skip
STARTS, SEED = 16, 0
# Fig 2A's rested VM2 uEPSC, its charge over its peak in ms (`build_kazama.py`): held out.
RESTED_MS = 299.419369 / 15.927365
RESTED_BAR = 0.25  # no SEM on one trace: the form's read inside this share of it


def impulses(q: dict[str, float], times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each spike's fast and slow release from rest: depletion, desensitization, facilitation.
    With `kappa`, the fast resource recovers at 1 / tau + kappa c, c a residual each spike adds 1
    to and decaying over `tau_c`, integrated in closed form over the interval (step 11's S3)."""
    fast, slow = np.empty(times.size), np.empty(times.size)
    x = d = x2 = 1.0
    f = c = 0.0
    for k, t in enumerate(times):
        dt = t - times[k - 1] if k else 0.0
        boost = q["kappa"] * c * q["tau_c"] * (1 - np.exp(-dt / q["tau_c"]))
        x = 1 - (1 - x) * np.exp(-dt / q["tau"] - boost)
        c = c * np.exp(-dt / q["tau_c"]) + 1
        d = 1 - (1 - d) * np.exp(-dt / q["tau_d"])
        x2 = 1 - (1 - x2) * np.exp(-dt / q["tau2"])
        f *= np.exp(-dt / q["tau_phi"])
        fast[k], slow[k] = x * d, x2 * (1 + f)
        x, d, x2, f = x * (1 - q["u"]), d * (1 - q["delta"]), x2 * (1 - q["u2"]), f + q["phi"]
    return fast, slow


def kernel(t: np.ndarray, tau_r: float, tau_d: float) -> np.ndarray:
    """A unit-peak difference of exponentials from 0, zero before it."""
    tau_r = min(tau_r, 0.95 * tau_d)
    peak = tau_r * tau_d / (tau_d - tau_r) * np.log(tau_d / tau_r)
    norm = np.exp(-peak / tau_d) - np.exp(-peak / tau_r)
    s = np.maximum(t, 0.0)
    return np.where(t >= 0, (np.exp(-s / tau_d) - np.exp(-s / tau_r)) / norm, 0.0)


def current(q: dict[str, float], times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """pA inward on `grid` (ms, the clock `times` is on), and the slow component's share of it."""
    fast, slow = impulses(q, times)
    lag = grid[:, None] - times[None, :] - q["latency"]
    i_fast = kernel(lag, q["tau_r"], q["tau_f"]) @ fast
    i_slow = q["weight"] * (kernel(lag, q["tau_r"], q["tau_s"]) @ slow)
    i_slow = q["amplitude"] * i_slow
    i_slow = i_slow / (1 + i_slow / q["ceiling"])
    return np.stack((q["amplitude"] * i_fast + i_slow, i_slow))


def train_current(q: dict[str, float], hz: float, grid: np.ndarray) -> np.ndarray:
    """Kazama's protocol: 7 Hz for 4 s, then `hz` for 500 ms; `grid` counts from the train."""
    times = synapse.after(synapse.train(hz))
    total, slow = current(q, times, grid + operating.CONDITION_MS)
    before = current(q, times, np.array([operating.CONDITION_MS - STEP_MS]))[0, 0]
    return np.stack((total - before, slow))  # the recording's baseline is the train's eve


def unpack(form: str, z: np.ndarray) -> dict[str, float]:
    z = np.clip(z, -synapse.Z_MAX, synapse.Z_MAX)
    free = {}
    for n, v in zip(FORMS[form], z, strict=True):
        lo, hi = BOUNDED.get(n, (None, None))
        free[n] = np.exp(v) if lo is None else lo + (hi - lo) / (1 + np.exp(-v))
    return PINNED | free


def start(form: str) -> np.ndarray:
    """A fit's first start: PINNED's value where it is inside the constant's range, else mid."""
    z = []
    for n in FORMS[form]:
        lo, hi = BOUNDED.get(n, (None, None))
        if lo is None:
            z.append(np.log(PINNED[n] if 0 < PINNED[n] < np.inf else 10.0))
        else:
            share = (PINNED[n] - lo) / (hi - lo)
            z.append(np.log(share / (1 - share)) if 0 < share < 1 else -2.0)
    return np.array(z)


def fit(form: str, recorded: dict[float, pd.DataFrame]) -> dict[str, float]:
    """The form's constants by least squares in pA on the development traces, from STARTS starts."""
    rng = np.random.default_rng(SEED)
    grids = {hz: recorded[hz].x.to_numpy() for hz in DEVELOPMENT}

    def loss(z: np.ndarray) -> float:
        q = unpack(form, z)
        return float(sum(((train_current(q, hz, grids[hz])[0] - recorded[hz].value) ** 2).mean()
                         for hz in DEVELOPMENT))  # fmt: skip

    centre = start(form)
    found = [optimize.minimize(loss, centre + rng.normal(0, 1.0, centre.size) * (k > 0),
                               method="Nelder-Mead", options=synapse.SIMPLEX)
             for k in range(STARTS)]  # fmt: skip
    return unpack(form, min(found, key=lambda res: res.fun).x)


def amplitudes(q: dict[str, float], hz: float, n: int) -> np.ndarray:
    """Each test event's peak over the current just before it, over the first: Fig 8F's read."""
    grid = np.arange(-5.0, n * 1000 / hz + 5, 0.1)
    total = train_current(q, hz, grid)[0]
    out = []
    for k in range(n):
        t0 = k * 1000 / hz + q["latency"]
        window = (grid >= t0) & (grid < t0 + min(1000 / hz, 15.0))
        out.append(total[window].max() - total[np.searchsorted(grid, t0)])
    return np.array(out) / out[0]


def charges(q: dict[str, float], ms: float, rates: np.ndarray) -> np.ndarray:
    """Fig 9C or 9D's row: the charge in the train's first `ms` per rate over the 100 Hz one."""
    grid = np.arange(0.0, ms, STEP_MS)
    total = np.array([train_current(q, hz, grid)[0].sum() for hz in rates])
    return total / train_current(q, synapse.CHARGE_UNIT_HZ, grid)[0].sum()


def curare(q: dict[str, float], hz: float, n: int) -> float:
    """The slow component's share of a train's charge from rest: what curare leaves."""
    times = np.arange(n) * 1000 / hz
    grid = np.arange(0.0, times[-1] + 10 * q["tau_s"], STEP_MS)
    total, slow = current(q, times, grid)
    return float(slow.sum() / total.sum())


def score(form: str, q: dict[str, float], panels: dict, nagel: pd.Series) -> list[dict]:
    """One row per held-out set: the rows inside step 11's bar, the bias, the verdict."""
    sets = {}
    for hz in (15, 50):
        panel = panels[f"8F train {hz} Hz"]
        got = amplitudes(q, float(hz), len(panel))
        sem = np.maximum(panel["sem"].to_numpy(), synapse.SEM_FLOOR)
        sets[f"8F train {hz} Hz"] = ((got - panel.value.to_numpy()) / sem)[1:]
    for name, ms in synapse.CHARGE.items():
        panel = panels[name]
        free = ~panel.x.isin([*DEVELOPMENT, synapse.CHARGE_UNIT_HZ]).to_numpy()
        got = charges(q, ms, panel.x.to_numpy())
        r = (got - panel.value) / np.maximum(panel["sem"], synapse.SEM_FLOOR)
        sets[name + ", the rates no trace fitted"] = r.to_numpy()[free]
    sets["Nagel curare"] = np.array([(curare(q, *synapse.NAGEL_TRAINS[k]) - nagel[k])
                                     / (synapse.NAGEL_BAR / synapse.HOLDS_SEM)
                                     for k in synapse.NAGEL_TRAINS])  # fmt: skip
    grid = np.arange(0.0, 400.0, 0.1)
    rested = current(q, np.zeros(1), grid)[0]
    ratio = rested.sum() * 0.1 / rested.max()
    sets["2A rested charge over peak"] = np.array(
        [(ratio / RESTED_MS - 1) / (RESTED_BAR / synapse.HOLDS_SEM)])  # fmt: skip
    rows = []
    for name, r in sets.items():
        ok, share, bias = synapse.holds(r)
        rows.append({"form": form, "set": name, "holds": ok, "share": share, "bias": bias})
    return rows


def main() -> int:
    start = time.time()
    panels = synapse.load()
    recorded = {hz: panels[f"9B current {hz:.0f} Hz"] for hz in (*DEVELOPMENT, *HELD_OUT)}
    recorded = {hz: t[(t.x >= SPAN_MS[0]) & (t.x <= SPAN_MS[1])] for hz, t in recorded.items()}
    nagel = pd.read_parquet(synapse.NAGEL)
    nagel = nagel[nagel.drug == "curare"].set_index("condition").remaining
    rows = []
    print(f"forms fitted on Fig 9B's {DEVELOPMENT} Hz traces, {STARTS} starts, the "
          f"{HELD_OUT} Hz traces held out: rms in pA per trace")  # fmt: skip
    for form, free in FORMS.items():
        q = fit(form, recorded)
        rms = {hz: float(np.sqrt(((train_current(q, hz, t.x.to_numpy())[0] - t.value) ** 2).mean()))
               for hz, t in recorded.items()}  # fmt: skip
        late = np.arange(*PLATEAU_MS, STEP_MS)
        plateau = {hz: float(train_current(q, hz, late)[0].mean()) for hz in recorded}
        print(f"{form}: " + ", ".join(f"{n} {q[n]:.4g}" for n in free))
        print("    rms " + ", ".join(f"{hz:.0f} Hz {v:.2f}" for hz, v in rms.items())
              + "; the plateau "
              + ", ".join(f"{hz:.0f} Hz {v:.2f}" for hz, v in plateau.items()))  # fmt: skip
        rows += [{**r, **{f"rms_{hz:.0f}": v for hz, v in rms.items()}}
                 for r in score(form, q, panels, nagel)]  # fmt: skip
    lo, hi = PLATEAU_MS
    # `lif`'s own constants at a recorded amplitude, nothing fitted: Fig 8D's rested first event
    raw = pd.read_parquet(synapse.TRAINS)
    rested = float(raw[raw.panel == "8D train 7 Hz"].value.iloc[0])
    pinned = PINNED | {"amplitude": rested}
    print(f"lif's constants at Fig 8D's rested {rested:.2f} pA, nothing fitted: the plateau and "
          "the slow component's part of it: "
          + ", ".join("{:.0f} Hz {:.2f} {:.2f}".format(hz, *train_current(pinned, hz, late).mean(1))
                      for hz in recorded))  # fmt: skip
    print(f"    the recorded plateau, the mean pA over {lo:.0f} to {hi:.0f} ms: "
          + ", ".join(f"{hz:.0f} Hz {t.value[(t.x >= lo) & (t.x < hi)].mean():.2f}"
                      for hz, t in recorded.items()))  # fmt: skip
    table = pd.DataFrame(rows)
    cell = [f"{r.share:.2f} {r.bias:+.2f} {'holds' if r.holds else 'MISS'}"
            for r in table.itertuples()]  # fmt: skip
    print("\nper held-out set: the share of rows inside 2 SEM, the mean signed residual, verdict")
    wide = table.assign(cell=cell).pivot_table("cell", "set", "form", aggfunc="first")
    print(wide[list(FORMS)].to_string())
    held = table[table.form.isin(DECLARED)].groupby("form").holds.all()
    print("\nthe declared forms: " + ", ".join(
        f"{f} {'holds' if held[f] else 'misses'} its held-out sets" for f in DECLARED))  # fmt: skip
    table.to_parquet(OUT, index=False)
    print(f"{OUT}\n{time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
