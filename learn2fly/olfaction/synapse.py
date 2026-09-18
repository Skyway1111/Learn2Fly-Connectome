"""Step 11: the ORN-to-PN synapse on matched preparations, its forms, held-out trains, release."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity
from learn2fly.olfaction import operating

D = f"{DATA}/"
TRAINS = D + "kazama-2008/trains.parquet"  # build_trains.py
NAGEL = D + "nagel-2015/charge.parquet"  # build_nagel.py
OUT = D + "synapse-step11.parquet"
# The forms, each an exact event recursion on the fast component's peak over its rested value
# (docs/plans/2026-09-17-orn-transmission.md): the parameters in order.
S1, S2, S3, S4, S5 = 0, 1, 2, 3, 4
FORMS = {
    "S1": (S1, ("u", "tau")),
    "S2": (S2, ("u", "tau", "u2", "tau2", "share")),
    "S3": (S3, ("u", "tau", "kappa", "tau_c")),
    "S4": (S4, ("u", "tau_n", "tau_r", "rho")),
    # Not in the plan: two factors multiplied, entered after the four forms' first held-out read
    # put every one above Fig 8F's 50 Hz curve. That curve selected it and is no test of it.
    "S5": (S5, ("u", "tau", "u2", "tau2")),
}
DECLARED = ("S1", "S2", "S3", "S4")
UNIT = {"u", "u2", "share"}  # fitted on the logit, every other parameter on the log
# A fit's starts scatter around these logits and log ms, 1.5 wide.
CENTRE = {"u": 0.0, "u2": -2.0, "share": 0.0, "tau": 8.0, "tau2": 6.0, "kappa": -8.0,
          "tau_c": 6.0, "tau_n": 6.0, "tau_r": 9.0, "rho": 0.0}  # fmt: skip
# The arms nothing here fits: the kernel's pinned resource, and Kazama and Wilson 2009's own.
FIXED = {"K": lif.ORN_SYNAPSE["K"][:2], "KW": (0.28, 2400.0)}
SLOW = lif.ORN_SYNAPSE["K"][2:]  # the slow component's resource, which every form keeps
STARTS, SEED, Z_MAX = 48, 0, 15.0
SIMPLEX = {"xatol": 1e-6, "fatol": 1e-9, "maxiter": 6000}
SEM_FLOOR = operating.SEM_FLOOR
# One cell's trace has no SEM. The four reads of the 7 Hz steady state, Fig 8G's cloud 0.30, Fig
# 8D 0.35, S8C 0.44 and S8D 0.46, have SD 0.08, which stands for the spread between cells.
TRACE_SD = 0.08
TRACES = ("8D train 7 Hz", "S8C train 7 Hz")
HOLDS_SEM, HOLDS_SHARE = 2.0, 0.8  # a row holds inside this many SEM, a set when this share does
CONDITION = np.arange(0.0, operating.CONDITION_MS, 1000 / operating.CONDITION_HZ)
TRAIN_MS = operating.TRAIN_MS
# S8B follows "trains at 50 to 200 Hz": the geometric middle stands for them, its plateau free.
S8B_HZ = 100.0
DEVELOPMENT = ("8D train 7 Hz", "S8C train 7 Hz", "8F train 20 Hz", "S8D recovery after 7 Hz",
               "S8B recovery after 50 to 200 Hz")  # fmt: skip
SEVEN_HZ = ("8D train 7 Hz", "S8C train 7 Hz", "S8D recovery after 7 Hz")
UNNORMALIZED = ("S8D recovery after 7 Hz", "S8B recovery after 50 to 200 Hz")  # no row fixed at 1
HELD_OUT = ("8F train 15 Hz", "8F train 50 Hz")
CHARGE = {"9C charge 100 ms": 100.0, "9D charge 500 ms": 500.0}  # the panel's window in ms
CHARGE_UNIT_HZ = 100.0  # each charge panel is normalized to its own value here
DM4 = ("S2a train 4 Hz",)
# Nagel 2015 Fig 2c and 2e draw six pulses at 10 Hz and twenty at 50 Hz, from rest, in DM6. The
# builder read no bar off Fig 2f, so a remainder holds inside the panel's whisker, about 0.1.
NAGEL_TRAINS = {"10 Hz": (10.0, 6), "50 Hz": (50.0, 20)}
NAGEL_BAR = 0.1
TAU_FAST, TAU_SLOW = lif.TAU_S[("class", "ALPN")], lif.GS[("class", "ALPN")]
# Kazama and Wilson 2008 Fig 5C and S3: the release probability and the mEPSC's CV.
P_RELEASE, QUANTAL_CV = 0.79, 0.24
READINGS = ("depleted sites", "lowered probability")
SLOPE_BAR = 0.2  # Fig 8G's slope within this of a reading's


@njit(cache=True, error_model="numpy")
def _amplitudes(form: int, q: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The fast component's amplitude over its rested value at each spike, from rest."""
    out = np.empty(times.size)
    a, b = 1.0, (0.0 if form == S3 else 1.0)
    for k in range(times.size):
        dt = times[k] - times[k - 1] if k else 0.0
        if form == S1:
            a = 1 - (1 - a) * np.exp(-dt / q[1])
        elif form in (S2, S5):
            a = 1 - (1 - a) * np.exp(-dt / q[1])
            b = 1 - (1 - b) * np.exp(-dt / q[3])
        elif form == S3:  # the recovery rate 1 / tau + kappa c integrates in closed form
            a = 1 - (1 - a) * np.exp(-dt / q[1] - q[2] * b * q[3] * (1 - np.exp(-dt / q[3])))
            b *= np.exp(-dt / q[3])
        else:  # y' = M y on y = 1 - (n, r); M's off-diagonals are positive, its eigenvalues real
            m00, m01, m10 = -1 / q[1], 1 / q[1], q[3] / q[1]
            m11 = -1 / q[2] - q[3] / q[1]
            s, w = (m00 + m11) / 2, np.sqrt(((m00 - m11) / 2) ** 2 + m01 * m10)
            c, h = np.exp(s * dt) * np.cosh(w * dt), np.exp(s * dt) * np.sinh(w * dt) / w
            ya, yb = 1 - a, 1 - b
            a = 1 - ((c + h * (m00 - s)) * ya + h * m01 * yb)
            b = 1 - (h * m10 * ya + (c + h * (m11 - s)) * yb)
        if form in (S2, S5):
            out[k] = q[4] * a + (1 - q[4]) * b if form == S2 else a * b
            a *= 1 - q[0]
            b *= 1 - q[2]
        else:
            out[k] = a
            a *= 1 - q[0]
            if form == S3:
                b += 1
    return out


def amplitudes(form: str, q: tuple, times: np.ndarray) -> np.ndarray:
    """`_amplitudes` by name: a fixed arm is S1 at its constants."""
    kind = S1 if form in FIXED else FORMS[form][0]
    return _amplitudes(kind, np.asarray(q, float), np.asarray(times, float))


def unpack(form: str, z: np.ndarray) -> tuple:
    """A fit's unbounded coordinates as the form's constants."""
    z = np.clip(z, -Z_MAX, Z_MAX)  # a simplex step past this divides by an underflowed constant
    return tuple(1 / (1 + np.exp(-v)) if name in UNIT else np.exp(v)
                 for name, v in zip(FORMS[form][1], z, strict=True))  # fmt: skip


def after(times: np.ndarray) -> np.ndarray:
    """`times` after the 7 Hz conditioning train, as `operating.train_curve` places them."""
    return np.concatenate((CONDITION, operating.CONDITION_MS + times))


def train(hz: float, ms: float = TRAIN_MS) -> np.ndarray:
    return np.arange(round(ms * hz / 1000)) * 1000 / hz


def load() -> dict[str, pd.DataFrame]:
    """Every digitized panel by name, Fig 8F's curves from `build_kazama.py` among them."""
    panels = dict(tuple(pd.read_parquet(TRAINS).groupby("panel")))
    for name in TRACES:  # a pA trace over its first event
        panels[name] = panels[name].assign(value=panels[name].value / panels[name].value.iloc[0])
    old = pd.read_parquet(operating.KAZAMA_TARGETS)
    for hz in (15, 20, 50):
        rows = old[old.observable == f"train {hz} Hz"].sort_values("t_ms")
        panels[f"8F train {hz} Hz"] = pd.DataFrame(
            {"x": rows.t_ms.to_numpy(), "value": rows.value.to_numpy() / 100,
             "sem": rows["sem"].to_numpy() / 100})  # fmt: skip
    return panels


def predict(form: str, q: tuple, name: str, panel: pd.DataFrame) -> np.ndarray:
    """The form's read of one panel's rows, in the panel's own normalization."""
    x = panel.x.to_numpy()
    if name.startswith("8F train"):
        got = amplitudes(form, q, after(x))[CONDITION.size :]
        return got / got[0]
    if name in (*TRACES, *DM4):
        return amplitudes(form, q, x - x[0])
    if name == "S8D recovery after 7 Hz":
        return np.array([amplitudes(form, q, np.append(CONDITION, CONDITION[-1] + pause))[-1]
                         for pause in x])  # fmt: skip
    if name == "S8B recovery after 50 to 200 Hz":
        got = amplitudes(form, q, after(np.append(train(S8B_HZ), TRAIN_MS + x)))[-x.size :]
        # the plateau is free: the panel is in pA of cells whose rested amplitude it does not give
        w = 1 / np.maximum(panel["sem"].to_numpy(), SEM_FLOOR) ** 2
        return got * (w * got * panel.value).sum() / (w * got * got).sum()
    raise KeyError(name)


def residuals(form: str, q: tuple, panels: dict, names: tuple) -> dict[str, np.ndarray]:
    """Per panel, (model - recording) / sigma past the row its normalization fixes at 1."""
    out = {}
    for name in names:
        panel = panels[name]
        sem = TRACE_SD if name in TRACES else np.maximum(panel["sem"].to_numpy(), SEM_FLOOR)
        r = (predict(form, q, name, panel) - panel.value.to_numpy()) / sem
        out[name] = r if name in UNNORMALIZED else r[1:]
    return out


def fit(form: str, panels: dict) -> tuple:
    """The form's constants by weighted least squares on the development set, from STARTS starts."""
    rng = np.random.default_rng(SEED)

    def loss(z: np.ndarray) -> float:
        r = residuals(form, unpack(form, z), panels, DEVELOPMENT)
        return float(sum((v**2).sum() for v in r.values()))

    starts = [np.array([CENTRE[n] + rng.normal(0, 1.5) for n in FORMS[form][1]])
              for _ in range(STARTS)]  # fmt: skip
    found = [optimize.minimize(loss, z0, method="Nelder-Mead", options=SIMPLEX) for z0 in starts]
    return unpack(form, min(found, key=lambda res: res.fun).x)


def holds(r: np.ndarray) -> tuple[bool, float, float]:
    """A set's verdict, the share of its rows inside HOLDS_SEM, its mean signed residual in SEM."""
    share, bias = float((np.abs(r) <= HOLDS_SEM).mean()), float(r.mean())
    return share >= HOLDS_SHARE and abs(bias) < 1, share, bias


def charge(amps: np.ndarray, times: np.ndarray, tau: float, window: tuple) -> float:
    """The charge that exponentials of `tau` starting at `times` leave inside `window`."""
    t0, t1 = window
    seen = times < t1
    lead = np.exp(-np.maximum(t0 - times[seen], 0) / tau)
    return float((amps[seen] * tau * (lead - np.exp(-(t1 - times[seen]) / tau))).sum())


def slow_weight() -> float:
    """The slow component's amplitude over the fast one's, from its first-spike charge share."""
    return lif.ORN_SLOW_CHARGE * TAU_FAST / ((1 - lif.ORN_SLOW_CHARGE) * TAU_SLOW)


def transfer(form: str, q: tuple, hz: float, ms: float) -> float:
    """Both components' charge in the first `ms` of a train after the conditioning."""
    times = after(train(hz))
    window = (operating.CONDITION_MS, operating.CONDITION_MS + ms)
    fast = charge(amplitudes(form, q, times), times, TAU_FAST, window)
    return fast + slow_weight() * charge(amplitudes("S1", SLOW, times), times, TAU_SLOW, window)


def charge_rows(form: str, q: tuple, panel: pd.DataFrame, ms: float) -> np.ndarray:
    """A Fig 9 panel's residuals in SEM, its unit row left out."""
    full = transfer(form, q, CHARGE_UNIT_HZ, ms)
    r = np.array([transfer(form, q, hz, ms) / full for hz in panel.x]) - panel.value
    free = panel.x.to_numpy() != CHARGE_UNIT_HZ
    return (r / np.maximum(panel["sem"], SEM_FLOOR)).to_numpy()[free]


def curare(form: str, q: tuple, hz: float, n: int) -> float:
    """The slow component's share of a train's whole charge from rest: what curare leaves."""
    times = np.arange(n) * 1000 / hz
    fast = amplitudes(form, q, times).sum() * TAU_FAST
    slow = slow_weight() * amplitudes("S1", SLOW, times).sum() * TAU_SLOW
    return float(slow / (fast + slow))


def cv2_ratio(a: np.ndarray, reading: str) -> np.ndarray:
    """Fig 8G's ordinate, the first event's CV squared over a later one's, at amplitude `a`."""
    # the supplement's equation 3 with CV_I^2 = CV_II^2 = CV_m^2 / 2, its equation 5
    c = QUANTAL_CV**2 / 2
    if reading == "depleted sites":  # N a sites at p: the variance falls with the mean
        return a
    return a * ((1 - P_RELEASE) * (1 + c) + c) / ((1 - P_RELEASE * a) * (1 + c) + c)


def score(form: str, q: tuple, panels: dict, nagel: pd.Series) -> pd.DataFrame:
    """One row per set for the form: the rows inside the bar, the bias, the rms, the verdict."""
    sets = residuals(form, q, panels, DEVELOPMENT + HELD_OUT + DM4)
    sets |= {name: charge_rows(form, q, panels[name], ms) for name, ms in CHARGE.items()}
    sets["Nagel curare"] = np.array([(curare(form, q, *NAGEL_TRAINS[k]) - nagel[k])
                                     / (NAGEL_BAR / HOLDS_SEM) for k in NAGEL_TRAINS])  # fmt: skip
    rows = []
    for name, r in sets.items():
        ok, share, bias = holds(r)
        rows.append({"form": form, "set": name, "rows": r.size, "holds": ok, "share": share,
                     "bias": bias, "rms": float(np.sqrt((r**2).mean()))})  # fmt: skip
    return pd.DataFrame(rows)


def print_forms(panels: dict) -> tuple[dict[str, tuple], pd.DataFrame]:
    """Fit each form and print every set's verdict: the constants, and the table behind it."""
    nagel = pd.read_parquet(NAGEL)
    nagel = nagel[nagel.drug == "curare"].set_index("condition").remaining
    qs = FIXED | {form: fit(form, panels) for form in FORMS}
    rows = []
    for form, q in qs.items():
        names = FORMS["S1" if form in FIXED else form][1]
        rows.append(score(form, q, panels, nagel))
        dev = rows[-1][rows[-1].set.isin(DEVELOPMENT)]
        chi2 = float((dev.rms**2 * dev.rows).sum() / dev.rows.sum())
        print(f"{form}: " + ", ".join(f"{n} {v:.4g}" for n, v in zip(names, q, strict=True))
              + f"; development chi2 per row {chi2:.2f}; steady state at 7 Hz "
              f"{amplitudes(form, q, CONDITION)[-1]:.3f}, at 4 Hz "
              f"{amplitudes(form, q, np.arange(0, 20000, 250.0))[-1]:.3f}; curare leaves "
              + ", ".join(f"{curare(form, q, *v):.3f} at {k} ({nagel[k]:.3f})"
                          for k, v in NAGEL_TRAINS.items()))  # fmt: skip
    table = pd.concat(rows, ignore_index=True)
    print("\nper set: the share of rows inside 2 SEM, the mean signed residual in SEM, the verdict")
    cell = [f"{r.share:.2f} {r.bias:+.2f} {'holds' if r.holds else 'MISS'}"
            for r in table.itertuples()]  # fmt: skip
    wide = table.assign(cell=cell).pivot_table("cell", "set", "form", aggfunc="first")
    print(wide[list(qs)].to_string())
    table.to_parquet(OUT, index=False)
    return qs, table


def print_release(panels: dict) -> str:
    """Fig 8G against the two readings over the cloud's own span; the reading it takes."""
    # Every reading passes through the first pulse's (1, 1), so a line drawn to it hides the
    # difference. The recording's line is carried by the cloud, and so is each reading's here.
    g = panels["8G CV squared ratio on amplitude ratio"].set_index("x_unit")
    slope, intercept = g.value["line at 1"] - g.value["line at 0"], g.value["line at 0"]
    centre = g.loc["the cloud's ink centroid"]
    a = np.linspace(g.x["the cloud's left edge"], g.x["the cloud's right edge"], 50)
    print(f"\nFig 8G: the grey line has slope {slope:.3f} and intercept {intercept:.3f}; the "
          f"cloud's ink centres on ({centre.x:.3f}, {centre.value:.3f}) and spans "
          f"{a[0]:.3f} to {a[-1]:.3f}")  # fmt: skip
    taken = []
    for reading in READINGS:
        got = np.polyfit(a, cv2_ratio(a, reading), 1)
        at_cloud = float(cv2_ratio(np.array([centre.x]), reading)[0])
        ok = abs(got[0] - slope) <= SLOPE_BAR
        taken += [reading] if ok else []
        print(
            f"  {reading}: slope {got[0]:.3f}, intercept {got[1]:.3f}, {at_cloud:.3f} at the "
            f"cloud's amplitude: {'inside' if ok else 'outside'} {SLOPE_BAR} of the line"
        )
    return taken[0] if len(taken) == 1 else "mean"


def report(c: connectome.Connectome) -> tuple[dict[str, tuple], str, str, bool]:
    """The forms, the release test and branches 1 and 2: constants, best form, reading, held."""
    model_identity.print_identity(c, lif.Params(gain=lif.NETWORK_GAIN))
    panels = load()
    qs, table = print_forms(panels)
    vm2 = table[table.set.isin([*HELD_OUT, *CHARGE])]
    rms = vm2.groupby("form").rms.mean()
    # the declared forms only, and the fewer constants where two score alike
    best = min(DECLARED, key=lambda f: (round(rms[f], 2), len(FORMS[f][1])))
    print("\nheld-out VM2 rms in SEM per form: " + ", ".join(f"{k} {rms[k]:.2f}" for k in qs))
    reading = print_release(panels)
    mine = vm2[vm2.form == best]
    held = bool(mine.holds.all())
    seven = table[table.set.isin(SEVEN_HZ)].groupby("form").holds.all()
    dm4 = table[table.set.isin(DM4)].groupby("form").holds.all()
    print(f"\nbranch 1, adopt: {best} {'holds' if held else 'misses'} the held-out VM2 sets ("
          + ", ".join(f"{r.set} {'holds' if r.holds else 'MISS'}" for r in mine.itertuples())
          + ")")  # fmt: skip
    print("branch 2, the census and the interval history are the variable: the 7 Hz rows hold "
          "under " + (", ".join(f for f in DECLARED if seven[f]) or "no declared form")
          + "; DM4's 4 Hz train holds under " + (", ".join(f for f in qs if dm4[f]) or "none")
          + ", and all three 7 Hz rows with it under "
          + (", ".join(f for f in qs if dm4[f] and seven[f]) or "none"))  # fmt: skip
    return qs, best, reading, held


def main() -> int:
    start = time.time()
    report(connectome.load())
    print(f"{time.time() - start:.0f} s; `python census.py` adds the input model and the verdict")
    return 0


if __name__ == "__main__":
    sys.exit(main())
