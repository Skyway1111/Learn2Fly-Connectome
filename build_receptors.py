"""Digitize the GABA-B traces into TARGETS and fit one exponential per target family:
Wilson and Laurent 2005 Fig 2 (the PN's picrotoxin-sensitive and CGP54626-sensitive components,
the LN's picrotoxin remainder) and Inada 2017 Fig 4B and 5B (a KC's offset after its own spikes,
a KC under APL light with and without the antagonists)."""

# ruff: noqa: T201, PLR2004 - the printed table is the gate; the numbers are pixels and colours

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, optimize

import lif

PAPERS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/papers/"
TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/receptors/gabab.parquet"
# The family each digitized target reads as, and the pinned pair per family
FAMILY = {"PN": ("class", "ALPN"), "LN": ("class", "ALLN"), "KC": ("class", "Kenyon_Cell")}
COLUMNS = ["family", "panel", "condition", "t_ms", "value_mv"]
# Per panel: image, family, the trace box (x0, x1, y0, y1), the pixel columns time runs from
# (the GABA pulse's arrow or the light's onset) and the scale bar's box, mV and ms.
WL = "wilson-laurent-2005/zns0400508600002.jpg"
PANELS = {
    # Fig 2C3: the two subtracted components of a PN's GABA response, both black, crossing once;
    # the box starts under the pulse's arrow and left of the trace's first column.
    "wl_c3": (WL, "PN", (405, 557, 597, 668), 426, (559, 586, 584, 617), 4.0, 500.0),
    # Fig 5B: a KC under APL light (orange bar) in saline, picrotoxin, and both antagonists.
    "inada_5b": ("inada-2017/page6.png", "KC", (522, 812, 340, 478), 569, (740, 780, 412, 459),
                 4.0, 500.0),
    # Fig 4B: an a'/b' KC's offset after 500 ms of current, the red trace; the 1 s, 20 mV bar.
    "inada_4b": ("inada-2017/page5.png", "KC", (405, 640, 560, 662), 411, (739, 771, 589, 618),
                 20.0, 1000.0),
}  # fmt: skip
LIGHT_OFF_PX = 650  # Fig 5B: the light bar's last column
STEP_OFF_PX = 428  # Fig 4B: the current step's last column
DARK = 140  # a trace pixel in the grey Wilson and Laurent JPG is under this
BASELINE_PX = 16  # columns of baseline read before a pulse or a light
SLOW_PEAK_PX = (452, 472)  # Fig 2C3: the columns the slow component peaks in
TEXT_ROW = 654  # Fig 2C3: the labels' text starts at this row
LABEL_ROW = 605  # Fig 4B: the class label sits above this row
# Wilson and Laurent's population shares, the picrotoxin-resistant fraction of the GABA
# hyperpolarisation: PNs 1 - 0.46 (+- 0.05, n 14), LNs 1 - 0.98 (+- 0.03, n 6). The C3
# trace's own ratio is printed beside the PN's as the check.
WL_SHARE = {"PN": 1 - 0.46, "LN": 1 - 0.98}
KC_PTX_LEFT, KC_PTX_CGP_LEFT = 0.61, 0.26  # Inada Fig 5C, build_kenyon.py's rows
INADA_GREY = {"saline": (0, 60), "ptx": (150, 182), "ptx_cgp": (190, 216)}  # Fig 5B's greys

_images: dict[str, np.ndarray] = {}


def image(name: str) -> np.ndarray:
    if name not in _images:
        _images[name] = np.asarray(Image.open(PAPERS + name).convert("RGB")).astype(int)
    return _images[name]


def runs(column: np.ndarray) -> list[float]:
    """The centre row of each run of True in a boolean column."""
    lab, n = ndimage.label(column)
    return [float(np.flatnonzero(lab == k).mean()) for k in range(1, n + 1)]


WINDOW = 14  # px: a run further than this from a trace's extrapolation is a label or a leader


def clean(mask: np.ndarray, min_px: int = 100) -> np.ndarray:
    """The mask without its small connected components: specks, letters and label leaders."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    big = np.flatnonzero(np.bincount(lab.ravel())[1:] >= min_px) + 1
    return np.isin(lab, big)


def track(mask: np.ndarray, x_start: int, n_traces: int, y_start: float | None = None) -> np.ndarray:
    """Per column from x_start, the row of each of n_traces traces, (columns, n_traces).

    A trace starts at the run nearest `y_start` (the runs' mean when None) and continues along
    its own extrapolated slope, taking the nearest run within WINDOW; where the traces merge
    into one run they share it, and a column without a run holds the last row."""
    y = np.full((mask.shape[1], n_traces), np.nan)
    x_start = next(x for x in range(x_start, mask.shape[1]) if runs(mask[:, x]))
    first = runs(mask[:, x_start])
    y[x_start] = np.mean(first) if y_start is None else min(first, key=lambda r: abs(r - y_start))
    for x in range(x_start + 1, mask.shape[1]):
        slope = y[x - 1] - y[x - 2] if x >= x_start + 2 else np.zeros(n_traces)
        predicted = y[x - 1] + slope
        for k in range(n_traces):
            near = [r for r in runs(mask[:, x]) if abs(r - predicted[k]) <= WINDOW]
            y[x, k] = min(near, key=lambda r, p=predicted[k]: abs(r - p)) if near else y[x - 1, k]
    y[:x_start] = y[x_start]  # the columns before the first run hold its row
    return y


def calibrate(bar: tuple[int, int, int, int], mv: float, ms: float) -> tuple[float, float]:
    """Pixels per mV and ms per pixel from the scale bar's box (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = bar
    return (y1 - y0) / mv, ms / (x1 - x0)


def digitize_wl(panel: str = "wl_c3") -> pd.DataFrame:
    """Wilson and Laurent 2005 Fig 2C3: the CGP54626-sensitive component from its peak on.

    The two components are one black line each and their labels' leaders touch them, so the
    slow one is read from its peak, the deepest run after the crossing (SLOW_PEAK_PX) above the
    label text (TEXT_ROW), and followed to the baseline; the fast component's decay is not a
    receptor constant and the share comes from the paper's population number (WL_SHARE)."""
    name, family, (x0, x1, y0, y1), x_pulse, bar, mv, ms = PANELS[panel]
    im = image(name)[y0:y1, x0:x1].mean(-1)
    mask = im < DARK
    mask[TEXT_ROW - y0 :] = False
    px_mv, ms_px = calibrate(bar, mv, ms)
    # the baseline is the topmost run before the pulse: a label's leader shares those columns
    base = np.mean([min(runs(mask[:, x])) for x in range(x_pulse - x0 - BASELINE_PX, x_pulse - x0 - 3)])
    a, b = (x - x0 for x in SLOW_PEAK_PX)
    deepest = [max(runs(mask[:, x]) or [0]) for x in range(a, b)]
    peak = a + int(np.argmax(deepest))
    y = track(mask, peak, 1, y_start=max(deepest))[:, 0]
    t = (np.arange(mask.shape[1]) - (x_pulse - x0)) * ms_px
    rows = [(family, panel, "gaba_b", float(t[i]), float((base - y[i]) / px_mv))
            for i in range(peak, mask.shape[1])]  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS)


def digitize_inada_5b() -> pd.DataFrame:
    """Inada Fig 5B: one trace per grey level, the light on from the bar's first column."""
    name, family, (x0, x1, y0, y1), x_on, bar, mv, ms = PANELS["inada_5b"]
    rgb = image(name)[y0:y1, x0:x1]
    grey, sat = rgb.mean(-1), rgb.max(-1) - rgb.min(-1)
    px_mv, ms_px = calibrate(bar, mv, ms)
    rows = []
    bx0, bx1, by0, by1 = bar
    darker = np.zeros(grey.shape, bool)  # a darker trace's anti-aliased edge is not a lighter one
    for cond, (lo, hi) in INADA_GREY.items():
        mask = (grey >= lo) & (grey < hi) & (sat < 30) & ~darker
        mask[by0 - y0 - 2 : by1 - y0 + 3, bx0 - x0 - 2 : bx1 - x0 + 3] = False  # the scale bar
        mask = clean(mask)
        darker |= ndimage.binary_dilation(mask, iterations=2)
        y = track(mask, 0, 1)[:, 0]  # continuity, so a label or its leader is passed over
        base = np.nanmean(y[x_on - x0 - 40 : x_on - x0 - 4])
        t = (np.arange(mask.shape[1]) - (x_on - x0)) * ms_px
        rows += [(family, "inada_5b", cond, float(t[i]), float((base - y[i]) / px_mv))
                 for i in range(x_on - x0 - 40, mask.shape[1])]  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS)


def digitize_inada_4b() -> pd.DataFrame:
    """Inada Fig 4B: the a'/b' KC's red trace below its label, time from the step's onset."""
    name, family, (x0, x1, y0, y1), x_on, bar, mv, ms = PANELS["inada_4b"]
    rgb = image(name)[y0:y1, x0:x1]
    red = (rgb[..., 0] > 170) & (rgb[..., 1] < 110) & (rgb[..., 2] < 110)
    red[: LABEL_ROW - y0] = False  # the red class label above the trace; the step's spikes too
    px_mv, ms_px = calibrate(bar, mv, ms)
    y = np.array([np.median(np.flatnonzero(col)) if col.any() else np.nan for col in red.T])
    last = int(np.flatnonzero(~np.isnan(y)).max())  # the trace ends before the panel does
    y = pd.Series(y[: last + 1]).interpolate(limit_direction="both").to_numpy()
    base = np.median(y[: x_on - x0])  # the trace's own level before the current step
    t = (np.arange(y.size) - (x_on - x0)) * ms_px
    rows = [(family, "inada_4b", "step", float(t[i]), float((base - y[i]) / px_mv))
            for i in range(y.size)]  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS)


def decay(t: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
    """A exp(-t / tau) from the trace's most negative point on: amplitude, tau ms, RMS mV."""
    at = np.argmin(v)
    t, v = t[at:] - t[at], v[at:]
    (a, tau), _ = optimize.curve_fit(
        lambda t, a, tau: a * np.exp(-t / tau), t, v, p0=(v[0], 500.0), bounds=([-50, 10], [0, 10_000])
    )
    return float(a), float(tau), float(np.sqrt(((v - a * np.exp(-t / tau)) ** 2).mean()))


def component(df: pd.DataFrame, panel: str, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """Trace `a` minus trace `b` on `a`'s samples: the antagonist-sensitive component."""
    x, y = (df[(df.panel == panel) & (df.condition == c)] for c in (a, b))
    return x.t_ms.to_numpy(), x.value_mv.to_numpy() - np.interp(x.t_ms, y.t_ms, y.value_mv)


def fits(df: pd.DataFrame) -> pd.DataFrame:
    """Per family: the slow route's voltage share, its conductance share and tau, residuals."""
    rows = []
    c3 = df[df.panel == "wl_c3"]
    amp, tau, rms = decay(c3.t_ms.to_numpy(), c3.value_mv.to_numpy())
    rows.append(("PN", "wl_c3", np.nan, tau, amp, rms))
    for fam, share in WL_SHARE.items():
        rows.append((fam, "wl_text", share, np.nan, np.nan, np.nan))
    # The KC's tau is the picrotoxin-resistant trace's decay once the light is off, the receptor
    # read; the CGP54626-sensitive difference gives this trace's own share beside Fig 5C's.
    five = df[df.panel == "inada_5b"]
    ptx = five[five.condition == "ptx"]
    t, v = ptx.t_ms.to_numpy(), ptx.value_mv.to_numpy()
    off = t > (LIGHT_OFF_PX - PANELS["inada_5b"][3]) * calibrate(*PANELS["inada_5b"][4:7])[1]
    amp, tau, rms = decay(t[off], v[off])
    _, diff = component(df, "inada_5b", "ptx", "ptx_cgp")
    saline = five[five.condition == "saline"].value_mv.min()
    rows.append(("KC", "inada_5b", diff.min() / saline, tau, amp, rms))
    # Fig 4B, the offset after a KC's own spikes, is the loop through APL: a prediction target
    # (to-do.md 9b), read here so the rerun can put the model's time course beside it.
    sub = df[(df.panel == "inada_4b")]
    t, v = sub.t_ms.to_numpy(), sub.value_mv.to_numpy()
    off = t > (STEP_OFF_PX - PANELS["inada_4b"][3]) * calibrate(*PANELS["inada_4b"][4:7])[1] + 30
    amp, tau, rms = decay(t[off], v[off])
    rows.append(("KC", "inada_4b", np.nan, tau, amp, rms))
    return pd.DataFrame(rows, columns=["family", "panel", "share_v", "tau_ms", "amp_mv", "rms_mv"])


def conductance_share(share_v: float, v_rest: float) -> float:
    """The slow route's conductance fraction that gives `share_v` of the voltage response at
    `v_rest` under the model's reversals: g_B (E_K - v) against g_A (E_I - v)."""
    b_over_a = (share_v / (v_rest - lif.E_K)) / ((1 - share_v) / (v_rest - lif.E_I))
    return b_over_a / (1 + b_over_a)


def overlay(df: pd.DataFrame) -> None:
    """The digitized samples drawn back onto each panel's crop, one PNG beside TARGETS."""
    tiles = []
    for panel, (name, _, (x0, x1, y0, y1), x_t0, bar, mv, ms) in PANELS.items():
        crop = image(name)[y0:y1, x0:x1].astype(np.uint8).copy()
        px_mv, ms_px = calibrate(bar, mv, ms)
        sub = df[df.panel == panel]
        for k, cond in enumerate(sub.condition.unique()):
            tr = sub[sub.condition == cond]
            xs = np.rint(tr.t_ms / ms_px + (x_t0 - x0)).astype(int)
            base = crop.shape[0] * 0.15 if "inada" in panel else crop.shape[0] * 0.3
            ys = np.rint(base - tr.value_mv * px_mv).astype(int)
            ok = (xs >= 0) & (xs < crop.shape[1]) & (ys >= 0) & (ys < crop.shape[0])
            crop[ys[ok], xs[ok]] = [[255, 0, 0], [0, 160, 0], [0, 0, 255]][k % 3]
        tiles.append(Image.fromarray(crop).resize((crop.shape[1] * 3, crop.shape[0] * 3)))
    sheet = Image.new("RGB", (max(t.width for t in tiles), sum(t.height for t in tiles)), "white")
    at = 0
    for t in tiles:
        sheet.paste(t, (0, at))
        at += t.height
    sheet.save(Path(TARGETS).with_name("digitized.png"))


def pins(table: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per family, (conductance share, tau ms): PN from Fig 2C3, KC's share from Inada Fig 5C's
    numbers (build_kenyon.py) and its tau from Fig 4B, LN's share from its picrotoxin remainder."""
    at = table.set_index("panel")
    # Inada Fig 5C: picrotoxin leaves 0.61 of the response and both antagonists 0.26, so the
    # CGP54626-sensitive part is 0.35 and the picrotoxin-sensitive 0.39; the share is within the
    # part the two antagonists identify, since the model's inhibition has only the two routes.
    kc_share_v = (KC_PTX_LEFT - KC_PTX_CGP_LEFT) / (1 - KC_PTX_CGP_LEFT)
    rest = lif.Params(gain=1.0).v_rest
    return {
        "PN": (conductance_share(WL_SHARE["PN"], rest), at.loc["wl_c3", "tau_ms"]),
        "LN": (conductance_share(WL_SHARE["LN"], rest), at.loc["wl_c3", "tau_ms"]),
        "KC": (conductance_share(kc_share_v, rest), at.loc["inada_5b", "tau_ms"]),
    }


def main() -> int:
    """Nonzero unless the pinned ROUTES shares and GABA_B taus match the fits."""
    df = pd.concat([digitize_wl(), digitize_inada_5b(), digitize_inada_4b()], ignore_index=True)
    Path(TARGETS).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TARGETS, index=False)
    overlay(df)
    table = fits(df)
    print(f"{len(df):,} samples over {df.panel.nunique()} panels -> {TARGETS}")
    print(f"  {'family':7s}{'panel':11s}{'voltage share':>14s}{'tau ms':>8s}{'amp mV':>8s}{'RMS mV':>8s}")
    for r in table.itertuples():
        print(f"  {r.family:7s}{r.panel:11s}{r.share_v:14.3f}{r.tau_ms:8.0f}{r.amp_mv:8.2f}{r.rms_mv:8.3f}")
    pinned = pins(table)
    print("\n  the pins: the slow route's conductance share at the family's rest and its tau")
    ok = True
    for fam, (share, tau) in pinned.items():
        key = (("nt", "gaba"), FAMILY[fam])
        have = lif.GABA_B_ROUTES.get(key, (1.0, 0.0))[1], lif.GABA_B.get(FAMILY[fam], lif.TAU_GB)
        ok &= bool(np.isclose(share, have[0], rtol=1e-3) and np.isclose(tau, have[1], rtol=1e-3))
        print(f"  {fam:3s} share {share:.4f} ({have[0]:.4f} pinned), tau {tau:.1f} ms ({have[1]:.1f} pinned)")
    print("pinned GABA_B_ROUTES and GABA_B match" if ok else "PINNED DRIFT: paste the pins")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
