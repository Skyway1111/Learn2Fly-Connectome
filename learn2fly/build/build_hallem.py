"""Hallem and Carlson 2006's dose series, tabulated from Table S2, and the dose model on it."""

# ruff: noqa: T201 - the printed tables are the gate

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pymupdf

from learn2fly import DATA

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is chosen before pyplot loads

D = f"{DATA}/"
PDF = D + "papers/hallem-carlson-2006/mmc1.pdf"  # Cell's mmc1, ars.els-cdn.com serves it
DOOR = D + "hallem-2006/"  # DoOR.data's Or*.csv, the same screen at 10^-2
OUT = D + "hallem-2006/dose.parquet"
OVERLAY = D + "hallem-2006/overlay-table-s2.png"
S1_PAGE, S2_PAGE = 3, 4  # Table S1, the 110-odorant screen; Table S2, the dose and fruit series
RECEPTORS = 24  # both tables' column count, read back from their own headers
DECADES = (-2, -4, -6, -8)
DOSE_ODOURS = (
    "ethyl acetate", "pentyl acetate", "ethyl butyrate", "methyl salicylate", "1-hexanol",
    "1-octen-3-ol", "E2-hexenal", "2,3-butanedione", "2-heptanone", "geranyl acetate",
)  # fmt: skip
SFR_ROW = "spontaneous firing rate"
LINE_TOL = 4.0  # points of vertical centre inside which two words share a table row
NUMBER = re.compile(r"-?\d+(\.\d+)?")
FLOOR_HZ = 20.0  # below this a pair's 10^-2 point carries no usable position on the curve
EPS = 0.002  # the normalised response is clipped into (EPS, 1 - EPS) before the logit
SLOPES = np.arange(0.05, 3.001, 0.01)  # the Hill slope grid, decades^-1
FRACTIONS = np.arange(0.02, 1.0, 0.002)  # the comparison form's retained fraction per decade
LINEAR_FRACTION = 0.1  # step 6's scaling: the rate falls with the dilution
DOOR_MATCH = 0.95  # of Table S1's names DoOR carries, this share must equal S1 plus the sfr
ADOPTED = "hill, one slope"  # the per-receptor slope is refused by the held-out check


def lines(page: pymupdf.Page) -> list[list[tuple]]:
    """The page's words grouped into table rows by their vertical centre."""
    words = sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    out: list[list[tuple]] = []
    y = None
    for w in words:
        centre = (w[1] + w[3]) / 2
        if y is None or abs(centre - y) > LINE_TOL:
            out.append([])
            y = centre
        out[-1].append(w)
    return out


def read(page: pymupdf.Page) -> pd.DataFrame:
    """One table: its own receptor header, then every row of RECEPTORS numbers, by row label."""
    header, rows = None, {}
    for line in lines(page):
        words = [w[4] for w in line]
        if len(words) == RECEPTORS and all(re.fullmatch(r"\d+[a-z]", w) for w in words):
            header = ["Or" + w for w in words]
        elif len(words) > RECEPTORS and all(NUMBER.fullmatch(w) for w in words[-RECEPTORS:]):
            label = " ".join(words[: len(words) - RECEPTORS]).strip()
            rows[label] = [float(w) for w in words[-RECEPTORS:]]
    if header is None or not rows:
        raise RuntimeError(f"page {page.number}: no {RECEPTORS}-receptor header or rows")
    return pd.DataFrame(rows, index=header).T


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table S1, the 110-odorant screen with its spontaneous row, and Table S2's dose series."""
    with pymupdf.open(PDF) as pdf:
        return read(pdf[S1_PAGE]), read(pdf[S2_PAGE])


def series(s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
    """Every dose point long: its receptor, odour, decade, rate, 10^-2 pin and ceiling."""
    ceiling = s1.drop(index=SFR_ROW).max()
    rows = [
        (r, odour, c, s2.loc[f"{odour} {c}", r], s2.loc[f"{odour} -2", r], ceiling[r])
        for odour in DOSE_ODOURS
        for c in DECADES
        for r in s1.columns
    ]
    return pd.DataFrame(
        rows, columns=["receptor", "odour", "log_dilution", "hz", "hz_1e2", "ceiling"]
    )


def hill(hz_1e2: np.ndarray, ceiling: np.ndarray, log_dilution: np.ndarray,
         n: float | np.ndarray) -> np.ndarray:  # fmt: skip
    """The rate `n` decades' worth of dilution below a pair pinned at its 10^-2 rate."""
    y = np.clip(np.asarray(hz_1e2) / np.asarray(ceiling), EPS, 1 - EPS)
    z = np.log10(y / (1 - y)) + np.asarray(n) * (np.asarray(log_dilution) + 2)
    return np.asarray(ceiling) / (1 + 10.0**-z)


def fit(df: pd.DataFrame) -> float:
    """The slope that minimises squared error in Hz over the held decades of `df`."""
    err = [((hill(df.hz_1e2, df.ceiling, df.log_dilution, n) - df.hz) ** 2).sum() for n in SLOPES]
    return float(SLOPES[int(np.argmin(err))])


def fraction(df: pd.DataFrame) -> float:
    """The comparison form: one retained fraction per decade, no ceiling and no saturation."""
    err = [((df.hz_1e2 * f ** -(df.log_dilution + 2) - df.hz) ** 2).sum() for f in FRACTIONS]
    return float(FRACTIONS[int(np.argmin(err))])


def forms(df: pd.DataFrame, train: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each candidate's prediction for `df`'s rows, with every constant fitted on `train`."""
    n, f = fit(train), fraction(train)
    per = {r: fit(g) for r, g in train.groupby("receptor")}
    return {
        "hill, one slope": hill(df.hz_1e2, df.ceiling, df.log_dilution, n),
        "hill, per receptor": hill(
            df.hz_1e2, df.ceiling, df.log_dilution, df.receptor.map(per).fillna(n).to_numpy()
        ),  # fmt: skip
        "fraction per decade": df.hz_1e2 * f ** -(df.log_dilution + 2),
        "linear in dilution": df.hz_1e2 * LINEAR_FRACTION ** -(df.log_dilution + 2),
    }


def held_out(live: pd.DataFrame) -> pd.DataFrame:
    """Leave one odorant out: every constant refitted without it, then its series predicted."""
    got: dict[str, list] = {}
    obs = []
    for odour in DOSE_ODOURS:
        test = live[live.odour == odour]
        obs.append(test.hz.to_numpy())
        for name, pred in forms(test, live[live.odour != odour]).items():
            got.setdefault(name, []).append(np.asarray(pred))
    obs = np.concatenate(obs)
    at = np.concatenate(
        [live[live.odour == odour].log_dilution.to_numpy() for odour in DOSE_ODOURS]
    )
    rows = [
        (
            name,
            np.sqrt((e**2).mean()),
            np.median(abs(e)),
            e.mean(),
            *(np.sqrt((e[at == c] ** 2).mean()) for c in DECADES[1:]),
        )  # fmt: skip
        for name, v in got.items()
        for e in [np.concatenate(v) - obs]
    ]
    return pd.DataFrame(rows, columns=["form", "rms_hz", "median_abs_hz", "bias_hz",
                                       *(f"rms_1e{c}" for c in DECADES[1:])])  # fmt: skip


def door_check(s1: pd.DataFrame) -> tuple[int, int]:
    """DoOR's Hallem.2006.EN against Table S1 plus the spontaneous rate: names seen, names equal."""
    same, seen = 0, 0
    for receptor in s1.columns:
        csv = pd.read_csv(f"{DOOR}{receptor}.csv", sep=";")
        col: dict[str, float] = {}
        for name, value in zip(
            csv.Name.astype(str).str.lower(), csv["Hallem.2006.EN"], strict=True
        ):
            col.setdefault(name, value)
        for name, value in s1.drop(index=SFR_ROW)[receptor].items():
            got = col.get(name.lower(), np.nan)
            if not np.isfinite(got):
                continue
            seen += 1
            same += abs(got - value - s1.loc[SFR_ROW, receptor]) < 0.5
    return seen, same


def spread(s2: pd.DataFrame) -> pd.Series:
    """Fig 7C's collapse: the ten odour vectors' mean pairwise distance at each decade."""
    out = {}
    for c in DECADES:
        v = s2.loc[[f"{odour} {c}" for odour in DOSE_ODOURS]].to_numpy()
        d = np.linalg.norm(v[:, None, :] - v[None, :, :], axis=2)
        out[c] = float(d[np.triu_indices(len(v), 1)].mean())
    return pd.Series(out)


def overlay(live: pd.DataFrame, n: float) -> None:
    """Every receptor's tabulated points against the curves its 10^-2 pins put them on."""
    names = sorted(live.receptor.unique())
    fig, axes = plt.subplots(4, 6, figsize=(18, 11), sharex=True)
    grid = np.linspace(-8.5, -1.5, 60)
    for ax, receptor in zip(axes.ravel(), names, strict=False):
        g = live[live.receptor == receptor]
        for odour, s in g.groupby("odour"):
            pin, ceiling = s.hz_1e2.iloc[0], s.ceiling.iloc[0]
            line = ax.plot(grid, hill(np.full_like(grid, pin), np.full_like(grid, ceiling),
                                      grid, n), lw=1)  # fmt: skip
            ax.plot(s.log_dilution, s.hz, "o", ms=3, color=line[0].get_color(), label=odour)
            # the 10^-2 point is the pin, not a fitted point: open circles, never filled
            ax.plot(-2, pin, "o", ms=5, mfc="none", color=line[0].get_color())
        ax.set_title(f"{receptor}, R_max {g.ceiling.iloc[0]:.0f} Hz", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(names) :]:
        ax.axis("off")
    fig.supxlabel("log10 dilution")
    fig.supylabel("spikes/s above spontaneous")
    fig.suptitle(f"Hallem 2006 Table S2 against the fitted dose model, one slope n = {n:.2f}")
    fig.tight_layout()
    fig.savefig(OVERLAY, dpi=110)
    plt.close(fig)


def main() -> int:
    """Nonzero unless every calibration check passes and the Hill form beats the linear one."""
    s1, s2 = tables()
    dose = series(s1, s2)
    pinned = s2.loc[[f"{o} -2" for o in DOSE_ODOURS]].to_numpy()
    gap = float(np.abs(pinned - s1.loc[list(DOSE_ODOURS)].to_numpy()).max())
    seen, same = door_check(s1)
    apart = spread(s2)
    print(f"Table S1 {s1.shape[0] - 1} odorants x {s1.shape[1]} receptors plus the spontaneous "
          f"row; Table S2 {s2.shape[0]} rows, {len(DOSE_ODOURS)} odorants x {len(DECADES)} "
          f"decades plus the fruit series")  # fmt: skip
    print(f"calibration: Table S2's 10^-2 block against Table S1's own rows, max |diff| {gap:g}")
    print(f"calibration: DoOR's Hallem.2006.EN equals Table S1 plus the spontaneous rate on "
          f"{same} of {seen} matched names, {same / seen:.1%}")  # fmt: skip
    print("calibration: Fig 7C's collapse, the ten odour vectors' mean pairwise distance, "
          + ", ".join(f"10^{c}: {v:.0f}" for c, v in apart.items()))  # fmt: skip

    live = dose[(dose.hz_1e2 >= FLOOR_HZ) & (dose.log_dilution < -2)].reset_index(drop=True)
    n = fit(live)
    print("\nwhat the table says before any fit")
    floor = dose[dose.log_dilution == -8].hz
    print(f"  the 10^-8 block sits at the floor `door_rates` clips to: mean {floor.mean():.1f}, "
          f"SD {floor.std():.1f}, range {floor.min():.0f} to {floor.max():.0f} Hz")  # fmt: skip
    kept = live[live.log_dilution == -4].hz / live[live.log_dilution == -4].hz_1e2
    print(f"  over two decades a pair keeps a median {kept.median():.2f} of its 10^-2 rate, "
          f"quartiles {kept.quantile(0.25):.2f} to {kept.quantile(0.75):.2f}, against the 0.01 a "
          f"linear scaling keeps")  # fmt: skip
    past = live[(live.log_dilution == -4) & (live.hz > live.hz_1e2)]
    print(f"  {len(past)} of {(live.log_dilution == -4).sum()} pairs read higher at 10^-4 than at "
          f"10^-2, median excess {(past.hz - past.hz_1e2).median():.0f} Hz: the 10^-2 point is "
          f"past their peak and a monotone curve under-predicts them")  # fmt: skip
    from learn2fly.mushroom_body import (
        kenyon,  # noqa: PLC0415 - only the ceiling comparison needs DoOR's merged matrix
    )

    door = kenyon._ceilings().reindex(s1.columns) * (1 - kenyon.DOSE_EPS)
    screen = s1.drop(index=SFR_ROW).max() + s1.loc[SFR_ROW]
    ratio = door / screen
    print(f"  the DoOR ceilings `dose_rates` uses against Hallem's own screen maxima on these "
          f"{len(door)} receptors: r {np.corrcoef(door, screen)[0, 1]:.2f}, median ratio "
          f"{ratio.median():.2f}, range {ratio.min():.2f} to {ratio.max():.2f}, worst "
          f"{ratio.idxmin()} at {door[ratio.idxmin()]:.0f} against {screen[ratio.idxmin()]:.0f} Hz")  # fmt: skip
    print(f"\n{len(live)} held points over {live.groupby(['receptor', 'odour']).ngroups} pairs "
          f"whose 10^-2 rate clears {FLOOR_HZ:g} Hz, on {live.receptor.nunique()} receptors; "
          f"fitted slope n = {n:.2f} per decade, retained fraction {fraction(live):.3f}")  # fmt: skip
    out = held_out(live)
    print("\nleave one odorant out, predicting 10^-4, 10^-6 and 10^-8 from the 10^-2 pin")
    print("  " + out.round(2).to_string(index=False).replace("\n", "\n  "))

    rows = []
    for receptor, g in live.groupby("receptor"):
        own = fit(g)
        rows.append((receptor, g.ceiling.iloc[0], len(g), g.odour.nunique(), own,
                     float(np.sqrt(((hill(g.hz_1e2, g.ceiling, g.log_dilution, n) - g.hz) ** 2).mean())),
                     float(np.sqrt(((hill(g.hz_1e2, g.ceiling, g.log_dilution, own) - g.hz) ** 2).mean()))))  # fmt: skip
    per = pd.DataFrame(rows, columns=["receptor", "ceiling_hz", "points", "odours", "own_slope",
                                      "rms_shared_hz", "rms_own_hz"])  # fmt: skip
    print("\nper receptor, the shared slope's residual against its own fitted slope's")
    print("  " + per.round(2).to_string(index=False).replace("\n", "\n  "))

    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    dose.assign(slope=n).to_parquet(OUT, index=False)
    overlay(live, n)
    e = out.set_index("form")
    ok = gap == 0 and same / seen >= DOOR_MATCH and apart.is_monotonic_decreasing
    ok &= e.rms_hz[ADOPTED] < e.rms_hz["linear in dilution"]
    ok &= e.median_abs_hz[ADOPTED] < e.median_abs_hz["fraction per decade"]
    ok &= abs(e.bias_hz[ADOPTED]) < abs(e.bias_hz["fraction per decade"])
    print(f"\n{len(dose)} rows -> {OUT}, overlay {OVERLAY}; declared DOSE_HILL {n:.2f}. "
          f"'fraction per decade' is one scalar per decade, so it moves no ORN correlation and "
          f"has no ceiling above 10^-2; it is the null, not a candidate. "
          f"{'checks pass' if ok else 'CHECKS FAIL'}")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
