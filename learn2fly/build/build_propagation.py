"""Franconville 2018's OSF tables -> propagation.TARGETS, a row per pair, pulse count, condition."""

# ruff: noqa: T201 - the printed counts are the gate

from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from learn2fly.validation import propagation

OSF = "https://osf.io/download/"
GITHUB = "https://raw.githubusercontent.com/romainFr/CX-Functional-Analysis/master/"
FILES = {
    "stats_per_pair.csv": OSF + "bngx4/",
    "stats_per_run.csv": OSF + "9vnqp/",
    "stats_mecamylamine.csv": OSF + "w4x39/",
    "stats_picrotoxin.csv": OSF + "5a7a0d519f6c6e0010982774/",
    "LinesAndTypes.csv": GITHUB + "LinesAndTypes.csv",
    "labbookTable.csv": GITHUB + "labbookTable.csv",
    "supp1.csv": "https://cdn.elifesciences.org/articles/37017/elife-37017-supp1-v2.csv",
}
# The drug ratio reads the runs this long into the drug over the runs this long before it,
# in minutes, per fly, then the median over flies.
BEFORE, DURING = (-4.0, 0.0), (6.0, 11.0)
COLUMNS = [
    "pre", "post", "pulses", "condition", "integNorm", "distanceNorm", "signif1", "expType",
    "n", "ratio", "mapped",
]  # fmt: skip


def download() -> None:
    Path(propagation.DATA).mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not Path(propagation.DATA + name).exists():
            urlretrieve(url, propagation.DATA + name)  # noqa: S310 - fixed https URLs


def named(df: pd.DataFrame) -> pd.DataFrame:
    """`cellPair` long names -> Franconville type names in `pre` and `post`."""
    lines = pd.read_csv(propagation.DATA + "LinesAndTypes.csv")
    name = dict(zip(lines["Type Description"], lines["New Type Name"], strict=True))
    ends = df.cellPair.str.split("-to-", expand=True)
    out = df.assign(pre=ends[0].map(name), post=ends[1].map(name)).replace("Δ7", "Delta7")
    if out[["pre", "post"]].isna().any().any():
        msg = f"unnamed long names: {sorted(set(ends.to_numpy().ravel()) - set(name))}"
        raise ValueError(msg)
    return out


def intact() -> pd.DataFrame:
    s = named(pd.read_csv(propagation.DATA + "stats_per_pair.csv"))
    return pd.DataFrame({
        "pre": s.pre, "post": s.post, "pulses": s.nPulses_median.astype(int),
        "condition": "intact", "integNorm": s.integNorm, "distanceNorm": s.distanceNorm,
        "signif1": s.signif1.astype(bool), "expType": s.expType, "n": s.n, "ratio": float("nan"),
    })  # fmt: skip


def drug(condition: str) -> pd.DataFrame:
    """Per pair: the median over flies of each fly's during-over-before median integNorm."""
    runs = named(pd.read_csv(propagation.DATA + f"stats_{condition}.csv"))
    phase = pd.cut(runs.timeToDrug, [BEFORE[0], BEFORE[1], DURING[0], DURING[1]],
                   labels=["before", "wash-in", "during"], right=False)  # fmt: skip
    by = runs.assign(phase=phase).groupby(["pre", "post", "experiment", "phase"], observed=True)
    per_fly = by.integNorm_median.median().unstack("phase")  # noqa: PD010 - a reshape only
    ratio = (per_fly.during / per_fly.before).groupby(["pre", "post"]).agg(["median", "count"])
    ratio = ratio.reset_index()
    return pd.DataFrame({
        "pre": ratio.pre, "post": ratio.post,
        "pulses": int(runs.nPulses_median.mode().iloc[0]), "condition": condition,
        "integNorm": float("nan"), "distanceNorm": float("nan"), "signif1": False,
        "expType": "drug", "n": ratio["count"], "ratio": ratio["median"],
    })  # fmt: skip


def main() -> int:
    download()
    df = pd.concat([intact(), *(drug(name) for name in propagation.DRUGS)], ignore_index=True)
    df["mapped"] = df.pre.isin(propagation.TYPES) & df.post.isin(propagation.TYPES)
    df = df[COLUMNS]
    df.to_parquet(propagation.TARGETS, index=False)
    at = df[df.condition == "intact"]
    pairs = at.drop_duplicates(["pre", "post"])
    print(f"{len(pairs)} pairs tested at {sorted(at.pulses.unique().tolist())} pulses, "
          f"{pairs.mapped.sum()} map: {pairs[pairs.mapped].expType.value_counts().to_dict()}; "
          f"dropped: {pairs[~pairs.mapped].expType.value_counts().to_dict()}")  # fmt: skip
    for name in propagation.DRUGS:
        d = df[df.condition == name]
        print(f"{name}: {len(d)} pairs, {d.mapped.sum()} map; flies per pair {d.n.min()} to "
              f"{d.n.max()}, ratio {d.ratio.min():.2f} to {d.ratio.max():.2f}")  # fmt: skip
    print(f"{len(df)} rows -> {propagation.TARGETS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
