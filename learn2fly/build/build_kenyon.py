"""Inada, Tsuchimoto and Kazama 2017's Kenyon-cell recordings -> kenyon.TARGETS, one row per
observable and class, from the text where a number is printed and from the figure panels
otherwise (research/mushroom-body/physiology.md "The measurements")."""

# ruff: noqa: T201 - the printed counts are the gate

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from learn2fly.mushroom_body import kenyon

# observable, class, value, sem, n, role, source. `role` is calibration or withheld
# (research/mushroom-body/physiology.md "Calibration and prediction"). A panel read carries the
# panel; a printed number carries the sentence's location.
ROWS = [
    # calibration: Fig 2A input resistance in GOhm, Fig 2B rate at a held potential in Hz,
    # Fig 2C threshold in mV
    ("r_in_gohm", "a/b", 10.9, 1.1, 24, "calibration", "Fig 2A, panel"),
    ("r_in_gohm", "a'/b'", 11.5, 1.3, 19, "calibration", "Fig 2A, panel"),
    ("r_in_gohm", "g", 9.4, 0.6, 33, "calibration", "Fig 2A, panel"),
    ("rate_hz_at_-30", "a/b", 8.0, None, 10, "calibration", "Fig 2B, panel"),
    ("rate_hz_at_-30", "a'/b'", 14.0, None, 15, "calibration", "Fig 2B, panel"),
    ("rate_hz_at_-30", "g", 4.0, None, 7, "calibration", "Fig 2B, panel"),
    ("rate_hz_at_-20", "a/b", 20.0, None, 10, "calibration", "Fig 2B, panel"),
    ("rate_hz_at_-20", "a'/b'", 22.0, None, 15, "calibration", "Fig 2B, panel"),
    ("rate_hz_at_-20", "g", 17.0, None, 7, "calibration", "Fig 2B, panel"),
    ("v_th_mv", "a/b", -38.8, 1.0, 10, "calibration", "Fig 2C, panel; lif.V_TH"),
    ("v_th_mv", "a'/b'", -43.7, 1.2, 15, "calibration", "Fig 2C, panel; lif.V_TH"),
    ("v_th_mv", "g", -35.9, 2.5, 8, "calibration", "Fig 2C, panel; lif.V_TH"),
    # calibration: one glomerulus's PNs at their peak rate depolarise a KC by at most this
    (
        "single_glomerulus_peak_mv",
        "all",
        15.0,
        None,
        9,
        "calibration",
        "Fig S1G, panel: 67 ROIs from 9 KCs, 0 to 15 mV under PNs at 0 to 150 Hz",
    ),
    # withheld: Fig 1G the slope of the coactivated response against the sum of the singles
    (
        "summation_slope",
        "a/b",
        0.89,
        None,
        4,
        "withheld",
        "Results: slope = 0.89, 0.75, 0.86 for a/b, a'/b', g",
    ),
    ("summation_slope", "a'/b'", 0.75, None, 5, "withheld", "Results"),
    ("summation_slope", "g", 0.86, None, 15, "withheld", "Results"),
    (
        "summation_slope",
        "all",
        0.85,
        None,
        24,
        "withheld",
        "Results: linear fit for all KCs, slope 0.85, R2 0.81",
    ),
    # withheld: Fig 4C the offset 500 ms after a 500 ms current step per KC spike, mV per spike
    (
        "offset_mv_per_spike",
        "a/b",
        -0.2,
        None,
        15,
        "withheld",
        "Fig 4C, panel: slope over 3 to 15 spikes",
    ),
    ("offset_mv_per_spike", "a'/b'", -1.1, None, 19, "withheld", "Fig 4C, panel"),
    ("offset_mv_per_spike", "g", -0.1, None, 19, "withheld", "Fig 4C, panel"),
    # withheld: Fig 3D, 3E unconnected KCs under the 13 Mz19 PNs at 6.5 uW: about half inhibited
    (
        "unconnected_inhibited_fraction",
        "all",
        0.5,
        None,
        19,
        "withheld",
        "Fig 3D, 3E: k-means splits 19 unconnected KCs, about half at -1 to -9 mV 500 ms after "
        "light off",
    ),
    # withheld: Fig 5D APL activation saturates near this in every class, the same across classes
    (
        "apl_saturation_mv",
        "all",
        -10.0,
        None,
        22,
        "withheld",
        "Fig 5D, 5E: exponential fits, offset, steepness and gain the same across classes, "
        "p 0.92, 0.24, 0.72",
    ),
    # withheld: Fig 5C the APL response left under picrotoxin, and under picrotoxin plus CGP
    ("apl_share_ptx", "all", 0.61, 0.05, 10, "withheld", "Fig 5C, panel, normalized to saline"),
    ("apl_share_ptx_cgp", "all", 0.26, 0.05, 10, "withheld", "Fig 5C, panel"),
]
COLUMNS = ["observable", "kc_class", "value", "sem", "n", "role", "source"]


def main() -> int:
    df = pd.DataFrame(ROWS, columns=COLUMNS)
    Path(kenyon.TARGETS).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(kenyon.TARGETS, index=False)
    by = df.groupby("role").observable.nunique()
    print(f"{len(df)} rows over {df.observable.nunique()} observables: "
          f"{by.get('calibration', 0)} calibration, {by.get('withheld', 0)} withheld -> "
          f"{kenyon.TARGETS}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
