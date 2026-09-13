"""Currier 2025's ALL_RESPONSES.npy -> polarity.TARGETS: per type, the centre filter's last lobe
and the flicker traces, averaged over cells."""

# ruff: noqa: T201 - the printed counts are the gate

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import polarity

RESPONSES = polarity.DATA + "ALL_RESPONSES.npy"
NOISE = 20  # the filter's first second, 20 samples, is noise; a lobe is beyond NOISE_SD of it
NOISE_SD = 3.0


def last_lobe(trf: np.ndarray) -> float:
    """Signed peak of the filter's final lobe, the contiguous same-sign run ending nearest 0 ms."""
    beyond = np.flatnonzero(np.abs(trf) > NOISE_SD * trf[:NOISE].std())
    if not beyond.size:
        return 0.0
    end = beyond[-1]
    sign = np.sign(trf[end])
    start = end
    while start > 0 and np.sign(trf[start - 1]) == sign:
        start -= 1
    return float(sign * np.abs(trf[start : end + 1]).max())


def main() -> int:
    d = np.load(RESPONSES, allow_pickle=True).item()
    types, ids = np.asarray(d["cell_types"]).astype(str), np.asarray(d["cell_IDs"]).astype(str)
    shape = {k: np.asarray(v).shape for k, v in d.items()}
    print(f"keys {shape}; flicker time {np.asarray(d['flicker_time'])[[0, -1]]}, STRF time "
          f"{np.asarray(d['STRF_time'])[[0, -1]]}")  # fmt: skip
    for colour in ("blue", "uv"):  # an ROI without that colour is all zeros: missing, not flat
        strf = d[f"{colour}_STRFs"]
        strf[..., ~strf.any(axis=(0, 1, 2))] = np.nan
    rows = []
    for name in sorted(set(types) - {""}):
        rois = np.flatnonzero(types == name)
        cells = np.unique(ids[rois]).size
        row = {"type": name, "rois": rois.size, "cells": cells}
        for colour in ("blue", "uv"):
            # The type's centre filter: the strongest patch of the ROI-mean filter, as the paper.
            mean = np.nanmean(d[f"{colour}_STRFs"][..., rois], axis=-1)
            if np.isnan(mean).all():
                row[f"{colour}_last_lobe"], row[f"{colour}_trf"] = 0.0, np.zeros(60, np.float32)
                continue
            x, y = np.unravel_index(np.nanmax(np.abs(mean), axis=2).argmax(), mean.shape[:2])
            trf = mean[x, y]
            row[f"{colour}_last_lobe"] = last_lobe(trf)
            row[f"{colour}_trf"] = trf.astype(np.float32)
        flick = np.nanmean(d["flicker_responses"][:, :, rois], axis=-1)
        for k, f in enumerate(polarity.FREQS_HZ):
            row[f"flicker_{f}"] = flick[k].astype(np.float32)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(polarity.TARGETS, index=False)
    named = df.type.isin(set(polarity.recorded_types().index))
    main_set = df[df.cells >= polarity.MIN_CELLS]
    print(f"{types.size} ROIs, {np.unique(ids).size} cells, {len(df)} types ({named.sum()} in the "
          f"ROI log), {len(main_set)} with {polarity.MIN_CELLS}+ cells: blue last lobe ON "
          f"{(main_set.blue_last_lobe > 0).sum()}, OFF {(main_set.blue_last_lobe < 0).sum()}, "
          f"none {(main_set.blue_last_lobe == 0).sum()}")  # fmt: skip
    print(f"{len(df)} rows -> {polarity.TARGETS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
