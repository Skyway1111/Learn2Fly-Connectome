"""Vrontou 2021 Figure 4: PPL1 rate traces and pre-odour baselines, calibrated from ticks."""

# ruff: noqa: T201 - calibration checks and digitized reads

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from learn2fly import DATA

ROOT = Path(DATA)
FIGURE = ROOT / "papers/vrontou-2021/fig4-large.jpg"
OUT = ROOT / "vrontou-2021/vrontou.parquet"
OVERLAY = OUT.with_name("overlay-fig4.png")
TYPES = (
    "PPL1-alpha'3",
    "PPL1-alpha3",
    "PPL1-alpha2alpha'2",
    "PPL1-gamma2alpha'1",
    "PPL1-gamma1pedc",
    "PPL1-gamma1",
)
# M-R, the black before-training trace. Tick values top to bottom, read from the labels.
AXES = (
    (327, (10, 5, 0)),
    (1019, (15, 10, 5, 0)),
    (1711, (6, 4, 2)),
    (2404, (6, 4, 2)),
    (3096, (3, 2, 1)),
    (3794, (4, 2)),
)
BASELINE = (-1.0, 0.0)  # the paper's second before valve opening


def centers(mask: np.ndarray, offset: int) -> np.ndarray:
    hit = np.flatnonzero(mask)
    return np.array(
        [
            part.mean() + offset
            for part in np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1)
            if part.size
        ]
    )


def build() -> pd.DataFrame:
    im = Image.open(FIGURE).convert("RGB")
    assert im.size == (2986, 4167), "calibration needs the publisher's full-resolution figure"
    rgb = np.asarray(im)
    black = rgb.max(2) < 100
    draw = ImageDraw.Draw(im)
    rows = []
    for k, (bottom, values) in enumerate(AXES):
        top = bottom - 185
        yt = centers(black[top:bottom, 2480:2492].sum(1) > 5, top)
        xt = centers(black[bottom + 2 : bottom + 11, 2497:2730].sum(0) > 4, 2497)
        assert len(yt) == len(values) and len(xt) == 2, (k, yt, xt)
        yc = np.polyfit(yt, values, 1)
        assert np.max(np.abs(np.polyval(yc, yt) - values)) < 0.04
        print(f"{chr(77 + k)} {TYPES[k]}: y ticks {yt}, Hz {values}; x ticks {xt}, s (0, 5)")
        for x, y in [(2494, y) for y in yt] + [(x, bottom) for x in xt]:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline="red", width=2)
        for label, shift in (("cs-", 0), ("cs+", 246)):
            # The two plots share the printed rate scale, but each time axis has its own ticks.
            local_xt = centers(
                black[bottom + 2 : bottom + 11, 2502 + shift : 2726 + shift].sum(0) > 4,
                2502 + shift,
            )
            assert len(local_xt) == 2
            print(f"  {label}: x ticks {local_xt}, s (0, 5)")
            xs, ys = [], []
            for x in range(2502 + shift, 2726 + shift):
                ink = rgb[top : bottom - 3, x].max(1)
                y = np.flatnonzero(ink <= min(int(ink.min()) + 15, 180))
                if y.size:
                    xs.append(x)
                    ys.append(float(np.median(y)) + top)
            xs, ys = np.array(xs), np.array(ys)
            t = (xs - local_xt[0]) * 5 / (local_xt[1] - local_xt[0])
            hz = np.maximum(0, np.polyval(yc, ys))
            assert len(t) > 0.9 * 224, (k, label, len(t))
            pre = (t >= BASELINE[0]) & (t < BASELINE[1])
            assert pre.sum() >= 18
            common = {
                "panel": chr(77 + k),
                "type": TYPES[k],
                "stimulus": label,
                "condition": "before training",
                "unit": "Hz",
            }
            rows.extend(
                {**common, "measure": "trace", "time_s": ti, "value": hi}
                for ti, hi in zip(t, hz, strict=True)
            )
            rows.append(
                {**common, "measure": "baseline", "time_s": np.nan, "value": float(hz[pre].mean())}
            )
            draw.line(list(zip(xs, ys, strict=True)), fill="cyan", width=1)
            draw.line(
                [(xs[pre][0], float(ys[pre].mean())), (xs[pre][-1], float(ys[pre].mean()))],
                fill="red",
                width=3,
            )
    # G-L: isopentyl acetate and shock rate traces, each row's own printed 0/10/20 Hz ticks.
    for k, bottom in enumerate((618, 1312, 2006, 2700, 3394, 4088)):
        yt = centers(black[bottom - 220 : bottom - 4, 1037:1047].sum(1) > 5, bottom - 220)
        xt = centers(black[bottom + 2 : bottom + 16, 1050:1606].sum(0) > 7, 1050)
        assert len(yt) == 3 and len(xt) == 5
        yc, xc = np.polyfit(yt, (20, 10, 0), 1), np.polyfit(xt, (-5, 0, 5, 10, 15), 1)
        assert np.max(np.abs(np.polyval(yc, yt) - (20, 10, 0))) < 0.04
        assert np.max(np.abs(np.polyval(xc, xt) - (-5, 0, 5, 10, 15))) < 0.02
        print(f"{chr(71 + k)} {TYPES[k]}: y ticks {yt}, Hz (20, 10, 0); x ticks {xt}")
        for label, shift in (("isopentyl acetate", 0), ("shock", 769)):
            local_xt = centers(
                black[bottom + 2 : bottom + 16, 1050 + shift : 1606 + shift].sum(0) > 7,
                1050 + shift,
            )
            values = (-5, 0, 5, 10, 15) if label == "isopentyl acetate" else (-5, 0, 5, 10)
            assert len(local_xt) == len(values)
            xc = np.polyfit(local_xt, values, 1)
            assert np.max(np.abs(np.polyval(xc, local_xt) - values)) < 0.02
            print(f"  {label}: x ticks {local_xt}, s {values}")
            points = []
            for x in range(1060 + shift, 1603 + shift):
                ink = rgb[bottom - 220 : bottom - 5, x].max(1)
                y = np.flatnonzero(ink <= min(int(ink.min()) + 15, 150))
                if not y.size:
                    continue
                y = np.split(y, np.flatnonzero(np.diff(y) > 1) + 1)[-1]
                y = float(np.median(y)) + bottom - 220
                t, hz = float(np.polyval(xc, x)), max(0, float(np.polyval(yc, y)))
                points.append((x, y))
                rows.append(
                    {
                        "panel": chr(71 + k),
                        "type": TYPES[k],
                        "stimulus": label,
                        "condition": "no picrotoxin",
                        "unit": "Hz",
                        "measure": "trace",
                        "time_s": t,
                        "value": hz,
                    }
                )
            assert len(points) > 500
            draw.line(points, fill="cyan", width=1)
    OUT.parent.mkdir(exist_ok=True)
    im.save(OVERLAY)
    return pd.DataFrame(rows)


def main() -> None:
    df = build()
    df.to_parquet(OUT, index=False)
    print(df[df.measure == "baseline"].to_string(index=False))
    print(f"{len(df)} rows -> {OUT}; calibrated overlay -> {OVERLAY}")


if __name__ == "__main__":
    main()
