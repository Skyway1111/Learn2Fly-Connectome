"""Sensory encoders: the loom as LC4 and LPLC2 rates per Ache 2019, recruited by receptive field."""

# ruff: noqa: T201 - `python encoders.py` prints the calibration report

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

import connectome
import lif
from lif import Stimulus

LOOM_TYPES = ["LC4", "LPLC2"]
SIDE = "R"  # the eye the disc sits in; the GF the checks read is on the same side
DELAY_MS = 19  # disc to GF latency, Ache 2019 Fig 3A
# Ache 2019 eq 3, 4 and 7, the weighted GF components: LC4 in mV per deg/s of angular velocity,
# LPLC2 a Gaussian in log angular size peaking at LPLC2_MV. Never fit. research/loom-encoder.md.
LC4_MV_PER_DEG_S = 1.62 * 0.0002567
LPLC2_MV, LPLC2_DEG, LPLC2_WIDTH = 1.45 * 1.7, 42.0, 0.52
# Rate amplitudes, LC4 in Hz per deg/s and LPLC2 in peak Hz, pinned by `python encoders.py`: the
# direct drive into the ipsilateral GF at Shiu's constants peaks at the components above.
K = {"LC4": 0.002476296730371127, "LPLC2": 15.87735143725266}
RECRUITED = 0.01  # a cell below this weight is reported as not recruited


@dataclass(frozen=True)
class Loom:
    """A dark disc approaching at r/v, from start_deg at t0_ms to end_deg, then static."""

    r_v_ms: float = 40.0
    start_deg: float = 5.0
    end_deg: float = 90.0
    t0_ms: float = 200.0

    @property
    def contact(self) -> float:
        """The ms at which the disc would fill the eye."""
        return self.t0_ms + self.r_v_ms / np.tan(np.radians(self.start_deg / 2))

    @property
    def t_end(self) -> float:
        return self.t_at(self.end_deg)

    def t_at(self, deg: float) -> float:
        """The ms at which the disc subtends `deg`."""
        return self.contact - self.r_v_ms / np.tan(np.radians(deg / 2))

    def size_deg(self, t_ms: float | np.ndarray) -> np.ndarray:
        tau = np.maximum(self.contact - np.asarray(t_ms, float), 1e-9)
        return np.degrees(2 * np.arctan(self.r_v_ms / tau)).clip(
            self.start_deg, self.end_deg
        )

    def velocity_deg_s(self, t_ms: float | np.ndarray) -> np.ndarray:
        """Angular velocity in deg/s, zero before t0_ms and from t_end on."""
        t = np.asarray(t_ms, float)
        tau = self.contact - t
        v = np.degrees(2 * self.r_v_ms / (tau**2 + self.r_v_ms**2)) * 1000
        return np.where((t >= self.t0_ms) & (t < self.t_end), v, 0.0)


def rates(loom: Loom) -> dict[str, np.ndarray]:
    """Hz per ms of expansion per type: LC4 with velocity, LPLC2 a Gaussian in size, then zero."""
    t = np.arange(loom.t0_ms, loom.t_end)
    size = loom.size_deg(t)
    return {
        "LC4": K["LC4"] * loom.velocity_deg_s(t),
        "LPLC2": K["LPLC2"]
        * np.exp(-(np.log(size / LPLC2_DEG) ** 2) / (2 * LPLC2_WIDTH**2)),
    }


def recruitment(c: connectome.Connectome) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per type, the SIDE cells and each one's weight exp(-d^2 / 2 sd^2) from the loom's centre."""
    # The disc sits at the centroid of the population's receptive-field centres, which
    # build_graph.py reads from each cell's hex-assigned inputs; a cell without one weighs 0.
    n = c.neurons
    cells = {
        t: np.flatnonzero((n.type == t) & (n.somaSide == SIDE)).astype(np.int32)
        for t in LOOM_TYPES
    }
    rf = n[["rf_x", "rf_y", "rf_sd"]].to_numpy(float)
    known = rf[np.concatenate(list(cells.values())), :2]
    known = known[~np.isnan(known[:, 0])]
    centre = (
        known.mean(0) if known.size else np.full(2, np.nan)
    )  # a subgraph may hold none
    out = {}
    for t, idx in cells.items():
        d2 = ((rf[idx, :2] - centre) ** 2).sum(1)
        out[t] = idx, np.nan_to_num(np.exp(-d2 / (2 * rf[idx, 2] ** 2)))
    return out


def stimuli(c: connectome.Connectome, loom: Loom) -> list[Stimulus]:
    """One Stimulus per loom type: the recruited SIDE cells at the type's rate, DELAY_MS later."""
    rate = rates(loom)
    return [
        Stimulus(
            idx[w > 0], rate[t], loom.t0_ms + DELAY_MS, loom.t_end + DELAY_MS, w[w > 0]
        )
        for t, (idx, w) in recruitment(c).items()
    ]


def gf(c: connectome.Connectome) -> int:
    """The Giant Fiber on SIDE, the GF the loom's direct drive lands on."""
    n = c.neurons
    return int(np.flatnonzero((n.type == "DNp01") & (n.somaSide == SIDE))[0])


def direct_drive_mv(
    c: connectome.Connectome, p: lif.Params, stimuli: list[Stimulus], target: int
) -> np.ndarray:
    """Expected depolarisation of `target` per ms from `stimuli` alone, no threshold, no network."""
    # Each cell's rate through its synapses onto the target, depressed in the mean under
    # release and tau_rec, delayed by p.delay, convolved with the EPSP at p through its tail.
    onto = np.zeros(c.n)
    for i in np.concatenate([s.neurons for s in stimuli]):
        e = slice(c.ptr[i], c.ptr[i + 1])
        onto[i] = c.weight[e][c.post[e] == target].sum()
    w = onto * (p.gain * p.w_syn) * np.where(onto < 0, p.inh_ratio, 1.0)
    w *= lif.scale(c, p)[target] * np.where(c.modulatory, p.modulatory, 1.0)
    inc = np.zeros(
        int(np.ceil(max(s.t1_ms for s in stimuli)))
    )  # expected g increment per ms
    recover = 1 - np.exp(-1 / p.tau_rec)
    for s in stimuli:
        f = s.rate_per_step(1.0)[:, None] / 1000 * (1.0 if s.scale is None else s.scale)
        x = np.ones(s.neurons.size)  # the release resource, in the mean
        start = round(s.t0_ms)
        for k in range(f.shape[0]):
            inc[start + k] += (f[k] * x * w[s.neurons]).sum()
            x += (1 - x) * recover - p.release * f[k] * x
    t = np.arange(int(np.ceil(10 * p.tau_m)))
    epsp = p.tau_s / (p.tau_m - p.tau_s) * (np.exp(-t / p.tau_m) - np.exp(-t / p.tau_s))
    return np.concatenate((np.zeros(round(p.delay)), np.convolve(inc, epsp)))


def calibrate(c: connectome.Connectome, loom: Loom) -> dict[str, float]:
    """K per type so the drive at Shiu's constants peaks at the Ache component for this loom."""
    p = lif.Params(gain=1.0)
    peak_v = loom.velocity_deg_s(np.arange(loom.t0_ms, loom.t_end)).max()
    want = {"LC4": LC4_MV_PER_DEG_S * peak_v, "LPLC2": LPLC2_MV}
    return {
        t: K[t] * want[t] / direct_drive_mv(c, p, [s], gf(c)).max()
        for t, s in zip(LOOM_TYPES, stimuli(c, loom), strict=True)
    }


def main() -> int:
    """Nonzero when the pinned K drift from the calibration; prints the recruitment per type."""
    c = connectome.load()
    loom, p = Loom(), lif.Params(gain=1.0)
    target = gf(c)
    fresh = calibrate(c, loom)
    print(f"loom r/v {loom.r_v_ms:.0f} ms from {loom.t0_ms:.0f} ms, {loom.start_deg:.0f} to "
          f"{loom.end_deg:.0f} degrees over {loom.t_end - loom.t0_ms:.0f} ms, delayed "
          f"{DELAY_MS} ms into {c.neurons.instance[target]}")  # fmt: skip
    for t, s, (idx, w) in zip(
        LOOM_TYPES, stimuli(c, loom), recruitment(c).values(), strict=True
    ):
        peak = direct_drive_mv(c, p, [s], target).max()
        print(f"\n{t} {SIDE}: {idx.size} cells, {(w >= RECRUITED).sum()} recruited above "
              f"{RECRUITED:.0%}, effective count {w.sum():.2f}, {(w == 0).sum()} without hex "
              f"input; peak rate {(rates(loom)[t] * fresh[t] / K[t]).max():.1f} Hz; drive peak "
              f"{peak:.3f} mV pinned, {peak * fresh[t] / K[t]:.3f} calibrated")  # fmt: skip
        for k in np.argsort(-w)[: (w >= RECRUITED).sum()]:
            print(f"  {c.neurons.bodyId[idx[k]]:>8d}  weight {w[k]:.3f}  rf sd "
                  f"{c.neurons.rf_sd[idx[k]]:.2f}  synapses onto GF "
                  f"{c.synapses(idx[k : k + 1], np.array([target]))}")  # fmt: skip
    print(f"\nK: {fresh}")
    ok = all(np.isclose(fresh[t], K[t], rtol=1e-6) for t in LOOM_TYPES)
    print(
        "pinned K match"
        if ok
        else "PINNED K DRIFT: paste the line above into encoders.K"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
