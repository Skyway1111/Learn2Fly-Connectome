"""Sensory encoders: the loom as LC4 and LPLC2 rates that reproduce Ache 2019's GF components."""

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
# Disc-to-GF latency per type in ms: LC4 as Ache 2019 Fig 3A measured; LPLC2 0, since the
# recorded LPLC2 component peaks at the undelayed 42-degree time (TRAPS.md).
DELAY_MS = {"LC4": 19.0, "LPLC2": 0.0}
# Ache 2019 eq 3, 4 and 7, the weighted GF components in mV: LC4 per deg/s of angular velocity
# (C1 x W1), LPLC2 a Gaussian in log angular size peaking at K (C2 x W2). Never fit.
K = {"LC4": 1.62 * 0.0002567, "LPLC2": 1.45 * 1.7}
LPLC2_DEG, LPLC2_WIDTH = 42.0, 0.52
# Effective synapses of the recruited SIDE population onto the ipsilateral GF, each cell's
# weight times its synapses, pinned by `python encoders.py` from the real wiring: the rate that
# reproduces a component is set here, so a rewired null is driven at the real wiring's rate
# and its drive falls with its synapses.
ONTO_GF = {"LC4": 199.19640967999854, "LPLC2": 117.96153653250946}
# RMS mV between the drive and the component at Loom() under Shiu's constants: what no
# non-negative rate makes through this membrane, the tail after expansion ends. Pinned too.
RESIDUAL = {"LC4": 0.03348214186012365, "LPLC2": 0.045215187343896804}
TAIL_MS = 100.0  # the residual is read to this long after expansion ends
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


def components(loom: Loom, t_ms: np.ndarray) -> dict[str, np.ndarray]:
    """Ache's GF components in mV at undelayed times: LC4 with velocity, LPLC2 with size."""
    # Both zero once the disc is static: LPLC2 needs motion (Klapoetke 2017).
    t = np.asarray(t_ms, float)
    expanding = (t >= loom.t0_ms) & (t < loom.t_end)
    size = loom.size_deg(t)
    return {
        "LC4": K["LC4"] * loom.velocity_deg_s(t),
        "LPLC2": K["LPLC2"]
        * np.exp(-(np.log(size / LPLC2_DEG) ** 2) / (2 * LPLC2_WIDTH**2))
        * expanding,
    }


GF_TAU_M = lif.TAU_M[("type", "DNp01")]  # the GF's own membrane constant, ms


def epsp(p: lif.Params, tau_m: float = GF_TAU_M) -> np.ndarray:
    """Voltage per ms per mV of linear drive, the alpha shape of tau_m and p.tau_s, through
    its tail."""
    t = np.arange(int(np.ceil(20 * max(tau_m, p.tau_s))))
    return p.tau_s / (tau_m - p.tau_s) * (np.exp(-t / tau_m) - np.exp(-t / p.tau_s))


def deconvolve(v: np.ndarray, p: lif.Params, tau_m: float = GF_TAU_M) -> np.ndarray:
    """The drive increments, one ms before `v` starts to its end, whose EPSP train is `v`."""
    # The alpha shape's z-transform is k (am - ag) z^-1 / ((1 - am z^-1)(1 - ag z^-1)), so its
    # inverse is the second difference V[t+1] - (am + ag) V[t] + am ag V[t-1] over k (am - ag):
    # the discrete form of V + (tau_m + tau_s) V' + tau_m tau_s V'' over tau_s. Signed, exact.
    am, ag = np.exp(-1 / tau_m), np.exp(-1 / p.tau_s)
    k = p.tau_s / (tau_m - p.tau_s)
    padded = np.concatenate(([0.0, 0.0], v, [0.0]))
    return (padded[2:] - (am + ag) * padded[1:-1] + am * ag * padded[:-2]) / (k * (am - ag))


def per_synapse_mv(p: lif.Params) -> float:
    """Linear drive per synapse per spike into the GF at `p`: its conductance times the GF's
    input resistance at SIZE_REF times the excitatory driving force at rest, in mV."""
    return p.gain * lif.G_SYN * lif.R_REF * (lif.E_E - p.v_rest)


def rates(loom: Loom, p: lif.Params) -> dict[str, np.ndarray]:
    """Hz per ms per type from the type's stimulus start, the component deconvolved at `p`."""
    # The increment lands ONTO_GF synapses at once, so the rate is the increment over the
    # population's increment per spike; a negative increment is no rate, clipped at zero.
    t = np.arange(loom.t0_ms, loom.t_end)
    return {
        name: np.maximum(deconvolve(v, p), 0.0) / (per_synapse_mv(p) * ONTO_GF[name] / 1000)
        for name, v in components(loom, t).items()
    }


def start_ms(loom: Loom, name: str, p: lif.Params) -> float:
    """When `name`'s stimulus starts: the disc plus its latency, less the delay and the EPSP's
    one-ms lag."""
    return loom.t0_ms + DELAY_MS[name] - p.delay - 1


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


def stimuli(c: connectome.Connectome, loom: Loom, p: lif.Params) -> list[Stimulus]:
    """One Stimulus per loom type: the recruited SIDE cells at the type's rate from its start."""
    rate = rates(loom, p)
    return [
        Stimulus(idx[w > 0], rate[t], (t0 := start_ms(loom, t, p)), t0 + rate[t].size, w[w > 0])
        for t, (idx, w) in recruitment(c).items()
    ]


def gf(c: connectome.Connectome) -> int:
    """The Giant Fiber on SIDE, the GF the loom's direct drive lands on."""
    n = c.neurons
    return int(np.flatnonzero((n.type == "DNp01") & (n.somaSide == SIDE))[0])


def direct_drive_mv(
    c: connectome.Connectome, p: lif.Params, stimuli: list[Stimulus], target: int
) -> np.ndarray:
    """Expected depolarisation of `target` per ms from `stimuli` alone, no threshold, no
    network: the linear response at the target's rest, its driving force held."""
    # Each cell's rate through its synapses onto the target, depressed in the mean under
    # release and tau_rec, delayed by p.delay, convolved with the target's EPSP through its
    # tail. A modulatory cell's spikes land in m, not on the membrane.
    onto = np.zeros(c.n)
    for i in np.concatenate([s.neurons for s in stimuli]):
        e = slice(c.ptr[i], c.ptr[i + 1])
        onto[i] = c.weight[e][c.post[e] == target].sum()
    force = np.where(onto < 0, p.inh_ratio * (lif.E_I - p.v_rest), lif.E_E - p.v_rest)
    w = np.abs(onto) * (p.gain * lif.G_SYN) * lif.resistance(c, p)[target] * force
    w[c.modulatory] = 0.0
    tau_m = lif.by_family(c, lif.TAU_M, p.tau_m)[target]
    inc = np.zeros(
        int(np.ceil(max(s.t1_ms for s in stimuli)))
    )  # expected g increment per ms
    release, tau_rec = lif.depression(c, p)
    for s in stimuli:
        f = s.rate_per_step(1.0)[:, None] / 1000 * (1.0 if s.scale is None else s.scale)
        x = np.ones(s.neurons.size)  # the release resource, in the mean
        recover, u = 1 - np.exp(-1 / tau_rec[s.neurons]), release[s.neurons]
        start = round(s.t0_ms)
        for k in range(f.shape[0]):
            inc[start + k] += (f[k] * x * w[s.neurons]).sum()
            x += (1 - x) * recover - u * f[k] * x
    return np.concatenate((np.zeros(round(p.delay)), np.convolve(inc, epsp(p, tau_m))))


def drive(loom: Loom, p: lif.Params) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per type on GF time: ms, the delayed component, and the clipped rate's drive at `p`."""
    t = np.arange(loom.t0_ms, loom.t_end)
    inc = {
        name: r / 1000 * per_synapse_mv(p) * ONTO_GF[name] for name, r in rates(loom, p).items()
    }
    out = {}
    for name, v in components(loom, t).items():
        start = round(start_ms(loom, name, p)) + round(p.delay)
        ms = np.arange(start, loom.t_end + DELAY_MS[name] + TAIL_MS)
        want = np.interp(ms - DELAY_MS[name], t, v, left=0.0, right=0.0)
        got = np.convolve(inc[name], epsp(p))[: ms.size]
        out[name] = ms, want, np.pad(got, (0, ms.size - got.size))
    return out


def residual(loom: Loom, p: lif.Params) -> dict[str, float]:
    """RMS mV per type between the drive and the component over expansion and TAIL_MS after."""
    return {
        name: float(np.sqrt(((got - want) ** 2).mean()))
        for name, (_, want, got) in drive(loom, p).items()
    }


def calibrate(c: connectome.Connectome) -> dict[str, float]:
    """ONTO_GF per type from the recruitment and each cell's synapses onto the ipsilateral GF."""
    target = np.array([gf(c)])
    return {
        t: float(sum(wk * c.synapses(idx[k : k + 1], target) for k, wk in enumerate(w)))
        for t, (idx, w) in recruitment(c).items()
    }


def main() -> int:
    """Nonzero when ONTO_GF or RESIDUAL drift from the wiring; prints the recruitment per type."""
    c = connectome.load()
    loom, p = Loom(), lif.Params(gain=1.0)
    target = gf(c)
    fresh, fresh_res = calibrate(c), residual(loom, p)
    print(f"loom r/v {loom.r_v_ms:.0f} ms from {loom.t0_ms:.0f} ms, {loom.start_deg:.0f} to "
          f"{loom.end_deg:.0f} degrees over {loom.t_end - loom.t0_ms:.0f} ms, into "
          f"{c.neurons.instance[target]}")  # fmt: skip
    recruited = recruitment(c)
    for t, s in zip(LOOM_TYPES, stimuli(c, loom, p), strict=True):
        idx, w = recruited[t]
        ms, want, got = drive(loom, p)[t]
        peak = direct_drive_mv(c, p, [s], target).max()
        print(f"\n{t} {SIDE}: {idx.size} cells, {(w >= RECRUITED).sum()} recruited above "
              f"{RECRUITED:.0%}, effective count {w.sum():.2f}, {(w == 0).sum()} without hex "
              f"input; {fresh[t]:.1f} effective synapses onto GF ({ONTO_GF[t]:.1f} pinned); "
              f"latency {DELAY_MS[t]:.0f} ms; peak rate {s.rate_hz.max():.1f} Hz; component peak "
              f"{want.max():.3f} mV at {ms[want.argmax()]:.0f} ms, drive peak {got.max():.3f} at "
              f"{ms[got.argmax()]:.0f}, through the wiring {peak:.3f}; residual "
              f"{fresh_res[t]:.4f} mV RMS ({RESIDUAL[t]:.4f} pinned), max "
              f"{np.abs(got - want).max():.3f} at {ms[np.abs(got - want).argmax()]:.0f} ms"
              )  # fmt: skip
        for k in np.argsort(-w)[: (w >= RECRUITED).sum()]:
            print(f"  {c.neurons.bodyId[idx[k]]:>8d}  weight {w[k]:.3f}  rf sd "
                  f"{c.neurons.rf_sd[idx[k]]:.2f}  synapses onto GF "
                  f"{c.synapses(idx[k : k + 1], np.array([target]))}")  # fmt: skip
    print(f"\nONTO_GF = {fresh}\nRESIDUAL = {fresh_res}")
    ok = all(np.isclose(fresh[t], ONTO_GF[t], rtol=1e-6) for t in LOOM_TYPES) and all(
        np.isclose(fresh_res[t], RESIDUAL[t], rtol=1e-6) for t in LOOM_TYPES
    )
    print("pinned ONTO_GF and RESIDUAL match" if ok else "PINNED DRIFT: paste the two lines")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
