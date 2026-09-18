"""Step 11: a PN's input from the ORN census under a synapse, and the step's verdict."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy import signal

from learn2fly.core import connectome, lif
from learn2fly.olfaction import kazama, operating, synapse

PAIRS = synapse.D + "kazama-2008/pairs.parquet"  # build_trains.py, Kazama 2009 Fig 5a
OUT = synapse.D + "census-step11.parquet"
QUANTUM_PA = 1.05  # Kazama and Wilson 2008 Fig 5C's quantal size
RELEASE = ("mean", "depleted sites", "lowered probability")  # the mean, then synapse.READINGS
# Kazama and Wilson 2009: the pair's r with the declared bar, a DM4 PN's spontaneous EPSC rate
# with one antenna, and the DM4 ORNs' own rate in that preparation, where Dweck reads 9.4 Hz.
PAIR_R, EVENT_HZ, DM4_HZ = (0.64, 0.1), (74.9, 8.6), 3.44
UEPSC_PA = (41.0, 4.0)  # Kazama and Wilson 2008 Fig 4A, DM4's rested uEPSC
VOLTAGE_SD = 3.4  # Gouwens and Wilson 2009 Fig 7A, DM1 whole-cell; the tonic is kazama.TONIC_MV
SIM_S, BURN_S, DT_MS, SEED = 60.0, 30.0, 0.1, 0
WARM_STEPS = 10_000  # 1 s of DT_MS, twelve slow decays, dropped from every voltage read
LEAK_STEP_MV = 50.0  # the second leak of the two that solve the affine voltage for its rest


def interval_shape(panels: dict) -> tuple:
    """Fig 5c as a sampler's table: bin centres in ms, their shares, the tail's share and mean."""
    curve, tail = panels["5c interspike interval"], panels["5c interval tail"].value.to_numpy()
    return (curve.x.to_numpy(), curve.value.to_numpy() / curve.value.sum(), float(tail[0]),
            float(tail[1]))  # fmt: skip


def renewal(rng: np.random.Generator, hz: float, seconds: float, shape: tuple | None) -> np.ndarray:
    """Spike times in ms of a renewal train at `hz` with Fig 5c's interval shape, scaled in time."""
    if shape is None:  # Kazama 2009 Fig 5g's control: one constant interval, a random phase
        return np.arange(rng.uniform(0, 1000 / hz), seconds * 1000, 1000 / hz)
    edges, p, share, past = shape
    n = int(seconds * hz * 1.5) + 50
    inside = rng.choice(edges, n, p=p) + rng.uniform(-0.5, 0.5, n) * (edges[1] - edges[0])
    isi = np.where(rng.random(n) < share, edges[-1] + rng.exponential(past, n), inside)
    isi *= 1000 / hz / ((1 - share) * (edges * p).sum() + share * (edges[-1] + past))
    times = np.cumsum(isi)
    return times[times < seconds * 1000]


def released(rng: np.random.Generator, a: np.ndarray, sites: float, reading: str) -> np.ndarray:
    """Each event's amplitude over its rested mean under one reading of the depression `a`."""
    if reading == "mean":
        return a
    # a weak ORN has a fraction of a site: the count is rounded at random, or the probability
    # carries the remainder, so either reading keeps the mean at `a`
    if reading == "depleted sites":
        n, p = np.floor(sites * a + rng.random(a.size)).astype(int), synapse.P_RELEASE
    else:
        n = max(round(sites), 1)
        p = np.minimum(synapse.P_RELEASE * a * sites / n, 1.0)
    k = rng.binomial(n, p)
    quanta = k + synapse.QUANTAL_CV * np.sqrt(k) * rng.standard_normal(a.size)
    return np.maximum(quanta, 0) / (sites * synapse.P_RELEASE)


def inputs(c: connectome.Connectome, pn: int, side: str | None = None,
           own_hz: float | None = None) -> pd.DataFrame:  # fmt: skip
    """Every ORN with a contact on `pn`: its row, contacts, rate, conductances, rested uEPSC."""
    # `side` keeps one antenna's ORNs; `own_hz` puts the cognate ORNs at a preparation's own rate
    edges = np.flatnonzero((c.post == pn) & (c.weight > 0))
    pre = c.pre[edges]
    orn = lif.family(c, operating.ORN)[pre]
    table = pd.DataFrame({"orn": pre[orn], "contacts": c.weight[edges][orn]})
    table = table.groupby("orn", as_index=False).contacts.sum()
    if side is not None:
        table = table[c.neurons.rootSide.to_numpy()[table.orn] == side]
    types = c.neurons.type.to_numpy()
    own = types[table.orn] == "ORN_" + types[pn].split("_")[0]
    hz = lif.spontaneous(c)[table.orn]
    fast, slow = lif.orn_shares()
    ns = table.contacts * lif.G_SYN * lif.NETWORK_GAIN
    return table.assign(own=own, hz=hz if own_hz is None else np.where(own, own_hz, hz),
                        fast_ns=ns * fast, slow_ns=ns * slow,
                        pa=ns * fast * (lif.E_E - kazama.HOLD_MV))  # fmt: skip


def events(
    arm: tuple, reading: str, feeds: list[pd.DataFrame], shape: tuple | None
) -> pd.DataFrame:
    """Per ORN spike past the burn-in: time, ORN, the slow factor, and per PN the fast one."""
    # two streams: a release reading draws more numbers and must not move a spike
    rng, rng_release = np.random.default_rng(SEED).spawn(2)
    orns = pd.concat(feeds).drop_duplicates("orn").set_index("orn").hz
    rows = []
    for orn, hz in orns.items():
        times = renewal(rng, hz, BURN_S + SIM_S, shape)
        keep = times >= BURN_S * 1000
        a = synapse.amplitudes(*arm, times)[keep]
        row = {"t": times[keep] - BURN_S * 1000, "orn": orn,
               "slow": synapse.amplitudes("S1", synapse.SLOW, times)[keep]}  # fmt: skip
        for k, feed in enumerate(feeds):
            mine = feed[feed.orn == orn]
            sites = float(mine.pa.iloc[0]) / (synapse.P_RELEASE * QUANTUM_PA) if len(mine) else 0.0
            # release is drawn per PN: the sites differ, the history and so `a` is shared
            row[f"x{k}"] = released(rng_release, a, sites, reading) if sites else 0 * a
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True).sort_values("t", ignore_index=True)


@njit(cache=True)
def _voltage(at: np.ndarray, fast: np.ndarray, slow: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """A passive point PN's voltage per step under the two conductances, the kernel's update."""
    # `cell` is the step count, the resistance in GOhm, the membrane constant and the leak
    steps, r, tau_m, leak = int(cell[0]), cell[1], cell[2], cell[3]
    v, ge, gs, k = leak, 0.0, 0.0, 0
    out = np.empty(steps)
    ag, ags = np.exp(-DT_MS / synapse.TAU_FAST), np.exp(-DT_MS / synapse.TAU_SLOW)
    for i in range(steps):
        while k < at.size and at[k] <= i:
            ge += fast[k]
            gs += slow[k]
            k += 1
        total = r * (ge + gs)
        v_inf = (leak + total * lif.E_E) / (1 + total)
        v = v_inf + (v - v_inf) * np.exp(-DT_MS / tau_m * (1 + total))
        out[i] = v
        ge *= ag
        gs *= ags
    return out


def voltage(c: connectome.Connectome, pn: int, feed: pd.DataFrame, ev: pd.DataFrame) -> tuple:
    """The PN's tonic depolarisation and voltage SD in mV, the leak solved for its recorded rest."""
    by = feed.set_index("orn")
    fast = by.fast_ns[ev.orn].to_numpy() * ev.x0.to_numpy()
    slow = by.slow_ns[ev.orn].to_numpy() * ev.slow.to_numpy()
    rest, _, _, tau_m = lif.FAMILIES[("class", "ALPN")]  # the recorded rest, not the solved leak
    at, steps = np.floor(ev.t.to_numpy() / DT_MS), SIM_S * 1000 / DT_MS
    # the voltage is affine in the leak, so two runs solve the leak that puts the mean at rest
    lo, hi = (_voltage(at, fast, slow, np.array([steps, lif.resistance(c)[pn], tau_m, leak]))
              for leak in (rest - LEAK_STEP_MV, rest))  # fmt: skip
    lo, hi = lo[WARM_STEPS:], hi[WARM_STEPS:]  # the climb from the leak is no fluctuation
    w = (rest - lo.mean()) / (hi.mean() - lo.mean())
    return float(LEAK_STEP_MV * (1 - w)), float((lo + w * (hi - lo)).std())


def current(pa: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """The fast clamp current in pA per ms that events of `pa` make, for `kazama.detect`."""
    kick = np.bincount(np.floor(t_ms).astype(int), pa, int(SIM_S * 1000))
    return -signal.lfilter([1.0], [1.0, -np.exp(-1 / synapse.TAU_FAST)], kick)


def pair_row(feeds: list[pd.DataFrame], ev: pd.DataFrame) -> dict[str, float]:
    """Two PNs under one antenna's spikes: event rates, amplitudes, and the synchronous pairs' r."""
    pa = [f.set_index("orn").pa.reindex(ev.orn).fillna(0).to_numpy() * ev[f"x{k}"].to_numpy()
          for k, f in enumerate(feeds)]  # fmt: skip
    both = (pa[0] >= kazama.FLOOR_PA) & (pa[1] >= kazama.FLOOR_PA)
    seen = [kazama.detect(current(x, ev.t.to_numpy()))[1] for x in pa]
    return {
        "over the floor/s": float(np.mean([(x >= kazama.FLOOR_PA).sum() / SIM_S for x in pa])),
        "detected/s": float(np.mean([len(s) / SIM_S for s in seen])),
        "detected pA": float(np.mean([s.mean() for s in seen])),
        "detected SD": float(np.mean([s.std() for s in seen])),
        "pair pA": float(np.mean([x[both].mean() for x in pa])),
        "pair SD": float(np.mean([x[both].std() for x in pa])),
        "pair r": float(np.corrcoef(pa[0][both], pa[1][both])[0, 1]),
    }  # fmt: skip


def print_pairs(c: connectome.Connectome, arms: dict[str, tuple], shape: tuple) -> pd.DataFrame:
    """DM4's two PNs with one antenna: Kazama 2009's rate for every reading, then Dweck's."""
    dm4 = c.select(["DM4_adPN"])
    pairs = pd.read_parquet(PAIRS)
    print(f"\nDM4 with one antenna, {SIM_S:.0f} s: recorded {EVENT_HZ[0]} +- {EVENT_HZ[1]} "
          f"events/s, pair r {PAIR_R[0]}, pair amplitudes "
          + " and ".join(f"{pairs[k].mean():.1f} +- {pairs[k].std():.1f}" for k in pairs)
          + " pA (Fig 5a), 10.6 +- 1.2 detected (2008's text)")  # fmt: skip
    rows = []
    for own_hz, readings in ((DM4_HZ, RELEASE), (None, RELEASE[:1])):
        for side in ("R", "L"):
            feeds = [inputs(c, pn, side, own_hz) for pn in dm4]
            for pn, feed in zip(dm4, feeds, strict=True):
                own = feed[feed.own]
                print(
                    f"  antenna {side}, PN {pn}: {len(own)} DM4 ORNs at {own.hz.mean():.2f} Hz "
                    f"of {len(feed)} connected, census {feed.hz.sum():.1f} arrivals/s "
                    f"({own.hz.sum():.1f} cognate), rested uEPSC {own.pa.mean():.1f} +- "
                    f"{own.pa.std():.1f} pA (recorded {UEPSC_PA[0]} +- {UEPSC_PA[1]})"
                )
            shared = feeds[0][feeds[0].own].merge(feeds[1], on="orn")
            r = np.corrcoef(shared.contacts_x, shared.contacts_y)[0, 1]
            print(
                f"  antenna {side}: {len(shared)} DM4 ORNs reach both PNs, their contact counts "
                f"correlated {r:.2f}"
            )
            label = {"DM4 Hz": feeds[0].hz[feeds[0].own].mean(), "antenna": side}
            rows += [label | {"arm": name, "release": reading,
                              **pair_row(feeds, events(arm, reading, feeds, shape))}
                     for name, arm in arms.items() for reading in readings]  # fmt: skip
            if own_hz is not None:
                regular = events(arms["KW"], RELEASE[1], feeds, None)
                rows.append(label | {"arm": "KW, constant interval", "release": RELEASE[1],
                                     **pair_row(feeds, regular)})  # fmt: skip
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    return table


def print_voltage(c: connectome.Connectome, arms: dict[str, tuple], shape: tuple) -> pd.DataFrame:
    """DM4 at both rates and DM1, both antennae: the tonic depolarisation and the voltage SD."""
    print(f"\nboth antennae, {SIM_S:.0f} s, a passive point PN, feedforward: recorded voltage SD "
          f"{VOLTAGE_SD} mV (Gouwens Fig 7A, DM1), tonic scale {kazama.TONIC_MV[0]:.1f} to "
          f"{kazama.TONIC_MV[1]:.1f} mV")  # fmt: skip
    rows = []
    for glomerulus, own_hz in (("DM4", DM4_HZ), ("DM4", None), ("DM1", None)):
        pn_type = f"{glomerulus}_adPN" if glomerulus == "DM4" else f"{glomerulus}_lPN"
        for pn in c.select([pn_type]):
            feed = inputs(c, pn, None, own_hz)
            for name, arm in arms.items():
                for reading in RELEASE[:2]:
                    ev = events(arm, reading, [feed], shape)
                    tonic, sd = voltage(c, pn, feed, ev)
                    rows.append({
                        "cell": f"{glomerulus} {pn}", "own ORNs": int(feed.own.sum()),
                        "own Hz": feed.hz[feed.own].mean(), "arm": name, "release": reading,
                        "arrivals/s": len(ev) / SIM_S, "mean release": float(ev.x0.mean()),
                        "tonic mV": tonic, "voltage SD mV": sd})  # fmt: skip
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    return table


def main() -> int:
    start = time.time()
    c = connectome.load()
    qs, best, reading, held = synapse.report(c)
    arms = {k: (k, qs[k]) for k in ("K", "KW", best)}
    shape = interval_shape(synapse.load())
    dm4, volts = print_pairs(c, arms, shape), print_voltage(c, arms, shape)
    pd.concat([dm4, volts], ignore_index=True).to_parquet(OUT, index=False)
    # branch 3 is read at the preparation's own rate under the arms that hold DM4's own train
    own = dm4[np.isclose(dm4["DM4 Hz"], DM4_HZ) & dm4.arm.isin(["K", "KW"])]
    pairs = pd.read_parquet(PAIRS)
    cv = float(np.mean([pairs[k].std() / pairs[k].mean() for k in pairs]))
    at = own.assign(cv=own["pair SD"] / own["pair pA"]).set_index("release")
    inside = (at.loc[[reading], "pair r"] - PAIR_R[0]).abs() <= PAIR_R[1]
    dm1 = volts[volts.cell.str.startswith("DM1")].groupby("release")["voltage SD mV"].mean()
    print(f"\nbranch 3, conditional release: the pair's amplitude CV reads "
          f"{at.loc['mean'].cv.mean():.2f} on the mean release and {at.loc[reading].cv.mean():.2f} "
          f"on {reading} against the recorded {cv:.2f}; r reads "
          f"{at.loc['mean', 'pair r'].mean():.2f} and {at.loc[reading, 'pair r'].mean():.2f} "
          f"against {PAIR_R[0]} +- {PAIR_R[1]}, inside on {int(inside.sum())} of {inside.size} "
          f"rows; DM1's voltage SD reads {dm1['mean']:.2f} and {dm1[reading]:.2f} mV against "
          f"{VOLTAGE_SD}")  # fmt: skip
    print(f"verdict: {'branch 1' if held and inside.all() else 'no branch holds whole'}; Fig 8G "
          f"takes {reading}; lif keeps K; {time.time() - start:.0f} s")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
