"""Step 12's entry: the odour pathway audited from receptor mapping to the plastic readout."""

# Record research/mushroom-body/odour-pathway.md; `--entry` is step 12R's, kc-frame.md. The
# arms differ only in the Kenyon cells' frame; the bank, the dilution and the APL are step 7's.

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import contextlib
import sys
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.learning import conditioning, learning, retention, teaching
from learn2fly.mushroom_body import kenyon, representation
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

# The KC operating points, each (Inada's hold or not, the frame `kenyon.preparation` takes):
# the two declared frames, Chen's native rest, and a sensitivity above Inada's thresholds that
# is never an adoption, how far above them Turner's shares sit (odour-pathway.md).
ARMS: dict[str, tuple[bool, str | Mapping[str, float] | None]] = {
    "mixed: Inada's hold, Chen's thresholds": (True, "mixed"),
    "inada: Inada's hold, Inada's thresholds": (True, "inada"),
    "Chen's rest, Chen's thresholds": (False, None),
    **{f"Inada's hold, Inada's thresholds + {mv:g} mV":
       (True, {k: v + mv for k, v in kenyon.INADA_TH.items()}) for mv in (4.0, 8.0, 12.0)},
}  # fmt: skip
# Turner 2008 Fig 2D, the share of (cell, odour) pairs with a spiking response per class, its
# 0 to 10% bin read as no response: 29, 27 and 15 cells, together the text's 6%; 1 of 15 g cells.
TURNER_CLASS = {"a/b": 0.041, "a'/b'": 0.107, "g": 0.023}
TURNER_PN = (0.59, 0.14)  # Turner 2008 Fig 2A, PNs responding per odour at 4 SD of baseline
CUES = (kenyon.DISSIMILAR[0], kenyon.ODOURS[kenyon.DISSIMILAR[1]])  # the bank's names for them
PROBES = 60  # KCs probed per class and side
SIDES = ("L", "R")
READOUTS = 8  # output types listed per cue
# 12R's entry: the declared frame and its reference, at Turner's dilution, a decade either side
# of it and Chen's protocol, the held-out concentrations; the pairs are Chen's.
ENTRY_FRAMES = (kenyon.FRAME, "mixed")
ENTRY_DILUTIONS = {
    "turner": 0.0,
    "turner - 1 decade": -1.0,
    "turner + 1 decade": 1.0,
    "chen": None,
}  # decades from Turner's; None is Chen's own protocol
PAIRS = {"similar": kenyon.SIMILAR, "dissimilar": kenyon.DISSIMILAR}


def operating_point(held: bool, frame: str | Mapping[str, float] | None) -> Iterator[None]:  # noqa: FBT001 - ARMS' row
    """One ARMS row: `kenyon.preparation` at `frame`, or the cells' own operating point."""
    return kenyon.preparation(frame=frame) if held else contextlib.nullcontext()


def by_side(sub: connectome.Connectome) -> dict[tuple[str, str], np.ndarray]:
    side = sub.neurons.somaSide.to_numpy()
    return {(k, s): idx[side[idx] == s] for k, idx in kenyon.kcs(sub).items() for s in SIDES}


def mapping(sub: connectome.Connectome, named: set[str], dilution: representation.Dilution) -> None:
    """Receptor to glomerulus to PN: what DoOR cannot reach, then the PNs an odour recruits."""
    uni = np.flatnonzero(kenyon.uniglomerular(sub, named))
    glom = pd.Series([t.split("_")[0] for t in sub.neurons.type.to_numpy()[uni]])
    _, _, door = kenyon._door()  # noqa: SLF001 - the mapping `odour_rates` itself reads
    unmapped = sorted(set(glom) - set(door.glomerulus))
    print(f"\n== mapping: {uni.size} uniglomerular PNs over {glom.nunique()} glomeruli; DoOR maps "
          f"no receptor to {unmapped}, {int(glom.isin(unmapped).sum())} PNs at rest under every "
          f"odour; DoOR glomeruli without a MaleCNS ORN type: "
          f"{sorted(set(door.glomerulus) - named)}")  # fmt: skip
    # Turner's PN criterion on a Poisson rest: 4 SDs of a 200 ms bin's count above its mean.
    bin_s = representation.TURNER_BIN_MS / 1000
    floor = kenyon.PN_REST_HZ + 4 * np.sqrt(kenyon.PN_REST_HZ / bin_s)
    hz = np.array([representation.rates(sub, named, label, dilution)
                   for label in representation.BANK])  # fmt: skip
    share = (hz > floor).mean(1)
    print(
        f"  PN recruitment over the bank, prescribed rate above {floor:.1f} Hz: "
        f"{share.mean():.2f} +- {share.std():.2f} against Turner's {TURNER_PN[0]} +- "
        f"{TURNER_PN[1]}; rate median {np.median(hz):.0f} Hz, "
        f"{(hz > 0.9 * kenyon.OLSEN[0]).mean():.0%} above 0.9 R_max"
    )
    side = sub.neurons.somaSide.to_numpy()[uni]
    rate = np.zeros((len(CUES), sub.n))
    rate[:, uni] = hz[[representation.BANK.index(label) for label in CUES]]
    drive = [np.bincount(sub.post, np.abs(sub.weight) * r[sub.pre] * (sub.weight > 0), sub.n)
             for r in rate]  # fmt: skip
    rows = [(k, s, idx.size, *(d[idx].mean() for d in drive))
            for (k, s), idx in by_side(sub).items()]  # fmt: skip
    print(
        f"  laterality: {[int((side == s).sum()) for s in SIDES]} PNs on {SIDES}; PN synapse-Hz "
        f"per KC"
    )
    print("  " + pd.DataFrame(rows, columns=["class", "side", "kcs", *CUES]).round(0)
          .to_string(index=False).replace("\n", "\n  "))  # fmt: skip


def subthreshold(sub: connectome.Connectome, p: lif.Params, named: set[str],
                 dilution: representation.Dilution) -> None:  # fmt: skip
    """Per class and side, the odour's peak depolarisation against the distance to threshold."""
    groups = {key: kenyon.sample(idx, PROBES) for key, idx in by_side(sub).items()}
    side = sub.neurons.somaSide.to_numpy()
    groups |= {("APL", side[i]): np.array([i]) for i in sub.select(["APL"])}
    probe = np.concatenate(list(groups.values()))
    v_th = lif.operating_point(sub, p)[1][probe]
    duration = kenyon.T0 + kenyon.RESPONSE_MS
    jobs = [lif.Job(sub, p, duration, representation.stimuli(sub, named, label, 0, "independent",
                                                             dilution), 0, probe)
            for label in CUES]  # fmt: skip
    a, b = p.steps(kenyon.T0), p.steps(kenyon.T0 + kenyon.ODOUR_MS)
    for label, s in zip(CUES, parallel.run_many(jobs), strict=True):
        base = s.v[:, a - p.steps(100.0) : a].mean(1)
        peak = s.v[:, a:b].max(1) - base
        gi, ge = s.g[:, 1, a:b].mean(1), s.g[:, 0, a:b].mean(1)
        spiked = np.isin(probe, s.neuron[s.t_ms >= kenyon.T0])
        rows, at = [], 0
        for (k, sd), idx in groups.items():
            sel = slice(at, at + idx.size)
            at += idx.size
            rows.append((k, sd, base[sel].mean(), (v_th[sel] - base[sel]).mean(), peak[sel].mean(),
                         np.percentile(peak[sel], 90), peak[sel].max(),
                         spiked[sel].mean(), ge[sel].mean(), gi[sel].mean()))  # fmt: skip
        print(
            f"\n  {label}, one trial, {PROBES} KCs per class and side: mV before the odour, to "
            f"threshold, the odour's peak above it; the APL rows are graded cells"
        )
        cols = [
            "class",
            "side",
            "before",
            "to_threshold",
            "peak_mean",
            "peak_p90",
            "peak_max",
            "spiked",
            "ge_ns",
            "gi_ns",
        ]
        print("  " + pd.DataFrame(rows, columns=cols).round(3).to_string(index=False)
              .replace("\n", "\n  "))  # fmt: skip


def readouts(circ: conditioning.Circuit, cells: np.ndarray, label: str) -> None:
    """Where `cells` reach: step 7's plastic set per output, then every output type by synapses."""
    sub, g4 = circ.sub, circ.plastic[conditioning.GAMMA4].to_numpy()
    for output in conditioning.OUTPUTS:
        sel = retention.cued(circ, cells, output)
        whole = g4[circ.plastic.post.to_numpy() == circ.outputs[output]].sum()
        print(
            f"  {label} onto {output}: {int(sel.sum())} plastic edges, {int(g4[sel].sum())} "
            f"gamma-4 synapses of its {int(whole)}"
        )
    mbon = (sub.neurons["class"] == "MBON").to_numpy()
    kc = (sub.neurons["class"] == "Kenyon_Cell").to_numpy()
    cue = np.zeros(sub.n, bool)
    cue[cells] = True
    edge = kc[sub.pre] & mbon[sub.post]
    names = sub.neurons.instance.str.replace(r"_[LR]$", "", regex=True).to_numpy()[sub.post[edge]]
    w = np.abs(sub.weight[edge])
    table = pd.DataFrame({"output": names, "all": w, "cue": w * cue[sub.pre[edge]]})
    table = table.groupby("output").sum().assign(share=lambda t: t.cue / t["all"])
    print(f"  {label}: the {READOUTS} output types its {cells.size} cells reach by most synapses")
    print("  " + table.nlargest(READOUTS, "cue").round(4).to_string().replace("\n", "\n  "))


def arm(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params, name: str,  # noqa: PLR0913 - the graph, the circuit, the rules, the arm, its trials and its bank
        seeds: int, labels: tuple[str, ...]) -> None:  # fmt: skip
    """One operating point: recruitment per class and side over the bank, then the two cues."""
    named, dilution = kenyon.glomeruli(c), representation.protocol(retention.ODOUR_DILUTION)
    print(f"\n== {name}")
    settings = {"arm": name, "dilution": retention.ODOUR_DILUTION, "seeds": seeds}
    model_identity.print_identity(sub, p, settings=settings)
    got = representation.run_bank(sub, p, labels, seeds, "independent", dilution)
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    _, called = representation.turner_code(got, kc, labels, seeds, lif.baseline_ms(sub, p))
    share = pd.DataFrame({key: called.loc[idx].mean() for key, idx in by_side(sub).items()})
    print(
        f"  recruited on Turner's criterion over {len(labels)} odours, share of the class's "
        f"cells, mean and SD across odours; {sum(s.censored for s in got.values())} censored"
    )
    print("  " + pd.DataFrame({"mean": share.mean(), "sd": share.std()}).round(4).T
          .to_string().replace("\n", "\n  "))  # fmt: skip
    whole = {k: float(called.loc[idx].to_numpy().mean()) for k, idx in kenyon.kcs(sub).items()}
    print("  per class: " + ", ".join(f"{k} {v:.4f} against Turner's {TURNER_CLASS[k]}"
                                      for k, v in whole.items())
          + f"; every KC {called.to_numpy().mean():.4f} against "
          f"{kenyon.TURNER_RECRUITMENT[0]} +- {kenyon.TURNER_RECRUITMENT[1]}")  # fmt: skip
    subthreshold(sub, p, named, dilution)
    circ = conditioning.circuit(c, sub=sub)
    cells = [kc[called[label].to_numpy()] for label in CUES]
    for label, recruited in zip(CUES, cells, strict=True):
        readouts(circ, recruited, label)
    print(
        f"  of {CUES[1]}'s gamma-4 synapses on {conditioning.PRIMARY}, the share {CUES[0]} also "
        f"drives: {retention.shared_onto(circ, *cells):.4f}"
    )


# 12R: the entry at the declared frame, its reference beside it.


def dilutions() -> dict[str, representation.Dilution]:
    """ENTRY_DILUTIONS resolved: the protocols by name, the held-out decades around Turner's."""
    turner = representation.protocol("turner")
    return {name: representation.protocol("chen") if decades is None else turner + decades
            for name, decades in ENTRY_DILUTIONS.items()}  # fmt: skip


def classes(sub: connectome.Connectome, trials: pd.DataFrame, called: pd.DataFrame,
            seeds: int) -> pd.DataFrame:  # fmt: skip
    """Per class: the recruited share, mean and SD across odours, the called cells' reliability."""
    rows = []
    for name, idx in kenyon.kcs(sub).items():
        share = called.loc[idx].mean()
        hit = trials.loc[idx].to_numpy()[called.loc[idx].to_numpy()]
        rows.append({"class": name, "cells": idx.size, "share_mean": share.mean(),
                     "share_sd": share.std(), "turner": TURNER_CLASS[name],
                     "reliability": hit.mean() / seeds if hit.size else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def pairs(circ: conditioning.Circuit, kc: np.ndarray, called: pd.DataFrame,
          rel: pd.DataFrame) -> pd.DataFrame:  # fmt: skip
    """Per Chen pair: the binary z against its split-half repeat, and the share on each output."""
    repeat = rel[rel.axis == representation.BINARY].set_index("odour").repeat_z
    rows = []
    for name, pair in PAIRS.items():
        a, b = (kenyon.ODOURS.get(label, label) for label in pair)
        z = representation.fisher(*(called[x].to_numpy().astype(float) for x in (a, b)))
        cells = {x: kc[called[x].to_numpy()] for x in (a, b)}
        rows.append({"pair": name, "cells": (cells[a].size, cells[b].size), "binary_z": z,
                     "repeat_z": float(repeat[[a, b]].mean()),
                     "z_over_repeat": z / float(repeat[[a, b]].mean()),
                     **{f"share_{o}": retention.shared_onto(circ, cells[a], cells[b], o)
                        for o in conditioning.OUTPUTS}})  # fmt: skip
    return pd.DataFrame(rows)


def outputs(circ: conditioning.Circuit, p: lif.Params, named: set[str], labels: tuple[str, ...],
            seeds: int, dilution: representation.Dilution) -> pd.DataFrame:  # fmt: skip
    """The outputs and the DANs under each cue: MBON input, the free membrane, DAN spikes."""
    # `teaching.probed` adds the gamma-4 DANs and one cell per other loop compartment to the
    # probe registry, so a teaching-loop effect of the odour reads off the same trial.
    probed = teaching.probed(circ)
    probe = conditioning.probe(probed)
    duration = kenyon.T0 + conditioning.WINDOW_MS + 200
    jobs = [lif.Job(circ.sub, p, duration,
                    representation.stimuli(circ.sub, named, label, seed, "independent", dilution),
                    seed, probe)
            for label in labels for seed in range(seeds)]  # fmt: skip
    rows = []
    for (label, seed), s in zip(((x, k) for x in labels for k in range(seeds)),
                                parallel.run_many(jobs), strict=True):  # fmt: skip
        # `read`'s third parameter is `cue`, the onset (TRAPS.md), so the label is `odour`
        rows += conditioning.read(probed, s, kenyon.T0, 0.0, p, odour=label, trial=seed)
    df = pd.DataFrame(rows)
    df["kind"] = np.where(df.output.str.contains("#", regex=False), "gamma-4 DAN",
                          np.where(df.output.str.contains(" ", regex=False), "loop DAN",
                                   df.role))  # fmt: skip
    return df


def entry_arm(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params,  # noqa: PLR0913 - the graph, the circuit, the rules, the frame, the dilution and its trials
              frame: str, name: str, dilution: representation.Dilution, seeds: int,
              ) -> learning.Bounds:  # fmt: skip
    """One frame at one dilution: the classes, the pairs, the power statement, the outputs."""
    named, labels = kenyon.glomeruli(c), representation.BANK
    print(f"\n== entry: frame {frame}, dilution {name}, "
          f"{representation.shown(None, dilution)}, APL {retention.ODOUR_APL_MOHM:g} MOhm, "
          f"V_GRADED {lif.V_GRADED:g}, {seeds} trials")  # fmt: skip
    model_identity.print_identity(sub, p, settings={"frame": frame, "dilution": name,
                                                    "seeds": seeds})  # fmt: skip
    circ = conditioning.circuit(c, sub=sub)
    got = representation.run_bank(sub, p, labels, seeds, "independent", dilution)
    censored = sum(s.censored for s in got.values())
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    baseline = lif.baseline_ms(sub, p)
    trials, called = representation.turner_code(got, kc, labels, seeds, baseline)
    print(f"  recruitment per class on Turner's criterion over {len(labels)} odours, and the "
          f"called cells' reliability, their responding trials over {seeds}; {censored} "
          "censored")  # fmt: skip
    learning.show(classes(sub, trials, called, seeds), 4)
    print(f"  every KC {called.to_numpy().mean():.4f} against Turner's "
          f"{kenyon.TURNER_RECRUITMENT[0]} +- {kenyon.TURNER_RECRUITMENT[1]}")  # fmt: skip
    cue_labels = tuple(dict.fromkeys(kenyon.ODOURS.get(x, x) for pair in PAIRS.values()
                                     for x in pair))  # fmt: skip
    rel = representation.reliability(got, kc, cue_labels, seeds, baseline)
    print("  the pairs on the binary code, their split-half repeat, and the synapse-weighted "
          "share of B's gamma-4 read that A also drives, per output")  # fmt: skip
    learning.show(pairs(circ, kc, called, rel), 4)
    dissimilar = tuple(kenyon.ODOURS.get(x, x) for x in kenyon.DISSIMILAR)
    cells = {label: kc[called[label].to_numpy()] for label in dissimilar}
    print("  the power statement, the dissimilar pair per output")
    table = retention.power(circ, cells, dissimilar)
    learning.show(table, 4)
    out = outputs(circ, p, named, cue_labels, seeds, dilution)
    print(f"  the outputs, their controls and the DANs under each cue, mean over {seeds} trials:"
          f" charge at the {conditioning.HOLD_MV:g} mV clamp over {conditioning.WINDOW_MS:g} ms,"
          " the APL shunt, the free cell's peak and its spikes above the pre-cue window")  # fmt: skip
    learning.show(out.groupby(["kind", "output", "odour"], sort=False)
                  [["charge_pc", "gi_ns", "peak_mv", "spikes"]].mean(), 3)  # fmt: skip
    return [
        (f"entry {frame} {name}: no run censored", censored == 0 and not out.censored.any()),
        (
            f"entry {frame} {name}: both dissimilar cues reach a gamma-4 synapse on "
            f"{conditioning.PRIMARY}",
            bool(table[table.output == conditioning.PRIMARY].g4_synapses.min() > 0),
        ),
    ]


def entry(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params, seeds: int,
          frames: tuple[str, ...] = ENTRY_FRAMES) -> int:  # fmt: skip
    """Every frame at every dilution, the declared bounds at the end."""
    rows: learning.Bounds = []
    for frame in frames:
        with kenyon.preparation(frame=frame), \
                conditioning.apl_resistance(retention.ODOUR_APL_MOHM):  # fmt: skip
            for name, d in dilutions().items():
                rows += entry_arm(c, sub, p, frame, name, d, seeds)
    result = learning.verdict(rows)
    print(f"exit {result}; {learning.tally(rows)}")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=representation.SEEDS)
    ap.add_argument("--odours", type=int, help="the first N of the bank beside the two cues")
    ap.add_argument("--entry", action="store_true", help="12R's entry at the declared frame")
    ap.add_argument("--frames", nargs="+", default=ENTRY_FRAMES, choices=list(kenyon.FRAMES),
                    help="--entry's frames")  # fmt: skip
    a = ap.parse_args(argv)
    labels = tuple(dict.fromkeys((*CUES, *representation.BANK[: a.odours])))
    c, p = connectome.load(), reflexes.PARAMS
    sub, _, _ = kenyon.mushroom_body(c)
    print(f"PARAMS: {p}")
    mapping(sub, kenyon.glomeruli(c), representation.protocol(retention.ODOUR_DILUTION))
    if a.entry:
        return entry(c, sub, p, a.seeds, tuple(a.frames))
    for name, (held, frame) in ARMS.items():
        with operating_point(held, frame), \
                conditioning.apl_resistance(retention.ODOUR_APL_MOHM):  # fmt: skip
            arm(c, sub, p, name, a.seeds, labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
