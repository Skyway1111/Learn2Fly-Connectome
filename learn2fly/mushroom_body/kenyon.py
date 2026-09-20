"""The Kenyon-cell benchmark: Inada 2017's calibration figures at PARAMS, then the withheld ones."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the Inada figures and the circuit they run on (10a) share one home

from __future__ import annotations

import argparse
import contextlib
import functools
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.build import build_mb_synapses
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus
from learn2fly.olfaction import operating
from learn2fly.validation import propagation, reflexes

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

TARGETS = f"{DATA}/inada-2017/kenyon.parquet"
# 10a: the circuit alone, its boundary's uniglomerular PNs at Turner 2008 Fig 3F's rest and
# Olsen 2010 Eq 1 under an odour, Rmax, sigma and the exponent (kenyon-cell-benchmark.md "10a").
PN_REST_HZ = 4.6
OLSEN = (165.0, 12.0, 1.5)
# Olsen 2010 Eq 2 and 6, population model; zero retains step 14's Eq 1.
PN_LATERAL = 0.0
OLSEN_RECEPTORS = (
    "Or2a", "Or7a", "Or9a", "Or10a", "Or19a", "Or22a", "Or23a", "Or33b",
    "Or35a", "Or43a", "Or43b", "Or47a", "Or47b", "Or49b", "Or59b", "Or65a",
    "Or67a", "Or67c", "Or82a", "Or85a", "Or85b", "Or85f", "Or88a", "Or98a",
)
MISSING = "zero"  # reference; "mask" preserves unmeasured pairs in every observation
# Turner 2008's and Chen 2026's odours under DoOR's names, their ORN rates from DoOR's merged
# matrix on Hallem 2006's scale (`door_rates`); a mixture the weighted sum, clipped at the top.
ODOURS = {"OCT": "3-octanol", "MCH": "4-methylcyclohexanol", "PA": "pentyl acetate"}
MIXTURES = {"4O:1M": {"OCT": 0.8, "MCH": 0.2}, "1O:4M": {"OCT": 0.2, "MCH": 0.8}}
DOOR = f"{DATA}/hallem-2006/"
DOOR_SCALE = (-24.0, 294.0)  # door_response_range.csv, Hallem.2006.EN
# Odorants DoOR's `Name` column does not carry under the name their recording uses; `_door`
# indexes CAS as well, so these resolve through it (Turner 2008's panel, `representation.BANK`).
DOOR_CAS = {
    "acetoin": "513-86-0",
    "butyl butyrate": "109-21-7",
    "trans-2-hexenal": "6728-26-3",
    "isoamyl acetate": "123-92-2",
    "propionic acid": "79-09-4",
}
# `dose_rates`' model (dose-model.md): a pair's DoOR rate sits on one saturating curve per
# receptor, and a decade of dilution shifts it DOSE_HILL in logit10 of its share of the ceiling.
DOSE_HILL = 0.68  # per decade, what leave-one-odorant-out picks; Si 2019 Fig 3A reads ~0.7
DOSE_PIN = -2.0  # DoOR's merged matrix is Hallem's 1:100, so its rates pin this dilution
DOSE_EPS = 0.002  # the normalised rate is clipped into (DOSE_EPS, 1 - DOSE_EPS) before the logit
# Hallem's own air dilution in decades, 5.9 of 29.9 ml/s by Turner 2008's Fig 5 match: a
# protocol's model dilution is its delivered log10 dilution plus this term (dose-model.md).
HALLEM_FLOW = 0.705
ODOUR_MS = 500.0  # Turner 2008: the valve open 500 ms
RESPONSE_MS = 2000.0  # Turner 2008: a response is read 0 to 2 s after odour onset
# Withheld, committed in kenyon-cell-benchmark.md "10a" before the run: Turner 2008's KCs
# recruited per odour; Chen 2026 Fig 2D to 2F's sparseness and pair correlations (Fisher z).
TURNER_RECRUITMENT = (0.06, 0.05)
CHEN = {"sparseness": 0.94, "similar_z": 0.52, "dissimilar_z": 0.42}
SIMILAR, DISSIMILAR = ("4O:1M", "1O:4M"), ("4O:1M", "PA")
# 15c: APL split into one graded node per neuropil the synapse file resolves, the rest pooled
MB_NEUROPILS = ("CA", "PED", "aL", "a'L", "bL", "b'L", "gL")
CLASSES = {
    "a/b": ["KCab-c", "KCab-m", "KCab-p", "KCab-s"],
    "a'/b'": ["KCa'b'-ap1", "KCa'b'-ap2", "KCa'b'-m"],
    "g": ["KCg-d", "KCg-m", "KCg-s1", "KCg-s2", "KCg-s3", "KCg-s4"],
}
MZ19 = [
    "DA1_lPN",
    "DA1_vPN",
    "DC3_adPN",
    "VA1d_adPN",
    "VA1d_vPN",
]  # Fig 3's 13 PNs, one side
SIDE = "R"
# Fig 1's single-glomerulus stimulation: one glomerulus's PNs at the Fig S1E rates for the
# laser's dwell; two glomeruli for the summation of Fig 1G.
GLOMERULI = ["DM6_adPN", "VM2_adPN", "DL5_adPN", "VA2_adPN"]
PN_HZ = (50.0, 100.0, 150.0)
LIGHT_MS = 300.0
MZ19_HZ = 200.0  # Fig S3A, the strongest light
MZ19_MS = 500.0
HELD = (-30.0, -20.0)  # Fig 2B holding potentials the rate is read at
SPIKES = (3, 6, 9, 12, 15)  # Fig 4C's linear range of forced KC spikes over STEP_MS
STEP_MS = 500.0
APL_LIGHT_MS = 1000.0  # Inada Fig 5B: amber bar spans twice the 500 ms scale
OFFSET_MS = 500.0  # the offset is read this long after the step or the light
APL_NS = (1.0, operating.APL_NS, 16.0, 64.0)  # effective conductance; nS-to-mW is unmeasured
PROBES = 20  # KCs per class probed per condition
T0 = 200.0
PTX = {"gaba": propagation.GABA_B_SHARE}  # Fig 5C's picrotoxin; plus CGP is every GABA weight
# Inada's preparation, two protocol facts of the recording, never the network's defaults
# (research/mushroom-body/odour-representation.md "Inada's preparation").
INADA_HOLD_MV = -60.0  # "Cells were held at around -60 mV by injecting a hyperpolarizing current"
# Nernst for the pipette's 1 mM KCl against 117 mM outside, -122.3 mV, in the uncorrected frame:
# the declared arm, where `lif.E_I_FAMILY` carries the KC reversal Fig 5D pins.
INADA_E_I_MV = -109.3
KC_FAMILY = ("class", "Kenyon_Cell")  # `lif.E_I_FAMILY`'s KC row, the one `--e-i` sweeps
# Inada 2017 Fig 2C's firing thresholds, mV uncorrected, ex vivo at his -60 mV hold, current
# steps, n 15, 10, 8. Turner 2008 in vivo reads -36.3 from -58 mV with no class split.
INADA_TH = {"a/b": -39.0, "a'/b'": -44.0, "g": -36.0}
# A KC frame is one study's hold under its thresholds (kc-frame.md): `inada` the declared
# candidate, `mixed` the reference arm, his hold at Chen 2026's `lif._KC` thresholds.
FRAMES: dict[str, Mapping[str, float] | None] = {
    "inada": INADA_TH, "mixed": None, "native": None,
}
FRAME = "inada"


@contextlib.contextmanager
def preparation(e_i_mv: float | None = None,
                frame: str | Mapping[str, float] | None = None, *,
                cells: list[int] | np.ndarray | None = None) -> Iterator[None]:  # fmt: skip
    """Inada's hold for the block at a FRAMES name or a threshold mapping; `e_i_mv` the KCs' E_I."""
    # A constant injected current is a leak shift, so the hold is the KC families' rest; a frame's
    # threshold and reset are its own, since Chen's a'/b' reset sits above Inada's threshold.
    kept_families, kept_e_i = dict(lif.FAMILIES), dict(lif.E_I_FAMILY)
    kept_holds = dict(lif.HOLDS)
    frame = FRAME if frame is None else frame
    thresholds = FRAMES[frame] if isinstance(frame, str) else frame
    gohm = lif.R_IN["KC"][1] / 1000
    pa = ", ".join(
        f"{name} {(INADA_HOLD_MV - kept_families['type', types[0]][0]) / gohm:+.2f} pA"
        for name, types in CLASSES.items()
    )
    for name, types in CLASSES.items():
        for t in types:
            rest, v_th, reset, tau = kept_families["type", t]
            if frame == "native":
                rest, v_th, reset, tau = lif._KC[name]
            if thresholds is not None:
                v_th = thresholds[name]
                if frame != "native":
                    reset = INADA_HOLD_MV
            lif.FAMILIES["type", t] = (
                rest if frame == "native" else INADA_HOLD_MV, v_th, reset, tau)
    if cells is not None:
        lif.HOLDS.update(dict.fromkeys(map(int, cells), INADA_HOLD_MV))
    if e_i_mv is not None:
        lif.E_I_FAMILY[KC_FAMILY] = e_i_mv
    held = lif.E_I_FAMILY.get(KC_FAMILY, lif.E_I)
    at = (
        "Chen 2026's ramp thresholds, two studies' frames"
        if thresholds is None
        else "thresholds "
        + ", ".join(f"{k} {v:g}" for k, v in thresholds.items())
        + " mV, the reset at the hold"
    )
    name = frame if isinstance(frame, str) else "offset"
    if frame == "native":
        print(f"Native KC frame: Chen rest, reset and starting thresholds; "
              f"{0 if cells is None else len(cells)} probed cells held at {INADA_HOLD_MV:g} mV")
    else:
        print(f"Inada's preparation, frame {name}: KCs held at {INADA_HOLD_MV:g} mV ({pa}), {at}, "
              f"KC reversal {held:g} mV against the network's {lif.E_I:g}")  # fmt: skip
    try:
        yield
    finally:
        lif.FAMILIES.clear()
        lif.FAMILIES.update(kept_families)
        lif.E_I_FAMILY.clear()
        lif.E_I_FAMILY.update(kept_e_i)
        lif.HOLDS.clear()
        lif.HOLDS.update(kept_holds)


def kcs(c: connectome.Connectome) -> dict[str, np.ndarray]:
    return {name: c.select(types) for name, types in CLASSES.items()}


def inputs_from(c: connectome.Connectome, src: np.ndarray) -> np.ndarray:
    """Synapses from `src` onto every neuron."""
    onto = np.zeros(c.n)
    for i in src:
        e = slice(c.ptr[i], c.ptr[i + 1])
        np.add.at(onto, c.post[e], np.abs(c.weight[e]))
    return onto


def sample(idx: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(k, idx.size), replace=False)) if idx.size else idx


def side(c: connectome.Connectome, types: list[str]) -> np.ndarray:
    idx = c.select(types)
    return idx[(c.neurons.somaSide.to_numpy()[idx] == SIDE)]


def glomeruli(c: connectome.Connectome) -> set[str]:
    """The glomeruli with ORNs in `c`, by type name."""
    return {t[4:] for t in c.neurons.type.dropna() if t.startswith("ORN_")}


def uniglomerular(c: connectome.Connectome, named: set[str]) -> np.ndarray:
    """Bool per neuron: a cholinergic PN whose type names one glomerulus of `named`."""
    types = c.neurons.type.fillna("")
    one = types.str.split("_").str[0].isin(named).to_numpy() & types.str.endswith("PN").to_numpy()
    return one & lif.family(c, operating.EPN)


def mushroom_body(c: connectome.Connectome) -> tuple[connectome.Connectome, np.ndarray, float]:
    """The circuit with a silent boundary whose uniglomerular PNs rest at PN_REST_HZ."""
    sub, rows, share = operating.bounded(c, build_mb_synapses.mushroom_body_mask(c))
    own = np.full(sub.n, np.nan)
    own[rows] = 0.0
    own[rows[uniglomerular(sub, glomeruli(c))[rows]]] = PN_REST_HZ
    return replace(sub, neurons=sub.neurons.assign(spontaneous_hz=own)), rows, share


@functools.cache
def _door() -> tuple[dict[str, str], pd.DataFrame, pd.DataFrame]:
    """DoOR's name and CAS index, its merged matrix and its receptor-to-glomerulus mapping."""
    # Read once: the odour bank asks for 25 odours and the 50-odd Or*.csv files do not change.
    keys = {}
    for path in Path(DOOR).glob("Or*.csv"):
        d = pd.read_csv(path, sep=";")
        cols = (d.Name.astype(str), d.CAS.astype(str), d.InChIKey.astype(str))
        for name, cas, key in zip(*cols, strict=True):
            keys.setdefault(name.lower(), key)
            keys.setdefault(cas, key)
    matrix = pd.read_csv(DOOR + "door_response_matrix.csv", sep=";", index_col=0)
    mapping = pd.read_csv(DOOR + "door_mappings.csv", sep=";").dropna(subset=["glomerulus"])
    mapping = mapping[~mapping.glomerulus.str.contains(r"\+")]
    # DoOR names the ac3A glomerulus `DL2d/v`, "separation unclear"; MaleCNS types its PNs DL2d
    # and DL2v, so the one label reaches both (research/mushroom-body/kc-frame.md).
    mapping["glomerulus"] = mapping.glomerulus.map(_split)
    return keys, matrix, mapping.explode("glomerulus")


def _split(glomerulus: str) -> list[str]:
    """`DL2d/v` as `DL2d` and `DL2v`; any other label as itself."""
    if "/" not in glomerulus:
        return [glomerulus]
    head, tail = glomerulus.split("/")
    return [head, head[: -len(tail)] + tail]


def _receptor_rates(name: str) -> pd.Series:
    """Per receptor, an odour's Hz at DoOR's 1:100, the merged matrix on Hallem's scale."""
    keys, matrix, _ = _door()
    lo, hi = DOOR_SCALE
    lookup = DOOR_CAS.get(name.lower(), name.lower())
    key = keys.get(lookup, name)
    hz = (matrix.loc[key] * (hi - lo) + lo).clip(lower=0)
    return hz.fillna(0.0) if MISSING == "zero" else hz


def receptor_rest() -> pd.Series:
    """DoOR's SFR row on the same scale as its odour matrix; absent SFR stays absent."""
    lo, hi = DOOR_SCALE
    return (_door()[1].loc["SFR"] * (hi - lo) + lo).clip(lower=0)


def _by_glomerulus(hz: pd.Series) -> pd.Series:
    """Per glomerulus, the largest rate of the receptors DoOR's mapping puts in it."""
    _, _, mapping = _door()
    mapping = mapping[mapping.receptor.isin(hz.index)]
    return hz[mapping.receptor].groupby(mapping.glomerulus.to_numpy()).max()


@functools.cache
def _ceilings() -> pd.Series:
    """Per receptor, DoOR's own largest rate: the ceiling `dose_rates` normalises against."""
    # The matrix that supplies a rate supplies its ceiling, DOSE_EPS above DoOR's maximum, so a
    # rate at the pin comes back out of `dose_rates` unchanged (dose-model.md, the screen maxima).
    _, matrix, _ = _door()
    lo, hi = DOOR_SCALE
    return (matrix.max() * (hi - lo) + lo).fillna(1.0).clip(lower=1.0) / (1 - DOSE_EPS)


def door_rates(name: str) -> pd.Series:
    """An odour's ORN rate in Hz per glomerulus from DoOR's merged matrix on Hallem's scale."""
    return _by_glomerulus(_receptor_rates(name))


def dose_rates(label: str, dilution: float | Mapping[str, float]) -> pd.Series:
    """Per glomerulus, `label`'s ORN rate at log10 liquid `dilution`, one number or one per odour."""
    return _by_glomerulus(odour_receptors(label, dilution))


def odour_receptors(label: str,
                    dilution: float | Mapping[str, float] | None = None) -> pd.Series:
    """An odour or blend's receptor rates, with unknown components kept unknown."""
    if dilution is None:
        return sum(share * _receptor_rates(ODOURS.get(part, part))
                   for part, share in MIXTURES.get(label, {label: 1.0}).items()).clip(
                       upper=DOOR_SCALE[1])
    # Nothing per pair is fitted. A blend adds its components' doses at one receptor, MIXTURES'
    # shares on the dilution; Hallem ran no mixture series, so that rule is an assumption.
    ceiling = _ceilings()
    dose = 0.0
    for part, share in MIXTURES.get(label, {label: 1.0}).items():
        hz = _receptor_rates(ODOURS.get(part, part))
        y = (hz / ceiling.reindex(hz.index)).clip(0.0, 1 - DOSE_EPS)
        at = _dilution_of(dilution, part) + np.log10(share) - DOSE_PIN
        dose = dose + (y / (1 - y)) ** (1 / DOSE_HILL) * 10.0**at
    return ceiling.reindex(dose.index) / (1 + dose**-DOSE_HILL)


def _dilution_of(dilution: float | Mapping[str, float], label: str) -> float:
    """`label`'s log10 dilution: one number for the whole bank, or its own entry in a map."""
    return float(dilution) if isinstance(dilution, int | float) else float(dilution[label])


def odour_rates(label: str, dilution: float | Mapping[str, float] | None = None) -> pd.Series:
    """Per glomerulus, the ORN rate of a MIXTURES blend, an ODOURS key or a DoOR name."""
    # No dilution is DoOR's own 1:100 with a blend the weighted sum of its components' rates,
    # step 6's convention; a dilution goes through `dose_rates`.
    if dilution is not None:
        return dose_rates(label, dilution)
    if MISSING == "mask":
        return _by_glomerulus(odour_receptors(label))
    if label not in MIXTURES:
        return door_rates(ODOURS.get(label, label))
    total = sum(share * door_rates(ODOURS[part]) for part, share in MIXTURES[label].items())
    return total.clip(upper=DOOR_SCALE[1])


def pn_rate(orn_hz: np.ndarray, receptors: pd.Series | None = None) -> np.ndarray:
    """Olsen's Eq 2; the reference Eq 1 when lateral input is absent."""
    r_max, sigma, k = OLSEN
    x = np.asarray(orn_hz, float) ** k
    s = 0.0 if receptors is None else PN_LATERAL * receptors.reindex(
        OLSEN_RECEPTORS).fillna(receptor_rest()).sum() / 190
    return r_max * x / (x + s**k + sigma**k)


def pn_glomeruli(label: str, dilution: float | Mapping[str, float] | None = None) -> pd.Series:
    """PN drive per glomerulus, shared by the membrane model and its comparators."""
    hz = odour_rates(label, dilution)
    if MISSING == "mask":
        hz = hz.fillna(_by_glomerulus(receptor_rest()))
    rates = pn_rate(hz.to_numpy(), odour_receptors(label, dilution) if PN_LATERAL else None)
    return pd.Series(rates, index=hz.index).fillna(PN_REST_HZ)


def pn_rates(sub: connectome.Connectome, named: set[str], label: str,
             dilution: float | Mapping[str, float] | None = None) -> np.ndarray:
    """PN drive; unmeasured glomeruli take SFR, with PN_REST_HZ when SFR is absent too."""
    idx = np.flatnonzero(uniglomerular(sub, named))
    hz = pn_glomeruli(label, dilution)
    return np.array([hz.get(t.split("_")[0], PN_REST_HZ if MISSING == "mask" else 0.0)
                     for t in sub.neurons.type.to_numpy()[idx]])


def odour_stimulus(sub: connectome.Connectome, named: set[str], label: str, t0: float,
                   dilution: float | Mapping[str, float] | None = None) -> Stimulus:  # fmt: skip
    """The circuit's uniglomerular PNs at Olsen's rate for `label`'s ORN rates, ODOUR_MS from t0."""
    idx = np.flatnonzero(uniglomerular(sub, named))
    return Stimulus(idx.astype(np.int32), 1.0, t0, t0 + ODOUR_MS,
                    pn_rates(sub, named, label, dilution))


def population(
    c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params, seed: int
) -> pd.DataFrame:
    """Per odour, the KCs recruited over RESPONSE_MS, Chen's population sparseness, the counts."""
    named = glomeruli(c)
    labels = [*ODOURS, *MIXTURES]
    jobs = [
        lif.Job(sub, p, T0 + RESPONSE_MS + 200, [odour_stimulus(sub, named, label, T0)], seed)
        for label in labels
    ]
    got = parallel.run_many(jobs)
    kc = np.concatenate(list(kcs(sub).values()))
    rows, counts = [], {}
    for label, s in zip(labels, got, strict=True):
        window = (s.t_ms >= T0) & (s.t_ms < T0 + RESPONSE_MS)
        r = np.bincount(s.neuron[window], minlength=sub.n)[kc].astype(float)
        counts[label] = r
        n = r.size  # Chen 2026's S_p, Treves and Rolls' form corrected for the population size
        sparse = (1 - (r.mean() ** 2) / (r**2).mean()) / (1 - 1 / n) if r.any() else np.nan
        rows.append((label, float((r > 0).mean()), sparse, float(r.mean()), s.censored))
    df = pd.DataFrame(rows, columns=["odour", "recruited", "sparseness", "kc_hz", "censored"])
    df["kc_hz"] /= RESPONSE_MS / 1000
    return df, counts


def overlap(counts: dict[str, np.ndarray], pair: tuple[str, str]) -> float:
    """The Fisher z of the Pearson correlation between two odours' KC count vectors."""
    a, b = counts[pair[0]], counts[pair[1]]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    r = float(np.corrcoef(a, b)[0, 1])
    return float(np.arctanh(np.clip(r, -0.999999, 0.999999)))


def apl_split(sub: connectome.Connectome) -> connectome.Connectome:
    """Only calyx APL-to-KC contacts inhibit the point KC; axonal inhibition is unmodelled."""
    syn = pd.read_parquet(build_mb_synapses.OUT, columns=["pre", "post", "neuropil"])
    ref = sub.reference
    apl, kc = ref.select(["APL"]), np.concatenate(list(kcs(ref).values()))
    syn = syn[syn.pre.isin(apl) & syn.post.isin(kc)]
    keys = syn.pre.to_numpy(np.int64) * ref.n + syn.post.to_numpy()
    ca = pd.Series(syn.neuropil.eq("CA").to_numpy(), index=keys).groupby(level=0).mean()
    pre, post = sub.reference_rows[sub.pre], sub.reference_rows[sub.post]
    edge = np.isin(pre, apl) & np.isin(post, kc)
    fraction = ca.reindex(pre[edge].astype(np.int64) * ref.n + post[edge])
    if fraction.isna().any():
        raise ValueError("APL-to-KC edge missing from mb-synapses.parquet")
    weight = sub.weight.copy()
    weight[edge] *= fraction.to_numpy(np.float32)
    return replace(sub, weight=weight)


def apl_compartments(sub: connectome.Connectome, c: connectome.Connectome) -> connectome.Connectome:
    """`sub` with each APL as one graded node per MB_NEUROPILS holding that neuropil's contacts."""
    # Independent nodes (Amin 2020), each of type APL so it reads R_IN and GRADED, the contacts
    # placed by build_mb_synapses.py's parquet and the other neuropils pooled: architecture.md.
    syn = pd.read_parquet(build_mb_synapses.OUT)
    body = pd.Index(sub.neurons.bodyId)
    full = c.neurons.bodyId.to_numpy()
    pre, post = body.get_indexer(full[syn.pre]), body.get_indexer(full[syn.post])
    apl = sub.select(["APL"])
    is_apl = np.zeros(sub.n, bool)
    is_apl[apl] = True
    keep = (pre >= 0) & (post >= 0) & (is_apl[pre] | is_apl[post])
    pre, post = pre[keep], post[keep]
    roi = syn.neuropil.astype(str).to_numpy()[keep]
    names = [*MB_NEUROPILS, "other"]
    slot = np.array([names.index(r) if r in MB_NEUROPILS else len(MB_NEUROPILS) for r in roi])
    node = {
        (int(a), k): sub.n + i * len(names) + k
        for i, a in enumerate(apl)
        for k in range(len(names))
    }
    new_pre = np.array([node[(i, k)] if is_apl[i] else i for i, k in zip(pre, slot, strict=True)])
    new_post = np.array([node[(j, k)] if is_apl[j] else j for j, k in zip(post, slot, strict=True)])
    sign = np.sign(sub.weight)
    edge_sign = {}
    old_pre = sub.pre
    for e in np.flatnonzero(is_apl[old_pre] | is_apl[sub.post]):
        edge_sign[(int(old_pre[e]), int(sub.post[e]))] = float(sign[e])
    split = pd.DataFrame({"pre": new_pre, "post": new_post, "src": pre, "dst": post})
    split = split.groupby(["pre", "post", "src", "dst"]).size().reset_index(name="w")
    pairs = zip(split.src, split.dst, strict=True)
    split["w"] *= [edge_sign.get((int(s), int(d)), 1.0) for s, d in pairs]
    untouched = ~(is_apl[old_pre] | is_apl[sub.post])
    pre_all = np.concatenate((old_pre[untouched], split.pre.to_numpy()))
    post_all = np.concatenate((sub.post[untouched], split.post.to_numpy()))
    w_all = np.concatenate((sub.weight[untouched], split.w.to_numpy(np.float32)))
    n = sub.n + len(apl) * len(names)
    order = np.lexsort((post_all, pre_all))
    ptr = np.concatenate(([0], np.cumsum(np.bincount(pre_all[order], minlength=n))))
    rows = sub.neurons.iloc[np.repeat(apl, len(names))].copy()
    rows["instance"] = [f"APL_{k}" for _ in apl for k in names]
    rows["bodyId"] = -np.arange(1, len(rows) + 1)  # placeholders, never a real body
    neurons = sub.neurons.copy()
    neurons.loc[apl, "type"] = "APL_whole"  # contactless from here: not the APL the rules read
    neurons = pd.concat([neurons, rows], ignore_index=True)
    in_syn = np.concatenate((sub.in_synapses, np.bincount(post_all, np.abs(w_all), n)[sub.n :]))
    modulatory = np.concatenate((sub.modulatory, np.zeros(len(rows), bool)))
    return connectome.Connectome(
        ptr,
        post_all[order].astype(np.int32),
        w_all[order].astype(np.float32),
        neurons,
        in_syn,
        modulatory,
        sub.reference,
        np.concatenate((sub.reference_rows, np.repeat(sub.reference_rows[apl], len(names)))),
    )


def rate_held(p: lif.Params, v_held: float, v_th: float, v_reset: float, tau_m: float) -> float:
    """A LIF's rate in Hz held at `v_held` by current: the time from reset to threshold."""
    if v_reset >= v_th:
        return np.nan  # no subthreshold reset trajectory in this combination of recordings
    if v_held <= v_th:
        return 0.0
    return 1000.0 / (p.refractory + tau_m * np.log((v_held - v_reset) / (v_held - v_th)))


def calibration_table(c: connectome.Connectome, p: lif.Params) -> pd.DataFrame:
    """Fig 2A to 2C from the pinned reads: R_i under the rule, the rate at HELD, the threshold."""
    rules = lif.rules(c, p)
    rows = []
    for name, idx in kcs(c).items():
        v_th, v_reset, tau_m = (
            rules["v_th"][idx], rules["v_reset"][idx], p.dt / rules["dt_tau"][idx],
        )
        rows.append((name, "r_in_gohm", float(np.median(rules["r"][idx]))))
        rows.append((name, "v_th_mv", float(v_th.mean())))
        for held in HELD:
            rates = np.array([rate_held(p, held, th, reset, tau)
                              for th, reset, tau in zip(v_th, v_reset, tau_m, strict=True)])
            rows.append((name, f"rate_hz_at_{held:.0f}", float(rates.mean())))
        if (v_reset >= v_th).any():
            print(f"{name}: {(v_reset >= v_th).sum()} cells lack a subthreshold reset; rates unscored")
    return pd.DataFrame(rows, columns=["kc_class", "observable", "predicted"])


def depolarisation(s: lif.Spikes, t0: float, t1: float, rest: np.ndarray) -> np.ndarray:
    """Per probe, the mean voltage above its own rest over [t0, t1) ms."""
    a, b = round(t0 / 0.1), round(t1 / 0.1)
    return s.v[:, a:b].mean(1) - rest


def held_cells(c: connectome.Connectome, cells: np.ndarray) -> connectome.Connectome:
    """A recording's own probed cells at Inada's hold; carried with each batch job."""
    held = np.full(c.n, np.nan)
    held[cells] = INADA_HOLD_MV
    return replace(c, neurons=c.neurons.assign(held_mv=held))


def responses(
    c: connectome.Connectome, p: lif.Params, seed: int, *, single: bool = False,
    held: bool = False,
) -> dict[str, pd.DataFrame]:
    """Every run the benchmark reads, in one batch; the tables per observable."""
    # `single`: Fig 4C forces one KC per run, as the recording did (10a, the circuit).
    classes = kcs(c)
    duration = T0 + STEP_MS + OFFSET_MS + 200
    jobs, plan, probes = [], [], []
    held_graphs = {}

    def job(graph: connectome.Connectome, stimuli: list, probe: np.ndarray, key: tuple) -> None:
        if held:
            key_graph = id(graph), probe.tobytes()
            if key_graph not in held_graphs:
                held_graphs[key_graph] = held_cells(graph, probe)
            graph = held_graphs[key_graph]
        jobs.append(lif.Job(graph, p, duration, stimuli, seed, probe))
        plan.append(key)
        probes.append(probe)

    # Fig 1: one glomerulus's PNs, and two at once, probing KCs that receive both.
    glom = {g: side(c, [g]) for g in GLOMERULI}
    onto = {g: inputs_from(c, idx) for g, idx in glom.items()}
    for g in GLOMERULI:
        probe = np.concatenate([
            sample(idx[onto[g][idx] > 0], PROBES, seed) for idx in classes.values()
        ])  # fmt: skip
        for hz in PN_HZ:
            job(
                c, [Stimulus(glom[g], hz, T0, T0 + LIGHT_MS, driven=True)], probe, ("single", g, hz)
            )
    a, b = GLOMERULI[:2]
    both = np.concatenate([
        sample(idx[(onto[a][idx] > 0) & (onto[b][idx] > 0)], PROBES, seed) for idx in classes.values()
    ])  # fmt: skip
    for key, src in (
        ("A", glom[a]),
        ("B", glom[b]),
        ("AB", np.concatenate([glom[a], glom[b]])),
    ):
        job(c, [Stimulus(src, PN_HZ[1], T0, T0 + LIGHT_MS, driven=True)], both, ("sum", key))
    # Fig 3: the Mz19 PNs at 200 Hz, connected and unconnected KCs.
    mz = side(c, MZ19)
    onto_mz = inputs_from(c, mz)
    probe = np.concatenate([
        np.concatenate([sample(idx[onto_mz[idx] > 0], PROBES, seed),
                        sample(idx[onto_mz[idx] == 0], PROBES, seed)])
        for idx in classes.values()
    ])  # fmt: skip
    job(c, [Stimulus(mz, MZ19_HZ, T0, T0 + MZ19_MS, driven=True)], probe, ("mz19", "intact"))
    # Fig 4C: a KC forced to spike k times over STEP_MS, its offset after.
    forced = np.concatenate([sample(idx, PROBES, seed) for idx in classes.values()])
    for k in SPIKES:
        for cells in forced[:, None] if single else [forced]:
            job(
                c,
                [Stimulus(cells, k / STEP_MS * 1000, T0, T0 + STEP_MS, driven=True)],
                cells,
                ("offset", k, *(cells.tolist() if single else ())),
            )
    apl = apl_responses(c, p, seed, held=held)
    spikes = [
        s for k in range(0, len(jobs), propagation.BATCH)
        for s in parallel.run_many(jobs[k : k + propagation.BATCH])
    ]  # fmt: skip
    got = dict(zip(plan, spikes, strict=True))
    return {
        "censored": pd.concat(
            [pd.Series({k: s.censored for k, s in got.items()}), apl["censored"]]
        ),
        **tables(c, p, got, dict(zip(plan, probes, strict=True)), held=held),
        "apl": apl["apl"],
    }


def apl_responses(c: connectome.Connectome, p: lif.Params, seed: int, *, held: bool = False) -> dict:
    """Fig 5C/D: graded APL light, each KC relative to its own pre-light voltage."""
    classes = kcs(c)
    probe = np.concatenate([sample(idx, PROBES, seed) for idx in classes.values()])
    if held:
        c = held_cells(c, probe)
    label = {int(i): name for name, idx in classes.items() for i in idx}
    jobs, plan = [], []
    for condition, graph, levels in (
        ("intact", c, APL_NS),
        ("ptx", c.blocked(PTX), (APL_NS[1],)),
        ("ptx_cgp", c.blocked({"gaba": 0.0}), (APL_NS[1],)),
    ):
        model_identity.print_identity(graph, p)
        for g in levels:
            light = Stimulus(graph.select(["APL"]), 0.0, T0, T0 + APL_LIGHT_MS, conductance_ns=g)
            jobs.append(lif.Job(graph, p, T0 + APL_LIGHT_MS, [light], seed, probe))
            plan.append(("apl", condition, g))
    got = parallel.run_many(jobs)
    rows = []
    for (_, condition, g), s in zip(plan, got, strict=True):
        base = s.v[:, p.steps(T0 - 100) : p.steps(T0)].mean(1)
        dip = s.v[:, p.steps(T0 + APL_LIGHT_MS - 100) : p.steps(T0 + APL_LIGHT_MS)].mean(1) - base
        rows += [(condition, g, label[int(i)], float(v)) for i, v in zip(probe, dip, strict=True)]
    return {
        "apl": pd.DataFrame(rows, columns=["condition", "apl_ns", "kc_class", "dip_mv"]),
        "censored": pd.Series({k: s.censored for k, s in zip(plan, got, strict=True)}),
    }


def tables(  # noqa: C901 - one block per figure
    c: connectome.Connectome,
    p: lif.Params,
    got: dict[tuple, lif.Spikes],
    which: dict[tuple, np.ndarray],
    *, held: bool = False,
) -> dict[str, pd.DataFrame]:
    """Per figure, the observables from the probed voltages against each cell's own rest."""
    classes = kcs(c)
    label = np.empty(c.n, object)
    for name, idx in classes.items():
        label[idx] = name
    rest = np.full(c.n, INADA_HOLD_MV) if held else lif.rules(c, p)["v_rest"]
    out = {}
    rows = []
    for g in GLOMERULI:
        for hz in PN_HZ:
            s = got["single", g, hz]
            at = rest[which["single", g, hz]]
            peak = s.v[:, round(T0 / 0.1) : round((T0 + LIGHT_MS) / 0.1)].max(1) - at
            probe = which["single", g, hz]
            rows += [(g, hz, int(i), float(v)) for i, v in zip(probe, peak, strict=True)]
    out["single"] = pd.DataFrame(rows, columns=["glomerulus", "pn_hz", "kc", "peak_mv"])
    a, b, ab = (
        depolarisation(got["sum", k], T0, T0 + LIGHT_MS, rest[which["sum", k]])
        for k in ("A", "B", "AB")
    )
    cls = label[which["sum", "A"]]
    out["sum"] = pd.DataFrame({"kc_class": cls, "single_sum": a + b, "both": ab})
    s = got["mz19", "intact"]
    onto_mz = inputs_from(c, side(c, MZ19))
    probe = which["mz19", "intact"]
    during = depolarisation(s, T0, T0 + MZ19_MS, rest[probe])
    after = depolarisation(
        s, T0 + MZ19_MS + OFFSET_MS - 50, T0 + MZ19_MS + OFFSET_MS + 50, rest[probe]
    )
    out["mz19"] = pd.DataFrame({
        "kc_class": label[probe], "connected": onto_mz[probe] > 0, "during_mv": during, "after_mv": after,
        "spikes": [s.count(np.array([i]), T0, T0 + MZ19_MS) for i in probe],
    })  # fmt: skip
    rows = []
    for key, s in got.items():
        if key[0] != "offset":
            continue
        k, forced = key[1], which[key]
        after = depolarisation(
            s, T0 + STEP_MS + OFFSET_MS - 50, T0 + STEP_MS + OFFSET_MS + 50, rest[forced]
        )
        rows += [
            (label[i], k, s.count(np.array([i]), T0, T0 + STEP_MS), float(v))
            for i, v in zip(forced, after, strict=True)
        ]
    out["offset"] = pd.DataFrame(rows, columns=["kc_class", "asked", "spikes", "offset_mv"])
    return out


def predictions(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One predicted number per recorded observable and class, from the tables."""
    rows = []
    single = t["single"]
    rows.append(("single_glomerulus_peak_mv", "all", single.peak_mv.max()))
    both = t["sum"]
    for name, sub in [("all", both), *both.groupby("kc_class")]:
        if len(sub) > 2 and sub.single_sum.std() > 0:
            rows.append(
                (
                    "summation_slope",
                    name,
                    float(np.polyfit(sub.single_sum, sub.both, 1)[0]),
                )
            )
    off = t["offset"]
    for name, sub in off.groupby("kc_class"):
        ok = sub.spikes.between(3, 15)
        if ok.sum() > 2 and sub.spikes[ok].std() > 0:
            rows.append(
                (
                    "offset_mv_per_spike",
                    name,
                    float(np.polyfit(sub.spikes[ok], sub.offset_mv[ok], 1)[0]),
                )
            )
    mz = t["mz19"]
    un = mz[~mz.connected]
    if len(un):
        rows.append(("unconnected_inhibited_fraction", "all", float((un.after_mv < -1).mean())))
    return pd.concat(
        [
            pd.DataFrame(rows, columns=["observable", "kc_class", "predicted"]),
            apl_predictions(t["apl"]),
        ],
        ignore_index=True,
    )


def apl_predictions(apl: pd.DataFrame) -> pd.DataFrame:
    """Saturation and blocker shares from the same graded-light assay."""
    rows = []
    intact = apl[apl.condition == "intact"]
    top = intact[intact.apl_ns == APL_NS[-1]]
    rows.append(("apl_saturation_mv", "all", float(top.dip_mv.mean())))
    for name, sub in top.groupby("kc_class"):
        rows.append(("apl_saturation_mv", name, float(sub.dip_mv.mean())))
    base = intact[intact.apl_ns == APL_NS[1]].dip_mv.mean()
    for drug, key in (("ptx", "apl_share_ptx"), ("ptx_cgp", "apl_share_ptx_cgp")):
        rows.append(
            (
                key,
                "all",
                float(apl[apl.condition == drug].dip_mv.mean() / base) if base else np.nan,
            )
        )
    return pd.DataFrame(rows, columns=["observable", "kc_class", "predicted"])


def targets() -> pd.DataFrame | None:
    return pd.read_parquet(TARGETS) if Path(TARGETS).exists() else None


def print_table(title: str, pred: pd.DataFrame, rec: pd.DataFrame | None) -> None:
    print(
        f"\n  {title}\n  {'observable':32s}{'class':8s}{'predicted':>11s}{'recorded':>10s}{'sem':>7s}{'n':>4s}"
    )
    for r in pred.itertuples():
        line = f"  {r.observable:32s}{r.kc_class:8s}{r.predicted:11.3f}"
        if rec is not None:
            at = rec[(rec.observable == r.observable) & (rec.kc_class == r.kc_class)]
            if len(at):
                a = at.iloc[0]
                sem = f"{a['sem']:7.2f}" if not pd.isna(a["sem"]) else " " * 7
                line += f"{a.value:10.3f}{sem}{a.n:4.0f}"
        print(line)


def print_population(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params,
                     seed: int) -> None:  # fmt: skip
    """The 10a rows: KCs recruited and sparseness per odour, the pairs' overlap, the bars."""
    df, counts = population(c, sub, p, seed)
    print(f"\n  10a, the circuit under Turner 2008's and Chen 2026's odours, {RESPONSE_MS:.0f} ms"
          f" windows: recruited against Turner's {TURNER_RECRUITMENT[0]:.0%} +- "
          f"{TURNER_RECRUITMENT[1]:.0%}, sparseness against Chen's "
          f"{CHEN['sparseness']}")  # fmt: skip
    table = df.round(3).to_string(index=False)
    print("  " + table.replace("\n", "\n  "))
    similar, dissimilar = overlap(counts, SIMILAR), overlap(counts, DISSIMILAR)
    print(f"  overlap, Fisher z: {SIMILAR[0]} against {SIMILAR[1]} {similar:.3f} (Chen "
          f"{CHEN['similar_z']}), {DISSIMILAR[0]} against {DISSIMILAR[1]} {dissimilar:.3f} "
          f"(Chen {CHEN['dissimilar_z']}); similar above dissimilar: "
          f"{similar > dissimilar}")  # fmt: skip


def main(  # noqa: PLR0913 - the benchmark's five settings
    seed: int, gain: float | None = None, *, circuit: bool = False, compartments: bool = False,
    odours: bool = False, apl_only: bool = False, held: bool = False, e_i: float | None = None,
    frame: str = FRAME,
) -> int:  # fmt: skip
    with preparation(e_i, frame) if held else contextlib.nullcontext():
        return _run(seed, gain, circuit=circuit, compartments=compartments, odours=odours,
                    apl_only=apl_only)  # fmt: skip


def _run(  # noqa: PLR0913 - main's settings, inside the preparation
    seed: int, gain: float | None, *, circuit: bool, compartments: bool, odours: bool,
    apl_only: bool,
) -> int:  # fmt: skip
    c = connectome.load()
    p = reflexes.PARAMS if gain is None else replace(reflexes.PARAMS, gain=gain)
    print(f"{'PARAMS' if gain is None else 'PARAMS at gain'}: {p}")
    graph = c
    if circuit or compartments or odours:
        graph, rows, share = mushroom_body(c)
        resting = (lif.spontaneous(graph)[rows] > 0).sum()
        print(f"the mushroom body alone: {graph.n - rows.size:,} cells with {rows.size:,} boundary"
              f" cells supplying {share:.1%} of their input synapses, {resting} uniglomerular "
              f"PNs at {PN_REST_HZ} Hz")  # fmt: skip
    if compartments:
        graph = apl_compartments(graph, c)
        print(f"APL as {graph.select(['APL']).size} graded nodes, one per neuropil and one more")
    model_identity.print_identity(graph, p)
    if odours:
        print_population(c, graph, p, seed)
    rec = targets()
    if apl_only:
        t = apl_responses(graph, p, seed)
        print_table("Fig 5C/D, graded APL light", apl_predictions(t["apl"]), rec)
        print_apl(t["apl"])
        if t["censored"].any():
            print(f"censored APL runs: {t['censored'][t['censored']].index.tolist()}")
        return int(t["censored"].any())
    calibration = calibration_table(graph, p)
    print_table("calibration, Fig 2A to 2C from the pinned reads (rate at a held potential is the "
                "LIF's closed form)", calibration, rec)  # fmt: skip
    t = responses(graph, p, seed, single=circuit or compartments)
    censored = t.pop("censored")
    if censored.any():
        print(f"\n  censored runs: {[k for k, v in censored.items() if v]}")
    pred = predictions(t)
    single = t["single"].groupby(["glomerulus", "pn_hz"]).peak_mv.agg(["mean", "max"])
    print("\n  calibration, Fig 1D and S1G: one glomerulus's PNs, peak KC depolarisation in mV")
    print(single.round(2).to_string())
    print_s1g(t["single"], seed)
    print_table("withheld figures", pred, rec)
    mz = t["mz19"].groupby(["kc_class", "connected"])[["during_mv", "after_mv", "spikes"]].mean()
    print("\n  Fig 3: the Mz19 PNs at 200 Hz, mean over probed KCs")
    print(mz.round(2).to_string())
    print_apl(t["apl"])
    if rec is None:
        print(f"\nno targets at {TARGETS}: predictions only")
        return 1
    return 0


S1G_KCS = 9  # Fig S1G reads 67 ROIs from this many KCs; the model's max is over PROBES x 3


def print_s1g(single: pd.DataFrame, seed: int, draws: int = 200) -> None:
    """Fig S1G's 0 to 15 mV range at its own sampling: the peak's spread, and 9 KCs' max."""
    # The max over 60 probed KCs and four glomeruli is not Inada's max over nine cells.
    top = single[single.pn_hz == PN_HZ[-1]]
    rng = np.random.default_rng(seed)
    cells = top.kc.unique()
    peak = top.groupby("kc").peak_mv.max().to_numpy()
    drawn = [peak[rng.choice(peak.size, S1G_KCS, replace=False)].max() for _ in range(draws)]
    q = np.percentile(top.peak_mv, [50, 90, 99])
    print(f"  at {PN_HZ[-1]:.0f} Hz over {cells.size} KCs: median {q[0]:.1f}, p90 {q[1]:.1f}, p99 "
          f"{q[2]:.1f}, max {top.peak_mv.max():.1f} mV; the max of {S1G_KCS} drawn KCs "
          f"{np.mean(drawn):.1f} +- {np.std(drawn):.1f} against Fig S1G's 15")  # fmt: skip


def print_apl(apl: pd.DataFrame) -> None:
    print(
        "\n  Fig 5: KC last-100-ms voltage minus pre-light baseline, mV; effective light"
        " conductance in nS (optical intensity calibration unmeasured)"
    )
    print(
        apl.groupby(["condition", "apl_ns", "kc_class"])
        .dip_mv.mean()
        .unstack("kc_class")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gain", type=float, help="PARAMS at this gain, the 9a rerun")
    ap.add_argument("--circuit", action="store_true", help="the mushroom body alone (10a)")
    ap.add_argument("--compartments", action="store_true", help="the circuit with APL split (15c)")
    ap.add_argument("--odours", action="store_true", help="the recruitment and overlap rows")
    ap.add_argument("--apl-only", action="store_true", help="only Fig 5C/D's graded-light runs")
    ap.add_argument("--held", action="store_true", help="Inada's holding current (step 6)")
    ap.add_argument(
        "--e-i",
        type=float,
        default=None,
        help="the KCs' inhibitory reversal in mV; the declared one when absent",
    )
    ap.add_argument(
        "--frame",
        choices=list(FRAMES),
        default=FRAME,
        help="the KC frame under --held: the candidate or the reference arm",
    )
    a = ap.parse_args()
    sys.exit(
        main(
            a.seed,
            a.gain,
            circuit=a.circuit,
            compartments=a.compartments,
            odours=a.odours,
            apl_only=a.apl_only,
            held=a.held,
            e_i=a.e_i,
            frame=a.frame,
        )
    )
