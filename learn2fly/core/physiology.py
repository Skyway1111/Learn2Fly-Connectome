"""Whole-brain internal states, hormones, circadian clock, sleep, persistence, social state,
and ORN ephaptic coupling over MaleCNS v1.0 cell selections.

Mechanisms:
1. Thirst (Jourjine 2016): hemolymph osmolarity / water deficit via ISNs, LB3a water GRNs, Usnea.
2. Internal nutrient sensing (Miyamoto 2012, Dus 2015): Gr43a/DH44/PhG + IPC hemolymph sugar/hunger.
3. Hormones: systemic AKH, ILPs, JH, and ecdysone from endocrine cells onto receptor-bearing families.
4. Circadian clock (Reinhard 2024, Liang 2016): ~225 MaleCNS clock neurons with 24h PER/TIM + PDF.
5. Sleep (Donlea 2011, Liu 2016, Bushey 2011): Process S in ER5/dFB, arousal damping, downscaling.
6. Persistent internal states (Jung 2020): minute-scale pCd/pC1 recurrent integrator (tau = 180 s).
7. Mating & social state (Yapici 2008, Hoopfer 2015, Schretter 2020): SAG/SPSN, P1/pC1/pIP10, aIPg.
8. Ephaptic coupling (Su 2012, Zhang 2019): fast non-synaptic lateral inhibition in co-housed ORNs.
"""

from __future__ import annotations

import dataclasses
import math
import re
import weakref
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from learn2fly.core.connectome import Connectome

# ---- Co-housed antennal & palp ORN sensilla (Couto 2005, Su 2012, Lin & Potter 2015) ------------
# Ordered A, B, C, D by neuron size (A = largest spike amplitude -> strongest ephaptic driver).
SENSILLA: dict[str, tuple[str, ...]] = {
    # Antennal basiconic (ab1-ab10)
    "ab1": ("DM1", "VA2", "V", "DL1"),  # Or42b, Or92a, Gr21a/Gr63a, Or10a
    "ab2": ("DM4", "DM5"),  # Or59b, Or85a
    "ab3": ("DM2", "VM5d"),  # Or22a, Or85b
    "ab4": ("DL5", "DA2"),  # Or7a, Or56a
    "ab5": ("VA6", "DM3"),  # Or82a, Or47a
    "ab6": ("DC2", "VA5"),  # Or13a, Or49b
    "ab7": ("VM5v", "VC4"),  # Or98a, Or67c
    "ab8": ("VM2", "VM3"),  # Or43b, Or9a
    "ab9": ("D", "VA3"),  # Or69a, Or67b
    "ab10": ("DM6", "DL4"),  # Or67a, Or49a/Or85f
    # Maxillary palp basiconic (pb1-pb3)
    "pb1": ("VM7d", "VC2"),  # Or42a, Or71a
    "pb2": ("VC1", "VA7l"),  # Or33c/Or85e, Or46a
    "pb3": ("VM7v", "VA4"),  # Or59c, Or85d
    # Antennal intermediate (ai1-ai3) & pheromone trichoid (at4)
    "ai1": ("DC2",),  # Or13a (single-ORN reclassification of ab6A; paired via ab6)
    "ai2": ("DC3", "DA3"),  # Or83c, Or23a
    "ai3": ("DC1", "DA4m", "DA4l"),  # Or19a, Or2a, Or43a
    "at4": ("VA1v", "VA1d", "DL3"),  # Or47b, Or88a, Or65a
}

# Relative ephaptic driving strength by intra-sensillar neuron rank (A > B > C > D; Zhang 2019).
_SENSILLUM_RANK_WEIGHT = (1.0, 0.60, 0.50, 0.45)

# Reverse map: bare glomerulus name -> list of (partner_glomerulus, partner_weight)
_EPHAPTIC_PARTNERS: dict[str, tuple[tuple[str, float], ...]] = {}
for _gloms in SENSILLA.values():
    if len(_gloms) < 2:
        continue
    for _i, _g in enumerate(_gloms):
        _partners = [
            (_gloms[_j], _SENSILLUM_RANK_WEIGHT[min(_j, len(_SENSILLUM_RANK_WEIGHT) - 1)])
            for _j in range(len(_gloms))
            if _j != _i
        ]
        if _g not in _EPHAPTIC_PARTNERS:
            _EPHAPTIC_PARTNERS[_g] = tuple(_partners)

# Peak excitability phase (ZT hours, [0, 24)) per circadian clock class (Liang 2016, Reinhard 2024).
CLOCK_PEAK_ZT: dict[str, float] = {
    "s_lnv": 1.5,  # Morning M-cells: pre-dawn / dawn peak
    "l_lnv": 4.5,  # Light-driven PDF arousal cells: morning / midday peak
    "lnd": 11.0,  # Evening E-cells: pre-dusk peak
    "dn1": 23.0,  # Dorsal anterior/posterior morning/pre-dawn peak
    "dn2": 14.0,  # Early-night dorsal clock relay
    "lpn": 16.0,  # Lateral posterior night/sleep-promoting clock cells
    "dn3": 17.5,  # Dorsal posterior CPDN3/pSP-b nighttime peak
}

# Circadian clock drive/threshold amplitudes (mV) per class.
_CLOCK_DRIVE_MV: dict[str, float] = {
    "s_lnv": 4.5,
    "l_lnv": 4.0,
    "lnd": 4.0,
    "dn1": 3.5,
    "dn2": 3.0,
    "lpn": 3.0,
    "dn3": 3.0,
}

# Physiology modulation bounds (safety clamps so downstream LIF kernels remain finite & stable).
_TH_BOUNDS = (-15.0, 15.0)
_DRIVE_BOUNDS = (-15.0, 15.0)
_EFF_BOUNDS = (0.1, 4.0)

_TWO_PI = 2.0 * math.pi
_DAY_S = 86_400.0
_OMEGA_DAY = _TWO_PI / _DAY_S

_TABLED: dict[type, type] = {}


def _tabled(base: type) -> type:
    """Subclass `base` carrying its own `rule_names`/`rule_values` table (matches solver._tabled)."""
    if base not in _TABLED:
        existing = {f.name for f in dataclasses.fields(base)}
        fields = [
            f
            for f in (
                ("rule_names", tuple, field(default=())),
                ("rule_values", np.ndarray, field(default=None, repr=False)),
                ("rule_memo", dict, field(default_factory=dict, repr=False, compare=False)),
            )
            if f[0] not in existing
        ]
        _TABLED[base] = (
            dataclasses.make_dataclass(f"Phys{base.__name__}", fields, bases=(base,), frozen=True)
            if fields
            else base
        )
    return _TABLED[base]


def _exp_relax(x: float, target: float, dt_s: float, tau_s: float) -> float:
    """Unconditionally stable exact exponential relaxation over any dt_s >= 0."""
    if dt_s <= 0.0 or tau_s <= 0.0:
        return x
    alpha = -math.expm1(-dt_s / tau_s)
    return x + (target - x) * alpha


def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _union(*arrays: np.ndarray) -> np.ndarray:
    parts = [a for a in arrays if a.size]
    return np.unique(np.concatenate(parts)).astype(np.int32) if parts else np.zeros(0, np.int32)


def _col(n: pd.DataFrame, name: str) -> pd.Series | None:
    if name not in n.columns:
        return None
    return n[name].fillna("").astype(str)


def _select_cells(
    n: pd.DataFrame,
    *,
    types: tuple[str, ...] = (),
    prefixes: tuple[str, ...] = (),
    fw_types: tuple[str, ...] = (),
    fw_regex: str | None = None,
    syn_regex: str | None = None,
    type_regex: str | None = None,
    classes: tuple[str, ...] = (),
    superclasses: tuple[str, ...] = (),
    hemilineages: tuple[str, ...] = (),
    exclude_types: tuple[str, ...] = (),
    exclude_superclasses: tuple[str, ...] = (),
) -> np.ndarray:
    """Sorted int32 indices matching MaleCNS columns with clean fallbacks."""
    mask = np.zeros(len(n), bool)
    t_col = _col(n, "type")
    fw_col = _col(n, "flywireType")
    syn_col = _col(n, "synonyms")
    cls_col = _col(n, "class")
    sup_col = _col(n, "superclass")
    hl_col = _col(n, "hemilineage")

    if types and t_col is not None:
        mask |= t_col.isin(types).to_numpy()
    if prefixes and t_col is not None:
        mask |= t_col.str.startswith(prefixes).to_numpy()
    if type_regex and t_col is not None:
        mask |= t_col.str.contains(type_regex, regex=True).to_numpy()
    if fw_types and fw_col is not None:
        # flywireType can contain comma-separated matches (e.g. "s-LNv_a,LNd_a")
        pat = "|".join(rf"(?:^|,){re.escape(x)}(?:,|$)" for x in fw_types)
        mask |= fw_col.str.contains(pat, regex=True).to_numpy()
    if fw_regex and fw_col is not None:
        mask |= fw_col.str.contains(fw_regex, regex=True).to_numpy()
    if syn_regex and syn_col is not None:
        mask |= syn_col.str.contains(syn_regex, regex=True).to_numpy()
    if classes and cls_col is not None:
        mask |= cls_col.isin(classes).to_numpy()
    if superclasses and sup_col is not None:
        mask |= sup_col.isin(superclasses).to_numpy()
    if hemilineages and hl_col is not None:
        mask |= hl_col.isin(hemilineages).to_numpy()

    if exclude_types and t_col is not None:
        mask &= ~t_col.isin(exclude_types).to_numpy()
    if exclude_superclasses and sup_col is not None:
        mask &= ~sup_col.isin(exclude_superclasses).to_numpy()
    return np.flatnonzero(mask).astype(np.int32)


def ephaptic_rates(
    orn_rates_by_glomerulus: Mapping[str, float],
    strength: float = 0.5,
    *,
    half_max_hz: float = 50.0,
    asymmetric: bool = True,
) -> dict[str, float]:
    """Fast non-synaptic ephaptic lateral inhibition between co-housed ORNs (Su 2012).

    Accepts bare glomerulus names (e.g. ``"DM1"``, ``"VA2"``, ``"DM2"``) or ``"ORN_<glom>"``
    keys and returns a dict with matching keys where each ORN's rate is attenuated by its
    co-housed sensillar partner(s)' activity:

        r_eff(i) = r_i / (1 + strength * sum_{j != i in sensillum} w_j * r_j / half_max_hz)

    With ``strength == 0`` or silent partners, rates are returned unchanged.
    """
    if strength < 0.0 or half_max_hz <= 0.0:
        msg = "ephaptic strength must be >= 0 and half_max_hz > 0"
        raise ValueError(msg)

    # Normalize keys -> bare glomerulus name for lookup while preserving caller key format.
    bare_rates: dict[str, float] = {}
    for k, v in orn_rates_by_glomerulus.items():
        g = k.removeprefix("ORN_")
        bare_rates[g] = max(float(v), 0.0)

    out: dict[str, float] = {}
    for k, v in orn_rates_by_glomerulus.items():
        r_i = max(float(v), 0.0)
        if strength == 0.0 or r_i == 0.0:
            out[k] = r_i
            continue
        g = k.removeprefix("ORN_")
        partners = _EPHAPTIC_PARTNERS.get(g)
        if not partners:
            out[k] = r_i
            continue
        drive = 0.0
        for p_glom, p_weight in partners:
            r_j = bare_rates.get(p_glom, 0.0)
            if r_j > 0.0:
                drive += (p_weight if asymmetric else 1.0) * r_j
        out[k] = r_i / (1.0 + strength * (drive / half_max_hz)) if drive > 0.0 else r_i
    return out


def _per_tim_equilibrium(zt_hours: float) -> tuple[float, float, float]:
    """Equilibrium (per_mrna, per_tim, pdf) on the 24h limit cycle at `zt_hours`."""
    # per/tim mRNA peaks ~ZT14, nuclear PER/TIM lags by 6h (~ZT20), PDF peaks near dawn (~ZT2).
    ang = _TWO_PI * (zt_hours % 24.0) / 24.0
    per_mrna = 0.5 + 0.45 * math.cos(ang - _TWO_PI * 14.0 / 24.0)
    per_tim = 0.5 + 0.45 * math.cos(ang - _TWO_PI * 20.0 / 24.0)
    pdf = 0.5 + 0.5 * math.cos(ang - _TWO_PI * 2.0 / 24.0)
    return per_mrna, per_tim, pdf


@dataclass(frozen=True)
class PhysiologyState:
    """Whole-fly internal physiological state.

    Default values represent a neutral fed, hydrated, daytime, awake, unperturbed fly for which
    ``Physiology.cell_modulations(PhysiologyState())`` is an exact (0.0, 0.0, 1.0) no-op.
    """

    # 1. Thirst (Jourjine 2016)
    thirst: float = 0.0  # [0, 1]: 0 hydrated, 1 water-deprived

    # 2. Internal nutrient sensing (Miyamoto 2012, Dus 2015)
    hemolymph_trehalose: float = 1.0  # [0, 2]: 1.0 fed euglycemia, 0.0 depleted
    hemolymph_fructose: float = 0.0  # [0, 2]: postprandial circulating fructose surge
    hunger: float = 0.0  # [0, 1]: 0 fed/satiated, 1 starved

    # 3. Systemic hemolymph hormones
    akh: float = 0.0  # [0, 1]: adipokinetic hormone (starvation / foraging)
    ilp: float = 0.5  # [0, 1]: insulin-like peptides (0.5 fed baseline)
    jh: float = 0.5  # [0, 1]: juvenile hormone (0.5 adult baseline)
    ecdysone: float = 0.5  # [0, 1]: 20-hydroxyecdysone (0.5 adult baseline)

    # 4. Circadian clock (Reinhard 2024; None = neutral uncoupled reference)
    zt_hours: float | None = None  # [0, 24) when active, None at neutral no-op
    per_mrna: float = 0.5  # [0, 1]: per/tim transcript level
    per_tim: float = 0.5  # [0, 1]: nuclear PER/TIM repressor complex
    pdf: float = 0.0  # [0, 1]: circadian PDF neuropeptide output

    # 5. Sleep homeostasis (Donlea 2011, Liu 2016, Bushey 2011)
    sleep_pressure: float = 0.0  # [0, 1]: Process S accumulated across wakefulness
    asleep: bool = False
    synaptic_scale: float = 1.0  # [0.8, 1.0]: sleep-dependent synaptic downscaling

    # 6. Persistent internal states (Jung 2020)
    persistence: float = 0.0  # [0, 1]: minute-scale pCd/pC1 recurrent arousal (tau = 180 s)

    # 7. Mating and social state (Yapici 2008, Hoopfer 2015, Schretter 2020)
    mating_state: float = 0.0  # [0, 1]: sex-peptide / SPSN / SAG post-mating state
    courtship: float = 0.0  # [0, 1]: P1 / pC1 / pIP10 courtship arousal
    aggression: float = 0.0  # [0, 1]: aIPg aggression state

    @property
    def is_neutral(self) -> bool:
        """True iff all state variables sit at their exact neutral defaults."""
        return (
            self.thirst == 0.0
            and self.hemolymph_trehalose == 1.0
            and self.hemolymph_fructose == 0.0
            and self.hunger == 0.0
            and self.akh == 0.0
            and self.ilp == 0.5
            and self.jh == 0.5
            and self.ecdysone == 0.5
            and self.zt_hours is None
            and self.pdf == 0.0
            and self.sleep_pressure == 0.0
            and not self.asleep
            and self.synaptic_scale == 1.0
            and self.persistence == 0.0
            and self.mating_state == 0.0
            and self.courtship == 0.0
            and self.aggression == 0.0
        )


def _safe_rate(spikes: lif.Spikes | None, idx: np.ndarray, t0: float, t1: float) -> float:
    """Mean firing rate (Hz) over `idx`, returning 0.0 if `spikes` is None or cells unrecorded."""
    if spikes is None or not idx.size or t1 <= t0:
        return 0.0
    try:
        return float(spikes.rate(idx, t0, t1))
    except ValueError:
        if spikes.counts is not None and spikes.span[1] > spikes.span[0]:
            dur_s = (spikes.span[1] - spikes.span[0]) / 1000.0
            return float(spikes.counts[idx].sum()) / idx.size / dur_s
        return 0.0


@dataclass
class Physiology:
    """Reusable MaleCNS physiological cell map, state integrator, and per-cell modulator."""

    c: Connectome
    # 1. Thirst
    isn: np.ndarray
    water_grn: np.ndarray
    usnea: np.ndarray
    sugar_grn: np.ndarray
    sugar_relays: np.ndarray
    # 2. Internal nutrient sensing & 3. Hormones
    gr43a_nutrient: np.ndarray
    ipc: np.ndarray
    cc_pathway: np.ndarray
    endocrine_cb: np.ndarray
    endocrine_vnc: np.ndarray
    oa: np.ndarray
    foraging_orn: np.ndarray
    pheromone_orn: np.ndarray
    mb_kc: np.ndarray
    mb_mbon: np.ndarray
    mb_dan: np.ndarray
    # 4. Circadian clock (by class)
    clock: dict[str, np.ndarray]
    clock_all: np.ndarray
    pdfr_targets: np.ndarray
    # 5. Sleep
    er5: np.ndarray
    dfb: np.ndarray
    wake_arousal: np.ndarray
    sensory_arousal: np.ndarray
    sleep_motor_gate: np.ndarray
    # 6. Persistent internal states
    pcd: np.ndarray
    pc1: np.ndarray
    # 7. Mating & social state
    sag: np.ndarray
    p1_courtship: np.ndarray
    courtship_song: np.ndarray
    aipg: np.ndarray
    # 8. Ephaptic sensillum ORN cell index map (glomerulus -> int32 cell indices)
    orn_by_glomerulus: dict[str, np.ndarray]
    sensilla_cells: dict[str, dict[str, np.ndarray]]
    # Current state (for stateful `step(dt_s)` usage)
    state: PhysiologyState = field(default_factory=PhysiologyState)

    @classmethod
    def of(cls, c: Connectome, state: PhysiologyState | None = None) -> Physiology:
        """Index every physiological cell group on MaleCNS `c`."""
        n = c.neurons

        # 1. Thirst (ISN, LB3a water GRNs, Usnea, LB3b/c/d sugar GRNs, feeding relays)
        isn = _select_cells(n, types=("ISN",), fw_types=("ISN",), syn_regex=r"\bISN\b")
        water_grn = _select_cells(n, types=("LB3a",))
        usnea = _select_cells(n, types=("GNG175",), fw_types=("CB0008",), syn_regex=r"\bUsnea\b")
        sugar_grn = _select_cells(n, types=("LB3b", "LB3c", "LB3d", "LB3"))
        sugar_relays = _select_cells(
            n, types=("ANXXX462a", "GNG232", "GNG197", "GNG215", "GNG132", "GNG108", "GNG588")
        )

        # 2. Internal nutrient sensing (Gr43a fallback + DH44 brain hexose + pharyngeal PhG GRNs)
        gr43a_nutrient = _select_cells(
            n,
            types=("DH44",),
            prefixes=("PhG",),
            fw_types=("DH44",),
            syn_regex=r"Gr43a|fructose",
            type_regex=r"Gr43a",
        )
        ipc = _select_cells(
            n, types=("IPC",), fw_types=("IPC",), syn_regex=r"\bIPC\b|DILP|Ilp[235]"
        )

        # 3. Hormones (endocrine secretory + receptor-bearing families)
        cc_pathway = _select_cells(
            n,
            types=("Hugin-RG", "CRZ01", "CRZ02", "DMS", "DH44", "AstA1"),
            fw_types=("Hugin-RG", "CRZ", "CRZ01", "CRZ02", "DMS", "DH44", "AstA1"),
            syn_regex=r"\bAKH\b|corpora cardiaca",
        )
        endocrine_cb = _select_cells(n, superclasses=("cb_endocrine",))
        endocrine_vnc = _select_cells(n, superclasses=("vnc_endocrine",))
        oa = _select_cells(n, prefixes=("OA-",))
        foraging_orn = _select_cells(n, types=("ORN_DM1", "ORN_DM4", "ORN_DM2", "ORN_VA2"))
        pheromone_orn = _select_cells(n, types=("ORN_DA1", "ORN_VA1v", "ORN_VA1d", "ORN_DL3"))
        mb_kc = _select_cells(n, classes=("Kenyon_Cell",))
        mb_mbon = _select_cells(n, classes=("MBON",))
        mb_dan = _select_cells(n, classes=("DAN",))

        # 4. Circadian clock (~225 MaleCNS clock neurons, Reinhard 2024)
        s_lnv = _select_cells(
            n,
            types=("s-LNv", "5thsLNv_LNd6"),
            fw_types=("s-LNv_b", "s-LNv_a", "s-LNv"),
            syn_regex=r"\bs-?LNv\b",
        )
        l_lnv = _select_cells(
            n, types=("l-LNv",), fw_types=("l-LNv",), syn_regex=r"\bl-?LNv\b"
        )
        lnd = _select_cells(
            n,
            types=("LNd_b", "LNd_c"),
            fw_types=("LNd_b", "LNd_c", "LNd_a"),
            syn_regex=r"\bLNd\b",
        )
        # Keep 5thsLNv_LNd6 cleanly accounted in s_lnv (and shared into clock_all without dupes)
        lnd = np.setdiff1d(lnd, s_lnv).astype(np.int32)
        dn1 = _select_cells(
            n,
            types=("DN1a", "DN1pA", "DN1pB", "aMe23", "SLP316"),
            fw_types=("DN1a", "DN1pA", "DN1pB", "DN1-l", "CB2443"),
            fw_regex=r"^DN1[ap]",
            exclude_superclasses=("sensory_descending", "descending_neuron"),
        )
        dn2 = _select_cells(
            n,
            types=("CB2970", "SLP403"),
            fw_types=("CB2970", "SLP403", "DN2"),
            type_regex=r"^DN2(?:$|_)",
            exclude_superclasses=("sensory_descending", "descending_neuron"),
        )
        dn3 = _select_cells(
            n,
            syn_regex=r"pSP-b|CPDN3|APDN3",
            fw_regex=r"^(?:s-|l-)?CPDN3|APDN3|^DN3",
            type_regex=r"^(?:s-|l-)?CPDN3|APDN3|^DN3",
            exclude_superclasses=("sensory_descending", "descending_neuron"),
        )
        lpn = _select_cells(
            n,
            types=("LPN_a", "LPN_b"),
            fw_types=("CB1215", "PV7c11", "LPN"),
            type_regex=r"^LPN(?:$|_)",
            exclude_types=("MZ_lv2PN",),
        )
        clock = {
            "s_lnv": s_lnv,
            "l_lnv": l_lnv,
            "lnd": lnd,
            "dn1": dn1,
            "dn2": dn2,
            "dn3": dn3,
            "lpn": lpn,
        }
        clock_all = _union(*clock.values())

        # 5. Sleep (ER5 ring neurons, dFB FB6/FB7, wake arousal, sensory arousal-threshold targets)
        er5 = _select_cells(n, types=("ER5",), fw_types=("ER5",), syn_regex=r"\bER5\b")
        dfb = _select_cells(n, prefixes=("FB6", "FB7"), fw_regex=r"^FB[67]")
        exr = _select_cells(n, types=("ExR1", "ExR2", "ExR3"))
        ppl1 = _select_cells(n, prefixes=("PPL1",))
        wake_arousal = _union(l_lnv, oa, exr, ppl1)
        sensory_arousal = _select_cells(
            n,
            classes=("olfactory", "visual", "ALPN", "mechanosensory_tactile", "gustatory"),
        )
        sleep_motor_gate = _select_cells(
            n,
            types=(
                "DNa01",
                "DNa02",
                "DNb01",
                "DNb02",
                "DNp09",
                "DNp15",
                "DNg100",
                "MDN",
                "CB0356",
                "AOTU012",
                "AOTU016_a",
                "LAL011",
                "CRE015",
                "LAL083",
            ),
            superclasses=("vnc_motor", "vnc_intrinsic"),
        )

        # PDFR targets: clock non-PDF classes + ER5 + IPC
        pdfr_targets = _union(lnd, dn1, dn2, lpn, er5, ipc)

        # 6. Persistent internal states (pCd, pC1)
        pcd = _select_cells(n, type_regex=r"^pCd", syn_regex=r"\bpCd\b")
        pc1 = _select_cells(n, prefixes=("pC1",), fw_regex=r"^pC1", syn_regex=r"\bpC1\b")

        # 7. Mating & social state (SAG/SPSN, male P1 = fru+ pMP4 pC1, pIP10/vPR6/mAL, aIPg)
        sag = _select_cells(
            n,
            types=("ANXXX150", "SAG", "SPSN"),
            fw_types=("AN_FLA_SMP_2", "SAG", "SPSN"),
            syn_regex=r"\bSAG\b|\bSPSN\b|sex.?peptide",
        )
        p1_syn = _select_cells(n, syn_regex=r"pMP4|pMP-e|\bP1[a-z]?\b")
        p1_courtship = np.intersect1d(pc1, p1_syn).astype(np.int32)
        if not p1_courtship.size:
            p1_courtship = pc1
        courtship_song = _select_cells(
            n,
            types=("pIP10", "vPR6"),
            type_regex=r"^mAL(?:_m|[456])",
            syn_regex=r"\bpIP10\b|\bvPR6\b",
        )
        aipg = _select_cells(n, prefixes=("aIPg",), fw_regex=r"^aIPg", syn_regex=r"\baIPg\b")

        # 8. Ephaptic coupling: MaleCNS ORN indices per glomerulus and per sensillum
        orn_by_glomerulus: dict[str, np.ndarray] = {}
        sensilla_cells: dict[str, dict[str, np.ndarray]] = {}
        for sens, gloms in SENSILLA.items():
            smap: dict[str, np.ndarray] = {}
            for g in gloms:
                if g not in orn_by_glomerulus:
                    orn_by_glomerulus[g] = c.select([f"ORN_{g}"])
                smap[g] = orn_by_glomerulus[g]
            sensilla_cells[sens] = smap

        return cls(
            c=c,
            isn=isn,
            water_grn=water_grn,
            usnea=usnea,
            sugar_grn=sugar_grn,
            sugar_relays=sugar_relays,
            gr43a_nutrient=gr43a_nutrient,
            ipc=ipc,
            cc_pathway=cc_pathway,
            endocrine_cb=endocrine_cb,
            endocrine_vnc=endocrine_vnc,
            oa=oa,
            foraging_orn=foraging_orn,
            pheromone_orn=pheromone_orn,
            mb_kc=mb_kc,
            mb_mbon=mb_mbon,
            mb_dan=mb_dan,
            clock=clock,
            clock_all=clock_all,
            pdfr_targets=pdfr_targets,
            er5=er5,
            dfb=dfb,
            wake_arousal=wake_arousal,
            sensory_arousal=sensory_arousal,
            sleep_motor_gate=sleep_motor_gate,
            pcd=pcd,
            pc1=pc1,
            sag=sag,
            p1_courtship=p1_courtship,
            courtship_song=courtship_song,
            aipg=aipg,
            orn_by_glomerulus=orn_by_glomerulus,
            sensilla_cells=sensilla_cells,
            state=PhysiologyState() if state is None else state,
        )

    def counts(self) -> dict[str, int]:
        """Matched MaleCNS cell counts per physiological circuit."""
        out = {
            "isn": int(self.isn.size),
            "water_grn": int(self.water_grn.size),
            "usnea": int(self.usnea.size),
            "sugar_grn": int(self.sugar_grn.size),
            "sugar_relays": int(self.sugar_relays.size),
            "gr43a_nutrient": int(self.gr43a_nutrient.size),
            "ipc": int(self.ipc.size),
            "cc_pathway": int(self.cc_pathway.size),
            "endocrine_cb": int(self.endocrine_cb.size),
            "endocrine_vnc": int(self.endocrine_vnc.size),
            "oa": int(self.oa.size),
            "clock_all": int(self.clock_all.size),
            "er5": int(self.er5.size),
            "dfb": int(self.dfb.size),
            "wake_arousal": int(self.wake_arousal.size),
            "pcd": int(self.pcd.size),
            "pc1": int(self.pc1.size),
            "sag": int(self.sag.size),
            "p1_courtship": int(self.p1_courtship.size),
            "courtship_song": int(self.courtship_song.size),
            "aipg": int(self.aipg.size),
            "ephaptic_orns": int(_union(*self.orn_by_glomerulus.values()).size),
        }
        for name, idx in self.clock.items():
            out[f"clock_{name}"] = int(idx.size)
        return out

    def step(
        self,
        dt_s: float,
        spikes: lif.Spikes | None = None,
        *,
        state: PhysiologyState | None = None,
        water_intake: float = 0.0,
        sugar_intake: float = 0.0,
        metabolic_rate: float = 1.0,
        wake_activity: float | None = None,
        arousal_trigger: float = 0.0,
        mating_event: float = 0.0,
        courtship_trigger: float = 0.0,
        aggression_trigger: float = 0.0,
        advance_clock: bool | None = None,
        ld_entrain: bool = True,
    ) -> PhysiologyState:
        """Advance physiological state by `dt_s` seconds using unconditionally stable updates.

        If `state` is None, reads and updates `self.state`. Returns the new `PhysiologyState`.
        """
        if dt_s < 0.0 or not math.isfinite(dt_s):
            msg = f"dt_s must be finite and >= 0, got {dt_s}"
            raise ValueError(msg)
        s = self.state if state is None else state
        if dt_s == 0.0:
            return s

        # Optional spike-rate feedback from a preceding brain launch.
        t0, t1 = (0.0, dt_s * 1000.0)
        if spikes is not None and spikes.span[1] > spikes.span[0]:
            t0, t1 = spikes.span
        r_isn = _safe_rate(spikes, self.isn, t0, t1)
        r_ipc = _safe_rate(spikes, self.ipc, t0, t1)
        r_cc = _safe_rate(spikes, self.cc_pathway, t0, t1)
        r_er5 = _safe_rate(spikes, self.er5, t0, t1)
        r_dfb = _safe_rate(spikes, self.dfb, t0, t1)
        r_pcd = _safe_rate(spikes, self.pcd, t0, t1)
        r_pc1 = _safe_rate(spikes, self.pc1, t0, t1)
        r_p1 = _safe_rate(spikes, self.p1_courtship, t0, t1)
        r_aipg = _safe_rate(spikes, self.aipg, t0, t1)
        r_lnv = 0.5 * (
            _safe_rate(spikes, self.clock["s_lnv"], t0, t1)
            + _safe_rate(spikes, self.clock["l_lnv"], t0, t1)
        )

        # 1. Thirst: evaporative water loss vs drinking intake (+ ISN feedback)
        # Evaporative desiccation timescale ~8 h (28800 s); drinking clears thirst in ~60 s.
        evap_target = 1.0 if not s.asleep else 0.5
        thirst = _exp_relax(s.thirst, evap_target, dt_s, 28_800.0)
        if water_intake > 0.0:
            thirst = _exp_relax(thirst, 0.0, dt_s * water_intake, 45.0)
        if r_isn > 5.0:
            thirst = _exp_relax(thirst, 1.0, dt_s * min(r_isn / 40.0, 1.0), 600.0)
        thirst = _clip(thirst, 0.0, 1.0)

        # 2. Internal nutrient sensing: trehalose, postprandial fructose, dynamic hunger
        met = max(float(metabolic_rate), 0.0) * (0.6 if s.asleep else 1.0)
        # Resting metabolic consumption depletes trehalose over ~12 h (43200 s).
        trehalose = _exp_relax(s.hemolymph_trehalose, 0.0, dt_s * met, 43_200.0)
        fructose = _exp_relax(s.hemolymph_fructose, 0.0, dt_s, 1800.0)  # 30-min clearance
        if sugar_intake > 0.0:
            # Meal raises both circulating trehalose and sharp postprandial fructose (Miyamoto 2012)
            trehalose = _exp_relax(trehalose, 1.6, dt_s * sugar_intake, 180.0)
            fructose = _exp_relax(fructose, 1.8, dt_s * sugar_intake, 60.0)
        trehalose = _clip(trehalose, 0.0, 2.0)
        fructose = _clip(fructose, 0.0, 2.0)

        # Hunger rises as trehalose falls below 1.0 and is blunted by postprandial fructose.
        effective_sugar = trehalose + 0.5 * fructose
        hunger_target = _clip(1.0 - effective_sugar, 0.0, 1.0)
        hunger = _clip(_exp_relax(s.hunger, hunger_target, dt_s, 900.0), 0.0, 1.0)

        # 3. Systemic hormones: AKH, ILPs, JH, ecdysone
        ilp_target = _clip(
            0.5 + 0.4 * (trehalose - 1.0) + 0.35 * fructose + 0.25 * min(r_ipc / 20.0, 1.0),
            0.0,
            1.0,
        )
        akh_target = _clip(
            0.85 * hunger + 0.2 * min(r_cc / 20.0, 1.0) - 0.3 * fructose,
            0.0,
            1.0,
        )
        jh_target = _clip(0.5 + 0.3 * s.courtship + 0.25 * s.mating_state, 0.0, 1.0)
        ecd_target = _clip(0.5 + 0.25 * s.mating_state + 0.15 * (1.0 - hunger), 0.0, 1.0)
        ilp = _clip(_exp_relax(s.ilp, ilp_target, dt_s, 600.0), 0.0, 1.0)
        akh = _clip(_exp_relax(s.akh, akh_target, dt_s, 600.0), 0.0, 1.0)
        jh = _clip(_exp_relax(s.jh, jh_target, dt_s, 3600.0), 0.0, 1.0)
        ecdysone = _clip(_exp_relax(s.ecdysone, ecd_target, dt_s, 3600.0), 0.0, 1.0)

        # 4. Circadian clock: 24-hour PER/TIM Hopf/Stuart-Landau oscillator + PDF output
        run_clock = (s.zt_hours is not None) if advance_clock is None else advance_clock
        if run_clock:
            zt0 = 6.0 if s.zt_hours is None else s.zt_hours
            zt_new = (zt0 + dt_s / 3600.0) % 24.0
            # Initialize limit cycle cleanly if starting from neutral (0.5, 0.5)
            u = 2.0 * (s.per_mrna - 0.5)
            v = 2.0 * (s.per_tim - 0.5)
            r = math.hypot(u, v)
            amp = 0.90
            if r < 1e-4:
                eq_m, eq_p, _ = _per_tim_equilibrium(zt0)
                u, v = 2.0 * (eq_m - 0.5), 2.0 * (eq_p - 0.5)
                r = math.hypot(u, v)
            # Exact polar rotation of the 24h PER/TIM feedback loop (per_mrna leads per_tim by 6h)
            theta = math.atan2(v, u) + _OMEGA_DAY * dt_s
            if ld_entrain:
                # Weak CRY light entrainment locks phase to ZT without discontinuities
                eq_m, eq_p, _ = _per_tim_equilibrium(zt_new)
                theta_eq = math.atan2(2.0 * (eq_p - 0.5), 2.0 * (eq_m - 0.5))
                dtheta = math.atan2(math.sin(theta_eq - theta), math.cos(theta_eq - theta))
                theta += dtheta * (-math.expm1(-dt_s / 21_600.0))
            # Exact radial relaxation onto the A = 0.90 limit cycle
            r_new = _exp_relax(r, amp, dt_s, 14_400.0)
            per_mrna = _clip(0.5 + 0.5 * r_new * math.cos(theta), 0.0, 1.0)
            per_tim = _clip(0.5 + 0.5 * r_new * math.sin(theta), 0.0, 1.0)
            _, _, pdf_eq = _per_tim_equilibrium(zt_new)
            pdf_target = _clip(pdf_eq + 0.25 * min(r_lnv / 20.0, 1.0), 0.0, 1.0)
            pdf = _clip(_exp_relax(s.pdf if s.zt_hours is not None else pdf_eq, pdf_target, dt_s, 1800.0), 0.0, 1.0)
        else:
            zt_new, per_mrna, per_tim, pdf = s.zt_hours, s.per_mrna, s.per_tim, s.pdf

        # 5. Sleep homeostasis (Process S in ER5 / dFB + circadian gating + synaptic downscaling)
        activity = (1.0 if wake_activity is None else max(float(wake_activity), 0.0)) + min(
            r_er5 / 20.0, 1.0
        )
        asleep = s.asleep
        if asleep:
            # Sleep clears Process S with tau ~ 2 h (7200 s) and downscales synapses (Bushey 2011)
            sleep_pressure = _clip(_exp_relax(s.sleep_pressure, 0.0, dt_s, 7200.0), 0.0, 1.0)
            synaptic_scale = _clip(_exp_relax(s.synaptic_scale, 0.85, dt_s, 10_800.0), 0.80, 1.0)
            if sleep_pressure <= 0.15 or arousal_trigger >= 0.8:
                asleep = False
        else:
            # Waking activity accumulates Process S with tau ~ 4 h (14400 s)
            sleep_pressure = _clip(
                _exp_relax(s.sleep_pressure, 1.0, dt_s * max(activity, 0.25), 14_400.0), 0.0, 1.0
            )
            synaptic_scale = _clip(_exp_relax(s.synaptic_scale, 1.0, dt_s, 14_400.0), 0.80, 1.0)
            # Circadian night (ZT 12-24) lowers sleep onset threshold; dFB spikes facilitate entry
            night_gate = 0.0
            if zt_new is not None:
                night_gate = 0.12 * max(0.0, math.cos(_TWO_PI * (zt_new - 18.0) / 24.0))
            onset = 0.75 - night_gate - 0.10 * min(r_dfb / 20.0, 1.0)
            if sleep_pressure >= onset and arousal_trigger < 0.5:
                asleep = True

        # 6. Persistent internal states (Jung 2020: pCd / pC1 recurrent integrator, tau = 180 s)
        persist_drive = _clip(
            arousal_trigger
            + 0.4 * courtship_trigger
            + 0.4 * aggression_trigger
            + 0.35 * min((r_pcd + r_pc1) / 30.0, 1.0),
            0.0,
            1.5,
        )
        if persist_drive > 0.0:
            # Fast charge during active stimulus / recurrent spiking, slow 180 s decay otherwise
            persistence = _exp_relax(s.persistence, _clip(persist_drive, 0.0, 1.0), dt_s, 15.0)
        else:
            persistence = _exp_relax(s.persistence, 0.0, dt_s, 180.0)
        persistence = _clip(persistence, 0.0, 1.0)

        # 7. Mating & social state (sex peptide tau ~ 24 h; courtship/aggression tau ~ 60 s)
        if mating_event > 0.0:
            mating_state = _exp_relax(s.mating_state, 1.0, dt_s * mating_event, 10.0)
        else:
            mating_state = _exp_relax(s.mating_state, 0.0, dt_s, 86_400.0)
        mating_state = _clip(mating_state, 0.0, 1.0)

        court_drive = _clip(
            courtship_trigger + 0.3 * min(r_p1 / 25.0, 1.0) + 0.15 * persistence - 0.5 * mating_state,
            0.0,
            1.0,
        )
        agg_drive = _clip(
            aggression_trigger + 0.3 * min(r_aipg / 25.0, 1.0) + 0.15 * persistence,
            0.0,
            1.0,
        )
        courtship = _clip(
            _exp_relax(s.courtship, court_drive, dt_s, 10.0 if courtship_trigger > 0 else 60.0),
            0.0,
            1.0,
        )
        aggression = _clip(
            _exp_relax(s.aggression, agg_drive, dt_s, 10.0 if aggression_trigger > 0 else 60.0),
            0.0,
            1.0,
        )

        nxt = replace(
            s,
            thirst=thirst,
            hemolymph_trehalose=trehalose,
            hemolymph_fructose=fructose,
            hunger=hunger,
            akh=akh,
            ilp=ilp,
            jh=jh,
            ecdysone=ecdysone,
            zt_hours=zt_new,
            per_mrna=per_mrna,
            per_tim=per_tim,
            pdf=pdf,
            sleep_pressure=sleep_pressure,
            asleep=asleep,
            synaptic_scale=synaptic_scale,
            persistence=persistence,
            mating_state=mating_state,
            courtship=courtship,
            aggression=aggression,
        )
        if state is None:
            self.state = nxt
        return nxt

    def cell_modulations(
        self, state: PhysiologyState | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-neuron ``(threshold_mv, drive_mv, efficacy_mult)`` for `state`.

        - ``threshold_mv`` (float64 [n]): additive delta to ``v_th`` (negative = more excitable).
        - ``drive_mv`` (float64 [n]): additive tonic depolarization to ``v_rest``.
        - ``efficacy_mult`` (float64 [n]): multiplicative factor on synaptic output ``gain``.

        Returns exact ``(0.0, 0.0, 1.0)`` arrays for a neutral ``PhysiologyState()``.
        """
        s = self.state if state is None else state
        n = self.c.n
        th = np.zeros(n, np.float64)
        dr = np.zeros(n, np.float64)
        eff = np.ones(n, np.float64)
        if s.is_neutral:
            return th, dr, eff

        # 1. Thirst (Jourjine 2016): ISNs drive water-seeking (LB3a/Usnea), suppress sugar intake
        if s.thirst > 0.0:
            t = _clip(s.thirst, 0.0, 1.0)
            dr[self.isn] += 6.0 * t
            th[self.isn] -= 3.0 * t
            eff[self.isn] *= 1.0 + 0.8 * t
            eff[self.water_grn] *= 1.0 + 1.0 * t
            dr[self.usnea] += 3.0 * t
            th[self.usnea] -= 2.5 * t
            eff[self.usnea] *= 1.0 + 0.5 * t
            # Reciprocal sugar suppression when thirsty
            eff[self.sugar_grn] *= max(1.0 - 0.45 * t, 0.2)
            th[self.sugar_relays] += 2.0 * t

        # 2. Internal nutrient sensing (Miyamoto 2012, Dus 2015)
        treh_dev = _clip(s.hemolymph_trehalose, 0.0, 2.0) - 1.0
        fruc = _clip(s.hemolymph_fructose, 0.0, 2.0)
        hunger = _clip(s.hunger, 0.0, 1.0)
        if treh_dev != 0.0 or fruc != 0.0 or hunger != 0.0:
            # Brain Gr43a/DH44/PhG sense elevated circulating fructose & trehalose
            nutrient_drive = 4.0 * fruc + 2.5 * treh_dev
            dr[self.gr43a_nutrient] += nutrient_drive
            th[self.gr43a_nutrient] -= 0.5 * nutrient_drive
            # IPCs (DILP cells) depolarize on high sugar and hyperpolarize in starvation
            ipc_drive = 3.5 * treh_dev + 4.0 * fruc - 2.5 * hunger
            dr[self.ipc] += ipc_drive
            th[self.ipc] -= 0.4 * ipc_drive
            eff[self.ipc] *= math.exp(0.35 * (treh_dev + fruc - hunger))
            # Hunger sensitizes sugar intake; postprandial fructose in satiated flies suppresses it
            sugar_gain = math.exp(0.65 * hunger - 0.35 * fruc * (1.0 - hunger))
            eff[self.sugar_grn] *= sugar_gain
            eff[self.sugar_relays] *= math.exp(0.35 * hunger - 0.20 * fruc * (1.0 - hunger))
            th[self.sugar_relays] -= 2.0 * hunger

        # 3. Systemic hormones (AKH, ILPs, JH, ecdysone)
        if s.akh > 0.0:
            akh = _clip(s.akh, 0.0, 1.0)
            # AKH inhibits ISNs via AKHR (Jourjine 2016: promotes sugar over water)
            dr[self.isn] -= 3.5 * akh
            th[self.isn] += 2.0 * akh
            # AKH excites octopaminergic foraging arousal & sugar relays
            dr[self.oa] += 3.0 * akh
            eff[self.oa] *= 1.0 + 0.4 * akh
            eff[self.sugar_grn] *= 1.0 + 0.35 * akh
            eff[self.sugar_relays] *= 1.0 + 0.25 * akh

        ilp_dev = _clip(s.ilp, 0.0, 1.0) - 0.5
        if ilp_dev != 0.0:
            # Insulin suppresses foraging ORNs (DM1/DM4 sNPFR, Root 2011) & feeding relays
            eff[self.foraging_orn] *= math.exp(-0.7 * ilp_dev)
            eff[self.sugar_relays] *= math.exp(-0.5 * ilp_dev)
            th[self.sugar_relays] += 2.5 * ilp_dev

        jh_dev = _clip(s.jh, 0.0, 1.0) - 0.5
        if jh_dev != 0.0:
            # Juvenile hormone enhances pheromone ORN (DA1/VA1v) & P1/pC1 courtship sensitivity
            eff[self.pheromone_orn] *= math.exp(0.6 * jh_dev)
            dr[self.p1_courtship] += 3.0 * jh_dev
            th[self.p1_courtship] -= 1.5 * jh_dev

        ecd_dev = _clip(s.ecdysone, 0.0, 1.0) - 0.5
        if ecd_dev != 0.0:
            # Ecdysone modulates mushroom-body EcR-bearing circuits (KCs, MBONs, DANs)
            eff[self.mb_kc] *= math.exp(0.25 * ecd_dev)
            eff[self.mb_mbon] *= math.exp(0.25 * ecd_dev)
            dr[self.mb_dan] += 2.0 * ecd_dev

        # 4. Circadian clock (Reinhard 2024, Liang 2016)
        pdf_level = _clip(s.pdf, 0.0, 1.0)
        if s.zt_hours is not None:
            zt = s.zt_hours % 24.0
            # If user constructed PhysiologyState(zt_hours=...) directly, evaluate equilibrium PDF
            if pdf_level == 0.0 and s.per_tim == 0.5 and s.per_mrna == 0.5:
                _, _, pdf_level = _per_tim_equilibrium(zt)
            for cls_name, idx in self.clock.items():
                if not idx.size:
                    continue
                peak = CLOCK_PEAK_ZT[cls_name]
                phase = math.cos(_TWO_PI * (zt - peak) / 24.0)
                amp_mv = _CLOCK_DRIVE_MV[cls_name]
                dr[idx] += amp_mv * phase
                th[idx] -= 0.45 * amp_mv * phase
                eff[idx] *= math.exp(0.20 * phase)
        if pdf_level > 0.0:
            # PDFR signaling modulates downstream clock & arousal targets (centered at 0.5)
            pdf_dev = pdf_level - 0.5
            dr[self.pdfr_targets] += 2.5 * pdf_dev
            th[self.pdfr_targets] -= 1.2 * pdf_dev

        # 5. Sleep homeostasis (Donlea 2011, Liu 2016, Bushey 2011)
        sp = _clip(s.sleep_pressure, 0.0, 1.0)
        if sp > 0.0 or s.asleep or s.synaptic_scale != 1.0:
            # ER5 ring neurons & dFB tangential neurons track and enforce sleep drive
            dr[self.er5] += 5.0 * sp
            th[self.er5] -= 2.5 * sp
            eff[self.er5] *= 1.0 + 0.5 * sp

            dfb_drive = sp + (0.35 if s.asleep else 0.0)
            dr[self.dfb] += 5.5 * dfb_drive
            th[self.dfb] -= 2.5 * dfb_drive
            eff[self.dfb] *= 1.0 + 0.5 * dfb_drive

            # Damp wake-promoting arousal circuits and raise sensory arousal thresholds
            damp = _clip(0.45 * sp + (0.55 if s.asleep else 0.0), 0.0, 1.0)
            dr[self.wake_arousal] -= 4.5 * damp
            th[self.wake_arousal] += 2.5 * damp
            eff[self.wake_arousal] *= max(1.0 - 0.45 * damp, 0.25)

            th[self.sensory_arousal] += 4.5 * damp
            eff[self.sensory_arousal] *= max(1.0 - 0.40 * damp, 0.30)

            # Behavioral sleep quiescence: dFB/ER5 sleep output suppresses locomotor DNs, premotor
            # relays, and VNC motor pools so the sleeping fly comes to a genuine motionless stop
            # through neural silencing alone (Donlea 2011; zero Python kinematic clamp).
            if s.asleep and self.sleep_motor_gate.size:
                dr[self.sleep_motor_gate] -= 22.0
                th[self.sleep_motor_gate] += 14.0
                eff[self.sleep_motor_gate] *= 0.10

            # Sleep-dependent global synaptic downscaling (Bushey 2011)
            scale = _clip(s.synaptic_scale, 0.80, 1.0)
            if scale != 1.0:
                eff *= scale

        # 6. Persistent internal states (Jung 2020: pCd / pC1 minute-scale arousal)
        if s.persistence > 0.0:
            p = _clip(s.persistence, 0.0, 1.0)
            dr[self.pcd] += 5.0 * p
            th[self.pcd] -= 2.5 * p
            eff[self.pcd] *= 1.0 + 0.5 * p
            dr[self.pc1] += 4.0 * p
            th[self.pc1] -= 2.0 * p
            eff[self.pc1] *= 1.0 + 0.4 * p
            dr[self.aipg] += 1.5 * p

        # 7. Mating & social state (Yapici 2008, Hoopfer 2015, Schretter 2020)
        if s.mating_state > 0.0:
            m = _clip(s.mating_state, 0.0, 1.0)
            # Sex peptide silences SPSN -> SAG ascending pathway and suppresses courtship
            dr[self.sag] -= 5.0 * m
            th[self.sag] += 3.0 * m
            eff[self.sag] *= max(1.0 - 0.55 * m, 0.20)
            dr[self.p1_courtship] -= 3.0 * m
            th[self.p1_courtship] += 2.0 * m
            # Post-mating boost to feeding relays
            eff[self.sugar_relays] *= 1.0 + 0.30 * m

        if s.courtship > 0.0:
            ct = _clip(s.courtship, 0.0, 1.0)
            dr[self.p1_courtship] += 6.0 * ct
            th[self.p1_courtship] -= 3.0 * ct
            eff[self.p1_courtship] *= 1.0 + 0.6 * ct
            dr[self.courtship_song] += 4.0 * ct
            th[self.courtship_song] -= 2.0 * ct
            # Courtship suppresses feeding priority
            eff[self.sugar_grn] *= max(1.0 - 0.35 * ct, 0.30)

        if s.aggression > 0.0:
            ag = _clip(s.aggression, 0.0, 1.0)
            dr[self.aipg] += 6.0 * ag
            th[self.aipg] -= 3.0 * ag
            eff[self.aipg] *= 1.0 + 0.6 * ag
            dr[self.pc1] += 2.0 * ag
            th[self.pc1] -= 1.0 * ag

        np.clip(th, *_TH_BOUNDS, out=th)
        np.clip(dr, *_DRIVE_BOUNDS, out=dr)
        np.clip(eff, *_EFF_BOUNDS, out=eff)

        # Apply full sleep quiescence on `sleep_motor_gate` AFTER general bounds so sleeping
        # locomotor DNs & VNC MNs genuinely silence to ~0 Hz without any Python kinematic clamp.
        if s.asleep and self.sleep_motor_gate.size:
            dr[self.sleep_motor_gate] = -28.0
            th[self.sleep_motor_gate] = 28.0
            eff[self.sleep_motor_gate] = 0.02
        return th, dr, eff

    def apply_rules(
        self, rules: Mapping[str, np.ndarray], state: PhysiologyState | None = None
    ) -> dict[str, np.ndarray]:
        """Return a new `lif.rules` dict with `cell_modulations(state)` applied cleanly."""
        th, dr, eff = self.cell_modulations(state)
        out = dict(rules)
        out["v_th"] = rules["v_th"] + th
        out["v_rest"] = rules["v_rest"] + dr
        out["gain"] = rules["gain"] * eff
        return out

    def apply(
        self, c: Connectome, p: lif.Params, state: PhysiologyState | None = None
    ) -> Connectome:
        """Return a Connectome with `state` baked into its per-cell rule table for `lif`/`gpu`.

        Returns `c` unchanged if `state` is neutral. Shares `c`'s CSR and routing caches.
        """
        s = self.state if state is None else state
        if s.is_neutral:
            return c
        base_rules = lif.rules(c, p)
        mod_rules = self.apply_rules(base_rules, s)
        kept = {
            f.name: getattr(c, f.name)
            for f in dataclasses.fields(c)
            if f.init and f.name not in ("reference", "reference_rows", "rule_names", "rule_values", "rule_memo")
        }
        names = tuple(mod_rules)
        values = np.stack([mod_rules[k] for k in names], axis=1)
        g = _tabled(type(c))(**kept, rule_names=names, rule_values=values)
        # Populate `c`'s route cache once so `g` shares `c`'s CSR, GPU pushed buffers, gaps
        # (including 3D multi-compartment axial couplings), and delay caches.
        lif.routed(c)
        for cache in (lif._routed, lif._terminal, lif._gaps, lif._delays):
            if id(c) in cache:
                cache[id(g)] = cache[id(c)]
                weakref.finalize(g, cache.pop, id(g), None)
        return g

    def ephaptic_rates(
        self,
        orn_rates_by_glomerulus: Mapping[str, float],
        strength: float = 0.5,
        *,
        half_max_hz: float = 50.0,
        asymmetric: bool = True,
    ) -> dict[str, float]:
        """Attenuate ORN rates per glomerulus by co-housed sensillar partner activity (Su 2012)."""
        return ephaptic_rates(
            orn_rates_by_glomerulus, strength=strength, half_max_hz=half_max_hz, asymmetric=asymmetric
        )

    def ephaptic_stimuli(
        self,
        orn_rates_by_glomerulus: Mapping[str, float],
        t0_ms: float,
        t1_ms: float,
        *,
        strength: float = 0.5,
        half_max_hz: float = 50.0,
        asymmetric: bool = True,
    ) -> list[lif.Stimulus]:
        """Build `lif.Stimulus` objects for ORN glomeruli after ephaptic lateral inhibition."""
        coupled = self.ephaptic_rates(
            orn_rates_by_glomerulus, strength=strength, half_max_hz=half_max_hz, asymmetric=asymmetric
        )
        stims: list[lif.Stimulus] = []
        for k, rate in coupled.items():
            if rate <= 0.0:
                continue
            g = k.removeprefix("ORN_")
            idx = self.orn_by_glomerulus.get(g)
            if idx is None:
                idx = self.c.select([f"ORN_{g}"])
            if idx.size:
                stims.append(lif.Stimulus(idx, float(rate), t0_ms, t1_ms))
        return stims
