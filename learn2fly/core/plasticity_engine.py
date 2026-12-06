"""Whole-brain vectorized plasticity & memory engine across 14 Drosophila mechanisms.

Covers all 14 biological plasticity mechanisms on the real MaleCNS connectome:
1.  kc_mbon                   - KC -> MBON associative LTD/LTP (Hige 2015, Handler 2019)
2.  compartment_learning      - Per-compartment rates, forgetting & DA thresholds (Aso & Rubin 2016)
3.  memory_phases             - STM -> MTM -> ARM -> CREB-LTM + spaced-trial bonus (Tully/Yin 1994)
4.  active_forgetting         - Dop1R2/Rac1 erasure by unpaired/ongoing DA (Berry 2012, Shuai 2010)
5.  nitric_oxide              - NOS+ DAN (PPL101, PAM01) opposing NO restoration (Aso 2019)
6.  mb_interneuron_plasticity - APL odour-response plasticity (Liu & Davis 2009) & DPM gating (Waddell 2000)
7.  memory_reevaluation       - Live MBON -> DAN feedback driving extinction & reconsolidation (Felsenberg 2017)
8.  state_gated_memory        - Hunger/NPF DAN gating (Krashes 2009) & starvation aversive-LTM switch-off (Placais & Preat 2013)
9.  cx_map_plasticity         - Hebbian ER1..ER6 -> EPG compass map anchoring (Fisher/Kim 2019)
10. fb_pattern_memory         - Visual pattern memory in FB layers (PFN/FC/hDelta -> FB*, Liu 2006)
11. habituation               - Olfactory habituation via GABAergic ALLN -> ALPN potentiation (Das 2011)
12. synaptic_homeostasis      - ORN -> ALPN synaptic scaling & axotomy compensation (Kazama 2008, 2011)
13. stdp                      - Asymmetric STDP window on KC outputs (Cassenaer & Laurent 2007)
14. operant_learning          - PKC-dependent premotor -> vnc_motor/MN9 operant plasticity (Brembs 2002)
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numba import njit

from learn2fly.build import build_mb_synapses
from learn2fly.learning import mbrate

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from learn2fly.core.connectome import Connectome
    from learn2fly.core.lif import Spikes

MECHANISMS: tuple[str, ...] = (
    "kc_mbon",
    "compartment_learning",
    "memory_phases",
    "active_forgetting",
    "nitric_oxide",
    "mb_interneuron_plasticity",
    "memory_reevaluation",
    "state_gated_memory",
    "cx_map_plasticity",
    "fb_pattern_memory",
    "habituation",
    "synaptic_homeostasis",
    "stdp",
    "operant_learning",
)

# Canonical mushroom-body compartments tiling all PAM01..15 and PPL101..106 territories.
MB_COMPARTMENTS: tuple[str, ...] = (
    "g1", "pedc", "g2", "g3", "g4", "g5",
    "a1", "a2", "a3", "ap3",
    "b1", "b2", "bp1", "bp2",
)
_COMP_IDX = {name: i for i, name in enumerate(MB_COMPARTMENTS)}

DAN_COMPARTMENT: dict[str, tuple[str, ...]] = {
    "PPL101": ("g1", "pedc"),
    "PPL102": ("g1",),
    "PPL103": ("g2",),
    "PAM12": ("g3",),
    "PAM07": ("g4",),
    "PAM08": ("g4",),
    "PAM01": ("g5",),
    "PAM15": ("g5",),
    "PAM11": ("a1",),
    "PPL105": ("a2",),
    "PPL106": ("a3",),
    "PPL104": ("ap3",),
    "PAM09": ("b1",),
    "PAM10": ("b1",),
    "PAM03": ("b2",),
    "PAM04": ("b2",),
    "PAM13": ("bp1",),
    "PAM14": ("bp1",),
    "PAM02": ("bp2",),
    "PAM05": ("bp2",),
    "PAM06": ("bp2",),
}

# Per-compartment biological profile (Aso & Rubin 2016; Berry 2012/2018; Aso 2019; Ichinose 2015):
# (eta_a_rel, eta_e_rel, forget_rate_hz, da_thresh_hz, ltm_gain, is_aversive, is_nos)
COMPARTMENT_PROFILES: dict[str, tuple[float, float, float, float, float, bool, bool]] = {
    "g1":   (1.60, 1.30, 1.0 / 2400.0,  8.0, 0.25, True,  True),
    "pedc": (1.60, 1.30, 1.0 / 2400.0,  8.0, 0.25, True,  True),
    "g2":   (1.50, 1.20, 1.0 / 1200.0, 10.0, 0.15, True,  False),
    "g3":   (1.10, 1.00, 1.0 / 3600.0, 11.0, 0.30, False, False),
    "g4":   (1.20, 1.10, 1.0 / 3600.0, 10.0, 0.35, False, False),
    "g5":   (1.45, 1.15, 1.0 / 2400.0,  9.0, 0.20, False, True),
    "a1":   (0.45, 0.45, 1.0 / 18000.0, 14.0, 1.30, False, False),
    "a2":   (0.30, 0.35, 1.0 / 21600.0, 16.0, 1.40, True,  False),
    "a3":   (0.20, 0.25, 1.0 / 28800.0, 18.0, 1.80, True,  False),
    "ap3":  (1.30, 1.00, 1.0 / 3600.0, 12.0, 0.25, True,  False),
    "b1":   (0.80, 0.80, 1.0 / 7200.0, 12.0, 0.60, False, False),
    "b2":   (0.70, 0.75, 1.0 / 10800.0, 13.0, 1.10, False, False),
    "bp1":  (0.90, 0.90, 1.0 / 5400.0, 12.0, 0.45, False, False),
    "bp2":  (1.00, 1.00, 1.0 / 4500.0, 11.0, 0.50, False, False),
}

NOS_COMPARTMENTS: tuple[str, ...] = ("g1", "pedc", "g5")  # Aso 2019: PPL101 & PAM01


@dataclass(frozen=True)
class PlasticityConfig:
    """Biologically grounded default constants for all 14 whole-brain plasticity mechanisms."""

    # Internal time-binning resolution for MB forward/backward coincidence
    sub_dt_ms: float = 25.0
    max_sub_bins: int = 200

    # 1. KC-to-MBON plasticity
    eta_a: float = 0.65            # forward LTD gain (per s at normalized KC*DA)
    eta_e: float = 0.45            # backward LTP gain (per s at normalized onset*IP3)
    tau_k_s: float = 0.20          # fast KC eligibility (s)
    tau_k2_s: float = 5.52         # slow KC eligibility (s, trace conditioning)
    k2_weight: float = 0.313       # slow trace weight (mbrate.Params)
    tau_on_s: float = 0.40         # KC onset high-pass constant (s)
    tau_d_s: float = 0.25          # fast DA trace (s)
    tau_i_s: float = 1.00          # 2-stage Dop1R2/IP3/ER-Ca delay (s, Handler 2019)
    da_hill: float = 4.0           # Hill exponent on phasic DA write threshold
    kc_rest_hz: float = 0.1
    kc_norm_hz: float = 20.0
    dan_rest_hz: float = 5.0
    mbon_rest_hz: float = 10.0
    w_min: float = 0.05
    w_max: float = 4.0

    # 3. Memory phases (STM -> MTM -> ARM -> CREB-LTM)
    tau_stm_s: float = 180.0       # ~3 min labile STM
    tau_mtm_s: float = 1800.0      # ~30 min MTM
    tau_arm_s: float = 7200.0      # ~2 h ARM (starvation-resistant)
    tau_ltm_s: float = 86400.0     # ~24 h CREB-dependent LTM
    k_stm_mtm: float = 0.004       # STM -> MTM transfer rate (1/s)
    k_mtm_arm: float = 0.0006      # MTM -> ARM transfer rate (1/s)
    k_mtm_ltm: float = 0.0012      # MTM -> LTM base transfer rate (1/s, scaled by CREB & compartment)
    ltm_basal: float = 0.05        # tiny LTM transfer without spacing
    spacing_min_s: float = 300.0   # minimum ITI (s) qualifying as spaced training (5-15 min)
    creb_step: float = 0.65        # CREB increment per spaced trial
    creb_max: float = 2.5
    tau_creb_s: float = 7200.0
    trial_da_thresh: float = 0.05  # integrated compartment DA marking a training event

    # 4. Active forgetting (Dop1R2 / Rac1)
    eta_forget: float = 0.45       # active erasure rate on unpaired DA (1/s)
    k_idle_on: float = 0.15        # KC trace below which synapse counts as idle
    tau_rac1_s: float = 600.0

    # 5. Nitric oxide (NOS+ DANs: PPL101, PAM01)
    tau_no_s: float = 300.0        # NO rise/diffusion constant (Aso 2019: ~5-10 min)
    tau_no_tag_s: float = 21600.0  # 6 h tag persistence
    eta_no: float = 0.0015         # opposing restoration rate (1/s per NO unit)

    # 6. APL odour-response plasticity & DPM consolidation gating
    eta_apl: float = 0.25          # CS+-paired depression of KC->APL / APL->KC
    tau_apl_rec_s: float = 3600.0
    w_apl_min: float = 0.3
    w_apl_max: float = 1.5
    eta_dpm: float = 0.08          # recurrent KC<->DPM consolidation potentiation
    tau_dpm_s: float = 3.0         # DPM activity integration window
    dpm_basal: float = 0.25        # basal STM->MTM gate when DPM is silent
    dpm_norm_hz: float = 10.0
    w_dpm_min: float = 0.5
    w_dpm_max: float = 2.0

    # 7. Memory re-evaluation (MBON -> DAN feedback)
    mbon_dan_fb_gain: float = 0.6  # live MBON -> DAN feedback gain (Hz per normalized weighted Hz)
    eta_reeval: float = 0.12       # plasticity on MBON -> DAN feedback synapses
    tau_reeval_rec_s: float = 3600.0
    k_reconsol: float = 0.008      # fraction of MTM/LTM labilized back to STM on CS+ reactivation
    reconsol_kc_hz: float = 5.0
    w_fb_min: float = 0.5
    w_fb_max: float = 2.5

    # 8. State-gated memory (hunger/NPF & starvation LTM switch-off)
    hunger_default: float = 0.5    # 0 = sated, 0.5 = fed/moderate, 1.0 = starved
    starvation_thresh: float = 0.8 # hunger >= threshold shuts off costly aversive LTM
    npf_hunger_gain: float = 0.4   # NPF spike boost to effective hunger
    tau_npf_s: float = 10.0

    # 9. Central-complex map plasticity (ER1..ER6 -> EPG)
    eta_cx: float = 0.35           # competitive Hebbian learning rate
    cx_norm_hz: float = 20.0
    cx_decay: float = 0.0005
    w_cx_min: float = 0.2
    w_cx_max: float = 3.0

    # 10. Fan-shaped body visual pattern memory ((PFN|FC|hDelta) -> FB*)
    eta_fb: float = 0.30
    tau_fb_s: float = 2.0
    fb_norm_hz: float = 20.0
    fb_decay: float = 0.0002
    w_fb_mem_min: float = 0.2
    w_fb_mem_max: float = 3.0

    # 11. Olfactory habituation (GABAergic ALLN -> ALPN potentiation)
    eta_hab: float = 0.22
    tau_hab_on_s: float = 2.0
    tau_hab_off_s: float = 300.0
    hab_norm_hz: float = 20.0
    w_hab_max: float = 2.5

    # 12. Synaptic homeostasis (ORN -> ALPN scaling)
    homeo_target_hz: float = 8.0
    eta_homeo: float = 0.15
    tau_homeo_s: float = 5.0
    w_homeo_min: float = 0.25
    w_homeo_max: float = 3.0

    # 13. Asymmetric STDP on KC outputs (Cassenaer & Laurent 2007)
    stdp_a_plus: float = 0.020
    stdp_a_minus: float = 0.022
    stdp_tau_plus_ms: float = 20.0
    stdp_tau_minus_ms: float = 20.0
    w_stdp_min: float = 0.25
    w_stdp_max: float = 2.5

    # 14. Operant learning (PKC-dependent premotor -> vnc_motor/MN9)
    eta_op: float = 0.35
    tau_pkc_s: float = 2.0
    op_norm_hz: float = 20.0
    op_dan_gain: float = 0.5
    op_decay: float = 0.0002
    w_op_min: float = 0.2
    w_op_max: float = 3.0


@njit(cache=True)
def _stdp_step(
    t_ms: np.ndarray,
    kind: np.ndarray,
    row: np.ndarray,
    kc_ptr: np.ndarray,
    kc_edge: np.ndarray,
    kc_post: np.ndarray,
    mbon_ptr: np.ndarray,
    mbon_edge: np.ndarray,
    mbon_pre: np.ndarray,
    x_pre: np.ndarray,
    t_pre: np.ndarray,
    y_post: np.ndarray,
    t_post: np.ndarray,
    w_stdp: np.ndarray,
    a_plus: float,
    a_minus: float,
    tau_plus: float,
    tau_minus: float,
    w_min: float,
    w_max: float,
) -> None:
    """Exact event-driven pair-based asymmetric STDP over sorted KC (0) and MBON (1) spikes."""
    inv_p, inv_m = 1.0 / tau_plus, 1.0 / tau_minus
    for k in range(t_ms.size):
        tk = t_ms[k]
        r = row[k]
        if kind[k] == 0:  # presynaptic KC spike -> LTD against decaying post trace
            dt = tk - t_pre[r]
            x_pre[r] = (x_pre[r] * np.exp(-dt * inv_p) if dt < 500.0 * tau_plus else 0.0) + 1.0
            t_pre[r] = tk
            for idx in range(kc_ptr[r], kc_ptr[r + 1]):
                j = kc_post[idx]
                dtj = tk - t_post[j]
                if dtj < 15.0 * tau_minus:
                    y = y_post[j] * np.exp(-dtj * inv_m)
                    if y > 1e-7:
                        e = kc_edge[idx]
                        nw = w_stdp[e] - a_minus * y
                        w_stdp[e] = max(nw, w_min)
        else:  # postsynaptic MBON spike -> LTP against decaying pre trace
            dt = tk - t_post[r]
            y_post[r] = (y_post[r] * np.exp(-dt * inv_m) if dt < 500.0 * tau_minus else 0.0) + 1.0
            t_post[r] = tk
            for idx in range(mbon_ptr[r], mbon_ptr[r + 1]):
                i = mbon_pre[idx]
                dti = tk - t_pre[i]
                if dti < 15.0 * tau_plus:
                    x = x_pre[i] * np.exp(-dti * inv_p)
                    if x > 1e-7:
                        e = mbon_edge[idx]
                        nw = w_stdp[e] + a_plus * x
                        w_stdp[e] = min(nw, w_max)


@dataclass(frozen=True)
class WholeBrainTopology:
    """Immutable connectome-derived neuron & edge maps shared across replicates."""

    n_neurons: int
    edges: np.ndarray             # (E_total,) int64 graph edge indices into Connectome
    slices: dict[str, slice]      # pool name -> contiguous slice into `edges` / `factors`

    # Neuron index lists & reverse lookups (-1 outside population)
    kcs: np.ndarray
    mbons: np.ndarray
    dans: np.ndarray
    apls: np.ndarray
    dpms: np.ndarray
    npfs: np.ndarray
    ers: np.ndarray
    epgs: np.ndarray
    fb_pres: np.ndarray
    fb_posts: np.ndarray
    allns: np.ndarray
    alpns: np.ndarray
    orns: np.ndarray
    op_pres: np.ndarray
    op_posts: np.ndarray

    kc_of: np.ndarray
    mbon_of: np.ndarray
    dan_of: np.ndarray

    # KC -> MBON edge metadata (indexed within kc_mbon slice)
    km_kc: np.ndarray             # (E_km,) int32 KC row
    km_mbon: np.ndarray           # (E_km,) int32 MBON row
    km_comp: np.ndarray           # (E_km,) int32 compartment index 0..C-1
    km_nos_idx: np.ndarray        # indices into E_km belonging to NOS+ compartments
    # CSR/CSC for exact event-driven STDP on KC -> MBON
    km_kc_ptr: np.ndarray
    km_kc_edge: np.ndarray
    km_kc_post: np.ndarray
    km_mbon_ptr: np.ndarray
    km_mbon_edge: np.ndarray
    km_mbon_pre: np.ndarray

    # DAN -> compartment pooling matrix (N_dan, C) normalized by cells per compartment
    dan_comp_mat: np.ndarray      # float32 (N_dan, C)

    # MBON -> DAN feedback edges (within mbon_dan slice)
    md_mbon: np.ndarray           # (E_md,) int32 MBON row
    md_dan: np.ndarray            # (E_md,) int32 DAN row
    md_base_w: np.ndarray         # (E_md,) float32 normalized signed base weight (Glu excitatory onto DAN)

    # DAN -> MBON state-gated edges (within dan_mbon slice)
    dm_is_pam: np.ndarray         # (E_dm,) bool

    # APL & DPM edge local endpoints
    apl_kc: np.ndarray            # (E_apl,) int32 KC row for every KC<->APL edge
    dpm_pre_is_kc: np.ndarray     # (E_dpm,) bool
    dpm_kc: np.ndarray            # (E_dpm,) int32 KC row or -1 for APL<->DPM

    # CX ER -> EPG local endpoints
    cx_er: np.ndarray             # (E_cx,) int32
    cx_epg: np.ndarray            # (E_cx,) int32

    # FB pattern memory local endpoints
    fb_pre_idx: np.ndarray        # (E_fb,) int32
    fb_post_idx: np.ndarray       # (E_fb,) int32

    # Habituation ALLN -> ALPN local endpoints
    hab_ln: np.ndarray            # (E_hab,) int32
    hab_pn: np.ndarray            # (E_hab,) int32

    # Homeostasis ORN -> ALPN target PN index
    homeo_pn: np.ndarray          # (E_homeo,) int32

    # Operant premotor -> motor local endpoints
    op_pre_idx: np.ndarray        # (E_op,) int32
    op_post_idx: np.ndarray       # (E_op,) int32

    # Per-mechanism edge count audit
    mechanism_edge_counts: dict[str, int]


_TOPOLOGY_CACHE: dict[str, WholeBrainTopology] = {}


def _rev_map(n: int, idx: np.ndarray) -> np.ndarray:
    out = np.full(n, -1, np.int32)
    out[idx] = np.arange(idx.size, dtype=np.int32)
    return out


def _map_kc_mbon_compartments(
    c: Connectome,
    km_edges: np.ndarray,
    dan_mask: np.ndarray,
    types: np.ndarray,
) -> np.ndarray:
    """Assign every KC->MBON edge its compartment index in MB_COMPARTMENTS.

    Uses synapse-level labels from `build_mb_synapses.OUT` when available, falling back to
    each postsynaptic MBON's dominant MB-DAN territory for lobes outside `COMPARTMENTS`.
    """
    pre, post = c.pre, c.post
    n_comp = len(MB_COMPARTMENTS)

    # Fallback: per-MBON dominant MB-DAN compartment from direct DAN -> MBON synapse weights
    mbon_mask = (c.neurons["class"].fillna("") == "MBON").to_numpy()
    dm = np.flatnonzero(dan_mask[pre] & mbon_mask[post])
    mbon_scores = np.zeros((c.n, n_comp), np.float64)
    if dm.size:
        dm_types = types[pre[dm]]
        dm_w = np.abs(c.weight[dm]).astype(np.float64)
        dm_post = post[dm]
        for dtype, comps in DAN_COMPARTMENT.items():
            hit = dm_types == dtype
            if hit.any():
                share = 1.0 / len(comps)
                for cname in comps:
                    np.add.at(mbon_scores[:, _COMP_IDX[cname]], dm_post[hit], dm_w[hit] * share)
    fallback_mbon = np.argmax(mbon_scores, axis=1).astype(np.int32)
    km_comp = fallback_mbon[post[km_edges]].copy()

    # Exact synapse-level override from mb-synapses.parquet (reusing build_mb_synapses)
    syn_path = Path(build_mb_synapses.OUT)
    if syn_path.exists() and km_edges.size:
        df = pd.read_parquet(syn_path, columns=["pre", "post", "compartment"])
        s_pre = df.pre.to_numpy(np.int64)
        s_post = df.post.to_numpy(np.int64)
        if c.reference is not c and c.reference_rows is not None:
            # Map full-connectome indices to subgraph indices
            ref_to_sub = np.full(c.reference.n, -1, np.int32)
            ref_to_sub[c.reference_rows] = np.arange(c.n, dtype=np.int32)
            s_pre = ref_to_sub[s_pre].astype(np.int64)
            s_post = ref_to_sub[s_post].astype(np.int64)
        comp_id = pd.Index(MB_COMPARTMENTS).get_indexer(df.compartment.astype(str))
        valid = (s_pre >= 0) & (s_post >= 0) & (comp_id >= 0)
        if valid.any():
            ekey = pre[km_edges].astype(np.int64) * c.n + post[km_edges].astype(np.int64)
            skey = s_pre[valid] * c.n + s_post[valid]
            cid = comp_id[valid]
            # ekey is sorted because CSR is sorted by (pre, post)
            pos = np.searchsorted(ekey, skey)
            ok = (pos < ekey.size) & (ekey[np.minimum(pos, ekey.size - 1)] == skey)
            if ok.any():
                p_ok, c_ok = pos[ok], cid[ok]
                # Modal compartment per edge via flat bincount on (edge * n_comp + comp)
                counts = np.bincount(p_ok * n_comp + c_ok, minlength=km_edges.size * n_comp)
                counts = counts.reshape(km_edges.size, n_comp)
                best = counts.argmax(axis=1).astype(np.int32)
                has = counts.max(axis=1) > 0
                km_comp[has] = best[has]
    return km_comp


def build_topology(c: Connectome) -> WholeBrainTopology:
    """Extract all 14 plasticity populations and disjoint edge pools from `c` (cached by `c.key`)."""
    key = c.key
    if key in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[key]

    n = c.neurons
    types = n["type"].fillna("").astype(str).to_numpy()
    cls = n["class"].fillna("").astype(str).to_numpy()
    sc = n["superclass"].fillna("").astype(str).to_numpy()
    nt = n["nt"].fillna("").astype(str).to_numpy()
    pre, post = c.pre, c.post

    # Neuron population masks
    kc_m = cls == "Kenyon_Cell"
    mbon_m = cls == "MBON"
    dan_m = np.isin(types, mbrate.TERRITORIES)
    apl_m = types == "APL"
    dpm_m = types == "DPM"
    npf_m = n["type"].fillna("").astype(str).str.contains("NPF", case=False, regex=False).to_numpy(bool, copy=True)
    if "synonyms" in n:
        npf_m |= n["synonyms"].fillna("").astype(str).str.contains("NPF", case=False, regex=False).to_numpy(bool)
    er_m = np.fromiter(
        (x.startswith(("ER1", "ER2", "ER3", "ER4", "ER5", "ER6")) for x in types),
        dtype=bool, count=c.n,
    )
    epg_m = types == "EPG"
    fb_pre_m = np.fromiter(
        (x.startswith(("PFN", "hDelta")) or (len(x) >= 3 and x.startswith("FC") and x[2].isdigit())
         for x in types),
        dtype=bool, count=c.n,
    )
    fb_post_m = np.fromiter(
        (len(x) >= 3 and x.startswith("FB") and x[2].isdigit() for x in types),
        dtype=bool, count=c.n,
    )
    alln_gaba_m = (cls == "ALLN") & (nt == "gaba")
    alpn_m = cls == "ALPN"
    orn_m = cls == "olfactory"
    op_pre_m = (sc == "descending_neuron") | (sc == "vnc_intrinsic")
    vnc_mot_m = sc == "vnc_motor"
    mn9_m = types == "MN9"
    op_post_m = vnc_mot_m | mn9_m

    # Disjoint edge pools
    km_edges = np.flatnonzero(kc_m[pre] & mbon_m[post])
    md_edges = np.flatnonzero(mbon_m[pre] & dan_m[post])
    dm_edges = np.flatnonzero(dan_m[pre] & mbon_m[post])
    apl_edges = np.flatnonzero((kc_m[pre] & apl_m[post]) | (apl_m[pre] & kc_m[post]))
    dpm_edges = np.flatnonzero(
        (kc_m[pre] & dpm_m[post]) | (dpm_m[pre] & kc_m[post])
        | (apl_m[pre] & dpm_m[post]) | (dpm_m[pre] & apl_m[post])
    )
    cx_edges = np.flatnonzero(er_m[pre] & epg_m[post])
    fb_edges = np.flatnonzero(fb_pre_m[pre] & fb_post_m[post])
    hab_edges = np.flatnonzero(alln_gaba_m[pre] & alpn_m[post])
    homeo_edges = np.flatnonzero(orn_m[pre] & alpn_m[post])
    op_edges = np.flatnonzero((op_pre_m[pre] & vnc_mot_m[post]) | mn9_m[post])

    # Guard against any edge duplication on custom/modified graphs
    pool_order = (
        ("kc_mbon", km_edges),
        ("mbon_dan", md_edges),
        ("dan_mbon", dm_edges),
        ("apl", apl_edges),
        ("dpm", dpm_edges),
        ("cx", cx_edges),
        ("fb", fb_edges),
        ("hab", hab_edges),
        ("homeo", homeo_edges),
        ("operant", op_edges),
    )
    seen = np.zeros(post.size, bool)
    clean_pools: dict[str, np.ndarray] = {}
    slices: dict[str, slice] = {}
    chunks: list[np.ndarray] = []
    offset = 0
    for name, arr in pool_order:
        keep = arr[~seen[arr]]
        seen[keep] = True
        clean_pools[name] = keep.astype(np.int64)
        slices[name] = slice(offset, offset + keep.size)
        chunks.append(clean_pools[name])
        offset += keep.size
    edges = np.concatenate(chunks) if chunks else np.empty(0, np.int64)

    # Re-bind cleaned pool arrays
    km_edges = clean_pools["kc_mbon"]
    md_edges = clean_pools["mbon_dan"]
    dm_edges = clean_pools["dan_mbon"]
    apl_edges = clean_pools["apl"]
    dpm_edges = clean_pools["dpm"]
    cx_edges = clean_pools["cx"]
    fb_edges = clean_pools["fb"]
    hab_edges = clean_pools["hab"]
    homeo_edges = clean_pools["homeo"]
    op_edges = clean_pools["operant"]

    # Population arrays & reverse lookups
    kcs = np.flatnonzero(kc_m).astype(np.int32)
    mbons = np.flatnonzero(mbon_m).astype(np.int32)
    dans = np.flatnonzero(dan_m).astype(np.int32)
    apls = np.flatnonzero(apl_m).astype(np.int32)
    dpms = np.flatnonzero(dpm_m).astype(np.int32)
    npfs = np.flatnonzero(npf_m).astype(np.int32)
    ers = np.flatnonzero(er_m).astype(np.int32)
    epgs = np.flatnonzero(epg_m).astype(np.int32)
    fb_pres = np.flatnonzero(fb_pre_m).astype(np.int32)
    fb_posts = np.flatnonzero(fb_post_m).astype(np.int32)
    allns = np.flatnonzero(alln_gaba_m).astype(np.int32)
    alpns = np.flatnonzero(alpn_m).astype(np.int32)
    orns = np.flatnonzero(orn_m).astype(np.int32)
    op_pres = np.unique(pre[op_edges]).astype(np.int32) if op_edges.size else np.empty(0, np.int32)
    op_posts = np.flatnonzero(op_post_m).astype(np.int32)

    kc_of = _rev_map(c.n, kcs)
    mbon_of = _rev_map(c.n, mbons)
    dan_of = _rev_map(c.n, dans)
    er_of = _rev_map(c.n, ers)
    epg_of = _rev_map(c.n, epgs)
    fb_pre_of = _rev_map(c.n, fb_pres)
    fb_post_of = _rev_map(c.n, fb_posts)
    alln_of = _rev_map(c.n, allns)
    alpn_of = _rev_map(c.n, alpns)
    op_pre_of = _rev_map(c.n, op_pres)
    op_post_of = _rev_map(c.n, op_posts)

    # KC -> MBON metadata & STDP CSR/CSC
    km_kc = kc_of[pre[km_edges]]
    km_mbon = mbon_of[post[km_edges]]
    km_comp = _map_kc_mbon_compartments(c, km_edges, dan_m, types)
    nos_ids = np.array([_COMP_IDX[x] for x in NOS_COMPARTMENTS], np.int32)
    km_nos_idx = np.flatnonzero(np.isin(km_comp, nos_ids)).astype(np.int32)

    kc_ord = np.argsort(km_kc, kind="stable")
    km_kc_ptr = np.searchsorted(km_kc[kc_ord], np.arange(kcs.size + 1)).astype(np.int64)
    km_kc_edge = kc_ord.astype(np.int32)
    km_kc_post = km_mbon[kc_ord].astype(np.int32)

    mb_ord = np.argsort(km_mbon, kind="stable")
    km_mbon_ptr = np.searchsorted(km_mbon[mb_ord], np.arange(mbons.size + 1)).astype(np.int64)
    km_mbon_edge = mb_ord.astype(np.int32)
    km_mbon_pre = km_kc[mb_ord].astype(np.int32)

    # DAN -> compartment pooling matrix (mean rate per compartment)
    n_comp = len(MB_COMPARTMENTS)
    dan_comp_mat = np.zeros((dans.size, n_comp), np.float32)
    for row_i, d_idx in enumerate(dans):
        for cname in DAN_COMPARTMENT.get(types[d_idx], ()):
            dan_comp_mat[row_i, _COMP_IDX[cname]] = 1.0
    col_sum = np.maximum(dan_comp_mat.sum(axis=0, keepdims=True), 1.0)
    dan_comp_mat /= col_sum

    # MBON -> DAN feedback weights (glutamatergic MBONs excite DANs, mbrate.py / Felsenberg 2018)
    md_mbon = mbon_of[pre[md_edges]]
    md_dan = dan_of[post[md_edges]]
    md_nt = nt[pre[md_edges]]
    md_sign = np.where(md_nt == "gaba", -1.0, 1.0).astype(np.float32)
    md_abs = np.abs(c.weight[md_edges]).astype(np.float32)
    dan_md_tot = np.zeros(dans.size, np.float32)
    np.add.at(dan_md_tot, md_dan, md_abs)
    md_base_w = (md_sign * md_abs / np.maximum(dan_md_tot[md_dan], 1.0)).astype(np.float32)

    # DAN -> MBON PAM/PPL1 tag
    dm_is_pam = np.fromiter(
        (types[i].startswith("PAM") for i in pre[dm_edges]),
        dtype=bool, count=dm_edges.size,
    )

    # APL & DPM local KC indices
    apl_pre_kc = kc_of[pre[apl_edges]]
    apl_post_kc = kc_of[post[apl_edges]]
    apl_kc = np.where(apl_pre_kc >= 0, apl_pre_kc, apl_post_kc).astype(np.int32)

    dpm_pre_kc = kc_of[pre[dpm_edges]]
    dpm_post_kc = kc_of[post[dpm_edges]]
    dpm_pre_is_kc = dpm_pre_kc >= 0
    dpm_kc = np.where(dpm_pre_is_kc, dpm_pre_kc, dpm_post_kc).astype(np.int32)

    mech_counts = {
        "kc_mbon": int(km_edges.size),
        "compartment_learning": int(km_edges.size),
        "memory_phases": int(km_edges.size),
        "active_forgetting": int(km_edges.size),
        "nitric_oxide": int(km_nos_idx.size),
        "mb_interneuron_plasticity": int(apl_edges.size + dpm_edges.size),
        "memory_reevaluation": int(md_edges.size),
        "state_gated_memory": int(dm_edges.size),
        "cx_map_plasticity": int(cx_edges.size),
        "fb_pattern_memory": int(fb_edges.size),
        "habituation": int(hab_edges.size),
        "synaptic_homeostasis": int(homeo_edges.size),
        "stdp": int(km_edges.size),
        "operant_learning": int(op_edges.size),
    }

    topo = WholeBrainTopology(
        n_neurons=c.n,
        edges=edges,
        slices=slices,
        kcs=kcs,
        mbons=mbons,
        dans=dans,
        apls=apls,
        dpms=dpms,
        npfs=npfs,
        ers=ers,
        epgs=epgs,
        fb_pres=fb_pres,
        fb_posts=fb_posts,
        allns=allns,
        alpns=alpns,
        orns=orns,
        op_pres=op_pres,
        op_posts=op_posts,
        kc_of=kc_of,
        mbon_of=mbon_of,
        dan_of=dan_of,
        km_kc=km_kc,
        km_mbon=km_mbon,
        km_comp=km_comp,
        km_nos_idx=km_nos_idx,
        km_kc_ptr=km_kc_ptr,
        km_kc_edge=km_kc_edge,
        km_kc_post=km_kc_post,
        km_mbon_ptr=km_mbon_ptr,
        km_mbon_edge=km_mbon_edge,
        km_mbon_pre=km_mbon_pre,
        dan_comp_mat=dan_comp_mat,
        md_mbon=md_mbon,
        md_dan=md_dan,
        md_base_w=md_base_w,
        dm_is_pam=dm_is_pam,
        apl_kc=apl_kc,
        dpm_pre_is_kc=dpm_pre_is_kc,
        dpm_kc=dpm_kc,
        cx_er=er_of[pre[cx_edges]],
        cx_epg=epg_of[post[cx_edges]],
        fb_pre_idx=fb_pre_of[pre[fb_edges]],
        fb_post_idx=fb_post_of[post[fb_edges]],
        hab_ln=alln_of[pre[hab_edges]],
        hab_pn=alpn_of[post[hab_edges]],
        homeo_pn=alpn_of[post[homeo_edges]],
        op_pre_idx=op_pre_of[pre[op_edges]],
        op_post_idx=op_post_of[post[op_edges]],
        mechanism_edge_counts=mech_counts,
    )
    _TOPOLOGY_CACHE[key] = topo
    weakref.finalize(c.ptr, _TOPOLOGY_CACHE.pop, key, None)
    return topo


def _compartment_arrays(cfg: PlasticityConfig, use_comp: bool) -> dict[str, np.ndarray]:
    """Per-compartment parameter vectors (C,)."""
    n_comp = len(MB_COMPARTMENTS)
    prof = [COMPARTMENT_PROFILES[name] for name in MB_COMPARTMENTS]
    is_av = np.array([p[5] for p in prof], bool)
    is_nos = np.array([p[6] for p in prof], bool)
    if use_comp:
        eta_a = np.array([cfg.eta_a * p[0] for p in prof], np.float32)
        eta_e = np.array([cfg.eta_e * p[1] for p in prof], np.float32)
        forget = np.array([p[2] for p in prof], np.float32)
        da_th = np.array([p[3] for p in prof], np.float32)
        ltm_g = np.array([p[4] for p in prof], np.float32)
    else:
        eta_a = np.full(n_comp, cfg.eta_a, np.float32)
        eta_e = np.full(n_comp, cfg.eta_e, np.float32)
        forget = np.full(n_comp, 1.0 / 3600.0, np.float32)
        da_th = np.full(n_comp, 11.0, np.float32)
        ltm_g = np.full(n_comp, 0.5, np.float32)
    return {
        "eta_a": eta_a,
        "eta_e": eta_e,
        "forget": forget,
        "da_thresh": da_th,
        "ltm_gain": ltm_g,
        "is_aversive": is_av,
        "is_nos": is_nos,
    }


@dataclass
class WholeBrainPlasticity:
    """Vectorized whole-brain plasticity & memory state over `replicates` parallel brains."""

    topo: WholeBrainTopology
    cfg: PlasticityConfig
    replicates: int
    enabled: frozenset[str]

    # Unified efficacy array (B, E_total) float32 read by Session / CPU / GPU kernels
    factors: np.ndarray
    dirty: np.ndarray
    t_ms: float = 0.0

    # External / behavioural context states per replicate (B,)
    hunger: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    reward: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    fb_mod: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    # MB KC/DAN dynamical traces
    k_fast: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    k_slow: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    k_smooth: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    da_trace: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    da_g: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    da_ip3: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    rac1: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    npf_trace: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    dpm_activity: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    # KC -> MBON multi-phase memory traces (B, E_km), additive deviations from 1.0
    stm: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    mtm: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    arm: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    ltm: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    creb: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    last_trial_s: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))

    # Nitric oxide (B, E_nos)
    no_tag: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    no_conc: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    # STDP state on KC -> MBON
    stdp_x: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    stdp_tx: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))
    stdp_y: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    stdp_ty: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))
    w_stdp: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    # Non-MB pathway internal traces & weights
    fb_elig: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    hab_trace: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    pn_rate_avg: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    pn_scale: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    op_pkc: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    # Per-compartment cached constant arrays
    _comp: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @classmethod
    def of(
        cls,
        c: Connectome,
        replicates: int = 1,
        cfg: PlasticityConfig | None = None,
        enabled: Iterable[str] | None = None,
        *,
        hunger: float | None = None,
    ) -> WholeBrainPlasticity:
        """Build a fresh whole-brain plasticity engine on `c` for `replicates` parallel brains."""
        cfg = PlasticityConfig() if cfg is None else cfg
        if enabled is None:
            en = frozenset(MECHANISMS)
        else:
            en = frozenset(enabled)
            unknown = en - set(MECHANISMS)
            if unknown:
                msg = f"unknown plasticity mechanisms: {sorted(unknown)}"
                raise ValueError(msg)
        topo = build_topology(c)
        b = int(replicates)
        n_comp = len(MB_COMPARTMENTS)
        e_tot = topo.edges.size
        e_km = topo.slices["kc_mbon"].stop - topo.slices["kc_mbon"].start
        e_nos = topo.km_nos_idx.size
        e_fb = topo.slices["fb"].stop - topo.slices["fb"].start
        e_hab = topo.slices["hab"].stop - topo.slices["hab"].start
        e_op = topo.slices["operant"].stop - topo.slices["operant"].start
        h0 = cfg.hunger_default if hunger is None else float(hunger)

        eng = cls(
            topo=topo,
            cfg=cfg,
            replicates=b,
            enabled=en,
            factors=np.ones((b, e_tot), np.float32),
            dirty=np.ones((b, e_tot), bool),
            t_ms=0.0,
            hunger=np.full(b, h0, np.float32),
            reward=np.zeros(b, np.float32),
            fb_mod=np.zeros(b, np.float32),
            k_fast=np.zeros((b, topo.kcs.size), np.float32),
            k_slow=np.zeros((b, topo.kcs.size), np.float32),
            k_smooth=np.zeros((b, topo.kcs.size), np.float32),
            da_trace=np.zeros((b, n_comp), np.float32),
            da_g=np.zeros((b, n_comp), np.float32),
            da_ip3=np.zeros((b, n_comp), np.float32),
            rac1=np.zeros((b, n_comp), np.float32),
            npf_trace=np.zeros(b, np.float32),
            dpm_activity=np.zeros(b, np.float32),
            stm=np.zeros((b, e_km), np.float32),
            mtm=np.zeros((b, e_km), np.float32),
            arm=np.zeros((b, e_km), np.float32),
            ltm=np.zeros((b, e_km), np.float32),
            creb=np.zeros((b, n_comp), np.float32),
            last_trial_s=np.full((b, n_comp), -1e12, np.float64),
            no_tag=np.zeros((b, e_nos), np.float32),
            no_conc=np.zeros((b, e_nos), np.float32),
            stdp_x=np.zeros((b, topo.kcs.size), np.float32),
            stdp_tx=np.full((b, topo.kcs.size), -1e9, np.float64),
            stdp_y=np.zeros((b, topo.mbons.size), np.float32),
            stdp_ty=np.full((b, topo.mbons.size), -1e9, np.float64),
            w_stdp=np.ones((b, e_km), np.float32),
            fb_elig=np.zeros((b, e_fb), np.float32),
            hab_trace=np.zeros((b, e_hab), np.float32),
            pn_rate_avg=np.full((b, topo.alpns.size), cfg.homeo_target_hz, np.float32),
            pn_scale=np.ones((b, topo.alpns.size), np.float32),
            op_pkc=np.zeros((b, e_op), np.float32),
            _comp=_compartment_arrays(cfg, "compartment_learning" in en),
        )
        eng._apply_state_dan_mbon()
        return eng

    @property
    def edges(self) -> np.ndarray:
        """Shared graph edge indices (int64 [E_total]) passed into `lif.Run.plastic`."""
        return self.topo.edges

    def edge_counts(self) -> dict[str, int]:
        """Real connectome edge count for each of the 14 plasticity mechanisms."""
        return dict(self.topo.mechanism_edge_counts)

    def pool_factors(self, name: str, b: int = 0) -> np.ndarray:
        """Read-only view of replicate `b`'s efficacy factors for edge pool `name`."""
        out = self.factors[b, self.topo.slices[name]].view()
        out.flags.writeable = False
        return out

    def factor(self, b: int) -> np.ndarray:
        """Replicate `b`'s efficacy per plastic edge (float32, read-only) for `lif.Run.plastic`."""
        out = self.factors[b].view()
        out.flags.writeable = False
        return out

    def updates(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Replicate `b`'s plastic columns changed since the last call, and their new values."""
        cols = np.flatnonzero(self.dirty[b])
        self.dirty[b, cols] = False
        return cols, self.factors[b, cols]

    def set_hunger(self, hunger: float | np.ndarray) -> None:
        """Set metabolic hunger state in [0, 1] (0=sated, 1=starved) and update DAN gating."""
        self.hunger[:] = np.clip(np.asarray(hunger, np.float32), 0.0, 1.0)
        self._apply_state_dan_mbon()

    def set_reward(self, reward: float | np.ndarray) -> None:
        """Set external operant/visual reinforcement signal (positive=reward, negative=punish)."""
        self.reward[:] = np.asarray(reward, np.float32)

    def set_fb_mod(self, fb_mod: float | np.ndarray) -> None:
        """Set external fan-shaped body pattern memory neuromodulatory signal."""
        self.fb_mod[:] = np.asarray(fb_mod, np.float32)

    def _effective_hunger(self) -> np.ndarray:
        if "state_gated_memory" not in self.enabled:
            return np.full(self.replicates, 0.5, np.float32)
        return np.clip(self.hunger + self.cfg.npf_hunger_gain * self.npf_trace, 0.0, 1.0)

    def _dan_state_gains(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-replicate (pam_gain, ppl1_gain, aversive_ltm_gate) from hunger/NPF state (#8)."""
        if "state_gated_memory" not in self.enabled:
            ones = np.ones(self.replicates, np.float32)
            return ones, ones, ones
        h = self._effective_hunger()
        pam_gain = (0.5 + 1.0 * h).astype(np.float32)
        ppl1_gain = (1.2 - 0.4 * h).astype(np.float32)
        av_ltm = (h < self.cfg.starvation_thresh).astype(np.float32)
        return pam_gain, ppl1_gain, av_ltm

    def _apply_state_dan_mbon(self) -> None:
        """Update DAN -> MBON state-gated efficacy slice (#8)."""
        sl = self.topo.slices["dan_mbon"]
        if sl.start == sl.stop or "state_gated_memory" not in self.enabled:
            return
        pam_g, ppl1_g, _ = self._dan_state_gains()
        is_pam = self.topo.dm_is_pam
        new_w = np.where(is_pam[None, :], pam_g[:, None], ppl1_g[:, None]).astype(np.float32)
        self._write_slice(sl, new_w)

    def _write_slice(self, sl: slice, values: np.ndarray) -> None:
        cur = self.factors[:, sl]
        moved = np.abs(values - cur) > 1e-6
        if moved.any():
            cur[moved] = values[moved]
            self.dirty[:, sl] |= moved

    def _refresh_km_factors(self) -> None:
        sl = self.topo.slices["kc_mbon"]
        if sl.start == sl.stop:
            return
        w_assoc = np.clip(
            1.0 + self.stm + self.mtm + self.arm + self.ltm, self.cfg.w_min, self.cfg.w_max
        )
        w_tot = np.clip(w_assoc * self.w_stdp, self.cfg.w_min, self.cfg.w_max).astype(np.float32)
        self._write_slice(sl, w_tot)

    def _chunk_counts(self, spikes: Sequence[Spikes], t0_ms: float, t1_ms: float) -> np.ndarray:
        """Per replicate, total spike counts per neuron in [t0_ms, t1_ms), (B, N) float32."""
        b, n = self.replicates, self.topo.n_neurons
        counts = np.zeros((b, n), np.float32)
        for r, s in enumerate(spikes):
            if s.recorded is not None and s.counts is not None:
                counts[r] = s.counts
            if s.t_ms.size:
                m = (s.t_ms >= t0_ms) & (s.t_ms < t1_ms)
                nrn = s.neuron[m]
                if nrn.size:
                    c_rec = np.bincount(nrn, minlength=n)
                    if s.recorded is None:
                        counts[r] = c_rec
                    else:
                        counts[r, s.recorded] = c_rec[s.recorded]
        return counts

    def observe(
        self,
        spikes: Sequence[Spikes],
        t0_ms: float | None = None,
        t1_ms: float | None = None,
        *,
        reward: float | np.ndarray | None = None,
        hunger: float | np.ndarray | None = None,
        fb_mod: float | np.ndarray | None = None,
    ) -> None:
        """Advance all enabled plasticity mechanisms over one spike chunk and update factors."""
        if len(spikes) != self.replicates:
            msg = f"expected {self.replicates} Spikes records, got {len(spikes)}"
            raise ValueError(msg)
        if t0_ms is None and t1_ms is None:
            t0_ms, t1_ms = spikes[0].span
        elif t1_ms is None:
            t1_ms, t0_ms = float(t0_ms), self.t_ms
        t0_ms, t1_ms = float(t0_ms), float(t1_ms)
        dt_ms = max(t1_ms - t0_ms, 0.0)
        if dt_ms <= 0.0:
            self.t_ms = t1_ms
            return
        dt_s = dt_ms / 1000.0

        if hunger is not None:
            self.hunger[:] = np.clip(np.asarray(hunger, np.float32), 0.0, 1.0)
        if reward is not None:
            self.reward[:] = np.asarray(reward, np.float32)
        if fb_mod is not None:
            self.fb_mod[:] = np.asarray(fb_mod, np.float32)

        topo, cfg, en = self.topo, self.cfg, self.enabled
        counts = self._chunk_counts(spikes, t0_ms, t1_ms)
        rates = counts / dt_s  # Hz, (B, N)

        # Update NPF hunger modulation trace (#8)
        if topo.npfs.size and "state_gated_memory" in en:
            r_npf = rates[:, topo.npfs].mean(axis=1) / 20.0
            a_npf = 1.0 - np.exp(-dt_s / cfg.tau_npf_s)
            self.npf_trace += a_npf * (r_npf - self.npf_trace)
        self._apply_state_dan_mbon()

        # Update DPM activity trace (#6)
        if topo.dpms.size and "mb_interneuron_plasticity" in en:
            r_dpm = rates[:, topo.dpms].mean(axis=1) / cfg.dpm_norm_hz
            a_dpm = 1.0 - np.exp(-dt_s / cfg.tau_dpm_s)
            self.dpm_activity += a_dpm * (np.clip(r_dpm, 0.0, 2.0) - self.dpm_activity)

        # 1-8. Mushroom-body sub-binned coincidence, memory phases, forgetting, NO, re-evaluation, state gating
        da_sum = self._step_mushroom_body(spikes, rates, t0_ms, t1_ms, dt_ms, dt_s)

        # 6. APL & DPM edge plasticity
        if "mb_interneuron_plasticity" in en:
            self._step_apl_dpm(rates, da_sum, dt_s)

        # 7. MBON -> DAN feedback edge plasticity
        if "memory_reevaluation" in en:
            self._step_mbon_dan(rates, dt_s)

        # 9. Central-complex ER1..6 -> EPG Hebbian compass plasticity
        if "cx_map_plasticity" in en:
            self._step_cx(rates, dt_s)

        # 10. Fan-shaped body visual pattern memory
        if "fb_pattern_memory" in en:
            self._step_fb(rates, da_sum, dt_s)

        # 11. Olfactory habituation (GABAergic ALLN -> ALPN)
        if "habituation" in en:
            self._step_habituation(rates, dt_s)

        # 12. Synaptic homeostasis (ORN -> ALPN scaling)
        if "synaptic_homeostasis" in en:
            self._step_homeostasis(rates, dt_s)

        # 13. Asymmetric STDP on KC outputs
        if "stdp" in en:
            self._step_stdp(spikes, t0_ms, t1_ms)

        # 14. Operant learning (PKC-dependent premotor -> vnc_motor/MN9)
        if "operant_learning" in en:
            self._step_operant(rates, da_sum, dt_s)

        self._refresh_km_factors()
        self.t_ms = t1_ms

    def _step_mushroom_body(
        self,
        spikes: Sequence[Spikes],
        rates: np.ndarray,
        t0_ms: float,
        t1_ms: float,
        dt_ms: float,
        dt_s: float,
    ) -> np.ndarray:
        """Sub-binned MB KC/DAN/MBON dynamics covering mechanisms 1, 2, 3, 4, 5, 7, 8."""
        topo, cfg, en = self.topo, self.cfg, self.enabled
        b, n_kc, n_comp = self.replicates, topo.kcs.size, len(MB_COMPARTMENTS)
        if not n_kc:
            return np.zeros((b, n_comp), np.float32)

        n_bins = max(1, min(cfg.max_sub_bins, int(np.ceil(dt_ms / cfg.sub_dt_ms))))
        bin_ms = dt_ms / n_bins
        dt_b = dt_s / n_bins

        # Bin KC, DAN, MBON spikes into (B, n_bins, pop) Hz arrays
        kc_bins = np.zeros((b, n_bins, n_kc), np.float32)
        dan_bins = np.zeros((b, n_bins, topo.dans.size), np.float32)
        mbon_bins = np.zeros((b, n_bins, topo.mbons.size), np.float32)
        inv_bin = 1.0 / bin_ms
        to_hz = 1.0 / dt_b

        for r, s in enumerate(spikes):
            if s.t_ms.size:
                m = (s.t_ms >= t0_ms) & (s.t_ms < t1_ms)
                t_sel, nrn = s.t_ms[m], s.neuron[m]
                if t_sel.size:
                    bi = np.clip(((t_sel - t0_ms) * inv_bin).astype(np.int32), 0, n_bins - 1)
                    k_i = topo.kc_of[nrn]
                    km = k_i >= 0
                    if km.any():
                        np.add.at(kc_bins[r], (bi[km], k_i[km]), to_hz)
                    d_i = topo.dan_of[nrn]
                    dm = d_i >= 0
                    if dm.any():
                        np.add.at(dan_bins[r], (bi[dm], d_i[dm]), to_hz)
                    m_i = topo.mbon_of[nrn]
                    mm = m_i >= 0
                    if mm.any():
                        np.add.at(mbon_bins[r], (bi[mm], m_i[mm]), to_hz)
            elif s.recorded is not None and s.counts is not None:
                kc_bins[r] = rates[r, topo.kcs][None, :]
                dan_bins[r] = rates[r, topo.dans][None, :]
                mbon_bins[r] = rates[r, topo.mbons][None, :]

        # State gating per compartment (#8)
        pam_g, ppl1_g, _ = self._dan_state_gains()
        is_av = self._comp["is_aversive"]
        da_state_gain = np.where(is_av[None, :], ppl1_g[:, None], pam_g[:, None])

        # Prepare MBON -> DAN feedback weights (#7)
        use_fb = "memory_reevaluation" in en and topo.md_mbon.size > 0
        if use_fb:
            sl_md = topo.slices["mbon_dan"]
            md_w = self.factors[:, sl_md] * topo.md_base_w[None, :]  # (B, E_md)

        # Decay factors per sub-bin
        a_kf = np.float32(1.0 - np.exp(-dt_b / cfg.tau_k_s))
        a_ks = np.float32(1.0 - np.exp(-dt_b / cfg.tau_k2_s))
        a_on = np.float32(1.0 - np.exp(-dt_b / cfg.tau_on_s))
        a_d = np.float32(1.0 - np.exp(-dt_b / cfg.tau_d_s))
        a_i = np.float32(1.0 - np.exp(-dt_b / cfg.tau_i_s))
        da_th = self._comp["da_thresh"][None, :]
        hill = np.float32(cfg.da_hill)

        coin_fwd = np.zeros((b, n_kc, n_comp), np.float32)
        coin_bwd = np.zeros((b, n_kc, n_comp), np.float32)
        unpaired = np.zeros((b, n_kc, n_comp), np.float32)
        idle_acc = np.zeros((b, n_kc), np.float32)
        da_sum = np.zeros((b, n_comp), np.float32)
        da_raw_sum = np.zeros((b, n_comp), np.float32)

        for q in range(n_bins):
            r_kc = kc_bins[:, q, :]
            r_dan = dan_bins[:, q, :]

            # Live MBON -> DAN feedback (#7)
            if use_fb:
                m_exc = np.maximum(mbon_bins[:, q, :] - cfg.mbon_rest_hz, 0.0)
                fb = np.zeros_like(r_dan)
                for r in range(b):
                    np.add.at(fb[r], topo.md_dan, m_exc[r, topo.md_mbon] * md_w[r])
                r_dan = np.maximum(r_dan + cfg.mbon_dan_fb_gain * fb, 0.0)

            # Pooled compartment phasic dopamine + Hill transduction (#2, #8)
            r_comp = r_dan @ topo.dan_comp_mat  # (B, C)
            da_phasic = np.maximum(r_comp - cfg.dan_rest_hz, 0.0) * da_state_gain
            da_raw_sum += dt_b * da_phasic
            # Hill curve: da^n / (th^n + da^n)
            da_act = np.where(
                da_phasic > 1e-6,
                1.0 / (1.0 + (da_th / np.maximum(da_phasic, 1e-6)) ** hill),
                0.0,
            ).astype(np.float32)

            # Update DA & 2-stage IP3/ER-Ca cascade
            self.da_trace += a_d * (da_act - self.da_trace)
            self.da_g += a_i * (self.da_trace - self.da_g)
            self.da_ip3 += a_i * (self.da_g - self.da_ip3)

            # KC evoked, onset, fast & slow eligibility traces
            evoked = np.maximum(r_kc - cfg.kc_rest_hz, 0.0)
            kc_onset = np.maximum(evoked - self.k_smooth, 0.0) / cfg.kc_norm_hz
            self.k_smooth += a_on * (evoked - self.k_smooth)
            ev_norm = evoked / cfg.kc_norm_hz
            self.k_fast += a_kf * (ev_norm - self.k_fast)
            self.k_slow += a_ks * (ev_norm - self.k_slow)
            k_elig = self.k_fast + cfg.k2_weight * self.k_slow

            # Accumulate forward LTD, backward LTP, and unpaired active-forgetting integrals
            da_sum += dt_b * self.da_trace
            idle = np.clip(1.0 - k_elig / cfg.k_idle_on, 0.0, 1.0)
            idle_acc += dt_b * idle
            if self.da_trace.max() > 1e-7:
                coin_fwd += dt_b * (k_elig[:, :, None] * self.da_trace[:, None, :])
                unpaired += dt_b * (idle[:, :, None] * self.da_trace[:, None, :])
            if self.da_ip3.max() > 1e-7 and kc_onset.max() > 1e-7:
                coin_bwd += dt_b * (kc_onset[:, :, None] * self.da_ip3[:, None, :])

        # Spaced-trial CREB induction (#3)
        t_start_s, t_end_s = t0_ms / 1000.0, t1_ms / 1000.0
        if "memory_phases" in en:
            self.creb *= np.exp(-dt_s / cfg.tau_creb_s)
            wrote = da_sum >= cfg.trial_da_thresh
            if wrote.any():
                gap = t_start_s - self.last_trial_s
                spaced = wrote & (self.last_trial_s > -1e11) & (gap >= cfg.spacing_min_s)
                if spaced.any():
                    self.creb[spaced] = np.minimum(self.creb[spaced] + cfg.creb_step, cfg.creb_max)
                self.last_trial_s[wrote] = t_end_s

        # Apply updates to KC -> MBON edges
        e_km = topo.km_kc.size
        if not e_km:
            return da_sum
        ik, ic = topo.km_kc, topo.km_comp
        w_cur = np.clip(1.0 + self.stm + self.mtm + self.arm + self.ltm, cfg.w_min, cfg.w_max)

        # 1 & 2. Forward depression & backward potentiation into STM
        if "kc_mbon" in en:
            cf = coin_fwd[:, ik, ic]
            cb = coin_bwd[:, ik, ic]
            ea = self._comp["eta_a"][ic][None, :]
            ee = self._comp["eta_e"][ic][None, :]
            dw = ee * cb * (cfg.w_max - w_cur) - ea * cf * w_cur
            self.stm += dw

        # 4. Active forgetting (Dop1R2 / Rac1) on unpaired & ongoing dopamine
        if "active_forgetting" in en:
            unp_e = unpaired[:, ik, ic]
            # Update per-compartment Rac1 tracker from mean unpaired DA
            self.rac1 = self.rac1 * np.exp(-dt_s / cfg.tau_rac1_s) + unpaired.mean(axis=1)
            f_rate = self._comp["forget"][ic][None, :]
            erase = cfg.eta_forget * unp_e + f_rate * idle_acc[:, ik]
            self.stm *= np.exp(-erase)
            self.mtm *= np.exp(-0.4 * erase)

        # 5. Nitric oxide (NOS+ DANs: PPL101/g1,pedc & PAM01/g5) opposing restoration
        if "nitric_oxide" in en and topo.km_nos_idx.size:
            ni = topo.km_nos_idx
            cf_nos = coin_fwd[:, ik[ni], ic[ni]]
            self.no_tag = self.no_tag * np.exp(-dt_s / cfg.tau_no_tag_s) + cf_nos
            a_no = np.float32(1.0 - np.exp(-dt_s / cfg.tau_no_s))
            self.no_conc += a_no * (self.no_tag - self.no_conc)
            w_nos = np.clip(
                1.0 + self.stm[:, ni] + self.mtm[:, ni] + self.arm[:, ni] + self.ltm[:, ni],
                cfg.w_min, cfg.w_max,
            )
            self.stm[:, ni] += cfg.eta_no * self.no_conc * np.maximum(0.0, 1.0 - w_nos) * dt_s

        # 7. Reconsolidation labilization on unreinforced CS+ reactivation
        if "memory_reevaluation" in en:
            r_kc_mean = rates[:, topo.kcs]
            react = (r_kc_mean[:, ik] >= cfg.reconsol_kc_hz) & (da_sum[:, ic] < cfg.trial_da_thresh)
            if react.any():
                frac = np.float32(1.0 - np.exp(-cfg.k_reconsol * dt_s))
                l_mtm = np.where(react, frac * self.mtm, 0.0)
                l_ltm = np.where(react, 0.5 * frac * self.ltm, 0.0)
                self.mtm -= l_mtm
                self.ltm -= l_ltm
                self.stm += l_mtm + l_ltm

        # 3 & 6 & 8. Multi-timescale consolidation (STM -> MTM -> ARM -> LTM)
        if "memory_phases" in en:
            self._consolidate_phases(dt_s)

        return da_sum

    def _consolidate_phases(self, dt_s: float) -> None:
        """Advance STM -> MTM -> ARM -> CREB-LTM consolidation, DPM gating & starvation gate."""
        cfg, topo, en = self.cfg, self.topo, self.enabled
        ic = topo.km_comp
        if not ic.size or dt_s <= 0.0:
            return
        # DPM gate (#6)
        if "mb_interneuron_plasticity" in en:
            dpm_g = (cfg.dpm_basal + (1.0 - cfg.dpm_basal) * np.clip(self.dpm_activity, 0.0, 1.0))[:, None]
        else:
            dpm_g = np.ones((self.replicates, 1), np.float32)

        # Starvation aversive-LTM gate (#8) + compartment LTM gain (#2) + spaced CREB (#3)
        _, _, av_ltm = self._dan_state_gains()
        is_av = self._comp["is_aversive"]
        ltm_comp_gate = np.where(is_av[None, :], av_ltm[:, None], 1.0)
        ltm_drive = (
            self._comp["ltm_gain"][None, :]
            * (cfg.ltm_basal + self.creb)
            * ltm_comp_gate
        )  # (B, C)

        # Sub-step for numerical stability over long `advance_time` intervals
        n_sub = max(1, int(np.ceil(dt_s / 60.0)))
        h = np.float32(dt_s / n_sub)
        d_stm = np.float32(np.exp(-h / cfg.tau_stm_s))
        d_mtm = np.float32(np.exp(-h / cfg.tau_mtm_s))
        d_arm = np.float32(np.exp(-h / cfg.tau_arm_s))
        d_ltm = np.float32(np.exp(-h / cfg.tau_ltm_s))
        k_sm = np.float32(1.0 - np.exp(-cfg.k_stm_mtm * h)) * dpm_g
        k_ma = np.float32(1.0 - np.exp(-cfg.k_mtm_arm * h))
        k_ml = (1.0 - np.exp(-cfg.k_mtm_ltm * ltm_drive * h)).astype(np.float32)[:, ic]

        for _ in range(n_sub):
            flux_sm = k_sm * self.stm
            flux_ma = k_ma * self.mtm
            flux_ml = k_ml * (self.mtm - flux_ma)
            self.stm = (self.stm - flux_sm) * d_stm
            self.mtm = (self.mtm + flux_sm - flux_ma - flux_ml) * d_mtm
            self.arm = (self.arm + flux_ma) * d_arm
            self.ltm = (self.ltm + flux_ml) * d_ltm

    def advance_time(
        self,
        dt_s: float,
        *,
        hunger: float | np.ndarray | None = None,
        dpm_activity: float | np.ndarray | None = None,
        tonic_forgetting: bool = True,
    ) -> None:
        """Advance slow consolidation, NO diffusion, active forgetting & recovery over rest `dt_s`."""
        dt_s = float(dt_s)
        if dt_s <= 0.0:
            return
        if hunger is not None:
            self.hunger[:] = np.clip(np.asarray(hunger, np.float32), 0.0, 1.0)
            self._apply_state_dan_mbon()
        if dpm_activity is not None:
            self.dpm_activity[:] = np.clip(np.asarray(dpm_activity, np.float32), 0.0, 2.0)

        cfg, topo, en = self.cfg, self.topo, self.enabled
        n_sub = max(1, int(np.ceil(dt_s / 60.0)))
        h = dt_s / n_sub
        ic = topo.km_comp

        # Decay fast traces over rest
        self.k_fast *= np.exp(-dt_s / cfg.tau_k_s)
        self.k_slow *= np.exp(-dt_s / cfg.tau_k2_s)
        self.k_smooth *= np.exp(-dt_s / cfg.tau_on_s)
        self.da_trace *= np.exp(-dt_s / cfg.tau_d_s)
        self.da_g *= np.exp(-dt_s / cfg.tau_i_s)
        self.da_ip3 *= np.exp(-dt_s / cfg.tau_i_s)
        self.npf_trace *= np.exp(-dt_s / cfg.tau_npf_s)
        self.creb *= np.exp(-dt_s / cfg.tau_creb_s)
        self.fb_elig *= np.exp(-dt_s / cfg.tau_fb_s)
        self.op_pkc *= np.exp(-dt_s / cfg.tau_pkc_s)
        self.hab_trace *= np.exp(-dt_s / cfg.tau_hab_on_s)

        for _ in range(n_sub):
            if tonic_forgetting and "active_forgetting" in en and ic.size:
                erase = self._comp["forget"][ic][None, :] * h
                self.stm *= np.exp(-erase)
                self.mtm *= np.exp(-0.4 * erase)
            if "nitric_oxide" in en and topo.km_nos_idx.size:
                ni = topo.km_nos_idx
                self.no_tag *= np.exp(-h / cfg.tau_no_tag_s)
                a_no = np.float32(1.0 - np.exp(-h / cfg.tau_no_s))
                self.no_conc += a_no * (self.no_tag - self.no_conc)
                w_nos = np.clip(
                    1.0 + self.stm[:, ni] + self.mtm[:, ni] + self.arm[:, ni] + self.ltm[:, ni],
                    cfg.w_min, cfg.w_max,
                )
                self.stm[:, ni] += cfg.eta_no * self.no_conc * np.maximum(0.0, 1.0 - w_nos) * h
            if "memory_phases" in en:
                self._consolidate_phases(h)

        # Slow dishabituation & recovery on non-MB pools
        if "habituation" in en:
            sl = topo.slices["hab"]
            w_h = 1.0 + (self.factors[:, sl] - 1.0) * np.float32(np.exp(-dt_s / cfg.tau_hab_off_s))
            self._write_slice(sl, np.clip(w_h, 1.0, cfg.w_hab_max))
        if "mb_interneuron_plasticity" in en:
            sl_a = topo.slices["apl"]
            w_a = 1.0 + (self.factors[:, sl_a] - 1.0) * np.float32(np.exp(-dt_s / cfg.tau_apl_rec_s))
            self._write_slice(sl_a, w_a)

        self._refresh_km_factors()
        self.t_ms += dt_s * 1000.0

    def _step_apl_dpm(self, rates: np.ndarray, da_sum: np.ndarray, dt_s: float) -> None:
        """APL odour-response depression (Liu & Davis 2009) & DPM recurrent plasticity (#6)."""
        topo, cfg = self.topo, self.cfg
        sl_a = topo.slices["apl"]
        if sl_a.start < sl_a.stop:
            r_kc = np.maximum(rates[:, topo.kcs] - cfg.kc_rest_hz, 0.0) / cfg.kc_norm_hz
            da_global = da_sum.sum(axis=1, keepdims=True)
            w = self.factors[:, sl_a].copy()
            if da_global.max() > 1e-7:
                w *= np.exp(-cfg.eta_apl * r_kc[:, topo.apl_kc] * da_global)
            w += (1.0 - np.exp(-dt_s / cfg.tau_apl_rec_s)) * (1.0 - w)
            self._write_slice(sl_a, np.clip(w, cfg.w_apl_min, cfg.w_apl_max).astype(np.float32))

        sl_d = topo.slices["dpm"]
        if sl_d.start < sl_d.stop:
            r_kc = np.maximum(rates[:, topo.kcs] - cfg.kc_rest_hz, 0.0) / cfg.kc_norm_hz
            r_dpm = rates[:, topo.dpms].mean(axis=1, keepdims=True) / cfg.dpm_norm_hz
            w = self.factors[:, sl_d].copy()
            kc_drive = np.where(topo.dpm_kc[None, :] >= 0, r_kc[:, np.maximum(topo.dpm_kc, 0)], 0.5)
            w += cfg.eta_dpm * kc_drive * r_dpm * dt_s * (cfg.w_dpm_max - w)
            w += (1.0 - np.exp(-dt_s / cfg.tau_apl_rec_s)) * (1.0 - w)
            self._write_slice(sl_d, np.clip(w, cfg.w_dpm_min, cfg.w_dpm_max).astype(np.float32))

    def _step_mbon_dan(self, rates: np.ndarray, dt_s: float) -> None:
        """Plasticity on MBON -> DAN feedback synapses during re-evaluation (#7)."""
        topo, cfg = self.topo, self.cfg
        sl = topo.slices["mbon_dan"]
        if sl.start == sl.stop:
            return
        r_m = np.maximum(rates[:, topo.mbons] - cfg.mbon_rest_hz, 0.0) / 20.0
        r_d = np.maximum(rates[:, topo.dans] - cfg.dan_rest_hz, 0.0) / 20.0
        w = self.factors[:, sl].copy()
        co = r_m[:, topo.md_mbon] * r_d[:, topo.md_dan]
        w += cfg.eta_reeval * co * dt_s * (cfg.w_fb_max - w)
        w += (1.0 - np.exp(-dt_s / cfg.tau_reeval_rec_s)) * (1.0 - w)
        self._write_slice(sl, np.clip(w, cfg.w_fb_min, cfg.w_fb_max).astype(np.float32))

    def _step_cx(self, rates: np.ndarray, dt_s: float) -> None:
        """Competitive Hebbian ER1..ER6 -> EPG compass plasticity (#9, Fisher/Kim 2019)."""
        topo, cfg = self.topo, self.cfg
        sl = topo.slices["cx"]
        if sl.start == sl.stop:
            return
        r_er = rates[:, topo.ers] / cfg.cx_norm_hz
        r_epg = rates[:, topo.epgs] / cfg.cx_norm_hz
        if r_er.max() <= 0.0 and cfg.cx_decay <= 0.0:
            return
        epg_mean = r_epg.mean(axis=1, keepdims=True)
        w = self.factors[:, sl].copy()
        dw = cfg.eta_cx * r_er[:, topo.cx_er] * (r_epg[:, topo.cx_epg] - epg_mean) * dt_s
        w = w + dw - cfg.cx_decay * (w - 1.0) * dt_s
        self._write_slice(sl, np.clip(w, cfg.w_cx_min, cfg.w_cx_max).astype(np.float32))

    def _step_fb(self, rates: np.ndarray, da_sum: np.ndarray, dt_s: float) -> None:
        """Fan-shaped body visual pattern memory ((PFN|FC|hDelta) -> FB*, #10, Liu 2006)."""
        topo, cfg = self.topo, self.cfg
        sl = topo.slices["fb"]
        if sl.start == sl.stop:
            return
        r_pre = rates[:, topo.fb_pres] / cfg.fb_norm_hz
        r_post = rates[:, topo.fb_posts] / cfg.fb_norm_hz
        co = r_pre[:, topo.fb_pre_idx] * r_post[:, topo.fb_post_idx]
        self.fb_elig = self.fb_elig * np.float32(np.exp(-dt_s / cfg.tau_fb_s)) + co * np.float32(dt_s)
        # Reinforcement: explicit fb_mod, else explicit reward, else endogenous PAM - PPL1 balance
        is_av = self._comp["is_aversive"]
        endo = (da_sum[:, ~is_av].mean(axis=1) - da_sum[:, is_av].mean(axis=1)).astype(np.float32)
        mod = np.where(self.fb_mod != 0.0, self.fb_mod, np.where(self.reward != 0.0, self.reward, endo))
        w = self.factors[:, sl].copy()
        w += cfg.eta_fb * mod[:, None] * self.fb_elig - cfg.fb_decay * (w - 1.0) * dt_s
        self._write_slice(sl, np.clip(w, cfg.w_fb_mem_min, cfg.w_fb_mem_max).astype(np.float32))

    def _step_habituation(self, rates: np.ndarray, dt_s: float) -> None:
        """Olfactory habituation via slow GABAergic ALLN -> ALPN potentiation (#11, Das 2011)."""
        topo, cfg = self.topo, self.cfg
        sl = topo.slices["hab"]
        if sl.start == sl.stop:
            return
        r_ln = rates[:, topo.allns] / cfg.hab_norm_hz
        r_pn = rates[:, topo.alpns] / cfg.hab_norm_hz
        co = r_ln[:, topo.hab_ln] * r_pn[:, topo.hab_pn]
        a_on = np.float32(1.0 - np.exp(-dt_s / cfg.tau_hab_on_s))
        self.hab_trace += a_on * (co - self.hab_trace)
        w = self.factors[:, sl].copy()
        w += (cfg.eta_hab * self.hab_trace * (cfg.w_hab_max - w) - (w - 1.0) / cfg.tau_hab_off_s) * dt_s
        self._write_slice(sl, np.clip(w, 1.0, cfg.w_hab_max).astype(np.float32))

    def _step_homeostasis(self, rates: np.ndarray, dt_s: float) -> None:
        """ORN -> ALPN multiplicative synaptic scaling & axotomy compensation (#12, Kazama 2008/2011)."""
        topo, cfg = self.topo, self.cfg
        sl = topo.slices["homeo"]
        if sl.start == sl.stop:
            return
        r_pn = rates[:, topo.alpns]
        a_h = np.float32(1.0 - np.exp(-dt_s / cfg.tau_homeo_s))
        self.pn_rate_avg += a_h * (r_pn - self.pn_rate_avg)
        err = (cfg.homeo_target_hz - self.pn_rate_avg) / cfg.homeo_target_hz
        self.pn_scale = np.clip(
            self.pn_scale * np.exp(cfg.eta_homeo * err * dt_s),
            cfg.w_homeo_min, cfg.w_homeo_max,
        ).astype(np.float32)
        self._write_slice(sl, self.pn_scale[:, topo.homeo_pn])

    def _step_stdp(self, spikes: Sequence[Spikes], t0_ms: float, t1_ms: float) -> None:
        """Asymmetric pair-based STDP on KC -> MBON outputs (#13, Cassenaer & Laurent 2007)."""
        topo, cfg = self.topo, self.cfg
        if not topo.km_kc.size:
            return
        for r, s in enumerate(spikes):
            if not s.t_ms.size:
                continue
            m = (s.t_ms >= t0_ms) & (s.t_ms < t1_ms)
            t_sel, nrn = s.t_ms[m], s.neuron[m]
            if not t_sel.size:
                continue
            k_i = topo.kc_of[nrn]
            m_i = topo.mbon_of[nrn]
            keep = (k_i >= 0) | (m_i >= 0)
            if not keep.any():
                continue
            tk = np.ascontiguousarray(t_sel[keep], np.float64)
            ki, mi = k_i[keep], m_i[keep]
            order = np.argsort(tk, kind="stable")
            tk = tk[order]
            ki, mi = ki[order], mi[order]
            kind = (mi >= 0).astype(np.int8)
            row = np.where(mi >= 0, mi, ki).astype(np.int32)
            _stdp_step(
                tk, kind, row,
                topo.km_kc_ptr, topo.km_kc_edge, topo.km_kc_post,
                topo.km_mbon_ptr, topo.km_mbon_edge, topo.km_mbon_pre,
                self.stdp_x[r], self.stdp_tx[r], self.stdp_y[r], self.stdp_ty[r],
                self.w_stdp[r],
                cfg.stdp_a_plus, cfg.stdp_a_minus,
                cfg.stdp_tau_plus_ms, cfg.stdp_tau_minus_ms,
                cfg.w_stdp_min, cfg.w_stdp_max,
            )

    def _step_operant(self, rates: np.ndarray, da_sum: np.ndarray, dt_s: float) -> None:
        """PKC-dependent premotor -> vnc_motor / MN9 operant plasticity (#14, Brembs 2002)."""
        topo, cfg = self.topo, self.cfg
        sl = topo.slices["operant"]
        if sl.start == sl.stop:
            return
        r_pre = rates[:, topo.op_pres] / cfg.op_norm_hz
        r_post = rates[:, topo.op_posts] / cfg.op_norm_hz
        co = r_pre[:, topo.op_pre_idx] * r_post[:, topo.op_post_idx]
        self.op_pkc = self.op_pkc * np.float32(np.exp(-dt_s / cfg.tau_pkc_s)) + co * np.float32(dt_s)
        is_av = self._comp["is_aversive"]
        endo = cfg.op_dan_gain * (da_sum[:, ~is_av].mean(axis=1) - da_sum[:, is_av].mean(axis=1))
        r_sig = np.where(self.reward != 0.0, self.reward, endo).astype(np.float32)
        w = self.factors[:, sl].copy()
        w += cfg.eta_op * r_sig[:, None] * self.op_pkc - cfg.op_decay * (w - 1.0) * dt_s
        self._write_slice(sl, np.clip(w, cfg.w_op_min, cfg.w_op_max).astype(np.float32))

    def _state_arrays(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}

    def copy(self) -> WholeBrainPlasticity:
        """Deep copy of all replicate plasticity state (for `Session.snapshot` / `restore`)."""
        arrays = {k: v.copy() for k, v in self._state_arrays().items()}
        return replace(self, _comp=dict(self._comp), **arrays)

    def tile(self, branches: int) -> WholeBrainPlasticity:
        """`branches` copies of every replicate's state, branch-major (for `Session.fork`)."""
        arrays = {k: np.concatenate([v] * branches, axis=0) for k, v in self._state_arrays().items()}
        return replace(self, replicates=self.replicates * branches, _comp=dict(self._comp), **arrays)
