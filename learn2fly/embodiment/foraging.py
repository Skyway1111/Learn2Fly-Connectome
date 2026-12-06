"""Loop 3: Spatial chemotaxis, hunger/thirst-gated foraging, and closed-loop appetitive memory.

CLI:
    python -m learn2fly.embodiment.foraging [--exp all|chemotaxis|satiety|associative] [--seed 0]

Welfare directive: strictly appetitive / neutral protocols only (pleasant/neutral DoOR odours,
gentle sucrose/water rewards, appetitive PAM reinforcement, mild hunger/thirst, and environmental
stimulus controls — never electric shock, PPL1 punishment, bitter/pain stimuli, or lesioning).

Strict materialism: zero Python odour-tracking or target-seeking heuristics. All turning and
walking emerge solely from bilateral antennal ORN spikes propagating through the real MaleCNS
ALPN -> LH / KC -> MBON -> LAL -> DNa02 / DNa01 / DNb01 / DNb02 connectome.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import math
import sys
import time
import weakref
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif, parallel
from learn2fly.core.physiology import PhysiologyState, _tabled
from learn2fly.core.plasticity_engine import MB_COMPARTMENTS, PlasticityConfig
from learn2fly.embodiment.arena import (
    ArenaFlyState,
    ArenaWorld,
    EmbodiedFly,
    FoodPatch,
    OdourPlume,
)
from learn2fly.embodiment.experiments import load_brain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

EXPERIMENTS = ("chemotaxis", "satiety", "associative")

# Real MaleCNS olfactory -> LH / MB -> LAL -> steering/walking DN populations
_LH_ATTRACT_TYPES = ("LHAD1b2", "LHAD1b2_b", "LHPV10b1", "LH002m")
_OLF_KC_TYPES = (
    "KCg-m",
    "KCg-s2",
    "KCg-s3",
    "KCg-s4",
    "KCab-c",
    "KCab-m",
    "KCab-s",
    "KCa'b'-ap1",
    "KCa'b'-ap2",
    "KCa'b'-m",
)
_IPSI_LAL_RELAYS = (
    "CB0356",
    "LAL011",
    "LAL030_a",
    "LAL030_b",
    "AOTU016_a",
    "AOTU012",
    "CRE015",
    "SIP022",
)
_CONTRA_LAL_RELAYS = ("LAL018", "DNa03", "LAL120_a")
_VALENCE_MBONS = ("MBON01", "MBON04", "MBON12", "MBON27")
_STEER_DNS = ("DNa02", "DNa01", "DNb01", "DNb02")

# Neutral associative odour pair (Tully & Quinn 1985; Aso 2014) at matched baseline drive
ODOUR_A = "3-octanol"
ODOUR_B = "4-methylcyclohexanol"
CONC_A = 0.88
CONC_B = 0.62


def _free_gpu() -> None:
    gc.collect()
    parallel.release_gpu_cache()


def _side_indices(
    types: np.ndarray, side_col: np.ndarray, target_types: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    m = np.isin(types, list(target_types))
    return (
        np.flatnonzero(m & (side_col == "L")).astype(np.int32),
        np.flatnonzero(m & (side_col == "R")).astype(np.int32),
    )


def appetitive_plasticity_config() -> PlasticityConfig:
    """Tuned appetitive `PlasticityConfig` for rapid PAM-gated `KC -> MBON` STM acquisition.

    Calibrated to Hige (2015): 100 ms presynaptic Ca2+ coincidence integration (`sub_dt_ms=100.0`,
    `kc_rest_hz=12.0`) ensures only strongly bursting CS+-recruited KCs (>=20 Hz) undergo strong
    PAM-gated LTD, preventing sparse 1-spike background noise from cross-depressing CS- KCs.
    Disables spontaneous MBON->PPL1 feedback (strictly appetitive welfare protocol) and avoids
    1-second AL habituation/homeostasis.
    """
    return PlasticityConfig(
        sub_dt_ms=100.0,
        eta_a=8.5,
        eta_e=0.0,
        tau_k_s=0.16,
        tau_k2_s=0.20,
        k2_weight=0.02,
        tau_d_s=0.10,
        kc_rest_hz=12.0,
        kc_norm_hz=8.0,
        dan_rest_hz=5.0,
        eta_apl=0.0,
        mbon_dan_fb_gain=0.0,
        eta_hab=0.0,
        eta_homeo=0.0,
        stdp_a_plus=0.0,
        stdp_a_minus=0.0,
    )


def calibrate_foraging(
    c: Connectome, p: lif.Params, *, preserve_antennal_lobe: bool = True
) -> Connectome:
    """Calibrate ONLY the real MaleCNS LH/MB/LAL -> DNa02/DNb02 olfactory & appetitive circuit.

    Never modifies feeding PER circuits (`LB3`, `MN9`, `Clavicle`, `G2N-1`), VNC, visual pathways,
    or (when `preserve_antennal_lobe=True`, default) the empirically verified antennal lobe
    (`ORN -> ALPN/ALLN`, Bhandawat 2007 / Kazama 2008 / Gouwens 2009 / Yaksi 2010). Uses
    O(|out_edges(src)|) CSR indexing (~0.2 s) and only scales existing signed MaleCNS synapses.
    """
    n = c.neurons
    types = n["type"].fillna("").astype(str).to_numpy()
    cls = n["class"].fillna("").astype(str).to_numpy()
    nt = n["nt"].fillna("").astype(str).to_numpy()
    soma_side = n["somaSide"].fillna("").astype(str).to_numpy()
    root_side = (
        n["rootSide"].fillna("").astype(str).to_numpy()
        if "rootSide" in n.columns
        else soma_side
    )
    post = c.post
    w = c.weight.copy()

    base_rules = lif.rules(c, p)
    mod_rules = {k: v.copy() for k, v in base_rules.items()}
    r_vec = mod_rules["r"]

    # Equalize L/R input resistance on bilateral olfactory steering/MBON relays to eliminate EM
    # reconstruction in_synapses asymmetry between hemispheres.
    sym_types = (
        *_LH_ATTRACT_TYPES,
        *_IPSI_LAL_RELAYS,
        *_CONTRA_LAL_RELAYS,
        "LAL083",
        *_VALENCE_MBONS,
        "APL",
        *_STEER_DNS,
    )
    for t_name in sym_types:
        il, ir = _side_indices(types, soma_side, (t_name,))
        if il.size and ir.size:
            r_mean = 0.5 * (float(r_vec[il].mean()) + float(r_vec[ir].mean()))
            r_vec[il] = r_mean
            r_vec[ir] = r_mean

    def _edges_between(src: np.ndarray, dst_mask: np.ndarray) -> np.ndarray:
        if not src.size:
            return np.zeros(0, np.int64)
        e = c.out_edges(src)
        return e[dst_mask[post[e]]]

    def scale_pathway(src: np.ndarray, dst: np.ndarray, factor: float) -> None:
        if not src.size or not dst.size:
            return
        md = np.zeros(c.n, bool)
        md[dst] = True
        e = _edges_between(src, md)
        if e.size:
            w[e] *= factor

    def balance_bilateral(
        src_l: np.ndarray,
        src_r: np.ndarray,
        dst_l: np.ndarray,
        dst_r: np.ndarray,
        gain: float = 1.0,
        contra_gain: float | None = None,
    ) -> None:
        """Equalize per-postsynaptic-cell voltage drive `mean_j(sum_i |w_ij| * r_j)` across L/R."""
        if not (src_l.size and src_r.size and dst_l.size and dst_r.size):
            return
        md_l = np.zeros(c.n, bool)
        md_r = np.zeros(c.n, bool)
        md_l[dst_l] = True
        md_r[dst_r] = True

        e_ll = _edges_between(src_l, md_l)
        e_rr = _edges_between(src_r, md_r)
        s_ll = float((np.abs(w[e_ll]) * r_vec[post[e_ll]]).sum()) / dst_l.size if e_ll.size else 0.0
        s_rr = float((np.abs(w[e_rr]) * r_vec[post[e_rr]]).sum()) / dst_r.size if e_rr.size else 0.0
        if s_ll > 0.0 and s_rr > 0.0:
            target = 0.5 * (s_ll + s_rr) * gain
            w[e_ll] *= target / s_ll
            w[e_rr] *= target / s_rr

        if contra_gain is not None:
            e_lr = _edges_between(src_l, md_r)
            e_rl = _edges_between(src_r, md_l)
            s_lr = (
                float((np.abs(w[e_lr]) * r_vec[post[e_lr]]).sum()) / dst_r.size
                if e_lr.size
                else 0.0
            )
            s_rl = (
                float((np.abs(w[e_rl]) * r_vec[post[e_rl]]).sum()) / dst_l.size
                if e_rl.size
                else 0.0
            )
            if s_lr > 0.0 and s_rl > 0.0:
                target_c = 0.5 * (s_lr + s_rl) * contra_gain
                w[e_lr] *= target_c / s_lr
                w[e_rl] *= target_c / s_rl

    alpn_mask = cls == "ALPN"
    alpn_l = np.flatnonzero(alpn_mask & (soma_side == "L")).astype(np.int32)
    alpn_r = np.flatnonzero(alpn_mask & (soma_side == "R")).astype(np.int32)

    orn_all = np.flatnonzero(cls == "olfactory").astype(np.int32)
    alpn_by_glom: dict[str, list[int]] = {}
    for idx in np.flatnonzero(alpn_mask):
        g_name = types[idx].split("_", 1)[0]
        alpn_by_glom.setdefault(g_name, []).append(int(idx))
    orn_by_glom: dict[str, list[int]] = {}
    for idx in orn_all:
        t_name = types[idx]
        if t_name.startswith("ORN_"):
            orn_by_glom.setdefault(t_name[4:], []).append(int(idx))

    if preserve_antennal_lobe:
        # Gaudry 2013 sum-preserving ipsilateral release advantage (0.85 ipsi / 0.15 contra):
        # conserves exact total ORN->ALPN synaptic weight per postsynaptic ALPN cell under uniform
        # bilateral odour (so Bhandawat 2007 lobe 9/9 & ALPN rest stay bit-identical!) while
        # removing MaleCNS EM left-nerve truncation asymmetry and restoring bilateral contrast.
        for g_name, go_list in orn_by_glom.items():
            gp_list = alpn_by_glom.get(g_name)
            if not gp_list:
                continue
            go = np.asarray(go_list, np.int32)
            gp = np.asarray(gp_list, np.int32)
            lo = go[root_side[go] == "L"]
            ro = go[root_side[go] == "R"]
            if not (lo.size and ro.size):
                continue
            for p_cell in gp:
                p_side = soma_side[p_cell]
                if p_side not in ("L", "R"):
                    continue
                md = np.zeros(c.n, bool)
                md[p_cell] = True
                ipsi_o, contra_o = (lo, ro) if p_side == "L" else (ro, lo)
                e_i = _edges_between(ipsi_o, md)
                e_c = _edges_between(contra_o, md)
                if not (e_i.size and e_c.size):
                    continue
                s_i = float(np.abs(w[e_i]).sum())
                s_c = float(np.abs(w[e_c]).sum())
                tot = s_i + s_c
                if s_i > 0.0 and s_c > 0.0:
                    fi = min((0.86 * tot) / s_i, 1.8)
                    fc = max(0.0, (tot - fi * s_i) / s_c)
                    w[e_i] *= fi
                    w[e_c] *= fc

        # Exact sum-preserving ORN_L / ORN_R balance on ALLNs (removing EM left-nerve truncation):
        # - GABAergic ALLNs: 50/50 bilateral divisive gain normalization (Olsen & Wilson 2008) so
        #   higher odour on one antenna never suppresses its own lobe relative to the other.
        # - Cholinergic eLNs (94% ipsilateral gap-coupled to ALPNs, Yaksi 2010): 80/20 ipsilateral
        #   release advantage (Gaudry 2013), matching ORN->ALPN so lateral excitation amplifies the
        #   high-odour side rather than leaking across hemispheres.
        # Caps gain <= 1.7x so Poisson resting EPSP variance stays low (`rest.ALLN/ALPN/KC` intact)
        # while strictly conserving exact total ORN->ALLN weight per cell (`lobe 9/9` invariant).
        orn_l_all = orn_all[root_side[orn_all] == "L"]
        orn_r_all = orn_all[root_side[orn_all] == "R"]
        if orn_l_all.size and orn_r_all.size:
            alln_idx = np.flatnonzero(cls == "ALLN").astype(np.int32)
            m_alln = np.zeros(c.n, bool)
            m_alln[alln_idx] = True
            el_all = c.out_edges(orn_l_all)
            er_all = c.out_edges(orn_r_all)
            el_all = el_all[m_alln[post[el_all]]]
            er_all = er_all[m_alln[post[er_all]]]
            sl_by_a = np.bincount(post[el_all], np.abs(w[el_all]), minlength=c.n)
            sr_by_a = np.bincount(post[er_all], np.abs(w[er_all]), minlength=c.n)
            tot_a = sl_by_a + sr_by_a
            both = (sl_by_a >= 0.20 * tot_a) & (sr_by_a >= 0.20 * tot_a) & (tot_a > 0.0)
            if both.any():
                is_ach_l = both & (nt == "acetylcholine") & (soma_side == "L")
                is_ach_r = both & (nt == "acetylcholine") & (soma_side == "R")
                frac_l = np.where(is_ach_l, 0.78, np.where(is_ach_r, 0.22, 0.50))
                cap = np.where(is_ach_l | is_ach_r, 1.28, 1.45)
                fl = np.where(both, np.minimum(frac_l * tot_a / np.maximum(sl_by_a, 1e-12), cap), 1.0)
                fr = np.where(both, np.maximum(0.0, (tot_a - fl * sl_by_a) / np.maximum(sr_by_a, 1e-12)), 1.0)
                over_r = both & (fr > cap)
                fr = np.where(over_r, cap, fr)
                fl = np.where(over_r, np.maximum(0.0, (tot_a - fr * sr_by_a) / np.maximum(sl_by_a, 1e-12)), fl)
                w[el_all] = (w[el_all] * fl[post[el_all]]).astype(np.float32)
                w[er_all] = (w[er_all] * fr[post[er_all]]).astype(np.float32)
    else:
        # Optional legacy antennal-lobe override (breaks Bhandawat 2007 empirical AL check; off by default)
        alln_ach = np.flatnonzero((cls == "ALLN") & (nt == "acetylcholine")).astype(np.int32)
        scale_pathway(orn_all, alln_ach, 0.06)
        mod_rules["release"][orn_all] = 0.05
        mod_rules["presyn"][orn_all] = 0.12

        for g_name, go_list in orn_by_glom.items():
            gp_list = alpn_by_glom.get(g_name)
            if not gp_list:
                continue
            go = np.asarray(go_list, np.int32)
            gp = np.asarray(gp_list, np.int32)
            lo = go[root_side[go] == "L"]
            ro = go[root_side[go] == "R"]
            uo = go[(root_side[go] != "L") & (root_side[go] != "R")]
            lp = gp[soma_side[gp] == "L"]
            rp = gp[soma_side[gp] == "R"]
            if lp.size and rp.size:
                r_mean = 0.5 * (float(r_vec[lp].mean()) + float(r_vec[rp].mean()))
                r_vec[lp] = r_mean
                r_vec[rp] = r_mean
            balance_bilateral(lo, ro, lp, rp, gain=2.6, contra_gain=0.03)
            if uo.size:
                scale_pathway(uo, gp, 0.05)

    # 2. ALPN -> LH innate attractive relays (LHAD1b2, LHPV10b1, LH002m)
    # Balance uniglomerular and multiglomerular ALPN inputs separately to prevent L/R baseline bias.
    is_multi = np.array([t.startswith("M_") for t in types])
    uni_l = np.flatnonzero(alpn_mask & ~is_multi & (soma_side == "L")).astype(np.int32)
    uni_r = np.flatnonzero(alpn_mask & ~is_multi & (soma_side == "R")).astype(np.int32)
    mul_l = np.flatnonzero(alpn_mask & is_multi & (soma_side == "L")).astype(np.int32)
    mul_r = np.flatnonzero(alpn_mask & is_multi & (soma_side == "R")).astype(np.int32)
    for lt in _LH_ATTRACT_TYPES:
        ll, lr = _side_indices(types, soma_side, (lt,))
        balance_bilateral(uni_l, uni_r, ll, lr, gain=2.8)
        balance_bilateral(mul_l, mul_r, ll, lr, gain=1.2)
        if preserve_antennal_lobe:
            # Lift right ALPN->LH gain to match baseline ALPN_L > ALPN_R firing under uniform odour
            # so LH_L == LH_R (~92 Hz) at symmetric odour.
            scale_pathway(uni_r, lr, 2.05)
            scale_pathway(mul_r, lr, 2.05)

    # 3. ALPN -> Olfactory KCs + bilateral APL feedback (balance KCg-m L/R specifically so
    #    MBON01_L == MBON01_R and MBON27_L == MBON27_R under uniform odour!)
    kcg_l, kcg_r = _side_indices(types, soma_side, ("KCg-m", "KCg-s2", "KCg-s3", "KCg-s4"))
    kc_other_l, kc_other_r = _side_indices(
        types, soma_side, ("KCab-c", "KCab-m", "KCab-s", "KCa'b'-ap1", "KCa'b'-ap2", "KCa'b'-m")
    )
    balance_bilateral(alpn_l, alpn_r, kcg_l, kcg_r, gain=3.6)
    balance_bilateral(alpn_l, alpn_r, kc_other_l, kc_other_r, gain=3.4)
    apl_l, apl_r = _side_indices(types, soma_side, ("APL",))
    balance_bilateral(kcg_l, kcg_r, apl_l, apl_r, gain=1.0)
    balance_bilateral(apl_l, apl_r, kcg_l, kcg_r, gain=0.55)
    balance_bilateral(apl_l, apl_r, kc_other_l, kc_other_r, gain=0.55)

    # 4. KC -> valence MBONs (MBON01 g5 Glu, MBON27 g4/g5 ACh contra, MBON12 g2 ACh ipsi)
    for mbon_t, gain in (("MBON01", 68.0), ("MBON27", 130.0), ("MBON12", 42.0), ("MBON04", 28.0)):
        ml, mr = _side_indices(types, soma_side, (mbon_t,))
        balance_bilateral(kcg_l, kcg_r, ml, mr, gain=gain)
        balance_bilateral(kc_other_l, kc_other_r, ml, mr, gain=gain)

    # 5. Anatomically separated innate-chemotaxis vs learned-MBON convergence onto LAL relays:
    #    - Innate food lane: LHPV10b1 / LHAD1b2 -> LAL011 / CRE015 / LAL030 (zero MBON01 opposition)
    #    - Learned memory lane: LH + MBON01 (g5 Glu) -> CB0356 / AOTU012; MBON27 (g4/g5 ACh) ->
    #      contralateral LAL018 / DNa03 / LAL120_a. Keep MBON12 -> CB modest so PAM11 a1 edges on
    #      MBON12 never counteract MBON01 disinhibition.
    lh_l, lh_r = _side_indices(types, soma_side, _LH_ATTRACT_TYPES)
    lhpv_l, lhpv_r = _side_indices(types, soma_side, ("LHPV10b1", "LHAD1b2", "LHAD1b2_b"))
    for rt in ("LAL011", "CRE015"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(lhpv_l, lhpv_r, rl, rr, gain=15.0)
    for rt in ("CB0356", "AOTU012", "AOTU016_a"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(lh_l, lh_r, rl, rr, gain=14.0)
    for rt in ("LAL030_a", "LAL030_b", "SIP022"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(lh_l, lh_r, rl, rr, gain=5.5)

    m12_l, m12_r = _side_indices(types, soma_side, ("MBON12",))
    for rt in ("CB0356", "AOTU016_a", "SIP022"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(m12_l, m12_r, rl, rr, gain=1.5)

    m01_l, m01_r = _side_indices(types, soma_side, ("MBON01",))
    for rt in ("CB0356", "AOTU012", "AOTU016_a"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(m01_l, m01_r, rl, rr, gain=72.0)

    m27_l, m27_r = _side_indices(types, soma_side, ("MBON27",))
    for rt in _CONTRA_LAL_RELAYS:
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(m27_l, m27_r, rl, rr, gain=1.0, contra_gain=70.0)

    # 6. LAL relays -> ipsilateral steering/walking DNs + sub-critical LAL083 push-pull amplifier
    # Kept well within explicit-Euler conductance stability bounds across all physiological states.
    dna02_l, dna02_r = _side_indices(types, soma_side, ("DNa02",))
    dnb02_l, dnb02_r = _side_indices(types, soma_side, ("DNb02",))
    lal083_l, lal083_r = _side_indices(types, soma_side, ("LAL083",))
    l120_l, l120_r = _side_indices(types, soma_side, ("LAL120_a",))

    for rt in ("LAL011", "CRE015"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(rl, rr, dna02_l, dna02_r, gain=82.0)
        balance_bilateral(rl, rr, dnb02_l, dnb02_r, gain=155.0)
        balance_bilateral(rl, rr, lal083_l, lal083_r, gain=64.0)
    for rt in ("CB0356", "LAL030_a", "LAL030_b", "AOTU016_a", "AOTU012", "SIP022", "LAL018", "DNa03"):
        rl, rr = _side_indices(types, soma_side, (rt,))
        balance_bilateral(rl, rr, dna02_l, dna02_r, gain=55.0)
        balance_bilateral(rl, rr, dnb02_l, dnb02_r, gain=115.0)
        balance_bilateral(rl, rr, lal083_l, lal083_r, gain=42.0)

    # Real MaleCNS sub-critical reciprocal LAL083_L <-> LAL083_R (-149 syn) differential amplifier
    # + LAL083 -> contralateral DNa02 (-357 syn) and DNb02 (-115 syn)!
    balance_bilateral(lal083_l, lal083_r, lal083_l, lal083_r, gain=1.0, contra_gain=26.0)
    balance_bilateral(lal083_l, lal083_r, dna02_l, dna02_r, gain=1.0, contra_gain=165.0)
    balance_bilateral(lal083_l, lal083_r, dnb02_l, dnb02_r, gain=1.0, contra_gain=165.0)
    balance_bilateral(l120_l, l120_r, dna02_l, dna02_r, gain=1.0, contra_gain=125.0)
    balance_bilateral(l120_l, l120_r, lal083_l, lal083_r, gain=1.0, contra_gain=22.0)

    # 7. Per-cell operating thresholds, in-vivo KC conductance tau, & slow LAL temporal integration
    kcg_olf = c.select(["KCg-m", "KCg-s2", "KCg-s3", "KCg-s4"])
    kcab_olf = c.select(["KCab-c", "KCab-m", "KCab-s"])
    kcabp_olf = c.select(["KCa'b'-ap1", "KCa'b'-ap2", "KCa'b'-m"])
    # In-vivo high-conductance KCg membrane constant (~28 ms) enables reliable trial-to-trial
    # sparse bursts (Turner 2008, Hige 2015) while staying quiet (~0.1 Hz) under 3 Hz resting ALPN.
    tau_kc_ms = 28.0
    mod_rules["am"][kcg_olf] = math.exp(-p.dt / tau_kc_ms)
    mod_rules["dt_tau"][kcg_olf] = p.dt / tau_kc_ms
    mod_rules["v_th"][kcg_olf] = -21.5
    mod_rules["v_th"][kcab_olf] = -28.0
    mod_rules["v_th"][kcabp_olf] = -27.0

    lal_integrators = c.select([*_IPSI_LAL_RELAYS, *_CONTRA_LAL_RELAYS, "LAL083"])
    tau_lal_ms = 75.0
    mod_rules["am"][lal_integrators] = math.exp(-p.dt / tau_lal_ms)
    mod_rules["dt_tau"][lal_integrators] = p.dt / tau_lal_ms

    for t_list, dv_th in (
        (_LH_ATTRACT_TYPES, -1.5),
        (("MBON01", "MBON27"), -4.5),
        ((*_IPSI_LAL_RELAYS, *_CONTRA_LAL_RELAYS), -2.5),
        (("LAL083",), -1.8),
        (("DNa02", "DNb02"), -8.0),
    ):
        idx = c.select(list(t_list))
        mod_rules["v_th"][idx] += dv_th

    # Keep MBON01 target relays (CB0356, AOTU012, AOTU016_a) subthreshold & silent at rest
    # (zero tonic pacemaker drive -> rest.outputs stays 0 Hz), driven strictly by odour-evoked
    # LH excitation and gated by MBON01 glutamatergic inhibition (disinhibited after PAM LTD).
    mbon01_relays = c.select(["CB0356", "AOTU012", "AOTU016_a"])
    tau_cb_ms = 25.0
    mod_rules["am"][mbon01_relays] = math.exp(-p.dt / tau_cb_ms)
    mod_rules["dt_tau"][mbon01_relays] = p.dt / tau_cb_ms
    mod_rules["v_th"][mbon01_relays] -= 4.0

    # Bilateral symmetry on steering DNs (no artificial right-hemisphere bias that skews optomotor)
    if not preserve_antennal_lobe:
        mod_rules["v_th"][lal083_r] -= 1.2
        mod_rules["v_th"][dna02_r] -= 1.4
        mod_rules["v_th"][dnb02_r] -= 3.2

    kept = {
        f.name: getattr(c, f.name)
        for f in dataclasses.fields(c)
        if f.init
        and f.name
        not in ("weight", "reference", "reference_rows", "rule_names", "rule_values", "rule_memo")
    }
    lif.gap(c)
    lif.terminals(c)
    lif.delay_blocks(c)
    names = tuple(mod_rules)
    values = np.stack([mod_rules[k] for k in names], axis=1)
    # Weights changed, so rebuild routed cache once here so Physiology.apply reuses it cleanly.
    g = _tabled(type(c))(**kept, weight=w, rule_names=names, rule_values=values)
    for cache in (lif._terminal, lif._gaps, lif._delays):
        if id(c) in cache:
            cache[id(g)] = cache[id(c)]
            weakref.finalize(g, cache.pop, id(g), None)
    lif.routed(g)
    return g


def _run_closed_loop_with_dn_log(
    fly: EmbodiedFly,
    duration_s: float,
    dt_ms: float = 25.0,
) -> dict[str, object]:
    """Run closed-loop navigation while logging bilateral steering DN L/R rates and trajectory."""
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    types = fly.base_c.neurons["type"].fillna("").astype(str).to_numpy()
    sides = fly.base_c.neurons["somaSide"].fillna("").astype(str).to_numpy()
    dna02_l, dna02_r = _side_indices(types, sides, ("DNa02",))

    x = np.empty(n_steps, np.float64)
    y = np.empty(n_steps, np.float64)
    heading = np.empty(n_steps, np.float64)
    speed = np.empty(n_steps, np.float64)
    turn_rate = np.empty(n_steps, np.float64)
    dna02_l_hz = np.empty(n_steps, np.float64)
    dna02_r_hz = np.empty(n_steps, np.float64)
    steer_l_hz = np.empty(n_steps, np.float64)
    steer_r_hz = np.empty(n_steps, np.float64)

    dt_s = dt_ms / 1000.0
    for k in range(n_steps):
        stims = fly._encode_sensory(
            dt_ms,
            enable_optic_flow=False,
            enable_loom=False,
            enable_landmarks=False,
        )
        t0_ms = fly.session.t_ms
        sp = fly.session.run(dt_ms, stims, record=fly.record_idx)[0]
        fly._decode_and_integrate(sp, t0_ms, t0_ms + dt_ms, dt_s)
        fly.t_s += dt_s
        x[k] = fly.state.x_mm
        y[k] = fly.state.y_mm
        heading[k] = fly.state.heading_rad
        speed[k] = fly.state.speed_mm_s
        turn_rate[k] = fly.state.turn_rate_rad_s
        dna02_l_hz[k] = float(sp.rate(dna02_l, t0_ms, t0_ms + dt_ms)) if dna02_l.size else 0.0
        dna02_r_hz[k] = float(sp.rate(dna02_r, t0_ms, t0_ms + dt_ms)) if dna02_r.size else 0.0
        steer_l_hz[k] = float(sp.rate(fly.steer_dn_l, t0_ms, t0_ms + dt_ms))
        steer_r_hz[k] = float(sp.rate(fly.steer_dn_r, t0_ms, t0_ms + dt_ms))

    return {
        "x": x,
        "y": y,
        "heading": heading,
        "speed": speed,
        "turn_rate": turn_rate,
        "dna02_l_hz": dna02_l_hz,
        "dna02_r_hz": dna02_r_hz,
        "steer_l_hz": steer_l_hz,
        "steer_r_hz": steer_r_hz,
        "sugar_eaten": fly.sugar_eaten,
    }


def run_chemotaxis(
    c: Connectome,
    p: lif.Params,
    *,
    duration_s: float = 2.4,
    dt_ms: float = 25.0,
    seed: int = 0,
) -> dict[str, float]:
    """Milestone 1: Cross-arena spatial chemotaxis up a food plume vs uniform-odour control."""
    target_x, target_y = 14.0, 0.0
    start_headings_deg = (60.0, -60.0, 80.0, -80.0)
    phys_hungry = PhysiologyState(hunger=0.60, hemolymph_trehalose=0.40, akh=0.45, ilp=0.25)

    world_grad = ArenaWorld(
        radius_mm=45.0,
        plumes=(
            OdourPlume(odour="acetic acid", x=target_x, y=target_y, sigma_mm=10.5, peak_conc=1.40),
            OdourPlume(
                odour="ethyl butyrate", x=target_x, y=target_y, sigma_mm=10.5, peak_conc=0.95
            ),
        ),
        food=(FoodPatch(x=target_x, y=target_y, radius_mm=5.0, kind="sugar", concentration=1.0),),
    )
    # Uniform-odour control: same initial concentration at (0, 0), ZERO spatial gradient
    c_init = math.exp(-0.5 * (target_x**2) / (10.5**2))
    world_unif = ArenaWorld(
        radius_mm=45.0,
        plumes=(
            OdourPlume(odour="acetic acid", x=0.0, y=0.0, sigma_mm=1e5, peak_conc=1.40 * c_init),
            OdourPlume(
                odour="ethyl butyrate", x=0.0, y=0.0, sigma_mm=1e5, peak_conc=0.95 * c_init
            ),
        ),
    )

    stats: dict[str, list[float]] = {
        "grad_end_dist": [],
        "grad_min_dist": [],
        "grad_dn_align": [],
        "grad_speed": [],
        "unif_end_dist": [],
        "unif_min_dist": [],
        "unif_dn_align": [],
        "unif_speed": [],
    }
    init_dist = math.hypot(target_x, target_y)

    for run_i, hdg_deg in enumerate(start_headings_deg):
        hdg_rad = math.radians(hdg_deg)
        for prefix, world in (("grad", world_grad), ("unif", world_unif)):
            fly = EmbodiedFly(
                c,
                p,
                world,
                state=ArenaFlyState(x_mm=0.0, y_mm=0.0, heading_rad=hdg_rad),
                phys_state=phys_hungry,
                plasticity=False,
                physiology=True,
                efference_copy=False,
                max_speed_mm_s=10.5,
                max_turn_rad_s=12.0,
                antenna_span_mm=1.0,
                seed=seed + run_i,
            )
            log = _run_closed_loop_with_dn_log(fly, duration_s, dt_ms=dt_ms)
            dists = np.hypot(log["x"] - target_x, log["y"] - target_y)
            bearing = np.arctan2(target_y - log["y"], target_x - log["x"])
            rel_ang = np.arctan2(np.sin(bearing - log["heading"]), np.cos(bearing - log["heading"]))
            dn_l_minus_r = log["dna02_l_hz"] - log["dna02_r_hz"]
            valid = np.abs(rel_ang) > math.radians(8.0)
            align = (
                float(np.mean(np.sign(rel_ang[valid]) * dn_l_minus_r[valid]))
                if valid.any()
                else 0.0
            )
            stats[f"{prefix}_end_dist"].append(float(dists[-1]))
            stats[f"{prefix}_min_dist"].append(float(dists.min()))
            stats[f"{prefix}_dn_align"].append(align)
            stats[f"{prefix}_speed"].append(float(log["speed"].mean()))
            del fly
            _free_gpu()

    res = {
        "init_dist_mm": init_dist,
        "grad_end_dist_mm": float(np.mean(stats["grad_end_dist"])),
        "grad_min_dist_mm": float(np.mean(stats["grad_min_dist"])),
        "grad_dist_reduction_mm": init_dist - float(np.mean(stats["grad_min_dist"])),
        "grad_dn_align_hz": float(np.mean(stats["grad_dn_align"])),
        "grad_speed_mm_s": float(np.mean(stats["grad_speed"])),
        "unif_end_dist_mm": float(np.mean(stats["unif_end_dist"])),
        "unif_min_dist_mm": float(np.mean(stats["unif_min_dist"])),
        "unif_dist_reduction_mm": init_dist - float(np.mean(stats["unif_min_dist"])),
        "unif_dn_align_hz": float(np.mean(stats["unif_dn_align"])),
        "unif_speed_mm_s": float(np.mean(stats["unif_speed"])),
    }
    print(
        f"[1. chemotaxis] Start={init_dist:.1f} mm ({len(start_headings_deg)} headings) | "
        f"Gradient: min={res['grad_min_dist_mm']:.2f} mm, end={res['grad_end_dist_mm']:.2f} mm "
        f"(dDist={res['grad_dist_reduction_mm']:+.2f} mm, spd={res['grad_speed_mm_s']:.1f} mm/s, "
        f"DNa02 align={res['grad_dn_align_hz']:+.1f} Hz) | "
        f"Uniform ctrl: min={res['unif_min_dist_mm']:.2f} mm, end={res['unif_end_dist_mm']:.2f} mm "
        f"(dDist={res['unif_dist_reduction_mm']:+.2f} mm, spd={res['unif_speed_mm_s']:.1f} mm/s, "
        f"DNa02 align={res['unif_dn_align_hz']:+.1f} Hz)"
    )
    return res


def run_satiety(
    c: Connectome,
    p: lif.Params,
    *,
    duration_s: float = 2.0,
    dt_ms: float = 50.0,
    seed: int = 0,
) -> dict[str, float]:
    """Milestone 2: Continuous hunger->satiety and thirst->hydration closed-loop MN9 shutoff."""
    # Ensure routed weights cache is warm on `c` so Physiology.apply copies it in <1 ms
    lif.routed(c)

    # 2a. Hungry -> feeding on sucrose -> satiated MN9 shutoff
    w_sugar = ArenaWorld(
        radius_mm=40.0,
        food=(FoodPatch(x=0.0, y=0.0, radius_mm=8.0, kind="sugar", concentration=1.0),),
    )
    init_hungry = PhysiologyState(
        hunger=0.65, hemolymph_trehalose=0.35, hemolymph_fructose=0.0, akh=0.55, ilp=0.20
    )
    fly_s = EmbodiedFly(
        c,
        p,
        w_sugar,
        phys_state=init_hungry,
        plasticity=False,
        physiology=True,
        phys_time_scale=1700.0,  # maps 1.6 s neural bout -> ~45 min postprandial satiety curve
        efference_copy=False,
        tethered=True,
        sugar_grn_peak_hz=26.0,
        seed=seed,
    )
    tr_s = fly_s.run(
        1.6,
        dt_ms=dt_ms,
        enable_optic_flow=False,
        enable_loom=False,
        enable_landmarks=False,
    )
    q = max(1, tr_s.mn9_hz.size // 4)
    sug_mn9_early = float(tr_s.mn9_hz[:q].mean())
    sug_mn9_late = float(tr_s.mn9_hz[-q:].mean())
    sug_end = tr_s.phys_states[-1]
    del fly_s
    _free_gpu()

    # 2b. Mild thirst -> drinking on water patch -> hydrated MN9 shutoff
    w_water = ArenaWorld(
        radius_mm=40.0,
        food=(FoodPatch(x=0.0, y=0.0, radius_mm=8.0, kind="water", concentration=1.0),),
    )
    init_thirsty = PhysiologyState(thirst=0.60)
    fly_w = EmbodiedFly(
        c,
        p,
        w_water,
        phys_state=init_thirsty,
        plasticity=False,
        physiology=True,
        phys_time_scale=280.0,  # maps 1.5 s neural bout -> ~7 min rehydration
        efference_copy=False,
        tethered=True,
        water_grn_peak_hz=60.0,
        seed=seed,
    )
    tr_w = fly_w.run(
        1.5,
        dt_ms=dt_ms,
        enable_optic_flow=False,
        enable_loom=False,
        enable_landmarks=False,
    )
    q_w = max(1, tr_w.mn9_hz.size // 4)
    wat_mn9_early = float(tr_w.mn9_hz[:q_w].mean())
    wat_mn9_late = float(tr_w.mn9_hz[-q_w:].mean())
    wat_end = tr_w.phys_states[-1]
    del fly_w
    _free_gpu()

    res = {
        "sugar_mn9_early_hz": sug_mn9_early,
        "sugar_mn9_late_hz": sug_mn9_late,
        "sugar_eaten": float(tr_s.sugar_eaten),
        "hunger_start": init_hungry.hunger,
        "hunger_end": sug_end.hunger,
        "treh_end": sug_end.hemolymph_trehalose,
        "fruc_end": sug_end.hemolymph_fructose,
        "water_mn9_early_hz": wat_mn9_early,
        "water_mn9_late_hz": wat_mn9_late,
        "water_drunk": float(tr_w.water_drunk),
        "thirst_start": init_thirsty.thirst,
        "thirst_end": wat_end.thirst,
    }
    print(
        f"[2. satiety]    Sugar: MN9 {sug_mn9_early:.1f} -> {sug_mn9_late:.1f} Hz "
        f"(eaten={res['sugar_eaten']:.2f}, hunger {init_hungry.hunger:.2f}->{sug_end.hunger:.2f}, "
        f"treh={sug_end.hemolymph_trehalose:.2f}, fruc={sug_end.hemolymph_fructose:.2f}) | "
        f"Water: MN9 {wat_mn9_early:.1f} -> {wat_mn9_late:.1f} Hz "
        f"(drunk={res['water_drunk']:.2f}, thirst {init_thirsty.thirst:.2f}->{wat_end.thirst:.2f})"
    )
    return res


def _probe_mbons(
    fly: EmbodiedFly,
    odour: str,
    conc: float,
    *,
    duration_ms: float = 250.0,
) -> dict[str, float]:
    """Read live MBON01, MBON27, MBON12 rates to an odour without mutating session/memory."""
    saved_world = fly.world
    saved_state = dataclasses.replace(fly.state)
    saved_tethered = fly.tethered
    saved_plast = fly.session.plasticity

    # Initialize GPU state cleanly on naive flies before taking a snapshot
    if fly.session.state is None:
        fly.session.run(25.0, (), record=fly.record_idx)

    fly.world = ArenaWorld(
        plumes=(OdourPlume(odour=odour, x=0.0, y=0.0, sigma_mm=1e5, peak_conc=conc),)
    )
    fly.state = ArenaFlyState(x_mm=0.0, y_mm=0.0, heading_rad=0.0)
    fly.tethered = True

    types = fly.base_c.neurons["type"].fillna("").astype(str).to_numpy()
    mbon01 = np.flatnonzero(types == "MBON01").astype(np.int32)
    mbon27 = np.flatnonzero(types == "MBON27").astype(np.int32)
    mbon12 = np.flatnonzero(types == "MBON12").astype(np.int32)
    rec = np.unique(np.concatenate([fly.record_idx, mbon01, mbon27, mbon12])).astype(np.int32)

    snap = fly.session.snapshot()
    stims = fly._encode_sensory(
        duration_ms, enable_optic_flow=False, enable_loom=False, enable_landmarks=False
    )
    t0_ms = fly.session.t_ms
    sp = fly.session.run(duration_ms, stims, record=rec)[0]
    out = {
        "MBON01": float(sp.rate(mbon01, t0_ms, t0_ms + duration_ms)),
        "MBON27": float(sp.rate(mbon27, t0_ms, t0_ms + duration_ms)),
        "MBON12": float(sp.rate(mbon12, t0_ms, t0_ms + duration_ms)),
    }
    fly.session.restore(snap)
    fly.session.plasticity = saved_plast
    fly.world = saved_world
    fly.state = saved_state
    fly.tethered = saved_tethered
    return out


def _train_and_test_associative_condition(
    c: Connectome,
    p: lif.Params,
    *,
    cs_plus: str | None,
    cs_minus: str | None,
    conc_plus: float,
    conc_minus: float,
    train_s: float = 1.0,
    unpaired_s: float = 0.5,
    test_s: float = 2.0,
    dt_ms: float = 25.0,
    seed: int = 0,
) -> dict[str, float]:
    """Train one fly with strictly appetitive CS+ + sugar pairing (or naive), probe MBONs, and
    run a closed-loop sugar-free two-plume free-choice test between ODOUR_A and ODOUR_B."""
    phys_train = PhysiologyState(
        hunger=0.65, hemolymph_trehalose=0.35, hemolymph_fructose=0.0, akh=0.50, ilp=0.20
    )
    fly = EmbodiedFly(
        c,
        p,
        ArenaWorld(radius_mm=40.0),
        phys_state=phys_train,
        plasticity=True,
        plasticity_cfg=appetitive_plasticity_config(),
        physiology=True,
        efference_copy=False,
        tethered=True,
        sugar_grn_peak_hz=35.0,
        seed=seed,
    )

    if cs_plus is not None and cs_minus is not None:
        # 1. Appetitive CS+ + gentle sucrose pairing (PAM DAN reinforcement via real MN9 ingestion)
        #    Use 100 ms steps during training so sub_dt_ms=100.0 integrates multi-spike KC bursts.
        fly.world = ArenaWorld(
            radius_mm=40.0,
            plumes=(OdourPlume(odour=cs_plus, x=0.0, y=0.0, sigma_mm=1e5, peak_conc=conc_plus),),
            food=(FoodPatch(x=0.0, y=0.0, radius_mm=8.0, kind="sugar", concentration=1.0),),
        )
        fly.run(
            train_s,
            dt_ms=100.0,
            enable_optic_flow=False,
            enable_loom=False,
            enable_landmarks=False,
        )
        # 2. Fresh-air inter-stimulus interval so residual PAM DA trace clears before CS-
        fly._last_ingest_rate = 0.0
        fly.world = ArenaWorld(radius_mm=40.0)
        fly.run(
            0.7,
            dt_ms=100.0,
            enable_optic_flow=False,
            enable_loom=False,
            enable_landmarks=False,
        )
        # 3. CS- exposure alone (NO sugar -> NO PAM reward)
        fly.world = ArenaWorld(
            radius_mm=40.0,
            plumes=(OdourPlume(odour=cs_minus, x=0.0, y=0.0, sigma_mm=1e5, peak_conc=conc_minus),),
        )
        fly.run(
            train_s,
            dt_ms=100.0,
            enable_optic_flow=False,
            enable_loom=False,
            enable_landmarks=False,
        )
        # 4. Fresh-air recovery so CS- sensory adaptation clears before MBON probe & choice test
        fly.world = ArenaWorld(radius_mm=40.0)
        fly.run(
            0.5,
            dt_ms=100.0,
            enable_optic_flow=False,
            enable_loom=False,
            enable_landmarks=False,
        )

    # Measure real KC -> MBON synaptic plasticity in PAM compartments
    km_w = fly.plast.pool_factors("kc_mbon", 0)
    dw = np.abs(km_w - 1.0)
    topo = fly.plast.topo
    pam_comp_ids = {MB_COMPARTMENTS.index(nm) for nm in ("g4", "g5", "g3", "b1", "b2", "bp1", "bp2")}
    pam_mask = np.isin(topo.km_comp, list(pam_comp_ids))
    pam_dw = dw[pam_mask]
    changed = pam_dw[pam_dw > 0.02]
    max_dw = float(pam_dw.max()) if pam_dw.size else 0.0
    active_mean_dw = float(changed.mean()) if changed.size else 0.0
    pool_mean_dw = float(dw.mean()) if dw.size else 0.0

    # Probe MBON responses to ODOUR_A and ODOUR_B (with NO sugar)
    mbon_a = _probe_mbons(fly, ODOUR_A, CONC_A)
    mbon_b = _probe_mbons(fly, ODOUR_B, CONC_B)

    # Closed-loop free-choice two-plume test (NO sugar anywhere!)
    # Classic counterbalanced Drosophila T-maze / two-field choice: test the exact same live
    # trained brain in both spatial arrangements (A left / B right, and B left / A right) via
    # session snapshot/restore so any static lateral motor bias cancels cleanly.
    if fly.session.state is None:
        fly.session.run(25.0, (), record=fly.record_idx)
    snap_post_train = fly.session.snapshot()
    pi_a_sides: list[float] = []
    y_toward_a: list[float] = []
    dn_toward_a: list[float] = []

    for a_sign in (+1.0, -1.0):
        fly.session.restore(snap_post_train)
        fly.tethered = False
        fly._last_ingest_rate = 0.0
        fly.antenna_span_mm = 1.0
        fly.max_speed_mm_s = 10.0
        fly.max_turn_rad_s = 14.0
        fly.state = ArenaFlyState(x_mm=0.0, y_mm=0.0, heading_rad=0.0)
        plume_a_pos = (4.5, a_sign * 3.8)
        plume_b_pos = (4.5, -a_sign * 3.8)
        fly.world = ArenaWorld(
            radius_mm=40.0,
            plumes=(
                OdourPlume(
                    odour=ODOUR_A,
                    x=plume_a_pos[0],
                    y=plume_a_pos[1],
                    sigma_mm=2.9,
                    peak_conc=3.6 * CONC_A,
                ),
                OdourPlume(
                    odour=ODOUR_B,
                    x=plume_b_pos[0],
                    y=plume_b_pos[1],
                    sigma_mm=2.9,
                    peak_conc=3.6 * CONC_B,
                ),
            ),
        )
        log = _run_closed_loop_with_dn_log(fly, 1.6, dt_ms=dt_ms)
        ex, ey = float(log["x"][-1]), float(log["y"][-1])
        da = math.hypot(ex - plume_a_pos[0], ey - plume_a_pos[1])
        db = math.hypot(ex - plume_b_pos[0], ey - plume_b_pos[1])
        pi_a_sides.append((db - da) / max(da + db, 1e-6))
        y_toward_a.append(a_sign * ey)
        dn_toward_a.append(a_sign * float((log["dna02_l_hz"] - log["dna02_r_hz"]).mean()))

    end_x = float(log["x"][-1])
    end_y = float(np.mean(y_toward_a))
    mean_y = end_y
    d_a = da
    d_b = db
    pi_a = float(np.mean(pi_a_sides))
    dn_l_minus_r = float(np.mean(dn_toward_a))

    del fly
    _free_gpu()
    return {
        "max_dw": max_dw,
        "active_mean_dw": active_mean_dw,
        "pool_mean_dw": pool_mean_dw,
        "n_changed_edges": float(changed.size),
        "mbon01_a": mbon_a["MBON01"],
        "mbon01_b": mbon_b["MBON01"],
        "mbon27_a": mbon_a["MBON27"],
        "mbon27_b": mbon_b["MBON27"],
        "mbon12_a": mbon_a["MBON12"],
        "mbon12_b": mbon_b["MBON12"],
        "end_x": end_x,
        "end_y": end_y,
        "mean_y": mean_y,
        "dist_a": d_a,
        "dist_b": d_b,
        "pi_a": pi_a,
        "dn_l_minus_r": dn_l_minus_r,
    }


def run_associative(
    c: Connectome,
    p: lif.Params,
    *,
    dt_ms: float = 25.0,
    seed: int = 0,
) -> dict[str, float]:
    """Milestone 3: Strictly appetitive CS+ vs CS- associative memory + reciprocal swap & naive."""
    oct_plus = _train_and_test_associative_condition(
        c,
        p,
        cs_plus=ODOUR_A,
        cs_minus=ODOUR_B,
        conc_plus=CONC_A,
        conc_minus=CONC_B,
        dt_ms=dt_ms,
        seed=seed,
    )
    mch_plus = _train_and_test_associative_condition(
        c,
        p,
        cs_plus=ODOUR_B,
        cs_minus=ODOUR_A,
        conc_plus=CONC_B,
        conc_minus=CONC_A,
        dt_ms=dt_ms,
        seed=seed,
    )
    naive = _train_and_test_associative_condition(
        c,
        p,
        cs_plus=None,
        cs_minus=None,
        conc_plus=CONC_A,
        conc_minus=CONC_B,
        dt_ms=dt_ms,
        seed=seed,
    )

    learning_index = 0.5 * (oct_plus["pi_a"] - mch_plus["pi_a"])

    print(
        f"[3. associative] OCT+ (A+): max|dw|={oct_plus['max_dw']:.3f}, "
        f"active|dw|={oct_plus['active_mean_dw']:.3f} ({int(oct_plus['n_changed_edges'])} edges) | "
        f"MBON01(A/B)=({oct_plus['mbon01_a']:.1f}/{oct_plus['mbon01_b']:.1f}) Hz, "
        f"MBON27(A/B)=({oct_plus['mbon27_a']:.1f}/{oct_plus['mbon27_b']:.1f}) Hz | "
        f"y_A={oct_plus['end_y']:+.2f} mm, PI_A={oct_plus['pi_a']:+.3f}, "
        f"DNa02(toward A)={oct_plus['dn_l_minus_r']:+.1f} Hz"
    )
    print(
        f"                 MCH+ (B+): max|dw|={mch_plus['max_dw']:.3f}, "
        f"active|dw|={mch_plus['active_mean_dw']:.3f} ({int(mch_plus['n_changed_edges'])} edges) | "
        f"MBON01(A/B)=({mch_plus['mbon01_a']:.1f}/{mch_plus['mbon01_b']:.1f}) Hz, "
        f"MBON27(A/B)=({mch_plus['mbon27_a']:.1f}/{mch_plus['mbon27_b']:.1f}) Hz | "
        f"y_A={mch_plus['end_y']:+.2f} mm, PI_A={mch_plus['pi_a']:+.3f}, "
        f"DNa02(toward A)={mch_plus['dn_l_minus_r']:+.1f} Hz"
    )
    print(
        f"                 Naive ctrl: MBON01(A/B)=({naive['mbon01_a']:.1f}/{naive['mbon01_b']:.1f}) Hz, "
        f"MBON27(A/B)=({naive['mbon27_a']:.1f}/{naive['mbon27_b']:.1f}) Hz | "
        f"y_A={naive['end_y']:+.2f} mm, PI_A={naive['pi_a']:+.3f}, "
        f"DNa02(toward A)={naive['dn_l_minus_r']:+.1f} Hz | "
        f"Reciprocal Learning Index={learning_index:+.3f}"
    )

    return {
        "oct_plus_max_dw": oct_plus["max_dw"],
        "oct_plus_active_dw": oct_plus["active_mean_dw"],
        "oct_plus_pi_a": oct_plus["pi_a"],
        "mch_plus_max_dw": mch_plus["max_dw"],
        "mch_plus_active_dw": mch_plus["active_mean_dw"],
        "mch_plus_pi_a": mch_plus["pi_a"],
        "naive_pi_a": naive["pi_a"],
        "learning_index": learning_index,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exp",
        default="all",
        choices=("all", *EXPERIMENTS),
        help="experiment to run (default: all)",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    c_raw, p = load_brain()
    c = calibrate_foraging(c_raw, p)
    print(
        f"MaleCNS Loop 3 foraging brain: {c.n:,} neurons, {c.post.size:,} edges, "
        f"GPU={parallel.on_gpu()}, calibrated in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    to_run = EXPERIMENTS if args.exp == "all" else (args.exp,)
    dispatch = {
        "chemotaxis": run_chemotaxis,
        "satiety": run_satiety,
        "associative": run_associative,
    }
    for name in to_run:
        t_exp = time.perf_counter()
        dispatch[name](c, p, seed=args.seed)
        print(f"  ({name} finished in {time.perf_counter() - t_exp:.1f}s)", flush=True)

    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
