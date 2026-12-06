"""Single unified MaleCNS brain builder shared by empirical `check --unified` and all embodiments.

Replaces separate per-demo calibration stacks (`calibrate_compass`, `calibrate_foraging`,
`calibrate_vnc`, `apply_transcriptomics`, `expand_compartments`) with one verified brain that:
1. Preserves the empirically validated antennal lobe (Bhandawat 2007 / Kazama 2008 / Gouwens 2009 /
   Yaksi 2010), feeding PER circuit (Shiu 2022/2024), Giant Fiber escape (Ache 2019), and causal
   propagation (Franconville 2018) so `python -m learn2fly.check --unified` passes with 0 problems.
2. Composes CX compass (`EPG`/`Delta7`/`PEN1`/`PFL3 -> DNa02`), olfactory foraging & appetitive
   memory (`LH`/`KC -> MBON -> LAL -> DNa02/DNb02`), VNC locomotion & proprioception (`calibrate_vnc`),
   real MaleCNS stop-to-feed (`Fdg/Rattle -> GNG458/DNge098/GNG103 -> DNg100/DNp09`) and
   stop-to-groom (`aDN1/aDN2/JO-FV -> DNge129/GNG555/CL366/GNG515 -> DNg100/DNp09/DNa02`) mutual
   inhibition, Davie/Ozel scRNA-seq biophysics (preserving recorded families), and 3D EM
   multi-compartment cables (`UNIFIED_MC_FAMILIES`).
"""

from __future__ import annotations

import dataclasses
import weakref
from typing import TYPE_CHECKING

import numpy as np

from learn2fly import model as model_file
from learn2fly.core import compartments, connectome, lif, transcriptomics

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

# Multi-arbor 3D EM cable families expanded in the unified brain (excludes ALPN, which already
# carries Gouwens 2009's 2-compartment cable in model.py, and MN9, which carries @prox=100.0).
UNIFIED_MC_FAMILIES: tuple[str, ...] = (
    "KCg-m",
    "PFN",
    "EPG",
    "PFL3",
    "PEN_b(PEN2)",
    "PEN_a(PEN1)",
    "DNb02",
    "MDN",
    "DNa01",
    "DNa02",
    "DNb01",
    "DNp09",
    "MBON01",
    "MBON27",
)


def _forward_caches(src: Connectome, dst: Connectome, *, include_routed: bool = False) -> None:
    caches = (
        (lif._routed, lif._terminal, lif._gaps, lif._delays)
        if include_routed
        else (lif._terminal, lif._gaps, lif._delays)
    )
    for cache in caches:
        if id(src) in cache:
            cache[id(dst)] = cache[id(src)]
            weakref.finalize(dst, cache.pop, id(dst), None)


def _wire_behavioral_mutual_inhibition(
    c: Connectome,
    raw_weight: np.ndarray | None = None,
) -> Connectome:
    """Calibrate real MaleCNS GABAergic stop-to-feed and stop-to-groom pathways onto walking DNs and VNC.

    Uses ONLY existing signed MaleCNS synapses (zero synthetic edges, zero effect at rest):
      - Brain stop-to-feed:  GNG588(Fdg)/GNG132(Rattle)/LB3 -> GNG458/DNge098/GNG103 -| DNg100/DNp09
      - VNC brake DNs:       Fdg/Rattle/LB3 -> DNg38/DNge101/DNge067/DNge098/DNge146/DNg60/DNg103/DNge051
                             (-15,500 real GABA synapses directly into VNC intrinsic & motor neurons!)
      - Stop-to-groom:       DNg62(aDN1)/DNge078(aDN2)/JO-FV -> DNge129 (-9,653 GABA -> VNC) /
                             GNG555/CL366/GNG515 -| DNg100/DNp09/DNa02 & VNC
    """
    w = c.weight.copy()
    w_src = c.weight if raw_weight is None else raw_weight
    post = c.post
    sup = c.neurons["superclass"].fillna("").astype(str).to_numpy()
    vnc_targets = np.flatnonzero(np.isin(sup, ("vnc_intrinsic", "vnc_motor"))).astype(np.int32)

    def _scale(src_types: list[str], dst_idx: np.ndarray, factor: float, *, from_raw: bool = False) -> None:
        src = c.select(src_types)
        if not src.size or not dst_idx.size:
            return
        md = np.zeros(c.n, bool)
        md[dst_idx] = True
        e = c.out_edges(src)
        hit = e[md[post[e]]]
        if hit.size:
            base = w_src[hit] if from_raw else w[hit]
            w[hit] = (base * np.float32(factor)).astype(np.float32)

    feed_src = ["GNG588", "GNG132", "GNG232", "GNG108", "GNG215", "LB3b", "LB3c", "LB3d"]
    feed_brakes = [
        "GNG458", "DNge098", "GNG103", "VES087", "DNg60",
        "DNg38", "DNge101", "DNge067", "DNge146", "DNg103", "DNge051",
    ]
    groom_src = ["SAD093", "DNg62", "DNge078", "JO-FV", "JO-EV1", "JO-EV3"]
    groom_brakes = ["DNge129", "GNG555", "CL366", "GNG515", "GNG146"]
    feed_walk_dns = c.select(["DNg100", "DNp09"])
    groom_walk_dns = c.select(["DNg100", "DNp09", "DNa02", "DNb02"])

    # Brain-level stop-to-feed & stop-to-groom onto walking DNs
    _scale(feed_src, c.select(feed_brakes), 10.0)
    _scale(feed_brakes, feed_walk_dns, 14.0)
    _scale(groom_src, c.select(groom_brakes), 6.0)
    _scale(groom_brakes, groom_walk_dns, 6.0)

    # VNC-level GABAergic descending brakes (restored from pre-VNC-calibration real MaleCNS edges
    # at the same conductance scale as `calibrate_vnc`'s premotor weights, zero effect at rest!)
    vnc_brake_dns = [
        "DNg38", "DNge101", "DNge067", "DNge098", "DNge146",
        "DNg60", "DNg103", "DNge051", "DNge129",
    ]
    _scale(vnc_brake_dns, vnc_targets, 75.0, from_raw=True)

    lif.gap(c)
    lif.terminals(c)
    lif.delay_blocks(c)
    repl: dict[str, object] = {"weight": w}
    if hasattr(c, "rule_memo"):
        repl["rule_memo"] = {}
    g = dataclasses.replace(c, **repl)
    _forward_caches(c, g, include_routed=False)
    return g


def unify_brain(
    c: Connectome,
    p: lif.Params,
    *,
    with_vnc: bool = True,
    with_flight: bool = True,
    with_transcriptomics: bool = True,
    with_compartments: bool = True,
    spontaneous_walking: bool = False,
    flight_mode: bool = False,
) -> tuple[Connectome, lif.Params, compartments.MultiCompartmentModel | None]:
    """Transform a base `model.py` brain into the single verified unified MaleCNS brain.

    Parameters
    ----------
    with_vnc : bool
        Include VNC locomotion/proprioception calibration (`calibrate_vnc`).
    with_transcriptomics : bool
        Apply Davie 2018 + Ozel 2021 scRNA-seq biophysics to unrecorded cell types
        (`preserve_recorded=True`, leaving direct electrophysiological recordings untouched).
    with_compartments : bool
        Expand multi-arbor neurons in `UNIFIED_MC_FAMILIES` into 3D EM cable compartments.
    spontaneous_walking : bool
        When True (for free-roaming unprompted arena embodiments), adds intrinsic noisy
        slow-adapting excitability on walking-initiation DNs (`DNp09`/`DNg100`) so spontaneous
        walking/pausing bouts emerge without external wake forcing or Python pause coin flips.
        Kept False during quiescent empirical rest checks (`check --unified`).
    """
    from learn2fly.embodiment.compass import calibrate_compass
    from learn2fly.embodiment.flight import calibrate_flight
    from learn2fly.embodiment.foraging import calibrate_foraging
    from learn2fly.embodiment.vnc_locomotion import calibrate_vnc

    g1, p1 = calibrate_compass(c, p)
    g2 = calibrate_foraging(g1, p1, preserve_antennal_lobe=True)

    # Reconcile shared DNa02/DNb02 thresholds & LAL -> DNa02/DNb02 gain between compass, foraging,
    # and 3D EM multi-compartment de-shunting (real DNa02@LAL and DNb02@LAL cables replace 1-comp
    # gain inflation, keeping DNa02/DNb02 and VNC leg MNs completely quiescent at 3 Hz ALPN rest).
    dna02 = g2.select(["DNa02"])
    dnb02 = g2.select(["DNb02"])
    steer_dn = g2.select(["DNa02", "DNb02"])
    lh_attract = g2.select(["LHAD1b2", "LHAD1b2_b", "LHPV10b1", "LH002m"])
    lal_relays = g2.select([
        "LAL011", "CRE015", "LAL030_a", "LAL030_b", "SIP022",
        "CB0356", "AOTU012", "AOTU016_a", "LAL018", "DNa03", "LAL120_a",
    ])
    lal083 = g2.select(["LAL083"])
    shared_lal = g2.select(["LAL018"])
    w = g2.weight.copy()
    if shared_lal.size and dna02.size:
        m_d2 = np.zeros(g2.n, bool)
        m_d2[dna02] = True
        e_lal = g2.out_edges(shared_lal)
        e_shared = e_lal[m_d2[g2.post[e_lal]]]
        if e_shared.size:
            w[e_shared] = (w[e_shared] * np.float32(0.25)).astype(np.float32)
    types_g2 = g2.neurons["type"].fillna("").astype(str).to_numpy()
    sides_g2 = g2.neurons["somaSide"].fillna("").astype(str).to_numpy()
    if with_compartments and steer_dn.size and lal_relays.size:
        # 3D DNa02@LAL and DNb02@LAL compartments naturally lift local R_in ~3-4x
        m_sd = np.zeros(g2.n, bool)
        m_sd[steer_dn] = True
        e_l2d = g2.out_edges(lal_relays)
        hit_sd = e_l2d[m_sd[g2.post[e_l2d]]]
        if hit_sd.size:
            w[hit_sd] = (w[hit_sd] * np.float32(0.25)).astype(np.float32)
        if lal083.size:
            e_83 = g2.out_edges(lal083)
            hit_83 = e_83[m_sd[g2.post[e_83]]]
            if hit_83.size:
                w[hit_83] = (w[hit_83] * np.float32(0.50)).astype(np.float32)

    rv = g2.rule_values.copy()
    rn = list(g2.rule_names)
    if "v_th" in rn:
        ti = rn.index("v_th")
        if dna02.size:
            rv[dna02, ti] += 27.0  # undo compass(-10)+foraging(-8)+3D cable R_in; 0 Hz at rest
        if dnb02.size:
            rv[dnb02, ti] += 10.0  # undo foraging(-8/-11.2); DNb02@LAL quiet at rest
        # Keep DNa02_L/DNb02_L quiet on hungry bare ground & balance LAL083 L/R threshold
        dna02_l = np.flatnonzero((types_g2 == "DNa02") & (sides_g2 == "L"))
        dnb02_l = np.flatnonzero((types_g2 == "DNb02") & (sides_g2 == "L"))
        lal83_r = np.flatnonzero((types_g2 == "LAL083") & (sides_g2 == "R"))
        if dna02_l.size:
            rv[dna02_l, ti] += 1.8
        if dnb02_l.size:
            rv[dnb02_l, ti] += 1.2
        if lal83_r.size:
            rv[lal83_r, ti] -= 3.0
        if lal_relays.size:
            rv[lal_relays, ti] += 6.0  # fire on odour-evoked ALPN (50-150 Hz), quiet at 3 Hz rest
        if lal083.size:
            rv[lal083, ti] += 6.0
        contra_lal = g2.select(["LAL018", "DNa03", "LAL120_a"])
        if contra_lal.size:
            rv[contra_lal, ti] += 14.0  # prevent naive MBON27->LAL018/DNa03 from opposing innate LH
        if lh_attract.size:
            rv[lh_attract, ti] += 3.2  # ignore 3 Hz spontaneous ALPN tone, fire on odour plumes
        mbon_val = g2.select(["MBON01", "MBON27", "MBON12", "MBON04"])
        if mbon_val.size:
            rv[mbon_val, ti] += 13.0  # silent at rest & low under naive food plumes
    if spontaneous_walking:
        # Emergent episodic walk/pause bout switching on Bolt (`DNg100`, Sapkal 2024 Nature):
        # noisy slow-BK adaptation produces irregular walking/pausing bouts (ZERO Python coin flips),
        # while MaleCNS's native massive GABAergic stop-to-feed (`GNG458`, -2,070 syn) and
        # stop-to-groom (`DNge129`/`GNG555`, -2,568 syn) inputs onto `DNg100` halt walking naturally!
        walk_init = g2.select(["DNg100"])
        if walk_init.size:
            if "v_th" in rn and "v_rest" in rn:
                rv[walk_init, rn.index("v_th")] = rv[walk_init, rn.index("v_rest")] + 7.6
            if "adapt" in rn:
                rv[walk_init, rn.index("adapt")] = 0.20
            if "noise" in rn:
                am = rv[walk_init, rn.index("am")]
                rv[walk_init, rn.index("noise")] = 2.6 * np.sqrt(
                    3.0 * (1.0 + am) / np.maximum(1.0 - am, 1e-12)
                )
            if "ca_inc" in rn and "bk" in rn and "aca" in rn and "ca_half" in rn:
                rv[walk_init, rn.index("ca_inc")] = 1.0
                rv[walk_init, rn.index("aca")] = np.exp(-p1.dt / 900.0)
                rv[walk_init, rn.index("bk")] = 4.5
                rv[walk_init, rn.index("ca_half")] = 3.5
        # Keep stop-to-feed/groom GABA relays & VNC brake DNs responsive when Fdg/Rattle/aDN fire
        stop_inh = g2.select([
            "GNG458", "DNge098", "GNG103", "VES087", "DNg60",
            "DNg38", "DNge101", "DNge067", "DNge146", "DNg103", "DNge051",
            "DNge129", "GNG555", "CL366", "GNG515",
        ])
        if stop_inh.size and "v_th" in rn:
            rv[stop_inh, rn.index("v_th")] -= 6.0
        groom_cmd = g2.select(["SAD093", "DNg62", "DNge078"])
        if groom_cmd.size and "v_th" in rn:
            rv[groom_cmd, rn.index("v_th")] -= 2.0

    lif.gap(g2)
    lif.terminals(g2)
    lif.delay_blocks(g2)
    g3 = dataclasses.replace(g2, weight=w, rule_values=rv, rule_memo={})
    _forward_caches(g2, g3, include_routed=False)

    pre_vnc_w = g3.weight
    g4 = calibrate_vnc(g3, p1) if with_vnc else g3
    g4 = _wire_behavioral_mutual_inhibition(g4, raw_weight=pre_vnc_w)
    if with_transcriptomics:
        g4 = transcriptomics.apply_transcriptomics(g4, p1, preserve_recorded=True)

    if with_flight:
        g4 = calibrate_flight(g4, p1, flight_saccades=flight_mode)

    # Keep feeding/grooming brake DNs tonically sustained while taste/groom sensory drive persists
    # (zero effect at rest because brake DNs are silent without sugar/groom input).
    if spontaneous_walking and g4.rule_values is not None:
        brakes = g4.select([
            "GNG458", "DNge098", "GNG103", "VES087", "DNg60",
            "DNg38", "DNge101", "DNge067", "DNge146", "DNg103", "DNge051", "DNge129",
        ])
        if brakes.size:
            rv4 = g4.rule_values.copy()
            rn4 = list(g4.rule_names)
            for col in ("adapt", "bk"):
                if col in rn4:
                    rv4[brakes, rn4.index(col)] = 0.0
            if "v_th" in rn4:
                rv4[brakes, rn4.index("v_th")] -= 4.0
            lif.gap(g4)
            lif.terminals(g4)
            lif.delay_blocks(g4)
            g4_new = dataclasses.replace(g4, rule_values=rv4, rule_memo={})
            _forward_caches(g4, g4_new, include_routed=True)
            g4 = g4_new

    mc: compartments.MultiCompartmentModel | None = None
    if with_compartments:
        mc = compartments.expand_compartments(g4, p1, families=UNIFIED_MC_FAMILIES)
        g4 = mc.connectome
    return g4, p1, mc


def load_unified_brain(
    *,
    with_vnc: bool = True,
    with_flight: bool = True,
    with_transcriptomics: bool = True,
    with_compartments: bool = True,
    spontaneous_walking: bool = False,
    flight_mode: bool = False,
) -> tuple[Connectome, lif.Params, compartments.MultiCompartmentModel | None]:
    """Load the base `model.py` brain (with `joint.Wiring` slow modulation/peptides) and unify it."""
    from learn2fly.validation import joint, solver

    c_raw = connectome.load()
    with solver.Bench(c_raw, model_file.arm(), 1, 87) as bench:
        m = solver.Model("current", bench.arm, model_file.knobs())
        fed = m.at(np.array([1.0 if k.name in model_file.HUNGER else k.value for k in m.knobs]))
        b = joint.boundary(model_file.boundary())
        wiring = joint.Wiring.of(bench.g)
        bench.wire = lambda g: wiring.graphs([g], b)[0]
        g0, p0 = bench.build(fed)
    return unify_brain(
        g0,
        p0,
        with_vnc=with_vnc,
        with_flight=with_flight,
        with_transcriptomics=with_transcriptomics,
        with_compartments=with_compartments,
        spontaneous_walking=spontaneous_walking,
        flight_mode=flight_mode,
    )
