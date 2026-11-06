"""The model: every number and choice that defines the simulated fly, in one file.

Edit here and `python -m learn2fly.check --watch` reads the model again on save.
`python -m learn2fly.check --adopt STUDY:TRIAL` writes a fit's values into KNOBS and BOUNDARY.

Sections: cells, synapses, sensory input, the whole brain's arm (edits to the graph), the knobs
(fitted dials on named cell groups) and the boundary (stimulus rates, hunger, mechanisms).
Units: mV, ms, nS, GOhm, Hz. A row's comment names its source; "unsourced" means fitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

# ---- Mechanisms: what a fly brain does, and what this model does of it --------------------------
#
# Every brain-level mechanism known in flies, by level. `modeled` ones run in the whole brain and
# switch: off drops their arm feature or ARM option, or pins their knobs and boundary values at
# neutral (the fit then leaves them alone). `experiment` ones run in a circuit module (the
# mushroom body, the PN cable, the optic lobe), not in the whole brain the checks read. `absent`
# ones are not modeled; `needs` says what it would take. Switching on anything not `modeled` is
# a config failure in `python -m learn2fly.check`.


@dataclass(frozen=True)
class Mechanism:
    status: str  # "modeled", "experiment" or "absent"
    on: bool
    what: str  # the mechanism and its evidence in flies
    needs: str = ""  # what modeling it would take
    feature: str = ""  # the arm feature it is (matched.FEATURES)
    option: str = ""  # the ARM option it is
    neutral: tuple = ()  # (knob or BOUNDARY name, value) pinned while off


M, E, A = "modeled", "experiment", "absent"
MECHANISMS = {
    # -- neurons --
    "conductance synapses": Mechanism(M, True, "synaptic input as conductances with reversal potentials "
        "(off: Shiu 2024's current synapses)", feature="conductance"),
    "recorded cell families": Mechanism(M, True, "per-family rest, threshold, reset and membrane constant "
        "from recordings (FAMILIES, R_IN)", feature="families"),
    "recorded thresholds": Mechanism(M, True, "thresholds THRESHOLD_ABOVE_REST over rest (off: Shiu's 7 mV)",
        feature="threshold"),
    "size-dependent resistance": Mechanism(M, True, "input resistance R_X_N / input synapses, larger cells "
        "less excitable (off: one resistance)", feature="size"),
    "graded transmission": Mechanism(M, True, "non-spiking release graded with voltage: APL only here; in "
        "flies also photoreceptors, lamina LMCs, many optic-lobe neurons, HS/VS, and a nonspiking population "
        "of antennal-lobe LNs (Schenk and Gaudry 2023; most LNs spike, Seki 2010)",
        "a graded unit class for every non-spiking type, with release curves", feature="graded"),
    "spike-frequency adaptation": Mechanism(M, True, "a spike-triggered slow K+ conductance on every unforced "
        "central cell, stronger on the SEZ latch component", "per-type adaptation from recordings",
        neutral=(("brain adaptation", 0.0), ("adaptation, stabilizer scope", 0.0))),
    "voltage-gated channel diversity": Mechanism(A, False, "per-type Na (para), K (Shaker, Shab, Shaw, Shal, "
        "slowpoke BK, SK), Ca (cacophony, Dmca1D) and Ih conductances shaping firing", "conductance-based "
        "units per type, constrained by RNA-seq (Davie 2018, Ozel 2021) and recordings"),
    "intrinsic bursting and rebound": Mechanism(A, False, "bursting and post-inhibitory rebound, e.g. the "
        "l-LNv clock neurons' bursts (Sheeba 2008)", "a bursting unit class per recorded type"),
    "dendritic compartments": Mechanism(E, False, "dendrites as cables with the spike initiated in the axon "
        "of a unipolar cell (Gouwens and Wilson 2009); the PN's cable and its star reduction run offline "
        "(olfaction/pn.py, siz.py)", "multi-compartment units where location matters (PNs, LPTCs, T4)"),
    "intracellular calcium": Mechanism(A, False, "calcium dynamics and calcium-activated K+ currents",
        "a calcium state per cell; also what calcium imaging observes"),
    "central spontaneous activity": Mechanism(M, True, "tonic firing of central cells where a recording "
        "names the rate and finds it unmodulated: DSOG1, a SPONTANEOUS terminal (Pool 2014); other central "
        "cells fire only as their inputs drive them", "resting rates for more types, or channel noise",
        feature="spontaneous"),
    "excitability homeostasis": Mechanism(E, False, "compensation for a changed inhibitory drive: after "
        "days of extra APL inhibition KCs regain excitation and APL activation falls (Apostolopoulou and Lin "
        "2020); the connectome keeps the MB's excitation-to-inhibition ratio as total excitation varies "
        "(Schlegel 2024); frozen per-KC offsets in mushroom_body/setpoint.py",
        "a slow per-cell controller in the kernel"),
    # -- synapses --
    "transmitter signs": Mechanism(M, True, "each synapse's sign from its sender's transmitter: "
        "acetylcholine excites; GABA, glutamate and histamine inhibit", feature="signs"),
    "sensory terminals": Mechanism(M, True, "sensory cells fire only as driven; central input moves their "
        "voltage, never their spikes", feature="terminals"),
    "route exceptions": Mechanism(M, True, "edges zeroed: KC-to-KC (no nicotinic response on KC axons, "
        "Barnstedt 2016), the cholinergic LNs onto PNs (electrical)", feature="routes"),
    "KC-to-KC muscarinic inhibition": Mechanism(A, False, "KCs inhibit one another through mAChR-B, "
        "sharpening odour-specific learning (Manoim 2022); the routes zero these edges",
        "a slow inhibitory route on KC-to-KC edges"),
    "muscarinic transmission": Mechanism(A, False, "metabotropic acetylcholine receptors: mAChR-A in KC "
        "dendrites is needed for KC-to-MBON plasticity (Bielopolski 2019)", "mAChR routes per target"),
    "short-term depression": Mechanism(M, True, "release resources that deplete and recover: ORN synapses "
        "(Kazama and Wilson 2008, Nagel 2015) with ORN-terminal presynaptic inhibition, and the SEZ "
        "cholinergic knob", "depression measured at more synapse types",
        feature="depression", neutral=(("SEZ cholinergic depression", 0.0),)),
    "short-term facilitation": Mechanism(A, False, "release that grows over a train at some synapses",
        "a facilitation variable where recordings show it"),
    "presynaptic inhibition, sweet terminals": Mechanism(M, True, "GABA-B on the sugar receptors' "
        "terminals dividing their release (Chu 2014)", option="presyn"),
    "slow GABA-B inhibition": Mechanism(E, False, "metabotropic GABA-B currents onto PNs (Wilson and "
        "Laurent 2005), ORN terminals (Olsen and Wilson 2008) and KCs (Inada 2017); GABA_B_ROUTES, off in "
        "the whole brain",
        "GABA_B_ROUTES on brain-wide with receptor atlases as priors"),
    "receptor kinetics": Mechanism(A, False, "per-receptor decays and reversals: nicotinic subunits, Rdl "
        "GABA-A, GluCl-alpha, histamine-gated chloride (ort, HisCl1); here one decay per family",
        "receptor identity per synapse from transcriptomes, kinetics per receptor"),
    "excitatory glutamate": Mechanism(A, False, "glutamate exciting through ionotropic receptors at some "
        "central synapses; every glutamatergic synapse inhibits here (GluCl-alpha, Liu and Wilson 2013)",
        "per-target glutamate sign from receptor expression"),
    "electrical synapses": Mechanism(M, True, "gap junctions (innexins, shakB) as reciprocal coupling "
        "currents on GAP's family pairs, the partner voltage held per delay block: eLNs with PNs (Yaksi and "
        "Wilson 2010). In flies also the giant fiber onto TTMn and PSI (Phelan 2008), APL with DPM (Wu "
        "2011), clock neurons; absent from the chemical connectome", "GAP rows for those pairs, and "
        "junction conductances measured rather than contact counts", feature="gap"),
    "co-transmission": Mechanism(A, False, "cells releasing several transmitters or a transmitter with "
        "peptides; a subset of mushroom-body DANs also releases nitric oxide (Aso 2019)", "a transmitter set per cell"),
    "stochastic release": Mechanism(A, False, "probabilistic vesicle release and quantal variability "
        "(here every event delivers its full weight)", "a release probability per synapse type"),
    "conduction delays": Mechanism(A, False, "delays that grow with axon length (here one 1.8 ms "
        "delay)", "per-edge delays from arbor geometry; the kernel's block is the delay"),
    "synapse location": Mechanism(A, False, "a synapse's effect depending on where it sits on the arbor; "
        "here only PATHWAY_GAIN and PATHWAY_INHIBITION, fitted efficacies on the sugar pathway's edges",
        "synapse coordinates (in MaleCNS) feeding compartmental units"),
    "ephaptic coupling": Mechanism(A, False, "non-synaptic inhibition between ORNs sharing a sensillum "
        "(Su 2012)", "pairing ORNs by sensillum"),
    "receptor desensitization": Mechanism(A, False, "receptors desensitizing under sustained transmitter",
        "a desensitization state per synapse type"),
    "uncalled transmitters": Mechanism(A, False, "2,221 neurons without a transmitter call default to "
        "excitatory (an assumption)", "transmitter predictions from MaleCNS synapse classifiers"),
    "slow relay excitation": Mechanism(M, True, "the first gustatory relays' excitation decaying over 40 ms "
        "at equal area (a model choice)", option="relay"),
    # -- neuromodulation and peptides --
    "feeding neuromodulation": Mechanism(M, True, "dopamine, serotonin and octopamine acting on slow routes "
        "within GNG and PRW, one coefficient per transmitter and target group", "receptor-specific action",
        neutral=tuple((f"{t}_{g}", 0.0) for t in ("da", "se", "oa") for g in ("cholinergic", "inhibitory"))),
    "brain-wide monoamines": Mechanism(A, False, "dopamine, octopamine, tyramine and serotonin changing "
        "excitability across the brain through their receptors (Dop1R1, Dop1R2, Dop2R, DopEcR, OAMB, "
        "Oct-beta, tyramine receptors, 5-HT1A, 1B, 2A, 2B and 7); outside the feeding territory their spikes reach no membrane",
        "receptor atlases per type and an effect per receptor"),
    "Usnea's peptide": Mechanism(M, True, "a slow excitatory route from Usnea to its targets (a hypothesis)",
        neutral=(("peptide", 0.0),)),
    "neuropeptides": Mechanism(A, False, "about 50 peptide genes (NPF, sNPF, DH44, DH31, tachykinin, "
        "leucokinin, SIFamide, PDF, allatostatins, corazonin, hugin, insulin-like peptides) acting by "
        "volume transmission (Nassel and Zandawala 2019); sNPF raises ORN output under hunger (Root 2011)",
        "release cells, receptor-bearing targets and their effects; not in the connectome"),
    "nitric oxide": Mechanism(A, False, "diffusible NO, a co-transmitter of a subset of mushroom-body DANs "
        "that shapes memory (Aso 2019)", "a diffusing messenger"),
    "hormones": Mechanism(A, False, "systemic signals: adipokinetic hormone, insulin-like peptides, "
        "juvenile hormone, ecdysone", "a hemolymph state read by receptor-bearing cells"),
    # -- plasticity and memory --
    "KC-to-MBON plasticity": Mechanism(E, False, "dopamine-gated bidirectional plasticity at Kenyon-cell "
        "outputs (Handler 2019, Hige 2015), plasticity.RULE on the mushroom-body circuit",
        "the rule in the whole brain's sessions"),
    "memory phases": Mechanism(A, False, "short-, middle-, anesthesia-resistant and protein-synthesis-"
        "dependent long-term memory (Tully 1994; CREB, Yin 1994)", "slow molecular states per compartment"),
    "active forgetting": Mechanism(A, False, "dopamine through Dop1R2 and Rac1 erasing memories (Berry 2012, "
        "Shuai 2010)", "a forgetting pathway in the rule"),
    "other mushroom-body plasticity": Mechanism(A, False, "APL's odour responses change with learning (Liu "
        "and Davis 2009); DPM is needed for retention (Waddell 2000) during a consolidation window (Keene "
        "2004)", "rules at those synapses"),
    "compartment-specific learning": Mechanism(A, False, "MB compartments learn and forget at their own "
        "rates and thresholds (Aso and Rubin 2016)", "per-compartment constants in the rule"),
    "memory re-evaluation": Mechanism(A, False, "extinction and reconsolidation through MBON-to-DAN feedback "
        "(Felsenberg 2017)", "the feedback loop live in the rule's sessions"),
    "state-gated memory": Mechanism(A, False, "hunger gates appetitive memory expression through NPF on MB "
        "DANs (Krashes 2009); starvation switches off costly aversive long-term memory (Placais and Preat "
        "2013)", "state routes onto the DANs"),
    "central-complex map plasticity": Mechanism(A, False, "ring-neuron to E-PG plasticity mapping visual "
        "scenes onto the heading (Fisher 2019, Kim 2019)", "a Hebbian rule on those edges"),
    "fan-shaped-body pattern memory": Mechanism(A, False, "visual pattern memory stored in fan-shaped-body "
        "layers, outside the mushroom body (Liu 2006)", "a plastic site in those layers"),
    "habituation": Mechanism(A, False, "olfactory habituation through potentiated LN-to-PN inhibition (Das "
        "2011)", "a slow potentiation at LN synapses"),
    "synaptic homeostasis": Mechanism(A, False, "a PN's unitary ORN input matched to its arbor and input "
        "resistance (Kazama and Wilson 2008); cutting ORN axons triggers compensation that silencing them "
        "does not (Kazama 2011)", "a homeostatic rule per synapse class"),
    "spike-timing plasticity": Mechanism(A, False, "spike-timing-dependent plasticity at KC outputs, shown in "
        "the locust (Cassenaer and Laurent 2007)", "an STDP rule where shown in flies"),
    "operant learning": Mechanism(A, False, "learning from one's own actions outside the mushroom body "
        "(PKC-dependent motor learning)", "a closed loop with the body"),
    # -- structural change --
    "synapse formation and loss": Mechanism(A, False, "adult synapses form and retract: synapse numbers rise "
        "with waking and fall with sleep (Bushey 2011), calyx microglomeruli reorganize with long-term "
        "memory (Baltruschat 2021), early-adult odour exposure resizes glomeruli (Devaud 2001, Sachse "
        "2007); wiring is stereotyped across individuals (Schlegel 2024), though its stability over one fly's "
        "life is unmeasured", "an edge-weight dynamics on hours to days"),
    "daily arbor remodeling": Mechanism(A, False, "clock neurons' terminals expand and retract each day "
        "(s-LNv, Fernandez 2008)", "clock-driven edge weights"),
    "adult neurogenesis": Mechanism(A, False, "new neurons in the adult brain: a low rate in the uninjured "
        "medulla cortex, raised by injury (Fernandez-Hernandez 2013), and injury-induced in the central "
        "brain (Crocker 2021)", "none for now"),
    "sex differences": Mechanism(A, False, "sexually dimorphic wiring of fruitless lineages (Cachero 2010); "
        "this model is a male's", "a female connectome or its dimorphic edits"),
    "individual variability": Mechanism(A, False, "idiosyncratic wiring and physiology that make individual "
        "behaviour (Linneweber 2020); this model is one male's connectome", "variance on the tables"),
    "aging": Mechanism(A, False, "age-dependent decline in memory and physiology", "age-dependent parameters"),
    # -- internal states and rhythms --
    "hunger": Mechanism(M, True, "deprivation raising sugar-receptor and relay efficacy",
        "the neural routes of hunger (NPF, sNPF, AKH, insulin)", neutral=(("a_grn", 0.0), ("a_g2", 0.0))),
    "thirst": Mechanism(A, False, "water deprivation shaping water and sugar responses (interoceptive ISNs, "
        "Jourjine 2016)", "a water state acting on its routes"),
    "internal nutrient sensing": Mechanism(A, False, "brain neurons sensing circulating sugar (Gr43a fructose "
        "sensor, Miyamoto 2012) and insulin-producing cells", "a hemolymph sugar state"),
    "circadian clock": Mechanism(A, False, "about 240 clock neurons (Reinhard 2024) with PER/TIM feedback and PDF signaling "
        "rhythmically changing excitability", "a clock state and its outputs on the clock neurons"),
    "sleep": Mechanism(A, False, "sleep pressure and its circuits (dorsal fan-shaped body, Donlea 2011; "
        "R5 ring neurons, R2 in Liu 2016)", "a sleep-drive state and its effectors"),
    "persistent internal states": Mechanism(A, False, "states held for minutes by an integrator network "
        "(pCd neurons, Jung 2020)", "recurrent persistence in the kernel's slow routes or a state variable"),
    "locomotor state": Mechanism(A, False, "walking and flight raising visual gain through octopamine "
        "(Chiappe 2010, Maimon 2010, Suver 2012)", "a behavioural state from the body loop"),
    "mating and social state": Mechanism(A, False, "mating state (sex peptide in females, Yapici 2008), "
        "courtship (P1, fruitless) and aggression states", "state variables on their circuits"),
    "temperature": Mechanism(A, False, "flies are poikilotherms: kinetics and rates change with temperature",
        "temperature-scaled time constants"),
    "attention and oscillations": Mechanism(A, False, "selective attention with 20-30 Hz local field "
        "potentials (van Swinderen and Greenspan 2003)", "a field readout and its sources"),
    # -- glia --
    "glial transmitter uptake": Mechanism(A, False, "astrocytes clearing GABA (GAT, Muthukumar 2014) and "
        "glutamate (EAAT1, Rival 2004)", "transmitter clearance per synapse"),
    "glial modulation": Mechanism(A, False, "astrocytes responding to octopamine and tyramine and releasing "
        "adenosine onto neurons (Ma 2016, larva)", "astrocyte units; glia are excluded from the graph"),
    "blood-brain barrier and ions": Mechanism(A, False, "surface glia controlling the brain's ionic and "
        "metabolic milieu", "extracellular ion state"),
    # -- the periphery and the body --
    "spontaneous sensory input": Mechanism(M, True, "receptor neurons' spontaneous firing (Dweck and "
        "Carlson 2023, Budelli 2019)", feature="spontaneous"),
    "bristle touch": Mechanism(M, True, "labellar mechanosensory bristles touched with each presentation",
        neutral=(("touch", 0.0),)),
    "sensory transduction": Mechanism(A, False, "receptor dynamics and adaptation in photoreceptors, ORNs "
        "and GRNs; here receptor neurons fire commanded Poisson rates", "transduction models per modality"),
    "efference copy": Mechanism(A, False, "motor commands suppressing expected visual input during saccades "
        "(Kim 2015, 2017)", "the body loop's motor commands"),
    "body feedback": Mechanism(A, False, "proprioception and the body's mechanics closing the loop through "
        "the VNC", "a body model (FlyGym) coupled at the VNC"),
    "energy limits": Mechanism(A, False, "metabolic limits on firing and release", "an energy budget"),
}  # fmt: skip


# ---- Cells ------------------------------------------------------------------------------------

# Every cell without a family row: Shiu 2024's LIF constants; the threshold sits
# THRESHOLD_ABOVE_REST above the rest (not Shiu's 7 mV).
V_REST = -52.0
THRESHOLD_ABOVE_REST = 20.0
TAU_M = 20.0
TAU_SYN = 5.0  # the fast synaptic decay, ge and gi
REFRACTORY = 2.2
DELAY = 1.8  # one delay block, 18 steps
DT = 0.1
JUNCTION_MV = 13.0  # Gouwens and Wilson 2009's solutions; a corrected study shifts by it
_KC = {
    # Chen 2026 Fig 3, ex vivo, corrected: rest, the ramp threshold and the constant of a -1 pA
    # step, n 11, 7 and 25 per class; Groschner 2018's in vivo constants, 190 and 118, agree.
    "a/b": (-65.0 + JUNCTION_MV, -33.0 + JUNCTION_MV, -65.0 + JUNCTION_MV, 187.0),
    "a'/b'": (-55.0 + JUNCTION_MV, -45.0 + JUNCTION_MV, -55.0 + JUNCTION_MV, 130.0),
    "g": (-61.0 + JUNCTION_MV, -21.0 + JUNCTION_MV, -61.0 + JUNCTION_MV, 127.0),
}
# The operating point per family from one study in one frame, junction potential uncorrected:
# rest, threshold, reset (mV), tau_m (ms); None takes the defaults above.
FAMILIES = {
    **{("type", t): _KC["a/b"] for t in ("KCab-c", "KCab-m", "KCab-p", "KCab-s")},
    **{("type", t): _KC["a'/b'"] for t in ("KCa'b'-ap1", "KCa'b'-ap2", "KCa'b'-m")},
    **{("type", t): _KC["g"] for t in ("KCg-d", "KCg-m", "KCg-s1", "KCg-s2", "KCg-s3", "KCg-s4")},
    # Gouwens and Wilson 2009, in vivo, corrected: rest under ORN input -57.8 +- 1.5 (n 12), the
    # assumed threshold -40, Table 1's median R_m C_m 21.6 ms.
    ("class", "ALPN"): (-57.8 + JUNCTION_MV, -40.0 + JUNCTION_MV, -57.8 + JUNCTION_MV, 21.6),
    # Wilson and Laurent 2005, in vivo, uncorrected: held at -55 to -60 to match the
    # cell-attached rate, threshold -39 +- 1, n 10.
    ("class", "ALLN"): (-57.5, -39.0, -57.5, None),
    # Hafez 2023, ex vivo, corrected (13 mV stated): rest -56.7 +- 2.0, tau 16.06 +- 2.3, n 5.
    ("type", "MBON14"): (-56.7 + JUNCTION_MV, None, -56.7 + JUNCTION_MV, 16.06),
    # Currier 2020 Table 1, in vivo, uncorrected: rest -29.4 +- 1.5, n 4.
    ("type", "EPG"): (-29.4, None, -29.4, None),
    # constants alone: Moreno-Sanchez 2024's passive fit of the GF, R_m 2,299 Ohm cm2 x C_m
    # 0.7 uF/cm2; Cuntz 2013 Table 3, HS, n 14.
    ("type", "DNp01"): (None, None, None, 1.6),
    **{("type", t): (None, None, None, 4.9) for t in ("HSE", "HSN", "HSS")},
}
# The FAMILIES rows recorded in vivo under the spontaneous sensory drive: the rest is an output
# of that drive, so the leak is the rest minus the drive's steady depolarisation.
IN_VIVO = {("class", "ALPN"), ("class", "ALLN"), ("type", "EPG")}
# Graded cells: no threshold, one factor event per delay block of max(v - rest, 0) / V_GRADED.
GRADED = {("type", "APL"): 1.0}
V_GRADED = 10.0
# Input resistance R_X_N / input synapses for every family R_IN does not record: R x N is
# near-invariant over the recorded families, their geometric mean.
R_X_N = 4294.63
# Recorded somatic input resistance in MOhm per family, read as its own R and R_X_N's anchor.
R_IN = {
    "GF": (("type", "DNp01"), 75.0),  # Lehnert 2013, 50 to 100, no n
    "PN DM1": (("type", "DM1_lPN"), 598.0),  # Gouwens and Wilson 2009, n 14
    # Inada 2017 Fig 2A: 10.9, 11.5 and 9.4 GOhm over a/b, a'/b' and g, no class difference
    # (p 0.30, n 24, 19, 33); Turner 2008 about 10 GOhm. One number for the class.
    "KC": (("class", "Kenyon_Cell"), 10000.0),
    "APL": (("type", "APL"), 120.0),  # Chen 2026 Fig S2B, the first whole-cell recording
    "T4": (("type", "T4a"), 5280.0),  # Groschner 2022, +- 0.12 GOhm
    "HS": (("type", "HSE"), 205.0),  # Cuntz 2013 Table 3, n 14
    "E-PG": (("type", "EPG"), 2300.0),  # Currier 2020 Table 1, n 4
    "P-EN1": (("type", "PEN_a(PEN1)"), 2520.0),  # Currier 2020, n 4
    "P-EN2": (("type", "PEN_b(PEN2)"), 3300.0),  # Currier 2020, n 6
    "MBON-a3": (("type", "MBON14"), 926.0),  # Hafez 2023, n 5
    "DNp03": (("type", "DNp03"), 281.0),  # Croke 2026, n 3
    "LN": (("class", "ALLN"), 2000.0),  # Wilson and Laurent 2005, 1 to 4 GOhm, n 7
}
BASELINE_MS = 1000.0  # the least a run spends under spontaneous input before its stimuli

# ---- Synapses ---------------------------------------------------------------------------------

E_E, E_I = 0.0, -60.0  # nicotinic and GABA-A reversal
# The GABA-A reversal per postsynaptic family, E_I elsewhere.
E_I_FAMILY = {
    # Inada 2017 Fig 5D's -10 mV saturation solved at the model's APL conductance, uncorrected,
    # -91.4 corrected; the pipette's -109.3 is the declared alternative.
    ("class", "Kenyon_Cell"): -78.4,
}
# The slow GABA-B route's reversal, potassium, by calculation for the recording solutions
# (Gouwens and Wilson 2009); no fly GABA-B reversal has been measured.
E_K = -97.0
G_SYN = 0.1  # nS per synaptic contact (Tobin 2017); `gain` scales it
# The gain the network runs at (half the physiological 0.1130) and the ORN-to-PN route's own:
# Kazama's 6.19 mV EPSP on the PN's 9.3 ms decay.
NETWORK_GAIN = 0.0565
ORN_PN_GAIN = 0.07844
# The ORN synapse's two release resources (release, tau_rec, release2, tau_rec2): K's fast one
# on Kazama and Wilson 2008's own prep with Nagel 2015's slow one; A and B Nagel's Fig 2d, S5.
ORN_SYNAPSE = {
    "K": (0.2243, 3507.5, 0.09, 629.0),
    "A": (0.23, 1006.0, 0.09, 629.0),
    "B": (0.23, 1006.0, 0.0073, 33247.0),
}
# Presynaptic depression per family; other families release with Params' (none by default).
DEPRESSION = {("class", "olfactory"): ORN_SYNAPSE["K"]}
# The slow excitatory conductance gs's decay per postsynaptic family: Nagel 2015's tau_g for the PN.
GS = {("class", "ALPN"): 80.0}
TAU_GS = 80.0
# The fast synaptic decay per postsynaptic family: Nagel 2015's PN nicotinic current.
TAU_S = {("class", "ALPN"): 9.3}
# The GABA-A decay per postsynaptic family where a source names one; others decay as ge.
TAU_I: dict[tuple, float] = {}
# The share of a first ORN spike's charge the slow, curare-resistant component carries (Nagel
# 2015 Fig 2f's curare remainder).
ORN_SLOW_CHARGE = 0.198


def orn_shares(tau_s: float, tau_gs: float, pn_gain: float, gain: float, q: float) -> tuple[float, float]:
    """The ORN-to-PN row of ROUTES: the fast and slow increment shares at `pn_gain` that give the
    slow route a share `q` of the charge on decays `tau_s` and `tau_gs`."""
    b = q * tau_s / (q * tau_s + (1 - q) * tau_gs)
    return pn_gain / gain * (1 - b), pn_gain / gain * b


ELN = (("class", "ALLN"), ("nt", "acetylcholine"))  # the cholinergic antennal-lobe local neurons
# Transmission per (pre family, post family): the share of an edge's conductance on the fast
# route and on the slow one; other edges are (1, 0).
ROUTES = {
    # KC axons carry no nicotinic receptor (Manoim 2022): no fast excitation; the anatomy stays.
    (("class", "Kenyon_Cell"), ("class", "Kenyon_Cell")): (0.0, 0.0),
    # eLN-to-PN is electrical (Yaksi and Wilson 2010: Cd2+ and mecamylamine leave it, shakB2 ends
    # it, n 37); eLN-to-eLN is Huang 2010's, mechanism unstated: zero.
    (ELN, ("class", "ALPN")): (0.0, 0.0),
    (ELN, ELN): (0.0, 0.0),
    # The ORN synapse at its own gain, the fast component on ge and the slow one on gs.
    (("class", "olfactory"), ("class", "ALPN")): orn_shares(
        TAU_S[("class", "ALPN")], GS[("class", "ALPN")], ORN_PN_GAIN, NETWORK_GAIN, ORN_SLOW_CHARGE),
}
# Electrical coupling per (family, family): nS per chemical contact between their cells, both
# directions' contacts summed into one reciprocal junction, I = g (V_partner - V) with the partner's
# voltage held over each delay block. Contact counts are an anatomical proxy: no junction conductance
# is measured. eLN-to-PN coupling survives Cd2+ and mecamylamine and ends in shakB2 (Yaksi and Wilson
# 2010); 0 leaves a pair uncoupled.
GAP = {(ELN, ("class", "ALPN")): 0.0}
# GABA-B rows a mechanism may add to ROUTES: the slow route's share of a spike's increment.
GABA_B_ROUTES = {
    # Wilson and Laurent 2005's pulse: picrotoxin blocks 46 +- 5% of the peak, n 14; the slow
    # component's 5.9 mV needs 0.24 nS at 563 ms, the fast's 8.2 nS at the PN's 9.3 ms.
    (("nt", "gaba"), ("class", "ALPN")): (1 - 0.0283987, 0.0283987),
    (("nt", "gaba"), ("class", "ALLN")): (1 - 7.40543e-05, 7.40543e-05),  # 98 +- 3%, n 6
    # Inada 2017 Fig 5C: picrotoxin leaves 0.61 of APL's dip, both antagonists 0.26, n 10.
    (("nt", "gaba"), ("class", "Kenyon_Cell")): (1 - 0.00831522, 0.00831522),
    # A forced ORN terminal has no fast route to read (Root 2008): its LN input is all slow.
    (("nt", "gaba"), ("class", "olfactory")): (0.0, 1.0),
}
# The slow route's decay per postsynaptic family, one exponential per recorded trace.
GABA_B = {("class", "ALPN"): 563.0, ("class", "Kenyon_Cell"): 279.6}
TAU_GB = 563.0
# Where gb divides release instead of shunting the membrane, and gs multiplies the event: ORN
# axon terminals carry the GABA-B receptor (Root 2008).
PRESYNAPTIC = {("class", "olfactory"): 1.0}
# nS per unit gain of terminal gb at which release halves (Nagel 2015's division).
PRE_HALF = 9.712

# ---- Sensory input ----------------------------------------------------------------------------

# Spontaneous rate per sensory family, Hz, and per central type whose tonic rate is recorded and
# unmodulated (a terminal: its inputs never fire it); other central cells get none.
SPONTANEOUS = {
    ("type", "DNg70"): 17.0,  # DSOG1, GABAergic: Pool 2014, cell-attached in live flies, 17 +- 6 Hz, unchanged by taste or hunger
    ("class", "olfactory"): 10.7,  # Dweck and Carlson 2023 Fig 2D, the 32 ORN classes' mean
    ("class", "gustatory"): 1.5,  # Dweck and Carlson 2023 Fig 2B, 2E, labellar GRNs
    ("type", "TRN_VP2"): 37.0,  # Budelli 2019, arista hot cells at 25 C, recorded in Ir93a mutants
}
# Per ORN type (Dweck and Carlson 2023 Fig 2D, Hallem's sfr for four), under data/.
SPONTANEOUS_TABLE = "spontaneous.parquet"
SUGAR = ("LB3a", "LB3b", "LB3c", "LB3d")  # labellar sugar receptors
# Which LB3 cells are water receptors: "none" (every LB3 cell sugar), "lb3a" or "fingerprint"
# (29 of 77 by output fingerprint); and the water cells' rates per stimulus, Hz.
WATER = "none"
ENCODING = "tip"  # Cameron 2010's L-type tips; "base", Dweck and Carlson 2023

# ---- The whole brain's arm: edits to the graph and its routing --------------------------------

# Shiu, Sterne 2022's sugar pathway, each stage's activation sufficient for PER: the second-order
# relays (Zorro, Clavicle, G2N-1, FMIn); Rattle, Fdg and Bract; and MN9's whole excitatory premotor
# population (PREMOTOR: 20 or more synapses onto MN9 in the unscaled graph, Roundup among them). The
# relays' edges onto the later stages, the middle stage's onto Bract and the premotor cells, and the
# premotor cells' onto MN9 share one fitted efficacy multiplier, standing in for differences in
# synaptic efficacy and electrotonic transfer the uniform size rule cannot carry; every inhibitory
# edge onto the pathway's cells shares another. Recurrent and within-stage excitation keep theirs.
# Under the size rule alone no stage reaches MN9 (Roundup at 40 Hz drove it to 3.5 Hz).
RELAYS = "GNG215|ANXXX462a|GNG232|GNG197"
MIDDLE = "GNG132|GNG588|DNge17[34]"
PREMOTOR = "DNge059|DNge062|DNge080|GNG108|GNG117|GNG120|GNG134|GNG142|GNG159|GNG234|GNG513|GNG537|GNG654"
PATHWAY_GAIN, PATHWAY_INHIBITION = 8.0, 2.0
ARM = {
    "base": "ref",  # every reference feature: signs, terminals, spontaneous input, conductances,
    # thresholds, the size rule, the families, the routes, graded APL, depression
    "excite": "GNG642+GNG643",  # these modulatory types transmit as fast synapses at their sign
    "damp": r".*\d+m:0.5",  # excitation among the male-specific central types halved
    "relay": "40",  # the first gustatory relays' excitation decays over 40 ms at equal area
    # the Ir94e relays' inhibition doubled; every inhibitory edge onto the sugar pathway x PATHWAY_INHIBITION
    "scalei": f"GNG592|GNG147>.*:2,.*>({RELAYS}|{MIDDLE}|GNG108|MN9):{PATHWAY_INHIBITION}",
    # the AN08B113 self-loop weakened (it breaks a latch); the sugar pathway's forward edges
    "scale": ",".join(["AN08B113>AN08B113:0.75", f"({RELAYS})>({MIDDLE}|{PREMOTOR}):{PATHWAY_GAIN}",
                       f"({MIDDLE})>(DNge17[34]|{PREMOTOR}):{PATHWAY_GAIN}", f"({PREMOTOR})>(MN9):{PATHWAY_GAIN}"]),
    "presyn": "1:563",  # every GABA synapse onto the sweet terminals on the slow GABA-B route
}


def arm() -> str:
    """ARM as `matched.spec` reads it, without the features and options of switched-off mechanisms."""
    off = [m for m in MECHANISMS.values() if m.status == M and not m.on]
    base = ARM["base"] + "".join(f"-{m.feature}" for m in off if m.feature)
    dropped = {m.option for m in off if m.option}
    return base + "".join(f"@{k}={v}" for k, v in ARM.items() if k != "base" and k not in dropped)


def pinned() -> dict[str, float]:
    """The knob and BOUNDARY values switched-off mechanisms hold at neutral."""
    return {name: v for m in MECHANISMS.values() if m.status == M and not m.on for name, v in m.neutral}


def knobs() -> tuple:
    """KNOBS with switched-off mechanisms' values pinned."""
    pins = pinned()
    return tuple(replace(k, value=pins.get(k.name, k.value)) for k in KNOBS)


def boundary() -> dict[str, float]:
    """BOUNDARY's values with switched-off mechanisms' pinned."""
    pins = pinned()
    return {k: pins.get(k, v) for k, (v, _, _) in BOUNDARY.items()}


def misconfigured() -> list[str]:
    """Mechanisms switched on that the whole brain does not implement."""
    return [f"{name}: switched on, but {'only a circuit experiment runs it' if m.status == E else 'not modeled'}"
            for name, m in MECHANISMS.items() if m.on and m.status != M]


# ---- Knobs: fitted dials on named cell groups -------------------------------------------------


@dataclass(frozen=True)
class Knob:
    """One dial: `field` moved by `value` over the cells `select` names, inside `bounds`."""

    name: str
    field: str  # what it moves: solver.FIELDS
    select: tuple = ("all",)  # cells: solver.cells
    value: float = 0.0
    bounds: tuple[float, float] = (-10.0, 10.0)
    measured: tuple[float, float] | None = None  # a measurement and its margin, in knob units
    source: str = "unsourced"

    def limits(self) -> tuple[float, float]:
        """The bounds, narrowed to the measurement's margin where one exists."""
        if self.measured is None:
            return self.bounds
        m, e = self.measured
        return max(self.bounds[0], m - e), min(self.bounds[1], m + e)


# Cell groups. ("onto", cells, n): net signed synapses onto `cells` of n or more (n > 0) or of n
# or fewer (n < 0), read off the arm's resolved fast weights. ("sweet",): the sugar receptors,
# all of LB3 unless WATER names water cells among them.
MN9 = ("type", "MN9")
MN9_EXCITE = ("onto", MN9, 20)  # MN9's excitatory premotor cells
MN9_INHIBIT = ("onto", MN9, -20)  # its inhibitory premotor cells
PREMOTOR_GATE = ("onto", MN9_EXCITE, -50)  # the inhibitors of its excitatory premotor cells
DESCENDING_PREMOTOR = ("and", ("superclass", "descending_neuron"), MN9_EXCITE)
SEZ_CHOLINERGIC = ("and", ("prefix", "type", ("GNG", "DNg", "DNge")), ("nt", "acetylcholine"))
EXTENSION_INHIBITORS = ("and", ("onto", ("type", ("MN9", "MN4a", "MN4b")), -5),
                        ("not", MN9_INHIBIT), ("not", ("contains", "superclass", "sensory")))  # fmt: skip
STABILIZER = ("bodyId", tuple(str(i) for i in json.loads(
    (Path(__file__).parent / "validation/stabilizer_scope.json").read_text())["scope"]))  # the SEZ latch component
SWEET = ("sweet",)

KNOBS = (
    # every unforced central cell adapts (the kernel's spike-triggered slow K+); scoped rows below override
    Knob("brain adaptation", "adaptation", ("not", ("contains", "superclass", "sensory")), 0.05, (0.0, 0.1)),
    Knob("descending threshold", "threshold", ("superclass", "descending_neuron"), 6.695005216807363, (-5.0, 12.0)),
    Knob("central drive", "drive", ("superclass", "cb_intrinsic"), 0.36081987934907406, (0.0, 10.0)),
    Knob("inhibition", "inhibition", ("all",), 0.2324226526162631, (-0.3, 1.0)),
    Knob("MN9 excitatory premotor drive", "drive", MN9_EXCITE, 0.0, (0.0, 30.0)),
    Knob("MN9 inhibitory premotor drive", "drive", MN9_INHIBIT, 20.89251202912142, (0.0, 30.0)),
    Knob("premotor gate drive", "drive", PREMOTOR_GATE, 10.160068480456259, (0.0, 30.0)),
    Knob("MN9 drive", "drive", MN9, 5.074830994026135, (0.0, 40.0)),
    Knob("SEZ cholinergic depression", "depression", SEZ_CHOLINERGIC, 0.0, (0.0, 0.8)),
    Knob("SEZ cholinergic recovery", "recovery", SEZ_CHOLINERGIC, 565.3409055813238, (50.0, 1500.0)),
    Knob("MN9 excitatory premotor threshold", "threshold", MN9_EXCITE, 0.0, (-15.0, 5.0)),
    Knob("LN drive", "drive", ("class", "ALLN"), 6.823995228393022, (-5.0, 10.0)),
    Knob("SEZ cholinergic threshold", "threshold", SEZ_CHOLINERGIC, -1.8412280889312287, (-6.0, 3.0)),
    # an effective gain on the sweet receptors' every output, their commanded rates unchanged
    Knob("sweet-GRN output efficacy", "static", SWEET, 0.5191133758255215, (0.2, 1.0)),
    Knob("GNG117 drive", "drive", ("type", "GNG117"), -0.8757136667450636, (-1.0, 1.0)),
    Knob("MN9 descending premotor threshold", "threshold", DESCENDING_PREMOTOR, 0.0, (-15.0, 5.0)),
    # Phantom, GABAergic, extends the proboscis: an inhibitor of extension must be active at rest
    Knob("extension inhibitor drive", "drive", EXTENSION_INHIBITORS, 14.324286956556373, (0.0, 30.0)),
    Knob("MN4 drive", "drive", ("type", ("MN4a", "MN4b")), 4.662062444456724, (0.0, 40.0)),
    Knob("adaptation, stabilizer scope", "adaptation", STABILIZER, 0.04111999266734028, (0.0, 0.05)),
    # hunger: set by the state, 1 + a s (BOUNDARY's a_grn, a_g2), never fitted directly
    Knob("sugar receptor efficacy", "efficacy", SWEET, 1.0, (0.2, 4.0)),
    Knob("G2N-1 and Clavicle efficacy", "efficacy", ("type", ("GNG232", "ANXXX462a")), 1.0, (0.2, 4.0)),
    # Chu 2014's GABA-B on the sweet terminals, at the arm's presyn routing
    Knob("sweet terminal GABA-B", "presynaptic", SWEET, 1.4733107390910691, (0.05, 5.0)),
    # the bitter receptors' every output, their commanded rates unchanged
    Knob("bitter GRN efficacy", "efficacy", ("type", ("LB1a", "LB1b", "LB1c", "LB1d")), 1.0, (0.5, 4.0)),
)  # fmt: skip
HUNGER = ("sugar receptor efficacy", "G2N-1 and Clavicle efficacy")

# ---- Boundary: stimulus rates, hunger states and mechanisms, each (value, low, high) ----------

BOUNDARY = {
    "r50": (67.87401630521354, 55.0, 100.0),  # commanded sugar Hz for 50 mM
    "d100": (30.655030201903884, 0.0, 60.0),  # 100 mM's rate above 50 mM's
    "d1m": (68.20916503024839, 0.0, 150.0),  # 1 M's above 100 mM's
    "s24": (0.8639275161488708, 0.0, 1.0),  # the 24 h deprived state's level (fed 0, 48 h 1)
    "a_grn": (0.18600278399722364, 0.0, 3.0),  # efficacy per unit state at the sugar receptors
    "a_g2": (2.1828143877940875, 0.0, 3.0),  # and at G2N-1 and Clavicle
    "touch": (85.16796049064557, 0.0, 100.0),  # Hz on the labellar bristles while touched
    "peptide": (0.40583688803984097, 0.0, 0.5),  # Usnea's slow excitatory route per synapse
    # modulation scoped to GNG and PRW: slow weight per territory synapse, by target group
    "da_cholinergic": (-0.058355315211053915, -0.3, 0.3),
    "da_inhibitory": (-0.2334934056438867, -0.3, 0.3),
    "se_cholinergic": (0.15221077411780698, -0.3, 0.3),
    "se_inhibitory": (-0.04469830093590854, -0.3, 0.3),
    "oa_cholinergic": (0.08745709376590916, -0.3, 0.3),
    "oa_inhibitory": (-0.12809719616355386, -0.3, 0.3),
}

# ---- Mushroom body and learning ---------------------------------------------------------------

# The KC frame: one study's hold under its thresholds. Inada 2017 Fig 2C's firing thresholds, mV
# uncorrected, ex vivo at his -60 mV hold, n 15, 10, 8; `mixed` holds at Chen 2026's thresholds.
INADA_TH = {"a/b": -39.0, "a'/b'": -44.0, "g": -36.0}
FRAMES = {"inada": INADA_TH, "mixed": None, "native": None}
FRAME = "inada"
# The KC-to-MBON level: 13A's at the rule's silent start (Hige 2015 Fig 4H's CS+ at -60 mV, APL
# weight APL_AT), and the one re-solved at the tonic rest.
LEVEL = 6.381
APL_AT = 0.5
REST_LEVEL = 2.002
# Tonic activity under the rule.
TONIC = {
    "kc_hz": 0.1,
    "dan_hz": 0.888657,
    "kc_source": "Turner 2008: 0.1 +/- 0.4 Hz, n=71, held at -58 mV",
    "dan_source": "Vrontou 2021 Fig 4Q CS- before training, -1 to 0 s; build_vrontou.py",
    "assumption": "gamma1pedc rate applied per cell to every tiling DAN, including PAM",
}
# The KC-to-MBON plasticity rule (bounded strength per pair and compartment), fitted on Handler
# 2019's Figs 5 and 6.
W_MAX = 8.0  # declared ceiling, checked against the fitted backward point's floor
W_START = 1.0  # every strength's start, a declared parameter of the gains
RULE = {
    "w_max": W_MAX,
    "tau_k": 1000.0,  # the KC calcium trace's decay: the step 3 scan's candidate, Fig 5E 0.23
    "tau_d": 1899.03,  # the sensor's decay, Fig 5C: the train's e-fold that pins vmax
    "tau_i": 500.0,  # the two-stage IP3 cascade's one constant: the Fig 5E shapes
    "eta_a": 5.51015e-05,  # depression per ms of coincidence, Fig 6E forward on g4 contacts
    "eta_e": 0.0403542,  # potentiation per IP3 unit, Fig 6E backward on g4 contacts
    "tau_a": 2576.75,  # cAMP's decay, an observable: Fig 5D's 0 s trace
    "tau_e": 6425.63,  # ER calcium's return, an observable: Fig 5D's -1.2 s trace
    "beta": 5.12516,  # the DAN-alone cAMP drive, an observable: Fig 5E's level at 6 s
    # Step 4's transduction, off at zero: candidate b, the low-level
    # constant km / vmax 100 ms and vmax from Handler's train e-fold (learning.clearance).
    "km": 0.152084,  # saturable clearance dD/dt = -vmax D / (km + D), pulse units per ms
    "vmax": 0.00152084,
    "n_hill": 0.0,  # the cooperative read a(D) = D^n / (K^n + D^n) on every branch; 0 reads D
    "k_hill": 0.0,
}
