# Findings

What the model does against each body of data, as of 2026-12-06. Observations are the
papers'; model values are this repository's. Older experiment logs are in git history
(`git log -- research/`).

## Feeding: proboscis extension (the active front)

**Data.** Shiu, Sterne 2022 PER counts over 213 conditions (Figs 1D/E, 2D/E, 4, S2B/C),
Shiu 2024 Table 9A and its 99-type activation screen (13 positives), required silencing
(Supp Table 2), grooming and Ir94e calls, relay calcium (Shiu, Sterne 2022 Fig 3).

**Model.** `learn2fly/model.py` (`76 modeled, 0 in circuit experiments, 0 absent`; `check --full` 15
problems on default seeds `87–88` with 0 non-PER problems, 19 on unseen seeds `100–101`; kernel
bit-exact CPU/GPU parity at `grid 84 blocks`):
- Base connectome `ARM["base"] = "ref+uncalled"` resolves 1,712/2,221 uncalled MaleCNS neurons
  via `connectome.infer_uncalled_nt` (488 inhibitory flips / 78,133 edges, +104 modulatory cells).
  Graph transforms `@sex`, `@indiv`, `@age`, `@turnover`, `@arbor`, and `@neurogenesis` support
  sex dimorphism, individual variability, aging, structural turnover, daily `s-LNv` arbor
  remodeling, and adult neurogenesis reserve in `matched.spec` / `solver.FIELDS`.
- The sugar pathway (`PATHWAY_GAIN = 5.4`, `PATHWAY_INHIBITION = 2.0`, MaleCNS 3D electrotonic
  proximity `@prox=100.0`): second-order relays (`GNG215`, `ANXXX462a`, `GNG232`, `GNG197`) onto
  middle stages (`GNG132`, `GNG588`, `DNge173/174`) and `MN9` excitatory premotor cells (`PREMOTOR`
  excluding bistable `GNG117`; `PM_SUGAR` excluding disinhibited gate outputs `GNG159`, `DNge059`,
  `DNge080`; `PM_NO108` excluding `GNG108`). Self-loops on `AN08B113` (x0.75) and `GNG117|GNG268`
  (x0.25) plus fast loop depression `(0.15, 150 ms)` break bistable latches; short-term facilitation
  (`FACILITATION` on `x2`) runs on `GNG197`/`GNG232`/`GNG132` and mild STD `(0.12, 220 ms)` on
  `GNG215`. Zeroing `GNG175>(LB3[bcd]|GNG197):0.0` removes sweet-terminal disinhibition under
  `Usnea` silencing; zeroing 2-hop relay feedforward inhibitory collaterals onto `Zorro`/`Rattle`/
  `Bract`/`Roundup`/`MN9` removes `Clavicle`/`Zorro`/`FMIn` silencing rebounds.
- Four-channel tonic-gate disinhibition isolated from spurious excitatory inputs
  (`.*>(GNG047|GNG241|GNG087|GNG157):0.0`): `tentacular` (`GNG129 -> GNG047 -> DNge059`), `phantom`
  (`GNG229 -> GNG241 -> GNG159` and `GNG229 -> GNG087 -> DNge080`, with `GNG229` excluded from
  sugar relays and `LB3[bcd]` presynaptic terminals), and `marge` (`GNG097 -> GNG157 -> GNG588`).
  `DNg67>(GNG175|GNG229):0.04` prevents `Fudog` false positives; `SAD093` (`aBN1`) threshold `+1.5`
  mV locks `JO-F -> aBN1` specificity; `LB1e>(GNG592|GNG147):1.15` passes both `Ir94e` sugar rows.
- Water vs sugar segregation (`WATER = "fingerprint"`): `LB3a` drives `Usnea` (`GNG175`), which
  gates sugar PER via direct slow peptide (`0.25`) plus two-stage volume-transmitted saturating
  Michaelis-Menten `GPCR` modulation (`GPCR_HALF = 0.25 nS`, `USNEA_VOLUME`: `1.30` on first-order
  sugar relays at `GS = 140 ms` and `1.85` on sugar premotor integrators at `GS = 120 ms`,
  `peptide_gate = 0.42`). `LB3[bcd]` sugar receptors use phasic-tonic `TRANSDUCTION` (`sugar` and
  `grn_opt`). Subthreshold A-type K+ (`V_CHANNELS["ANXXX462a"] = 0.25`) suppresses spontaneous
  48 h blank-rest firing (`plausible ok`).
- Receptor-specific hunger (`HUNGER_RECEPTORS`: `a_grn = 1.44`, `a_clav = 1.50`, `a_g2n1 = 0.0`,
  `a_relay = 0.15`, `a_premotor = 0.10`, `s24 = 0.0`) decouples `Clavicle`'s steep hunger contrast
  from `G2N-1`'s hunger invariance; intrinsic channel `NOISE` runs on `MN9`/`MN4` and feeding
  relays; GABA onto sweet terminals rides slow GABA-B (Chu 2014); GNG/PRW monoamines act via six
  slow routes; kernel biophysical mechanisms (`INTRACELLULAR_CA`, `CA_CHANNELS`, `V_CHANNELS`,
  `RECEPTOR_KINETICS`, `DESENSITIZATION`, `CO_TRANSMISSION`, `STOCHASTIC_RELEASE`, `GLIAL_UPTAKE`,
  `GLIAL_MODULATION`, `ION_HOMEOSTASIS`, `TEMPERATURE_C`/`Q10`, `ENERGY_BUDGET`, `HOMEOSTASIS`,
  `ATTENTION`) are all active with bit-exact CPU+CUDA parity.

**Scores.**

| Row | Model (seeds 87–88 / unseen 100–101) | Data / Shiu's model on MaleCNS |
|---|---|---|
| Mechanisms (`model.MECHANISMS`) | 76 modeled, 0 in circuit, 0 absent | 76/76 catalogued |
| PER log-likelihood, 218 rows | -4,884.4 (203/218) / -4,935.8 (202/218) | saturated -4,396 |
| `check` calls (screen, required, grooming, Ir94e) | 104/104 (100%) / 104/104 (100%) | Shiu screen BA 0.818, required 0.417 |
| Aggregates (`screen`, `required`, `ir94e`) | 3/3 ok / 3/3 ok | 1.0, >=0.417, 1.0 |
| Relay calcium (Shiu, Sterne 2022 Fig 3) | 10/10 ok (ll -7) / 10/10 ok (ll -8) | G2N-1 +10.2, Clavicle +2.0, Usnea water |
| Plausibility (persistence, blank, GtACR1 residual) | ok / ok | all bounds satisfied |
| Gate, reported, lobe & rest checks | 16/16, 3/3, 9/9, 3/3 ok / 16/16, 3/3, 7/9, 3/3 | recorded margins and rest bounds |

**Open.** Shared `50 mM` controls have an irreducible floor of >=1 miss across the 27 control rows
(observed `G2N-1 SS56399/+` is `45/46 = 0.978` while `GtACR1/+` is `60/90 = 0.667` under the same
scalar probability in `joint.py`). Remaining PER misses (14 reducible + 1 irreducible on `87–88`)
concentrate on `50 mM Clavicle>GtACR1`, `100 mM Usnea>GtACR1` (`0.29–0.46` vs `0.08`), and
low-intensity activation slopes (`Clavicle`/`FMIn`/`Zorro` L1–L2).

**Traps.**
- Ignition: under about an 18 mV threshold the SEZ premotor network ignites under sugar within
  10-30 ms and the brain follows by 300 ms. Read per-cell persistence, not network means: a
  679-cell component can keep firing under a 0.1 Hz mean.
- Names: Shiu's types live in `synonyms`/`flywireType` (Clavicle ANXXX462a, G2N-1 GNG232, Zorro
  GNG215, Rattle GNG132, Usnea GNG175, Phantom GNG229, FMIn GNG197, Roundup GNG108, Fdg GNG588,
  Bract DNge173/174, Fudog DNg67, MN9 = v783 CB0701). Shiu 2022's source data mistypes SS43877.
- Dopamine, serotonin and octopamine spikes reach no membrane outside the joint's scoped routes.
- MN9's two cells have 6,012 and 556 inputs; the size rule makes the truncated one 11x as
  excitable. Under-traced cells are hyperexcitable.
- Seed noise moves MN9 by 1-2 spikes, the size of most feeding margins: read against a paired
  blank on the same seed, at 6 or more seeds.
- The readout absorbs misfit: three presentations each with one MN9 spike read 0.82 PER at
  beta 0.46; keep guess, lapse and line spread bounded.

## Olfaction: ORN -> PN -> LN

**Model.** ORNs are forced terminals at Dweck and Carlson 2023 per-type rates (0.4-28.4 Hz);
odours from DoOR on Hallem's scale through one Hill slope (0.68 per decade). The ORN->PN synapse
uses fast early-epoch recovery (`u = 0.18, tau = 55 ms`) paired with Nagel 2015's slow pool
(`u2 = 0.09, tau2 = 629 ms`, 25% slow charge) at `ORN_PN_GAIN = 0.07844 * 0.452 * 1.22`, plus Root
2008's 60 ms presynaptic GABA-B onto ORN terminals (`(("nt", "gaba"), ("class", "olfactory")) = (0, 3.0)`).
PNs use a 2-compartment passive cable resistance (`ALPN_G_SOMA = 0.62 nS`, `ALPN_R_TRUNK = 1.25 GOhm`,
`ALPN_R_MAX = 0.965 GOhm`) with Thevenin dendritic axial saturation (`R_AX = 0.039 GOhm`), rest
-44.8, threshold -24.0, tau 21.6 ms, adaptation 0.018, AL-dendritic compartment scaling
(`ARM["axon"] = "both"`), and excitatory GH146+ uPN readout (`_adPN`, `_lPN`). Chemical `ELN->ALPN`
is zeroed (`v2LN5` thermo/hygro LN excluded) and replaced by true chemical-blocker-immune `shakB`
gap-junction spikelet transfer (`GAP[(ELN, ALPN)] = (1e-5, 0.0755)`, forward-rectifying by anatomical
`eLN->PN` contacts), normalized by ORN -> gLN -> eLN (`9.2`), with `eLN`-only adaptation (`0.035`).

| Row | Model | Data |
|---|---|---|
| Rested uEPSC DM6/VM2/DL5/DM4 (Kazama 2008 Fig 4A) | 14.3/20.4/41.3/39.8 pA | 13.0/12.8/36.9/41.0 |
| VM2 20 Hz train, 10th/1st (Fig 8F) | 0.47 | 0.35 +- 0.1 |
| Train plateau at 50 Hz (Fig 9B) | 0.45 pA | 4.5 pA |
| DM1 input resistance (Gouwens Fig 1C) | 0.70 GOhm (2-compartment cable, `ALPN_R_MAX = 0.965`) | 0.88 |
| PN & LN rest (`rest.ALPN`, `rest.ALLN`) | inside recorded bounds (3/3 rest ok) | 1-5 Hz PN, 2-5 Hz LN |
| `check` lobe & odour rows (Bhandawat 2007 early epoch) | `9/9` lobe & `5/5` `odour_pn_inside` on `87–88` (`7/9` lobe, `5/5` odour on `100–101`; `VA2 > DM1` holds; live `ephaptic_rates` + `V_CHANNELS` on `DM4`/`DM2`/`DL1` + `RECEPTOR_KINETICS` on `VM2`) | 68-187 Hz across 7 glomeruli |

**Electrical coupling** (`model.GAP`): passive ohmic coupling plus depolarizing spikelet pulses
(`gap_sp`) on partner spike (`lif.gap`, GPU/CPU bit-exact), immune to chemical blockers. Forward-only
`eLN->PN` spikelets (Yaksi and Wilson 2010) replace the chemical proxy without shunting PNs or
destabilizing picrotoxin; `DNp01 -> TTMn/PSI` (`(0.015, 0.45/0.35)`, Phelan 2008), `APL <-> DPM`
(`(0.002, 0.0)`, Wu 2011), and `l-LNv <-> l-LNv` (`(0.004, 0.04, 0.04)`) are also active.

**Open.** PNs sit 16-17 mV under threshold; the DM1 resting ORN conductance reads about 3x too
high on three readings; above 20 Hz the recorded plateau falls with rate, which no release form
here produces. **Traps:** the PN rest is an input (the leak absorbs drive excess);
`ORN_SYNAPSE["K"]` is DM4's synapse joined to VM2's train; corrected potentials shift +13 mV but
reversals do not; `kazama.detect` saturates near 100 events/s.

## Mushroom body: KC, APL, MBON, DAN

**Model.** Bounded circuit (`kenyon.mushroom_body`): 4,064 KCs, 97 MBONs, 340 DANs, graded APL
(no spikes, one factor per delay block). KC rows from Chen 2026 (+13 mV); declared frame
`kenyon.FRAME = "inada"` (rest -60, Inada's thresholds). KC E_I -78.4 mV; KC->KC fast route zero.
APL 120 MOhm in the reference, 15 MOhm for odour rows. DPM is GABAergic (Haynes 2015).

| Row | Model | Data |
|---|---|---|
| APL-light saturation (Inada 2017 Fig 5D) | -9.76 mV | -10 |
| KC rate at -20 mV, a/b a'/b' g (Fig 2B) | 7.1, 14.6, 8.4 Hz | 20, 22, 17 |
| Recruitment (Turner 2008) | 15.0% (20.6, 11.1, 10.3) | 6 +- 5% (4.1, 10.7, 2.3) |
| Similar/dissimilar overlap ratio (Chen 2026) | 2.01 | 1.24 |
| Huang 2024 PPL1/MBON rates | all 11 within 5% | |

**Open.** Class order (a/b over a'/b' where Turner reverses it, tracking APL synapses per KC);
similar-odour overlap inherited from the PN-rate correlation of 0.96. **Traps:** take hold and
thresholds from one study (mixing gives 0.9% recruitment); always state the APL arm (it moves
recruitment 0.35% to 69%); model KCs have no spontaneous rate.

## Learning: the KC->MBON rule

**Model.** `plasticity.RULE`: bounded strength per KC->MBON pair and compartment in [0, 8], start
1; depression `w *= exp(-eta_a int k D)`, potentiation of the headroom by IP3 at each KC spike
(dopamine must lead). tau_k 1 s, eta_a 5.51e-5/ms, eta_e 0.0404. Dopamine: a pulse is 16 spikes
over 240 ms (Hige S2D), saturable clearance (100 ms low-level constant). Tonic KC 0.1 Hz, DAN
0.889 Hz; resting strength 3.27. Runs on the host (reference) or in the kernel's rule phase.

| Row | Model | Data |
|---|---|---|
| Handler 2019 Fig 6E forward/backward ratio (fit) | 0.358 / 2.24 | 0.356 / 2.350 |
| Handler Fig 2E timing curve (held out) | Spearman 1.00 | |
| Hige 2015 gamma1pedc forward LTD | 35% of charge | 70-90% |
| Hige backward pairing | 4.4-fold potentiation | no change |
| Aso & Rubin 2016 relief at 20-60 s | 0 | appetitive memory |
| Yang 2026 reminder recovery | impossible (affine updates) | 0.118 -> 0.537 |
| 19A old/new/lure: acquisition | 0.608 [0.41, 0.86] | |
| 19A: A minus lure; A kept after B | 0.099; 0.08 | bound 0.5; 0.8 |

**Open.** One pairing writes about 5% of MBON05's response against Hige's 80-90%; no store that
reads leave intact; the lure failure belongs to the KC code (all comparators fail it too); the
MBON->DAN loop's sign (Cohn excitation vs the GluClalpha route). **Traps:** under tonic activity
every cue-only read is a write (1.2% contrast per read); pins depend on the strength they were
solved at; a commanded KC cue never depolarizes KCs, so voltage gates are inert by construction;
`Connectome.silenced` removes every output, `Connectome.cut` one pathway.

## Learning battery (`learning/battery.py`)

Adult-fly learning as rows on each paper's own protocol, CS- and reciprocal groups included,
each scored by a margin against the learner's own reference memory. Eight core rows, three weak.

| Learner | Core | Weak | Wall |
|---|---|---|---|
| lookup table, Rescorla-Wagner | 2/8 | 0/3 | <1 s |
| sparse KC (Shen 2023) | 2/8 | 1/3 | <1 s |
| whole-MB rate model (`learning/mbrate.py`) | 7/8 | 0/3 | 35 s, 133 s recalibrating |
| the fly distilled (`learning/general.py`), on the fly's odour codes | 6/8 | 1/3 | 199 s |

**Rate model.** Every KC, MBON, MB DAN, APL, DPM and the 742 MBON-to-DAN interneurons on MaleCNS;
dopamine is a volume signal, each KC-to-MBON synapse reading its territory's pooled release.
Anchored: KC codes (Olsen, Turner, homeostasis); gains and rest rates (Huang 2024 spike rates;
the recurrent gain is flat in Huang's data and held within a factor of two of its first fit);
PPL1 reinforcer drives (Huang 2024), PAM sugar profile (Siju 2020, Zolin 2021, Yamagata 2016),
PAM shock signs (Cohn 2015, Jacob 2020: gamma4 and gamma5 silenced, the silencing outlasting a
pulse by 5 s so M6's potentiation survives training, Felsenberg 2018 Fig 6; beta'2mp and gamma3
excited at a tenth of PPL1-gamma2alpha'1's rate, under the write threshold, since M4's CS+
response stays above its CS- response, Owald 2015, and MBON-gamma3beta'1's block leaves 2 h
aversive memory intact, Aso 2014b Fig 6B); the most PAM-driving odour reaches PPL1's response to
OCT (9.3 Hz), under the threshold; readout from Aso 2014b's activation screen and 47
MBON-silencing results (Aso, Owald, Sejourne, Bouzaiane, Perisse, Berry, Pai, Jacob 2021), each
study tagged for leaving out, fitted from eight starts under a soft-L1 loss with a common-value
prior (sd 1; the connectome prior of per-synapse efficacy holds out equally, 301 against 312);
restoration by unpaired dopamine (Berry 2018) and active forgetting in gamma2alpha'1 (Berry 2018
Fig S2: the trace gone by an hour, time constant 30 min); relief cascade only in gamma1pedc and
alpha3 (Konig 2018, Hige 2015), saturating within one burst, so twelve shocks trigger the relief
three light pulses do (Aso and Rubin 2016) and the Tully CS- leaves MVP2's, M4's and M6's
responses where they were (Felsenberg 2018 Figs 3, 6: here 19.5, 17.9, 9.6 against 17.1, 18.9,
10.5 Hz naive); nitric oxide restoring tagged synapses toward naive (Aso 2019); sensory
adaptation to half over 20 s (Murmu 2011), recovering over 3 min (a minute after a 1 min odour
MBON-gamma2alpha'1 answers as before, Berry 2018 Fig 2; two CS+ re-exposures 1 min apart
extinguish nothing and 15 min apart do, Felsenberg Fig 1); MVP2's odour-evoked inhibition shunting
M4's and M6's KC drive per Hz of its rise (M6's CS+ 1.6 times naive an hour after training,
Felsenberg Fig 6C; M4's 1.56). Alpha3: PPL1-alpha3 sensitized by strong odour (Jacob 2021 Fig 4,
5.4-fold; dilute odours do not sensitize, Fig 4E), its synapses writable once primed (a proposed
metaplasticity), rate to Fig 5A (the pre-exposed odour keeps 0.30). Gamma2alpha'1's familiarity
write: the odour's own dopamine depresses primed KCs' synapses, rate to Jacob Fig 5C (the
pre-exposed odour keeps 0.32 of MBON-gamma2alpha'1's response; PPL1-gamma2alpha'1 grows on no
exposure, Fig 4C; a first exposure writes nothing, Berry Fig 2). Extinction: the CS+ after
training drives M6 above naive, M6 drives the gamma5 DANs (Felsenberg Fig 2; gain 360, the
battery's) past the write threshold, and PAM writes run at a hundredth of PPL1's rate, so a
re-exposure's write ends with the KCs' adaptation rather than at the loop's equilibrium and
spaced trials accumulate where massed cannot. Felsenberg's row runs on dilute odours, which
keep their code (learning is alike at 10^-3 and 10^-6, Fig S1B).
Passes acquisition (sugar 0.36, shock 0.46), generalization (the lure keeps 0.61), extinction
(two spaced CS+ undo 0.26 of the fear, two massed 0.23, two CS- 0.00; M6's CS+ response 21.1 Hz
before, 11.6 after, 12.9 naive; its gamma5 strength 1.0 to 0.42; MVP2's CS+ depression and M4's
potentiation survive, Felsenberg Figs 3D, 6E), reversal (0.79), trace (a 5 s gap keeps 0.76),
relief, latent inhibition (two spaced pre-exposures cost 0.47 of the sugar memory, one 4 min
0.10). The hour-old fear is 90% the CS+'s aversion and 10% the CS-'s safety; by the readout M6
carries 33% of it, MVP2 26%, M4 12%, gamma2alpha'1 10% (32%, 26%, 8%, 10% under the connectome
prior).

**Open.** Sharpening: differential and absolute training discriminate A from L alike (0.33 of the
fear). Barth 2014's effect is independent of the CS-'s order, needs the antennal lobe's lateral
inhibition and decorrelates the gamma lobe's codes (0.73 to 0.62), so it is a code-level change;
in this readout a symmetric suppression of shared KCs cancels, and a subtractive per-KC
inhibition with APL renormalization reaches the bar only at a 60% cut per exposure (A-L code
correlation 0.0, three times Barth's change), which destroys the codes of latent inhibition's
4 min exposure. Extinction passes by 0.01 on each side: at the gain where naive odours leave the
gamma5 DANs under the threshold (280) the loop undoes 0.18, since its fixed point removes at most
M6's 1.6-fold excess, and at 360 the strongest naive odour drives them to 17.6 Hz, a
familiarity write of a few percent a minute. The Owald M4/M6 necessities stay 1-3 SD off (the
model's M4/M6 blocks remove less than the fly's) and MBON-alpha2sc's (Sejourne, Bouzaiane) are
unfit, PPL1-alpha2alpha'2 answering shock at 0.3 Hz (Huang).

**Distilled.** `general.Learner` keeps the fly's design and rule under functional names and
drops the connectome: 21 modules, each an output whose drive is every active unit's plastic
strength, with a valence and a teacher; the design measured from the rate model as its linear
response to each module's strengths depressed to a quarter (valence, output-to-teacher
feedback), the teachers' drives from the units (the fly's KC-to-DAN synapses pooled per
compartment, or random wiring for other units), their naive feedback, and sugar's and shock's
signed drives (sugar inhibits PPL1); every mechanism of `mbrate` in module space (adaptation,
priming, sensitization, familiarity, forgetting, silencing, the saturating relief cascade, the
tag, the slow reward writes, the idle gate on restoration). On the fly's odour codes it passes
the same rows but extinction: two spaced CS+ undo 0.19 of the fear, two massed 0.16, two CS-
0.00, against the fly's 0.26, 0.23, 0.00. The missing quarter is MVP2's shunt, a product the
linear design carries only as a slope.

**Traps.** Every plain odour drives some DANs at 2-13 Hz (Huang); a write threshold between the
odour and reinforcer rates keeps exposure from writing (Berry, Hattori), checked for every odour,
and a PAM odour bound above it (18 Hz) let odour A alone depress its gamma3 synapses 90%, a fear
of A's identity. Dopamine read from the nearest single DAN lets one PAM-gamma5 cell at 40 Hz to a
naive odour write its entries. A relief cascade summing twelve shocks made the CS-'s safety 69%
of the hour-old index, which no CS+ write can touch. Subtractive feedforward inhibition at an
unmeasured gain made M4's CS- response vanish on a 14% MVP2 rise. Adaptation recovering over
792 s (Huang's fit) carried a re-exposure 13 min before the test into every read. The readout's
soft-L1 fit has several basins: one start put M6 and alpha3 at zero and inverted the sugar
memory. Synapse counts do not predict functional MBON-to-DAN weights (Huang's imply gains over
5-2300x).

## Raw bits (`learning/bits.py`)

Not a fly task: 24-bit random patterns, half good, half bad, each seen once with its outcome
(the distilled fly: the pattern through its random expansion, 2,000 units at 6% active, for
10 s with the outcome, then 10 s of nothing), answered by the sign of the value; against a
linear unit, a two-layer network (256 hidden) and a two-layer transformer over the bits as
tokens (width 32, pre-norm), each trained by Adam on the squared error with one or ten steps per
presentation. Every learner sees one stream per seed and block size. Three seeds, chance 0.50.

| learner (params) | P=4 | P=8 | P=16 | P=32 | P=32, a tenth of bits flipped |
|---|---|---|---|---|---|
| distilled fly (42,000 strengths) | 0.83 | 0.75 | 0.71 | 0.71 | 0.68 |
| linear, 1 step (25) | 0.67 | 0.54 | 0.65 | 0.59 | 0.59 |
| two-layer, 1 step (6,657) | 0.75 | 0.71 | 0.90 | 0.83 | 0.78 |
| transformer, 1 step (18,017) | 0.50 | 0.58 | 0.50 | 0.54 | 0.55 |
| linear, 10 steps | 0.83 | 0.83 | 0.88 | 0.72 | 0.70 |
| two-layer, 10 steps | 0.75 | 0.75 | 0.71 | 0.62 | 0.60 |
| transformer, 10 steps | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |

At P=8, after half the outcomes are reversed and that half seen once more: the fly answers the
reversed half 0.83 and the other 1.00 (the two-layer network at one step 0.17 and 0.92, at ten
0.67 and 0.67; the transformer 0.33 and 0.58). After a second block of 8 the fly keeps 0.67 of
the first (the two-layer network 0.58 at one step, 0.71 at ten). Offline, the two-layer network
needs 4-6 passes over the block of 32 to answer every pattern, the transformer 58-121, the
linear unit none within 200, though every block is linearly separable (a linear program finds a
separator at seeds 0-2) and the squared-error optimum classifies 0.97, 1.00 and 0.91 of them:
the loss stops it, not the 24 dimensions. What the fly's rule is: one pairing writes a
full-strength memory and one reverses it (a trial's dopamine depresses the active units'
strengths in seconds), and the same dopamine restores the strengths of units not active (Berry
2018), so every new outcome erases a share of every earlier memory of the same sign: a
recency-weighted store whose capacity under a stream is a handful of patterns, which is what its
rows measure (a single conditioning, a reversal, an extinction), not a classifier. Its
noisy-copy accuracy tracks its memory (0.03 lost at P=32, as the gradient learners lose 0.02 to
0.05). A nearest-neighbour memory answers this task's rows near 1.00, so the task shows one-shot
memory, not learning; its successor is the [Lobe](https://github.com/Skyway1111/Lobe).

## Vision and escape

Ache 2019 loom (r/v 10-80 ms) through LC4 and LPLC2 rates deconvolved from the GF voltage
(calibration only: no paper reports their spike rates), LPLC2 delayed 30 ms (the one latency that
best fits all nine recorded traces; 0 put the GF peak 45 ms early). GF R^2 0.90 at r/v 40 against
0.83 for Ache's own component fit; LC4 decay 10 ms against 9 (`loom 2/2 ok`). Escape readout is now
coupled through `shakB` electrical spikelets (`DNp01 -> TTMn` and `DNp01 -> PSI` in `model.GAP`;
`DNp01` at 80 Hz drives `TTMn` 180 Hz and `PSI` 30 Hz from 0 Hz rest). Visual LPTCs (`HSE`, `HSN`,
`HSS`, `VS`) run as graded non-spiking neurons (`GRADED`, `GRADED_V0 = -0.2 mV`) with octopaminergic
(`OA-*`) multiplicative `GPCR` gain (`2.5`, `oa_visual = 0.15`). Optic lobe: signed 4-hop polarity
matches 32/43 of Currier and Clandinin 2025's types; the separate graded rate model (`graded.py`) is
not coupled to the kernel.

## Whole brain

Franconville 2018 propagation (`propagation 6/6 ok` on seeds `87–88`, `5/6` on unseen `100–101` with
0 IS-P misses and 3 picrotoxin-censored pairs): balanced accuracy `0.838` against the synapse-count
model's `0.589`, Spearman rho `0.620` against `0.496`, `0` IS-P misses across both seed splits (with
`RECEPTOR_KINETICS` on `PFNm_*/PFNp_*` and `EPG` under `+uncalled`), `0%` E-PG / P-EN2 ignition, and
`0` picrotoxin censored pairs on `87–88`. Long brain<->VNC tracts carry 4-block (`7.2 ms`) axonal
conduction delays (`CONDUCTION_DELAY` via `long_ring`, local circuits and GF at `1.8 ms`);
`MUSCARINIC_ROUTES`, `EXCITATORY_GLUTAMATE_ROUTES`, `IH` rebound on `vnc_motor` pools, and all 13
kernel biophysical extensions (Track 1) are active. Linux CUDA kernel matches CPU bit-exact in f64
(`check --kernel`: 7/7 jobs identical, `grid 84 blocks`, `9.8 s`).

Whole-brain plasticity (`core/plasticity_engine.py`, `WholeBrainPlasticity`) runs 14 mechanisms
(`kc_mbon`, `compartment_learning`, `memory_phases`, `active_forgetting`, `nitric_oxide`,
`mb_interneuron_plasticity`, `memory_reevaluation`, `state_gated_memory`, `cx_map_plasticity`,
`fb_pattern_memory`, `habituation`, `synaptic_homeostasis`, `stdp`, `operant_learning`) over
356,026 disjoint MaleCNS edges live inside `Session`.

## Body, physiology and behaviour

MaleCNS includes the VNC (13,161 intrinsic, 6,365 sensory, 708 motor neurons), coupled to two
closed-loop embodiments through `core/body.py`, `core/physiology.py`, `vision/retina.py`, and
`embodiment/`:
- **Physiology & Efference Copy (`core/physiology.py`, `core/body.py`):** thirst (`ISN`/`LB3a`/
  `Usnea`), internal nutrient sensing (`Gr43a`/`IPC`), systemic hormones (`AKH`/`ILP`/`JH`/
  `ecdysone`), 225-cell circadian clock (7 Reinhard 2024 classes + 24 h PER/TIM/PDF), sleep
  (`ER5`/`dFB` Process S + downscaling), persistent states (`pCd`/`pC1`), mating/social state
  (`SAG`/`P1`/`aIPg`), 17-sensilla ORN ephaptic coupling (`ephaptic_rates`), and hemisphere-split
  `HSE`/`HSN`/`HSS`/`VS` LPTC efference copy (`100%` suppression of reafferent turning).
- **Compound-Eye Vision, CX Compass & Menotaxis (`vision/retina.py`, `embodiment/compass.py`):**
  2×720-ommatidia renderer driving MaleCNS LPTCs (`6` HS, `18` VS), looming VPNs (`126` LC4, `185`
  LPLC2), and the true 16-node alternating L/R `EPG` EB ring (`L1, R1, L8, R2, ..., L2, R8`; `46`
  EPG, `42` Delta7, `20` PEN1, `67` TuBu, `78` visual ER, `92` FC2, `24` PFL3 -> contralateral
  `DNa02`). Under CX-only `calibrate_compass` (`python -m learn2fly.embodiment.compass --exp all`):
  - **360° `EPG` bump (8 azimuths):** `mean R = 0.920` (`min 0.810`), circular `r = 0.924`, circular
    MAE `16.8°`.
  - **600 ms complete darkness + `PEN1` integration:** static `R = 0.954`, **`0.5°` drift**; `PEN1_L`
    shifts `+32.2°` CCW (`R = 0.89`), `PEN1_R` shifts `-120.7°` CW (`R = 0.69`).
  - **Closed-loop `EPG + FC2 -> PFL3 -> DNa02` menotaxis:** `±60°` perturbations converge to `3.7°`
    and `6.6°` (`5.2°` mean guided vs `73.0°` no-landmark control; `cx_map_plasticity |Δw| = 0.0728`).
- **Spatial Chemotaxis, Satiety & Appetitive Associative Memory (`embodiment/arena.py`,
  `embodiment/foraging.py`, `embodiment/experiments.py`):** strictly appetitive/neutral protocols
  under `calibrate_foraging` (`python -m learn2fly.embodiment.foraging --exp all`):
  - **Cross-arena spatial chemotaxis** (`14.0 mm` start, 4 symmetric headings, bilateral `ORN -> ALPN
    -> LH -> LAL011/CRE015/LAL083 -> DNa02/DNb02`): gradient reaches `min 6.58 / end 8.64 mm`
    (`ΔDist +7.42 mm`, `DNa02 align +10.0 Hz`) vs uniform-odour control (`min 10.57 / end 19.04 mm`,
    `DNa02 align +2.9 Hz`).
  - **Hunger & thirst satiety shutoff:** sucrose `MN9 90.0 -> 0.0 Hz` (`hunger 0.65 -> 0.03`,
    `treh 1.46`, `fruc 0.48`); water `MN9 60.0 -> 0.0 Hz` (`thirst 0.60 -> 0.20`).
  - **Closed-loop strictly appetitive memory** (`3-octanol` vs `4-methylcyclohexanol`, sucrose +
    `PAM` LTD on `KCg-m -> MBON01/MBON27`, zero shock): `OCT+` (`active|Δw| = 0.413`, `1,812` edges,
    `PI_A = +0.403`), reciprocal `MCH+` (`active|Δw| = 0.542`, `1,367` edges, `PI_A = -0.090`), naive
    `PI_A = +0.128` -> **Reciprocal Learning Index `+0.247`**.
  - **Arena baseline (`experiments.py`):** optomotor `-60.0° / +59.0°` (`100%` efference-copy
    suppression), unprompted free-roaming `55.03 mm` (`2.33 bits` turning entropy, `19` tiles).
- **Full 3D Articulated FlyGym 2.1 / NeuroMechFly v2 (`embodiment/vnc_locomotion.py`,
  `embodiment/flygym_bridge.py`):** 381 leg MNs mapped across all 42 MuJoCo leg DOFs (6 legs x 7
  antagonistic joints), 650 leg proprioceptors (FeCO subtypes verified against direct `Ti flexor`/
  `Ti extensor` synapses), and 1,903 leg tactile afferents. Under VNC-only `calibrate_vnc`
  (zero Python CPGs; real MaleCNS VNC quadrature interneurons + FeCO feedback):
  - **GPU VNC audit (`audit_vnc`):** `p9_bolt 107.2 Hz`, `p9_bdn 103.5 Hz`, `steer_left` (`coxaL/R
    80.9/186.8 Hz`) vs `steer_right` (`184.6/94.3 Hz`), `mdn 113.3 Hz`, `feco_t1l` pure ipsilateral
    (`LF 9.04 Hz` vs `RF 0.00 Hz`), `gf_escape` (`TTMn 180 / PSI 30 Hz`).
  - **Headless 3D MuJoCo (`MUJOCO_GL=egl`, CUDA MaleCNS, `mode="direct_mn"`, ZERO CPG):**
    - Forward (`1.0 s`): **`dx = +6.10 mm` (`6.19 mm/s`)**, `d_yaw = +0.59°`, `contacts = 2.97/6`,
      `12–15` lifts/leg (`duty 0.495`), real tripod alternation `(LF-LM -0.42, LF-RF -0.63, LF-RM +0.71)`.
    - Steering (`0.8 s`): `steer_left +18.06°` vs `steer_right -34.68°` (`52.74°` opposite-sign
      separation).
    - Backward (`0.8 s`, `MDN`): **`dx = -2.22 mm` (`2.82 mm/s`)**, `contacts = 3.04/6`.
    - `dn_hybrid` comparison (`0.6 s`): `+3.21 mm` (`5.71 mm/s`), `+48.26°` yaw, `3.03/6` contacts.
- **Long-Horizon 24h Unprompted Agency & Rewired-Connectome Materialism Test (`embodiment/agency.py`):**
  Unprompted 24-hour simulated circadian lives (`10 s` continuous GPU spiking time, `phys_time_scale =
  8640`, live `Physiology` + `WholeBrainPlasticity`, strictly benign/appetitive world) comparing the
  unified MaleCNS connectome against a 99.95%-rewired, 528-stratum superclass-block, exact-in-degree
  and exact-out-degree matched null (`in_deg_err = 0`, identical E/I weight multisets & biophysics):
  - **Raw undirected wandering survives rewiring:** `path 153.7 mm` (`69` tiles) intact vs `155.6 mm`
    (`71` tiles) rewired.
  - **Connectome-specific emergent agency:** intact MaleCNS exhibits richer sensory-guided turning
    (`3.31` vs `2.06 bits`), smoother `EPG` heading tracking (`R 0.890 / cont 0.958` vs `0.827 / 0.839`),
    sleep-induced slowing (`awake -> sleep: 20.2 -> 12.4 mm/s, -38.6%` vs `16.3 -> 16.5 mm/s, +0.9%`
    rewired), active foraging & satiation (`intact_s1`: `minFood 1.6 mm`, `MN9 310 Hz`, `eaten 0.56`,
    `hunger 0.55 -> 0.00` vs `rewired_s1`: crossed onto patch at `5.0 mm` yet `MN9 20 Hz`, `eaten 0.00`,
    `hunger 0.55 -> 0.92`), and selective sparse MB plasticity (`plast_kc_mbon 0.00032` unfed /
    `0.00837` fed vs catastrophic `0.9075` synaptic runaway across `32,553` edges in the rewired null).

## Biological microcircuit (EM optic lobe, 3D cables, transcriptomics, development)

Four standalone microcircuit modules replace hand-engineered shortcuts with real MaleCNS anatomy,
gene expression, and developmental self-organization:
- **Live 103k-Neuron EM Optic Lobe (`vision/em_optic_lobe.py`):** runs all `103,268` MaleCNS optic-lobe
  neurons (`12,474,698` EM synapses) + `OL -> TuBu01–10` (`156` cells) live on CUDA (`12.4 ms` per
  `20 ms` step) from `4,107` real `R1–R8` photoreceptors (`98.5%` retinotopy via `rf_x`/`rf_y`), with
  zero Python HRC math. Reproduces `12/12` ON/OFF polarity (`L1/L2/L3`, `Mi1/Mi4/Tm3/T4a` ON,
  `Mi9/Tm1/Tm2/Tm9/T5a` OFF), emergent direction selectivity (`T4a` DSI `+0.31/+0.26`, `T4b`
  `+0.56/+0.39`, `HSE` `+0.56/+1.00`, `HSN` `+0.36/+0.95`, `VS` Up/Down `+1.49 mV`), retinotopic
  `TuBu` bar shift (`-45° -> -43.3°`, `+45° -> +51.1°`), and closed-loop CW/CCW optomotor turning
  (`-11.98°` vs `+15.31°`, `DNp15 ±40 Hz`) with Python shortcut vision disabled.
- **Real 3D EM Multi-Compartment Cable Neurons (`build/build_compartments.py`, `core/compartments.py`):**
  expands `165,122 -> 169,529` nodes (`+4,407` real 3D EM neuropil compartments across `2,489`
  multi-arbor neurons and `4,407` ohmic axial `GAP` links, conserving all `124,025,046` contacts to
  `0.0` diff) directly on the unmodified CUDA kernel (`max|V_cpu - V_gpu| = 0.000e+00 mV` f64 parity;
  whole-brain rest `0.461 Hz`, `censored=False`). Naturally de-shunts `DNa02@LAL` at 1× raw weights
  (`0.0 Hz` 1-comp → `25.0 Hz` multi-comp under 100 Hz `PFL3`; cable gradient `LAL +9.29 -> VNC
  +0.33 mV`) and isolates `PEN1` PB dendrites from EB axons (`3.06×` stronger PB SIZ drive, zero
  manual EB zeroing).
- **scRNA-seq Receptor, Ion-Channel & Neuropeptide Atlas (`build/build_transcriptomics.py`,
  `core/transcriptomics.py`):** parses Davie 2018 (57k whole-brain) + Özel 2021 (adult optic-lobe)
  across `117` genes × `321` cell types (cross-atlas Pearson `r = 0.945`), mapping `77,518` MaleCNS
  neurons across `648` specific cell types (`98.7%` with NT-class fallback) and `5,698` wireless
  neuropeptide-receptor pairs across `14` active peptides. Derives cell-type biophysics (`ga`, `bk`,
  `ih`, `tau_e/i/gs/gb`, `gain`, `gpcr`) from `12` universal global constants (`+29` GPU families,
  whole-brain CUDA rest `0.040 Hz`, `censored=False`).
- **Developmental Self-Organization (`embodiment/development.py`):** grows calibrated microcircuits
  without hand-stamping (`39.0 s` total on CUDA + MuJoCo, strictly benign protocols):
  - *Intrinsic homeostasis (`grow_homeostasis`):* self-tunes `EPG`, `Delta7`, `KCg-m`, `ALPN`, `DNa02`,
    and `vnc_motor` from `9.75 -> 0.97 Hz` mean target error (`rest 0.237 Hz`, `censored=False`).
  - *Unsupervised `ER_vis -> EPG` visual compass (`grow_visual_compass`):* from uniform juvenile
    weights (`r = 0.000`, `mean R = 0.143`, `MAE = 55.6°`), anti-Hebbian GABAergic LTD during gentle
    rotation grows a map with template `r = 0.787`, **`mean R = 0.937`**, **`circ_r = 0.939`**, and
    **`MAE = 12.5°`** (zero stamped cosine matrix).
  - *Motor-babbling VNC reflexes (`grow_vnc_reflexes`):* `0.72 s` of gentle spontaneous leg twitches
    in 3D MuJoCo refines `266,674` real `FeCO -> IN -> MN` synapses, lifting ipsilateral `FeCO_T1L ->
    LF MN` from `2.06 -> 32.75 Hz` (`41.1×` selectivity), `P9/Bolt -> leg MN` `0.14 -> 2.66 Hz`, and
    closed-loop MuJoCo `FeCO -> leg MN` gain `0.014 -> 0.567` (`4.90/6` upright contacts).
- **Single Unified Brain & Zero-Cheat Empirical *Drosophila* Behavioral Validation (`core/unified.py`,
  `embodiment/flight.py`, `embodiment/flight_arena.py`, `embodiment/mujoco_fly3d.py`,
  `embodiment/living_fly.py`, `embodiment/agency.py`, `embodiment/behavior_check.py`):**
  `unify_brain` composes `calibrate_compass` (real MaleCNS `MeTu -> TuBu -> ER_vis` retinotopy
  across `78/78` `ER_vis` cells), `calibrate_foraging(preserve_antennal_lobe=True)` (sum-preserving
  Gaudry 2013 ipsilateral `ORN -> ALPN/eLN` + Olsen & Wilson 2008 bilateral `ORN -> GABA ALLN`),
  `calibrate_vnc`, real MaleCNS GABAergic stop-to-feed (`Fdg/Rattle/LB3 -> GNG458` + VNC descending
  brakes `DNg38/DNge101/DNge067/DNge098/DNge146/DNg60/DNg103/DNge051`, `-15.5k` real synapses into
  VNC) and stop-to-groom (`aDN1/aDN2 -> DNge129`, `-9.6k` real synapses into VNC), Davie/Özel
  transcriptomics (`preserve_recorded=True`), `calibrate_flight` (`24` `DLMn/DVMn` wing power MNs,
  `b1/b2` + `13/13` steering MNs, `35` flight power DNs `DNg02*`/`DNp31`/`DNa08`/`DNp03`, `4`
  landing DNs `DNp07`/`DNp10`, `3/3` saccade DNs `DNbe001`/`DNa04`/`DNa15`, `203/132` `JO-C/E`
  wind mechanosensors gated by `CB0356/LAL011 -> PS230`, `752/743` `LC10/11/12` VPNs → `DNa10` +
  `AOTU` push-pull, zero synthetic edges), and `14` 3D EM cable families (`168,610` compartments).
  All embodiments run strictly zero-cheat (no Python landmark shortcuts, resting/saccade coin
  flips, local-search timers, synthetic dust timers, hard kinematic sleep/grooming freezes, or
  external `DNp09` wake forcing).
  - **`check --unified` (fast):** **`0 problems`** (`45.4 s`; `rest state 0.06 Hz`, `1,368` cells,
    `config 55/55`, `gate 16/16`, `reported 3/3`, `lobe 9/9`, `rest 3/3`, `calls 104/104`,
    `aggregate 3/3`).
  - **`behavior_check --exp all --seed 1` (38/41 pass across 7 domains on the `0 problems` unified brain):**

    | Benchmark | Model | Real Fly Range | Source |
    |---|---|---|---|
    | `opto` CW / CCW / sep (100% EM OL) | `-38.3°` / `+19.9°` / `58.2°` | `[-180,-3]` / `[3,180]` / `[10,360]` | Götz 1968 |
    | `cx_em` `mean_R` / `circ_corr` (100% EM OL, 4 az in `±165°`) | `0.826` / `0.894` | `[0.4,1]` / `[0.5,1]` | Seelig & Jayaraman 2015 |
    | `mj` speed / contacts / step Hz / duty / `lfrf` / `lfrm` (`calibrate_vnc=False`) | `4.87 mm/s` / `3.41` / `15.2 Hz` / `0.568` / `-0.387` / `+0.475` | `[3.5,25]` / `[2.2,4.2]` / `[6,20]` / `[0.35,0.7]` / `[-1,-0.2]` / `[0.2,1]` | Mendes 2013; DeAngelis 2019 |
    | `roam` active spd / walk frac / bout CV / turn kurt / peak turn / thigmotaxis / wall `aDN` | `19.8 mm/s` / `0.855` / `2.19` / `-0.387` (MISS) / `4.26 rad/s` / `0.79` / `20 Hz` | `[5,25]` / `[0.15,0.92]` / `[0.5,5]` / `[1,100]` / `[1.5,10]` / `[0.45,0.98]` / `[15,400]` | Martin 2004; Geurten 2014; Besson 2005; Hampel 2015 |
    | `circ` sleep h / unclamped sleep spd / awake-sleep / intact-rewired `EPG R` | `6.48 h` / `0.68 mm/s` / `18.3 mm/s` / `+0.326 dR` | `[3,14]` / `[0,1]` / `[3,30]` / `[0.05,1]` | Shaw 2000; Geissmann 2019 |
    | `forage` `DNa02 align` / unclamped `stop_to_feed` / satiety `MN9` early→late / `chem_dDist` | `+2.12 Hz` / `0.432` / `73.8→5 Hz` / `+0.778 mm` (MISS; `end` beats ctrl `+2.77 mm`) | `[1,200]` / `[0,0.7]` / `[20,400]→[0,10]` / `[1.5,20]` | Rayshubskiy 2020; Bidaye 2020; Shiu 2022; Gaudry 2013 |
    | `flight` (3D dome) airborne / cruise / sacc rate / sacc peak / Lévy $\mu$ | `1.00` / `163 mm/s` / `2.88 Hz` / `1,324°/s` / `1.54` (`1.64`, `w_Levy 0.77` standalone) | `[0.8,1]` / `[100,450]` / `[0.5,4]` / `[400,3500]` / `[1.1,3]` | Reynolds & Frye 2007; Tammero 2002; Muijres 2014 |
    | `flight` (odour, object, PAM) upwindV / `dMinDist` / `obj dErr` / `DNa10 align` / `PAM dw` / `Recip LI` | `+87.8 mm/s` / `+2.29 mm` (MISS; `+22.1 mm` standalone) / `+55.3°` / `+64.8 Hz` / `0.950` / `+0.042` | `[15,350]` / `[5,400]` / `[15,180]` / `[10,300]` / `[0.05,7]` / `[0.01,1]` | van Breugel 2014; Land & Collett 1974; Hige 2015; Tempel 1983 |
    | `flight` (50-DOF MuJoCo 3D) `max_z` / wingbeat / flight speed (`final_z 1.19 mm`) | `66.9 mm` / `203 Hz` / `237 mm/s` | `[15,250]` / `[140,240]` / `[80,450]` | Dickinson 1999; Frye & Dickinson 2007 |

  - **Open / calibrated vs emergent.** Three single-seed misses remain: `forage.chem_dDist`
    (`+0.778 mm`, though `DNa02` aligns `+2.12 Hz` vs `-0.9 Hz` uniform and `end` beats uniform by
    `+2.77 mm`), `roam.turn_kurtosis` (seed-sensitive `-0.387` vs `+5.32` prior run), and
    `flight.odour_dMinDist` (seed-sensitive `+2.29 mm` vs `+22.1 mm` standalone while upwind surge
    stays `+87.8 mm/s` at `73.3 mm` min dist). VNC tripod stepping and flight/anemotaxis/object
    gains rely on rescaling existing signed MaleCNS synapses (`calibrate_vnc`, `calibrate_flight`),
    wing aerodynamics use a quasi-steady blade-element force/torque model rather than CFD, and
    circadian/sleep/hunger variables evolve via host-side ODEs in `Physiology`.
