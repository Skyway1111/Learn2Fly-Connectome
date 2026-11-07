# Findings

What the model does against each body of data, as of 2026-11-06. Observations are the
papers'; model values are this repository's. Older experiment logs are in git history
(`git log -- research/`).

## Feeding: proboscis extension (the active front)

**Data.** Shiu, Sterne 2022 PER counts over 213 conditions (Figs 1D/E, 2D/E, 4, S2B/C),
Shiu 2024 Table 9A and its 99-type activation screen (13 positives), required silencing
(Supp Table 2), grooming and Ir94e calls, relay calcium (Shiu, Sterne 2022 Fig 3).

**Model.** `learn2fly/model.py` (values from joint-4a trial 0, refit by a development compass on
the fast read; `check --full` 66 problems, from 99):
- The sugar pathway at 8x efficacy (`PATHWAY_GAIN`): the second-order relays' edges onto Rattle, Fdg,
  Bract and MN9's whole excitatory premotor population (20+ synapses onto MN9), the middle stage's onto
  Bract and those premotor cells, and the premotor cells' onto MN9; every inhibitory edge onto the
  pathway at 2x (`PATHWAY_INHIBITION`); every unforced central cell adapts (spike-triggered slow K+,
  0.05). Under the size rule alone no stage reaches MN9 (Roundup at 40 Hz drove MN9 to 3.5 Hz); with the
  gain the premotor excitability offsets older fits needed (-11.5 mV threshold, +7 mV drive) go to zero,
  ending the spontaneous premotor volleys that fired MN9 under unrelated stimuli. A gain on every later
  stage (not the premotor population) made Bract and Roundup necessary, where flies need neither.
- Feeding-scoped base: male-specific central excitation halved; 40 ms equal-area excitation on
  the 424 cells with at least 20% gustatory input; Ir94e relays' inhibition x2; AN08B113
  self-loop x0.75 (breaks a latch); descending, central, SEZ cholinergic, MN9 and premotor drives
  and thresholds as knobs.
- A spike-triggered slow K+ (adaptation about 0.04) on the 668-cell excitatory SEZ latch
  component; without it sugar leaves that network firing indefinitely.
- Hunger raises efficacy at the sugar receptors and at G2N-1 and Clavicle; all GABA onto the LB3
  sweet terminals rides the slow GABA-B route (Chu 2014); dopamine, serotonin and octopamine act
  through six slow-route coefficients scoped to GNG and PRW; Usnea gets a slow peptide route;
  bristle touch drives `BM_Taste`; resting drive on the 108 MN9/MN4 inhibitors.
- Readout: a Weibull in the peak 200 ms rate of MN9 and MN4a/b, guess and lapse bounded by
  measurement, each line log-normal over dose ladders, fitted by marginal likelihood per read.

**Scores.**

| Row | Model | Data / Shiu's model on MaleCNS |
|---|---|---|
| PER log-likelihood, 213 conditions | -5,759, 179 of 218 rows inside p 0.01 (model.py, 2 seeds) | saturated -4,396 |
| Screen balanced accuracy (`check`) | above 0.817 at model.py, 1 seed: kitty false, clavicle, marge, phantom, tentacular missed | Shiu 0.818 |
| Required | 0.407-0.417 (`feeding-pair`) | 0.417 |
| Grooming, Ir94e calls | 1.0, 0.5 at model.py | 1.0, 1.0 |
| Activation of Phantom | Scapula 3.7 -> 2.3 Hz, GNG120 stays 2.7 mV under threshold: no PER | flies extend 68-93% |
| Silencing Rattle, Usnea at 50 mM | no change; Phantom raises MN9 x2.7 | 47 -> 13/60, 32/40 -> 6/44; Phantom none |
| Relay calcium, 1 M sucrose | Usnea 225, Phantom 218, G2N-1 86 Hz s (order inverted) | G2N-1 +10.2, Clavicle +2.0, Usnea 0 |

**Open.** Necessity is inverted: the second-order relays act net suppressive through
feedforward inhibition (GNG130, GNG041, GNG029), and Roundup is a false bottleneck in every model,
Shiu's included. Recruiting the relays costs 300-600 nats or ignites. Usnea is water-driven in
flies (29 of 77 LB3 cells, all LB3a, are water cells by output fingerprint) but the model's top
sugar relay; joint-6 was testing five receptor-boundary arms when stopped. Without its fitted
offsets the SEZ is a switch: MN9 0 Hz below 30 Hz input, 109 Hz at 100.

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
has two release resources (u 0.2243, tau 3,507 ms on ge; u 0.09, tau 629 ms on gs, 19.8% of the
charge) at gain 0.07844, set so the median DM6 connection gives Kazama's 6.19 mV uEPSP. PNs are
point LIF (rest -44.8, threshold -27 assumed, tau 21.6 ms), leak solved as rest minus the
mean-field ORN drive. eLN->PN and eLN->eLN are zeroed (electrical, not modelled); GABA-B rows
exist but are off.

| Row | Model | Data |
|---|---|---|
| Rested uEPSC DM6/VM2/DL5/DM4 (Kazama 2008 Fig 4A) | 14.3/20.4/41.3/39.8 pA | 13.0/12.8/36.9/41.0 |
| VM2 20 Hz train, 10th/1st (Fig 8F) | 0.47 | 0.35 +- 0.1 |
| Train plateau at 50 Hz (Fig 9B) | 0.45 pA | 4.5 pA |
| DM1 input resistance (Gouwens Fig 1C) | 0.34 GOhm | 0.88 |
| PN rest (Kazama 2009; Turner 2008) | median 0 Hz | 1-5 Hz |
| ORN->PN transform, 7 glomeruli (Bhandawat 2007) | r 0.52, PN 0-80 Hz | r > 0.8, PN 68-187 Hz |
| `check` lobe rows | 0 of 9 | |

**Electrical coupling** (`model.GAP`, eLN with PN, reciprocal, nS per contact) fitted with the lobe's
operating point by CMA-ES, eLN-eLN chemical recurrence on or off and ORN-to-LN drive 1x or 3x: at most 4
of the 10 lobe rows; DL1 stays at 0 Hz (Bhandawat: 91) and DM3 at 4-28 (156). Fig S2 shows DL1 PN onset
transients under flat ORNs for most odours. The model's eLNs barely move at onset (-51.2 to -51.8 mV,
0.1 to 1.4 Hz): they take 25% of their input from ORNs, behind release depleted to 11% at rest, while
DL1 PNs hyperpolarize 8 mV. Coupling strong enough to matter (1e-2 nS per contact) clamps PNs to the
eLN population's voltage, so even VM2 stops firing: a passive junction sampled once a block shunts, and
this LIF has no spike waveform to pass as a spikelet, which is how eLN spikes excite PNs. GAP stays 0
until a spikelet term exists. With eLN-specific ORN drive at 4x the lobe fit holds 5 of 10 rows.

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
memory, not learning; [design.md](design.md) checks the successor proposals on harder streams.

## Vision and escape

Ache 2019 loom (r/v 10-80 ms) through LC4 and LPLC2 rates deconvolved from the GF voltage
(calibration only: no paper reports their spike rates), LPLC2 delayed 30 ms (the one latency that
best fits all nine recorded traces; 0 put the GF peak 45 ms early). GF R^2 0.90 at r/v 40 against
0.83 for Ache's own component fit; LC4 decay 10 ms against 9. No escape readout: GF->TTMn and GF->PSI are
electrical and the graph is chemical. Optic lobe: signed 4-hop polarity matches 32/43 of Currier
and Clandinin 2025's types; the spiking network passes nothing beyond the forced photoreceptors;
the separate graded rate model (`graded.py`) is not coupled to the kernel.

## Whole brain

Franconville 2018 propagation: balanced accuracy 0.723 against the synapse-count model's 0.589,
rho 0.529 against 0.496; inhibitory pairs read 0 and picrotoxin censors 6 of 13 pairs.

## Body and behaviour (not started)

MaleCNS includes the VNC (13,161 intrinsic, 6,365 sensory, 708 motor neurons), so descending
neurons reach motor neurons without a hand-written VNC. MN9 is the only motor readout in use.
Candidates: FlyGym / NeuroMechFly v2 (42 position-controlled leg DoFs, MuJoCo, Apache-2.0) and
flybody (102 DoF, MuJoCo). Two lessons from other projects: a trained decoder carries behaviour on
its own (67.5% of rewired connectomes hover as well in one project), so run null-connectome
controls; and motor output from 2-3 hand-picked descending neurons is a controller, not a brain.
Dallmann 2025's proprioceptor recordings are the natural first replay test.
