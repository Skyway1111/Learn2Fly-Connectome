# The joint model

Matthew, 2026-11-04: build the mechanisms the biology requires and the model lacks, then fit them
all at once against every hard criterion. Constraints may depend on several missing pieces at once,
so a row-at-a-time search can fail to find a solution that exists. Hard criteria are observed
values; unobserved quantities are bounded for plausibility alone ([contract](contract.md)). The
starting point is [the scoped baseline](feeding-scoped.md) and [the network stabilizer](feeding-stabilizer.md).

## Mechanisms

| # | Mechanism | Evidence it exists | Model status | Fitted parameters |
|---|---|---|---|---|
| 1 | spike-frequency adaptation | intrinsic K+ adaptation is near universal; the SEZ network needs a stabilizer | native rule field `adapt` (knob field `adaptation`) writing `gb`, refused on presynaptic terminals | strength on the stabilizer scope |
| 2 | hunger state at the sugar receptors and at G2N-1 and Clavicle | Shiu, Sterne 2022 Fig 4 and Discussion: "sensory neurons and two second-order neurons" | one state per preparation (fed 0, 24 h `s24`, 48 h 1) setting efficacy (`gain`: transmitted events, depletion unchanged) to 1 + a s | `s24`, `a_grn`, `a_g2` |
| 3 | GABA-B at the sweet terminals | Chu et al. 2014 | `@presyn=1:563`: every GABA synapse onto LB3 on the slow route; the terminal's `gb` divides release at the `presyn` field's strength | knob `sweet terminal GABA-B` |
| 4 | neuromodulation (DA, 5-HT, OA) | GPCR action is near universal; Rattle and Bract send 6 to 9% of their output to the dopamine pair GNG665 | a modulatory sender's synapses in the feeding territory (GNG, PRW; `build_modulatory_roi`) feed the slow routes, `gs` for a positive coefficient and `gb` for a negative one. Sensory senders are excluded | six effective coefficients, transmitter × target group (cholinergic; GABA, glutamate, histamine), ±0.3 slow weight per synapse |
| 4b | Usnea's peptide | Usnea's Amontillado knockdown (Shiu 2024); target and action unknown | Usnea's targets take a second, slow excitatory route besides its GABA; at a terminal, `gs` multiplies release | `peptide`, ≥ 0 |
| 5 | the sensory input | [sugar input](sugar-input.md) | commanded LB3 rates; a presentation also touches the labellar bristles (`BM_Taste`) | 50 mM, 100 mM and 1 M rates, increasing; `touch` |
| 6 | the extension readout | Shiu 2022 names MN4, 6, 7 and 9 as extending segments (McKellar 2020: m9 rostrum, m4 haustellum, m6 and m7 labella); a silent motor pool moves nothing | the peak 200 ms per-cell rate of the rostrum (MN9) and haustellum (MN4a, MN4b) pools; a read extends by a Weibull in that rate, a fly when any read does, with guess and lapse rates; reads conditionally independent | λ, β, lapse; guess under the light-only controls' 95% upper limit (5 of 917: 0.0127) |
| 7 | flies are a population | graded fractions across light | each effector runs on a dose ladder (CsChrimson 0.05 to 15.8 nS, receptors 3 to 300 Hz, GtACR1 0.5 to 16 nS), refined twice at every interval where a pool's peak jumps 5 Hz; an individual's level is log-normal around its line's, a line's around the light map's, integrated out per line by marginal likelihood | light maps (inside the ladders), GtACR1, σ per effector, τ ≤ 0.3 |
| 8 | premotor operating points | no recordings; the generic 20 mV gap | fitted offsets | per-group threshold, inside plausibility |
| 9 | tonic inhibition of extension | Phantom, GABAergic, extends the proboscis (Fig 1D, Fig 4), so an inhibitor of extension is active at rest (Shiu 2022) | resting drive on the 108 other cells with 5 or more net inhibitory synapses onto MN9 and MN4 (under the 20 onto MN9 its premotor group takes), and on MN4 | two drives |

Parameters 6 and 7 are profiled inside each read by bounded L-BFGS-B, so they cost no simulation.
- **Integration:** an individual's spread exactly (the ladder's piecewise-linear interpolation under
  a normal has a closed form); a line's by a trapezoid over its posterior support, found on a coarse
  grid. Brute force agrees within 0.003 nats at the spreads' extremes.
- **Ladder resolution, unresolved:** on joint-3's trial 39 the first refinement pass moved the
  log-likelihood 201 nats and the second 14. Finalists whose ranking turns on differences of that
  size are refined further.
- **τ ≤ 0.3, a provisional regularization arm, not a measurement.** Same-type line pairs (Figs 1D,
  1E, 2D, 2E, supplements 2B and 2C) give a behavioural logit spread of 0, 95% upper limit about
  0.27; dividing by Fig 4's slopes gives 0.2 to 0.3 in log dose, but the slope belongs to those lines
  at their doses, and saturated pairs carry little information. Unbounded, τ reached 2 and gave Fdg's
  line 35 times the light's expression, evidence of compensation, not of the cutoff. Finalists are
  compared under a weaker bound on cached ladders; to come, τ estimated inside the dose-response
  likelihood with type-level freedom.
- **GtACR1, assumed to suppress strongly** (Mohammad 2017 shows effective behavioural inhibition and
  calibrates no residual): over a new line's population and each fitted line's posterior, a silenced
  type firing 1 Hz or more under sugar keeps at most a quarter of it, one sensitivity setting,
  penalized in the readout's fit and the score alike. Bounded on the average alone, fitted lines
  escaped it (Usnea SS37122 kept 72%); bounded per line, joint-3's trial 39 loses 135 nats, the
  network's silencing error. Complete silencing (the top rung) is read on finalists as a limiting
  diagnostic.

Approximations, declared:
- **Pooled dynamics:** modulation, the peptide and adaptation share `gs` and `gb` with the synaptic slow routes.
- **Effective groups:** the coefficients are responses of declared groups, not receptor identities.
- **A terminal's release:** gb divides release probability, 1 / (1 + presyn gb / PRE_HALF), for the
  event and the depletion alike. gs multiplies the event alone, (1 + gs / PRE_HALF), as efficacy
  does, so the resource stays in [0, 1]. PRE_HALF is the ORN terminal's (Nagel 2015). presyn is
  also the terminal flag, so its knob refuses zero.

Excluded readouts: MN7 abducts the labella, MN1, MN2D and MN2V retract the rostrum, and MN3 flexes the haustellum.
Assumed: Fig 4 used one line per type, fed and deprived alike; a line's CsChrimson and GtACR1
expression are independent; doses under a ladder's first rung act as its unstimulated reference.

## First reads

Default identity, fed and deprived graphs, seeds 87 to 90 (`data/solver/joint-first.log`,
`joint-diag.log`, `joint-pools.log`):
- **Activation:** Zorro, Rattle, Usnea, Phantom and Bract leave MN9 at 0 Hz even at 20 nS. The
  cells themselves fire at 170 to 440 Hz. Flies extend on 76 to 100%.
- **Silencing:** removing Rattle or Usnea leaves MN9 unchanged; flies drop to 0.22 and 0.14 at 50 mM.
  Shiu's model on MaleCNS gets the same three types backwards: Rattle, Zorro and Usnea silenced
  raise MN9 1.21 to 1.40 times.
- **Routes:** Rattle, Zorro and Bract reach MN9 net inhibitory through GNG130 and DNge051 (GABA),
  and drive MN2Da. Usnea's output is 37% onto LB3 terminals, inert while terminals are forced. The
  shared readout fit degenerated to 0.5 everywhere.
- **Modulation prototype** (`joint-modproto-sez.log`, sender-name scope): dopamine onto cholinergic
  targets at +0.2 drives MN9 to 95 to 112 Hz under Rattle, Bract or Zorro activation, through the
  GNG665 loop, with no ignition. At +0.5 every seed ignites. It latches after the light, and
  Rattle's silencing still changes nothing.
- **Touch is not Rattle's missing input on this anatomy:**
  - The bristles (`BM_Taste`) reach MN9, MN4 and MN7 net inhibitory and the retractors excitatory.
  - TPMN1, Rattle's largest input, leads to MN6, MN7 and MN3L.
  - Taste-peg mechanosensors can promote retraction (Zhou 2019).

  The open experiment is a factorial: sugar, contact and both, each with Rattle intact and
  silenced, with the pools read separately.
- **Mechanisms built, all at zero, presyn 1** (`joint-mech-first.log`): log-likelihood −6062 against
  −6773 before, θ 68 Hz. Dopamine 0.2, peptide 0.1 and touch 30 Hz give −5893, with 40 activation
  conditions still extending a second after the light.

## Constraints

- **Observed means the observable** (Astra). Extension counts are fitted through one shared
  observation model, by likelihood with the counts' uncertainty:
  - Table 9A;
  - the silencing and fed or deprived activation counts, where source data exist;
  - the screen's fractions.

  The MN9 at or under 0.8 classifier and the screen's any-spike call stay diagnostics. A summary is
  never counted beside the data it summarizes.
- **The extension counts** (`learn2fly/build/build_shiu2022.py`; Shiu, Sterne 2022's source data;
  213 conditions):
  - Figs 1D and 2D, activation, feeding state unstated;
  - Fig 1E and Fig 2E, silencing at 50 mM, 24 h deprived; Fig 1 supplement 2C, silencing at 100 mM;
  - Fig 4, activation of 12 types and the sugar receptors, fed against 48 h deprived, at four light
    intensities.

  In Fig 1E silencing Rattle takes extension from 47/60 to 13/60 and Usnea from 32/40 to 6/44;
  Phantom does nothing. At 100 mM Usnea (5/60) and Rattle (25/60) stay strong.
- **Their protocols** (Methods):
  - activation scores extension within 5 s of light. The standard light is 153 µW/mm²; Fig 4 uses
    1.8, 8.9, 17.8 and 153, fed or wet-starved 48 h, at 3 to 5 days old;
  - silencing presents 50 or 100 mM sucrose three times to water-satiated flies wet-starved 24 h,
    scoring a fly that extends at least once, Table 9A's rule.
- **Light to conductance:** one saturating map, c(I) = c_max I / (I + I_half), shared across types,
  its two parameters fitted.
- **Also observed:** grooming, the loom recordings and the recorded rest rates. Propagation and
  picrotoxin are read at readiness.
- **Preparation states follow the experiments.** One shared state variable drives a few
  population-specific effects. The required assay's 24 h deprivation and Fig 4's 48 h are not
  assumed identical. Water-satiated says nothing of food state, so an unspecified preparation is
  read over the declared states as a sensitivity, never chosen per row.
- **Plausibility, kept in separate categories:**
  - numerical failure: censoring or ignition;
  - implausible regimes: rates beyond refractory limits, sustained near-ceiling firing in unforced
    cells;
  - preparation-specific persistence: motor neurons firing on after a stimulus in an assay where the
    fly's return is observed.

  Persistent states as such are not prohibited.

## Procedure

`python -m learn2fly.validation.joint --trials N --seeds 2 --study NAME [--sampler cmaes --start
STUDY:TRIAL]` under `core.limited`. One Optuna study samples every free knob and every parameter
above at once; the readout's are profiled inside each read.

**What enters the likelihood:**
- Every count of Figs 1D, 1E, 2D, 2E, 4 and supplement 2B and 2C whose type maps (Cleaver GNG528 and
  Fudog DNg67 by synonym).
- The standard activation panels read in the fed state: Methods raise those flies on retinal food
  and make deprivation Fig 4's exception.
- Activation controls are the fed blank.
- Fig 1D's SS43877 pair is excluded, by panel and label: control 24/30 and CsChrimson 0/30 in the
  source data, where every other control reads 0 or 1. A probable column swap, retained here as a
  contradiction. Fig 1E's pair under the same label stays.

**The score:**
- the counts' negative marginal log-likelihood, every fly one observation. Per row, the prediction
  is integrated over its line's posterior, reusing that line's counts, and over the population for a
  new line;
- the development relays' calcium: a paired sugar and water Gaussian per type at one profiled gain
  ([receptor boundary](receptor-boundary.md)). Each study freezes its receptor and readout arms
  (`--water`, `--encoding`, `--readout`, `--beta-min`);
- 50 × the violations of the solver rows that are recordings or plausibility bounds: stability, the
  gate's rest, network, loom, bitter-alone and return rows, the lobe and the rests. Read in the fed
  state on the same wiring;
- 5 × the summed excess over 20 Hz of every motor pool, per seed, a second after each stimulus and
  in each state's blank, at the rungs the fitted population reaches (and one more);
- 5 × the unforced cells over 100 Hz in each state's blank;
- 10⁴ per ignited run at those rungs; ignition anywhere is reported.

**Reported only:**
- `bitter_margin`, `weak_mn9` and `dose_margin` (Matthew);
- `sugar_mn9`, `required` and `ir94e`, whose observations the counts carry;
- the held-out screen and grooming calls;
- Shiu's model's aggregates;
- the predicted blank PER.

`joint-1` (`joint-1.log`) scored retired proxies: development evidence only.

## Results

**joint-2** (`joint-2.log`, `joint-2-best124.log`, `joint-2-diag124.log`): TPE, one logistic in rate,
a shared light map sampled, 301 trials. The median never left 7,620. The best, trial 124, scores
7,010: log-likelihood −6,597 against a null of −7,953 and a saturated −4,367, 38% of the
explainable deviance. Solver 8.3; no ignition, no persistence.
- **One animal, not a population:** each condition's pools sit at 0 or near 95 Hz while flies grade
  with light. The logistic widened to 46 Hz, so a silent pool predicts 22% extension against the
  controls' 3 of about 600.
- **The relays are off:** under 50 mM sugar at 24 h, G2N-1 and Zorro fire 0 Hz and Clavicle 0.8.
  MN9's burst comes by the side route (inhibition 10^0.81), so silencing a relay, or Rattle, changes
  nothing. Rattle itself fires 4.5 and 13.5 Hz at 1.5 and 5 nS.
- **Phantom's route is silent at rest:** its targets that inhibit MN9 and MN4 (GNG241, GNG087,
  GNG017, GNG198) fire 0 Hz in the blank, so its activation does nothing.
- **Fudog:** a 200 ms MN9 burst at 96 Hz (3.8 Hz over the light) where flies extend 1 of 60.

**The population on trial 124, network unchanged** (`joint-3-check.log`, development objectives
before Astra's review): ladders with the logistic give −6,178; the Weibull with a free guess and line
effects −5,454, the guess of 0.07 absorbing conditions the network leaves silent. Bounding guess by
the controls gives −5,628 (`joint-3-start124.log`), read before the GtACR1 floor: its GtACR1 sits at
0.3 nS. Inhibitor drive 18 mV with MN4 12 mV (`joint-3-check-inhib.log`) sets MN4 firing at rest
(blank PER 0.36) and still leaves Phantom inert.

**joint-3** (`joint-3.log`): CMA-ES from joint-2's trial 124 under the objective of `6a3d37cc`, 300
trials. Its best came at trial 39 (−5,485), and later generations never beat it. Development
evidence: that objective's line spread was unbounded and its ladders unrefined. Trial 39 under the
corrected objective with the average-only silencing bound (`joint-4-read3-39r.log`): −5,706 against
a saturated −4,396; λ 4.8 Hz, τ at 0.3. Bounded per line: −5,841, GtACR1 5 nS. Its relays stay off under
sugar (G2N-1 0.2 Hz, Clavicle 0.5 and Zorro 0 at 50 mM). The scoped baseline recruits them (G2N-1
16, Clavicle 6, Zorro 6; `joint-4-read2-0.log`) and ignites 108 runs under activation.

**joint-4a** (`joint-4a.log`): CMA-ES from joint-3's trial 39, stopped at 61 of 150 trials;
joint-4b was not run. Its progress says little about what the parameterization can reach.
- **Scores:** the start 6,257 (−5,841), the best (trial 16) 6,137 (−5,720); most proposals 8,000
  to 23,000; one ignited.
- **Excess over saturated, start → trial 16:** silencing 50 mM 481 → 185, deprived 48 h 186 → 348,
  fed 167 → 226, standard 118 → 135, silencing 100 mM 156 → 141, Table 9A 84 → 33.
- **Trial 16's gain is the readout's:** lapse 0.227 under a 0.3 bound, σ_a 0.05. A fifth of flies
  never extending absorbs silencing's misses, against 1 M sucrose's 55 of 56. Lapse is now bounded
  by those rows' 95% upper limit, 0.096, as guess is by the controls. Re-read under it, trial 16
  scores 6,295 (−5,878), behind the start (`joint-4a-16-lapse.log`).
- **Recruiting the relays:** trials 42, 54 and 45 recruit G2N-1, Clavicle and Zorro, and lose 300 to
  600 nats in activation.
- **The readout's spike sensitivity** (synthetic trains through `peaks` and `extend`; MN9 2 cells,
  MN4 6): one MN9 spike in one presentation gives a fly 0.45 at trial 0's readout (β 0.46), 0.30
  at trial 6's and 0.08 at trial 16's lapse-bounded one. Repeated in all three presentations it gives
  0.82, 0.63 and 0.21, because hazards add across presentations as if independent. A shared
  per-fly threshold, which does not accumulate, and β ≥ 1 are structural arms; no recording
  calibrates either.

**Phantom and Usnea, localized** (`relayprobe-4a16.log`, `panel-4a16*.log`: trial 16, seeds 87 to
90, 50 mM at 24 h; GtACR1 at the fitted 8.6 nS, CsChrimson 2.6 nS; MN9 and MN4 peaks, Hz). At trial
16's readout every sugar condition reads PER 0.77, so rates are compared.

| Arm | Sugar | −Usnea | −Phantom | Both | Phantom act | Usnea act |
|---|---|---|---|---|---|---|
| intact | 17.5, 7.3 | 15.6, 10.0 | 46.9, 19.6 | 10.0, 4.8 | 1.9, 2.7 | 71.2, 45.8 |
| Phantom's fast output onto cholinergic cells cut | 17.5, 12.3 | 9.4, 5.6 | 46.9, 19.6 | 10.0, 4.8 | 10.6, 9.4 | |
| onto inhibitory cells cut | 11.9, 7.3 | 9.4, 6.0 | 46.9, 19.6 | 10.0, 4.8 | 2.5, 1.0 | |
| its slow GABA-B onto the sweet terminals cut | 20.6, 10.6 | | 46.9, 19.6 | | 8.1, 7.5 | |
| fast and slow cut | 46.9, 19.6 | | 46.9, 19.6 | | 1.2, 0.8 | |

- **Phantom's brake:** silencing it raises MN9 2.7-fold, where flies are unchanged (44/60 against
  47/60). Its fast inhibition of cholinergic cells and its slow inhibition of the sweet terminals
  carry the brake together; neither alone does. Its disinhibitory branch gives the sufficiency
  flies show, once either brake branch is cut.
- **Usnea through Phantom:** silencing Usnea raises Phantom from 36 to 89 Hz and silences G2N-1 and
  Zorro. With Phantom silenced, Usnea's removal cuts MN9 from 46.9 to 10.0 Hz; with Phantom
  clamped at its intact-sugar rate, from 13.1 to 7.5. Phantom's rise compensates rather than
  causes the loss. Usnea's activation drives the relays through the peptide route (0.29).
- **Usnea's anatomy:** its largest outputs inhibit the sweet terminals (LB3a–d, 1,320 of 3,535
  synapses), Clavicle (117) and Zorro (52). Usnea-specific Amontillado knockdown phenocopies its
  silencing (Shiu 2024), which supports peptide processing, not a peptide, receptor, target or sign.
- **Usnea does not respond to sugar** (Supp Table 2 col 1, Shiu, Sterne 2022; it responds to water),
  yet is required and sufficient. Here it fires 29 Hz under sugar, as in Shiu's model. Nothing
  scores the five development relays' responses yet.
- **Under the calcium protocol** (`calcium-4a.log`: 1 M sucrose for 6.25 s, 24 h state; trials 0
  and 16): Usnea is silent at rest and rises 43 to 47 Hz, a GCaMP6s-filtered area of 225 to 242 Hz s,
  beside Phantom's 218 to 292 and G2N-1's 69 to 86. Not tonic: the model makes Usnea a sugar relay.
- **The stimulus includes water receptors:** 29 of the 77 LB3 cells call water by fingerprint, and
  water cells feed Usnea, Phantom and Fudog. Split off with sourced water rates, they halve Usnea's
  sugar response at most and cost Phantom's and Clavicle's ([receptor boundary](receptor-boundary.md)).
- **Next:** combinations of Phantom's branch strengths, Usnea's peptide targets and the sweet
  terminals' GABA-B, read through the population readout with each arm as a control, then fitted
  jointly. No GABA sign is flipped without receptor and chloride evidence.
