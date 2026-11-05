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
| 6 | the extension readout | Shiu 2022 names MN4, 6, 7 and 9 as extending segments (McKellar 2020: m9 rostrum, m4 haustellum, m6 and m7 labella) | the peak 200 ms per-cell rate of the rostrum (MN9) and haustellum (MN4a, MN4b) pools; one shared logistic; OR over pools and presentations, which assumes them conditionally independent | θ and width (0.5 to 200 Hz), profiled per read by bounded L-BFGS-B and scored at the optimum |
| 7 | premotor operating points | no recordings; the generic 20 mV gap | fitted offsets | per-group threshold, inside plausibility |

Approximations, declared:
- **Pooled dynamics:** modulation, the peptide and adaptation share `gs` and `gb` with the synaptic slow routes.
- **Effective groups:** the coefficients are responses of declared groups, not receptor identities.
- **A terminal's release:** gb divides release probability, 1 / (1 + presyn gb / PRE_HALF), for the
  event and the depletion alike. gs multiplies the event alone, (1 + gs / PRE_HALF), as efficacy
  does, so the resource stays in [0, 1]. PRE_HALF is the ORN terminal's (Nagel 2015). presyn is
  also the terminal flag, so its knob refuses zero.

Excluded readouts: MN7 abducts the labella, MN1, MN2D and MN2V retract the rostrum, and MN3 flexes the haustellum.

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

`python -m learn2fly.validation.joint --trials N --seeds 2 --study NAME` under `core.limited`. One
Optuna study, multivariate TPE seeded with the scoped identity, samples every free knob and every
parameter above at once.

**What enters the likelihood:**
- Every count of Figs 1D, 1E, 2D, 2E, 4 and supplement 2B and 2C whose type maps (Cleaver GNG528 and
  Fudog DNg67 by synonym).
- The standard activation panels read in the fed state: Methods raise those flies on retinal food
  and make deprivation Fig 4's exception.
- Activation controls are the fed blank.
- Fig 1D's SS43877 pair is excluded: control 24/30 and CsChrimson 0/30 in the source data, where
  every other control reads 0 or 1. A probable column swap, retained here as a contradiction.

**The score:**
- the counts' raw negative log-likelihood, every fly one observation, residuals reported per assay;
- 50 × the violations of the solver rows that are recordings or plausibility bounds: stability, the
  gate's rest, network, loom, bitter-alone and return rows, the lobe and the rests. Read in the fed
  state on the same wiring;
- 5 × the summed excess over 20 Hz of every motor pool, per seed, a second after each stimulus and
  in each state's blank;
- 10⁴ per ignited run.

**Reported only:**
- `bitter_margin`, `weak_mn9` and `dose_margin` (Matthew);
- `sugar_mn9`, `required` and `ir94e`, whose observations the counts carry;
- the held-out screen and grooming calls;
- Shiu's model's aggregates;
- the predicted blank PER.

`joint-1` (5 trials, `data/solver/joint-1.log`) scored retired proxies through the solver loss, and
is kept as development evidence only (Astra's review). `joint-2` is the corrected objective.
Promotion on more seeds, readiness and the reserved confirmation set follow.
