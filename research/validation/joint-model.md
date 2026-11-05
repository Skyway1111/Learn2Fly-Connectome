# The joint model

Matthew, 2026-11-04: build the mechanisms the biology requires and the model lacks, then fit them
all at once against every hard criterion. Constraints may depend on several missing pieces at once,
so a row-at-a-time search can fail to find a solution that exists. Hard criteria are observed
values; unobserved quantities are bounded for plausibility alone ([contract](contract.md)). The
starting point is [the scoped baseline](feeding-scoped.md) and [the network stabilizer](feeding-stabilizer.md).

## Mechanisms

| # | Mechanism | Evidence it exists | Model status | Fitted parameters |
|---|---|---|---|---|
| 1 | spike-frequency adaptation | intrinsic K+ adaptation is near universal; the SEZ network needs a stabilizer | native rule field `adapt` (knob field `adaptation`), now writing `gb`; its own state next, so slow inhibition and presynaptic modulation stay apart (Astra) | strength per group: SEZ excitatory, premotors, MN9, the rest |
| 2 | hunger state at the sugar receptors and at G2N-1 and Clavicle | Shiu, Sterne 2022 Fig 4 | missing; the tested tonic excitability did not propagate. Planned: one state variable driving receptor encoding gain and a synaptic efficacy (transmitted gain, depletion unchanged) on G2N-1 and Clavicle | receptor encoding gain, G2N-1 and Clavicle output efficacy, per preparation |
| 3 | presynaptic inhibition of sugar terminals | Chu et al. 2014, GABA-B | `@presyn`, unused | strength |
| 4 | neuromodulatory membrane effects (5-HT, OA, DA) | near universal; the serotonergic screen positive | missing: modulatory spikes feed one pooled, unread trace | a trace per transmitter, coefficients per declared target group, bounded effects; no transmitter-wide sign (Astra) |
| 4b | peptides | Usnea's peptide processing | missing | a named source-target hypothesis, separate from 4 |
| 5 | the sensory input | [sugar input](sugar-input.md) | a constant commanded rate | rates for 50 mM and 1 M inside the bracket; a phasic onset factor |
| 6 | the extension readout | [PER fractions](per-readout.md) | a scanned threshold | the threshold θ |
| 7 | premotor operating points | no recordings; the generic 20 mV gap | fitted offsets | per-group threshold, inside plausibility |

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

1. Build mechanisms 2, 4 and 5 beside 1, each defaulting to the present model.
2. One likelihood over the observables, every assay family weighted once, residuals kept per assay.
3. Space-filling starts, then Optuna's multivariate TPE. Staged reads: a cheap stage on few seeds
   covering every assay family, rotating screen subsets; promotion on more seeds against the
   incumbent on the same draws; the full read last.
4. Readiness, then the reserved confirmation set.
