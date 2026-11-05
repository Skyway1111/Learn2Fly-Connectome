# The completion contract and its scorecard

[To-do](../../to-do.md#the-completion-contract) states the contract. This record declares its
terms and rows. `python -m learn2fly.validation.scorecard` reads the row tables below. It refuses
a computed row this record does not declare, and a declared row it does not compute. Results
live in [status](status.md#latest-scorecard), and the step's outcome in
[history](../../history.md).

## Grain and boundary

The grain is cell-type activity and behaviour, with cell level where recordings exist: the GF,
MBON05 and MBON11, the teacher DANs and the Kenyon cells. Behaviour is read from named neurons,
because no body exists. Extension is any MN9 spike, Shiu's rule. Grooming is an aBN1 or aDN1
spike, and escape is the GF's spike count. The learned choice is `benchmark.learned`'s normal CDF
of MBON05 and MBON11, which is declared external and passes no behavioural row.

The sensory boundary is commanded spikes at the afferents: GRNs by `LB` type, JO afferents by
`flywireType`, ORNs at Hallem's rates through the dose model, and LC4 and LPLC2 at rates
`encoders.rates` deconvolves from GF voltage components rather than computes forward. Light on
a central type is prescribed spikes with intrinsic spiking permitted (`driven=True`). It is not
an opsin conductance. The outcome enters as light on the teacher DANs' membranes, solved to
Hige 2015 S2D's 16.2 spikes per pulse, also declared external. The motor boundary is the
neurons, with no muscle or body. Whole-brain rows run on the traced MaleCNS selection, brain and
VNC. Learning rows run on the bounded mushroom-body circuit `kenyon.mushroom_body` carves from
the same graph, and the rest of the brain is absent from them.

## Preparation states

Every row runs at the model's one implicit state, since no internal-state variable exists. A
source's state is its preparation's, from its methods. "Not stated here" means the local text
does not state it, and the row's owning step reads the methods.

| Key | Source preparation | Feeding, hydration, deprivation, retinal food |
|---|---|---|
| P1 | Shiu 2024 split-GAL4 screen, CsChrimson PER | 48 h on molasses with 0.4 mM retinal, no stated deprivation (PMC10187186) |
| P2 | Shiu 2024 Ir94e PER at 50 mM and 1 M sucrose | water-satiated; the rest not stated here |
| P3 | Shiu, Sterne 2022 GtACR1 silencing, via Shiu 2024 Supp Table 2 | not stated here |
| P4 | Hampel 2015 and Shiu 2024 JO imaging | not stated here |
| P5 | Franconville 2018, ex vivo brain and VNC, females 5 to 9 days, 2 mM Ca and 4 mM Mg | an explant: feeding state does not apply |
| P6 | Ache 2019, in vivo GF whole-cell under looming | not stated in the local text |
| P7 | Bhandawat 2007, in vivo PN whole-cell, with Hallem 2006's ORN rates | not stated in the local text |
| P8 | The learning circuit: Hige 2015's in vivo entry and level, 19A's schedule | not stated in the local text |
| M | A model bound with no source preparation | none |

## Timescales

The kernel steps 0.1 ms in 1.8 ms delay blocks. Whole-brain rows are trials of 0.6 to 2.7 s
from rest, each seed a fresh draw. The learning stream runs minutes: a run-in, tests, pairings,
a 10-minute rest and extinction, each individual continuous with no reset. Hours and days, and
the brain-body sync interval, are not modelled.

## Intervention set

The model has prescribed spikes (`Stimulus`, `driven`), release block (`Connectome.silenced`),
receptor fractions (`Connectome.blocked`), pathway cut and scaling (`Connectome.cut`, `scaled`),
rewired nulls (`Connectome.rewired`), light on DAN membranes, the frozen-plasticity twin and the
recording preparations (`kenyon.preparation`, `teaching.reversal`,
`conditioning.apl_resistance`). It lacks graded opsin conductances, temperature-gated
effectors, receptor knockdown on a named receptor, modulator or peptide action on a membrane,
electrical coupling, internal state and a body. GtACR1 silencing runs as release block, which
is an assumption.

## Identities

`--model reference` is `reflexes.PARAMS` on `connectome.load()`, DPM's GABA override included.
Its learning rows run in Hige's preparation (`loop.hige_preparation`) at
`benchmark.REST_LEVEL`, under `data/teacher-14-ns.json`'s light. `--model native` is step 20's
result stage, the offset-class arm. Its whole brain is the APL split, the membrane boundaries
and APL-to-MBON 0.5 at the solved level, under `data/operating/20-ns.json`'s light. The run
prints one `identity` digest over the brain's and the circuit's graph and rule hashes and the code.
Identities hash paths under the repository root repo-relative. Before 2026-11-02 they held
the `Learn2Fly/` checkout's absolute path: physiology-20's rules `d2ac2be5eeb66fd2` reproduces
with that prefix and differs without it. Step 20's stored fingerprints were re-stamped
(`93149c8b48e19292` to `eaada98ed37c087b` for the KC tables, `89ab6e772953fe14` to
`670a88c85a4b543f` for the boundary) after `baseline.stage` verified each at the old path.

The native whole-brain rows run inside step 20's stage, as `baseline --blocks scorecard` ran
them. The KC native frame and the APL at the 15 MOhm loading control then hold for the whole
brain. The reference's whole brain keeps the APL's recorded 120 MOhm. This preparation
difference sits beside the candidate's declared changes, and 13B owns it.

## Hard criteria and plausibility

Matthew, 2026-11-04: only observed values are hard criteria. A quantity with no observation is
bounded for biological plausibility alone: no runaway, no forced silence, no impossible rate or
voltage.
- **Observed, binding:** the held-out assays, Shiu 2024 Table 9A's extension counts, the loom rows
  (Ache 2019), propagation and picrotoxin (Franconville 2018), the recorded rest rates and
  Bhandawat's PN rates.
- **Plausibility only:** the stability, ignition and return rows, sugar's GF and loom's MN9
  specificity, and a local persistence bound. Persistence counts motor neurons or any cell
  sustained after the stimulus, which the network-mean return row cannot see.
- **Reported, no longer binding:** `bitter_margin`, `dose_margin` and `weak_mn9`, whose bounds were
  unobserved.
- **Model parameters, not criteria:** the commanded receptor rate for a sucrose concentration lies
  within the literature bracket ([sugar input](sugar-input.md)), and the extension readout's
  threshold is fitted with the model.

## Verdicts

A row holds when its value meets its bound and stands at or above its comparison. For a score
(balanced accuracy, Spearman, R2), at or above means at least the comparison's score. A bounded
row stands at or above wherever the comparison model misses the same bound or the model holds
it. A comparison not yet scored at the row's protocol reads pending. The gate's Shiu column is
his model on MaleCNS at the gate's stimuli over six seeds ([matched arms](matched-arms.md)).
The held-out comparison is Shiu's model on MaleCNS under this set's protocol over six seeds
(`heldout.criterion`, `matched contract`): screen 0.818, required 0.417, grooming 1.000 and
Ir94e 1.000. It shares the reference's graph and mapping. Matthew chose it on 2026-11-04 and it is
fixed. A row must also hold on seeds no fit has seen. Acceptance is strict, also chosen by Matthew:
- freeze one identity;
- read it once on the reserved confirmation seeds, every-seed rules unchanged;
- report any failure.

Reserved seeds are never fitted or inspected beforehand. A failed confirmation sends work back to
development and spends its seeds: if they later inform development, they are development seeds.

| Attempt | Seeds | Identity | Outcome |
|---|---|---|---|
| 1 | 200 to 217 | `feeding-pair`, GNG117 +0.125 mV ([the GNG117 pair](feeding-pair.md#where-step-24-stands)) | failed: `bitter_margin` on 1 seed, `heldout.required` 0.407 |
| 2 | 900000 to 900017, reserved 2026-11-04 before the next search; no experiment had used them | | unread |

Before confirmation, one frozen identity must pass readiness under the true bounds: the canonical
scorecard's step-24 rows on seeds 0 to 5 and on each development block 87 to 104, 105 to 122 and
123 to 140. Each block carries the full required panel per seed: control and silenced counts,
margins and calls for every type, the non-required ones included. Passing permits confirmation; it
does not guarantee it. A search may screen with a cheaper subset, never promote on one. Calls are
paired with a blank run on the same seed ([held-out](heldout.md)).

His published v630 column (`heldout.shiu`) is reported beside it:
- **Screen 0.829:** either MN9 at 50 Hz.
- **Required:** Supp Table 2's silencing ratios.
- **Grooming:** Supp Table 8's rates; its JO-F to aBN1 1.23 Hz is a response under the any-spike
  rule, against the paper's own call.
- **Ir94e:** the paper's call, since no tabulated rate sits at this set's sugar doses. An unsupported row is tallied apart and
never passed. Exit 1 carries the scientific misses.

## Scored rows

| ID | Modality | Boundary | State | Observable | Bound | Comparison | Source |
|---|---|---|---|---|---|---|---|
| `gate.rest_net_hz` | rest | no input | M | unforced network Hz | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | stability bound |
| `gate.sugar_mn9` | taste | LB3 at 100 Hz | M | MN9 Hz, 250 to 800 ms | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | Shiu 2024 Fig 1 |
| `gate.sugar_net_hz` | taste | LB3 at 100 Hz | M | unforced network Hz | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | stability bound |
| `gate.sugar_gf` | taste | LB3 at 100 Hz | M | GF Hz | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | specificity bound |
| `gate.bitter_margin` | taste | LB3 and LB1 at 100 Hz | M | MN9 under half its sugar-alone rate | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | reported only (Matthew, 2026-11-04): the 0.5 factor is unobserved; bitter's observed suppression binds through Table 9A ([PER fractions](per-readout.md)) |
| `gate.bitter_mn9` | taste | LB1 at 100 Hz | M | MN9 Hz | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, misses 5/6 | Shiu 2024 Fig 3 |
| `gate.weak_mn9` | taste | LB3 at 20 Hz | M | MN9 Hz, 250 to 800 ms | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, misses 5/6 | reported only (Matthew, 2026-11-04): unobserved; 20 Hz has no sourced concentration ([sugar input](sugar-input.md)) |
| `gate.dose_margin` | taste | LB3 at 20 and 100 Hz | M | MN9 at 20 Hz under 0.9 of 100 Hz | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | reported only (Matthew, 2026-11-04): the 0.9 factor is unobserved; dose dependence binds through Table 9A's 50 mM and 1 M |
| `gate.loom_gf_drive_mv` | vision | LC4 and LPLC2 encoder rates | P6 | encoder drive into GF, peak mV | `reflexes.CHECKS`, every seed | none named | Ache 2019 |
| `gate.loom_gf_spikes` | vision | LC4 and LPLC2 encoder rates | P6 | GF spikes over the trial | `reflexes.CHECKS`, every seed | none named | Ache 2019 |
| `gate.loom_gf_stray` | vision | LC4 and LPLC2 encoder rates | P6 | GF spikes outside `GF_WINDOW` | `reflexes.CHECKS`, every seed | none named | Ache 2019 |
| `gate.loom_net_hz` | vision | LC4 and LPLC2 encoder rates | M | unforced network Hz | `reflexes.CHECKS`, every seed | none named | stability bound |
| `gate.loom_mn9` | vision | LC4 and LPLC2 encoder rates | M | MN9 Hz | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | specificity bound |
| `gate.quiet_return_hz` | taste | LB3 200 to 700 ms, then none | M | unforced Hz at 1.7 to 2 s less rest | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, misses 0/6 | return bound |
| `gate.quiet_mn9` | taste | LB3 200 to 700 ms, then none | M | MN9 Hz at 1.7 to 2 s | `reflexes.CHECKS`, every seed | Shiu 2024 on MaleCNS, holds 6/6 | return bound |
| `gate.odour_pn_inside` | olfaction | ethyl butyrate ORN rates | P7 | Bhandawat PN rates over his early epoch, 100 to 200 ms after onset, inside the points' spread | `reflexes.CHECKS`, every seed | none named | Bhandawat 2007, Hallem 2006 |
| `gate.odour_net_hz` | olfaction | ethyl butyrate ORN rates | M | unforced network Hz | `reflexes.CHECKS`, every seed | none named | stability bound |
| `heldout.screen` | taste, behaviour | 99 SEZ types at 50 Hz, `driven` | P1 | MN9 spikes over its paired blank, balanced accuracy | none | Shiu 2024 on MaleCNS, 0.818 | Shiu 2024 Supp Table 3 |
| `heldout.required` | taste, intervention | type release-blocked under LB3 100 Hz | P3 | MN9 at most 0.8 of control | none | Shiu 2024 on MaleCNS, 0.417 | Shiu, Sterne 2022 |
| `heldout.grooming` | mechanosensation | JO-CE or JO-F at 150 Hz | P4 | aBN1 or aDN1 spikes over the paired blank | none | Shiu 2024 on MaleCNS, 1.000 | Hampel 2015, Shiu 2024 |
| `heldout.ir94e` | taste, aversion | LB1e at 100 Hz on LB3 at 20 or 100 Hz | P2 | MN9 at most half its control | none | Shiu 2024 on MaleCNS, 1.000 | Shiu 2024 Supp Table 9A |
| `heldout.mean` | taste | the four assays | P1 to P4 | mean balanced accuracy | none | Shiu 2024 | the four above |
| `loom.gf_r2` | vision | LC4 and LPLC2 encoder rates | P6 | GF voltage R2 against the intact trace, r/v 40 | none | Ache 2019's four components summed, 0.83 | Ache 2019 |
| `loom.lc4_decay` | vision | LC4 alone, encoder rates | P6 | GF decay ms, r/v 20 | within 2 z of the trace | none named | Ache 2019 |
| `prop.ba` | causal | CX type trains at 30 Hz, `driven` | P5 | withheld pairs' calls, balanced accuracy | none | synapse count per post cell | Franconville 2018 |
| `prop.rho` | causal | CX type trains at 30 Hz, `driven` | P5 | Spearman against integNorm | none | synapse count per post cell | Franconville 2018 |
| `prop.is_p` | causal | IS-P trains | P5 | IS-P pairs missed | 0 | none named | Franconville 2018 |
| `pharm.picrotoxin` | pharmacology | GABA-A and GluCl fractions blocked | P5 | recorded drug pairs censored | 0 | none named | Franconville 2018 |
| `prop.ignite_epg` | causal | E-PG trains | M | runs ignited or censored | 0 | none named | stability bound |
| `prop.ignite_pen2` | causal | P-EN2 trains | M | runs ignited or censored | 0 | none named | stability bound |
| `learn.acquisition` | olfactory learning | bounded circuit, the light, `benchmark.learned` | P8 | A's Delta d after one episode | interval above 0 | Springer and Nawrot 2021 | [benchmark](../learning/benchmark.md) |
| `learn.discrimination` | olfactory learning | as above | P8 | A less the lure | interval above 0 | Springer and Nawrot 2021 | benchmark |
| `learn.lure` | olfactory learning | as above | P8 | the lure's read of A's | `benchmark.CEILINGS` | Springer and Nawrot 2021 | benchmark |
| `learn.outcome` | olfactory learning | as above, B punished | P8 | B's Delta d | interval below 0 | Springer and Nawrot 2021 | benchmark |
| `learn.sparing` | olfactory learning | as above | P8 | A after B over A | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.reversed` | olfactory learning | as above | P8 | share reversing B | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.return` | olfactory learning | as above | P8 | A after the reversal | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.extinction` | olfactory learning | as above | P8 | A lowered by cue-alone exposures | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.recovery` | olfactory learning | as above | P8 | the extinction loss restored by 10 min | `benchmark.FLOORS`, where extinction holds | Springer and Nawrot 2021 | benchmark |
| `learn.concentration` | olfactory learning | as above, a decade either side | P8 | A kept | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.context` | olfactory learning | as above, a context odour | P8 | A kept, reduced | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.load_acquisition` | olfactory learning | as above, 16 load cues | P8 | the later half's acquisition over the earlier | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.load_retention` | olfactory learning | as above | P8 | the first 4 cues kept at 16 | `benchmark.FLOORS` | Springer and Nawrot 2021 | benchmark |
| `learn.novel_lures` | olfactory learning | as above | P8 | novel lures' read of acquisition | `benchmark.CEILINGS` | Springer and Nawrot 2021 | benchmark |

## Rows the model cannot run

| ID | Modality | Needs | Missing operation | Step |
|---|---|---|---|---|
| `learn.yang` | olfactory learning | Yang's context-dependent recovery | a context input that reaches PPL1-alpha'2alpha2 | 16 |
| `learn.choice` | behaviour | old/new/lure choice by neurons downstream of the MBONs | a neural readout; `benchmark.learned` is external | 18 |
| `learn.outcome_route` | olfactory learning | the outcome reaching the DANs through an identified route | the sweet reward's route, OAMB on PAM cells | 21 |
| `learn.compartments` | olfactory learning | Aso and Rubin 2016, Felsenberg 2018, Ichinose 2015 | the compartment array | 21 |
| `feed.loop` | feeding | PER with contact and ingestion returning input | proboscis actuation and contact and ingestion feedback | 27, 28 |
| `state.satiety` | internal state | one sugar cue in starved and fed states | a state acting through named modulatory routes; a modulatory spike reaches no membrane | 28 |
| `state.transition` | internal state | transitions the model's own inputs produce | the same, moved by ingestion | 28, 29 |
| `taste.water` | taste | Shiu 2024's water assays, Supp Tables 5, 6 and 9B | a water GRN population, which MaleCNS does not separate from LB3 | none |
| `vision.motion` | vision | flyvis's ensemble and Currier and Clandinin 2025's 91 types | graded transmission in the kernel | 26 |
| `vision.forward` | vision | loom computed from the retina through the optic lobe | graded transmission and a retinal input | 26, 16 |
| `escape.electrical` | escape | the GF's electrical outputs, separated from chemical by an intervention | electrical coupling | 26 |
| `motor.force` | motor | motor-neuron activity setting force through a muscle model | the body interface | 27 |
| `motor.replay` | proprioception | Dallmann 2025's withheld movement state | sensory encoding into the VNC | 27 |
| `cx.heading` | navigation | the heading bump and ring-to-E-PG map plasticity | a closed visual loop | 15 |
| `walk.steer` | locomotion | walking and steering through the interface | the body interface | 17 |
| `behaviour.tasks` | behaviour | escape, phototaxis, odour approach and grooming executed | the body interface | 18 |

## The withheld set

[`withheld.json`](withheld.json), canonical sha256 `0de8d1ba1c104edbaaf2fd5b2d5e5a3b202d6c7e56bbfb4d9ff9e779dfaeceb3`
(`json.dumps(..., sort_keys=True)`), frozen 2026-11-02. The scorecard checks this digest before
it runs and exits 2 on a change. A change is a new freeze, recorded here with its reason.

It holds two things. First, Shiu, Sterne 2022's sugar responses of Bract, Fdg, FMIn, Rattle and
Roundup (Supp Table 2 col 1), which no fit, gate row or taste-path read touched before
2026-11-05 (exposure below). The column's
other five rows are development: the gate prints the Clavicle, G2N-1, Zorro, Usnea and Phantom
relays, and the taste path selected on them. All five members are positives, so they are scored
beside the gate's specificity rows. Second, a rule that withholds a quarter of every source
entering after the freeze by salted hash, before any model output on it is read. The rule leaves
no choice to the step that digitizes the source. The routine scorecard runs no member. Step 29
scores them, and any earlier evaluation is recorded here with its identity.

**Exposure, 2026-11-05.** `joint` read all five members' model rates under 50 and 100 mM sugar
in the 24 h state, a protocol near the members':
- **Code:** the uncommitted tree behind `0c69ceef`, then `0c69ceef` and `72ece123`. `f1446478` ends it
  through `joint.HIDDEN`.
- **Reports:** `joint-4-read3-0.log`, `joint-4-read3-39.log`, `joint-4-read3-39r.log`,
  `joint-4-read2-0.log` (`data/solver/`), and every joint-4a trial, 0 to 60 (`joint-4a.db`, user
  attribute `relays`). The four reads saw all five near 0 Hz.
- **Selection:** the silencing penalty's 1 Hz test admitted Roundup in joint-4a trials 4, 12, 24, 46,
  51, 57 and 59, and Rattle in 51, so the members entered the score there. joint-3 and earlier
  studies did not read them.
- **Decision:** membership is unchanged and the five are scored at step 29 as exposed validation,
  apart from untouched observations. A blind replacement would take new observations under the
  declared hash rule and a new freeze.

## Open

- The preparation states marked "not stated here" each wait on their source's methods.
- `gate.odour_pn_inside` pairs Hallem's ORN rates with Bhandawat's across-odour curve, a derived
  benchmark. The solver reports it and scores Bhandawat's own ethyl-butyrate recordings instead:
  his measured ORN PSTHs in, his PN early-epoch band out, at mean +- 2 SEM and at least +-10 Hz
  (`solver.matched_rows`, [mechanisms](mechanisms.md)). The scorecard has not yet adopted it.
- The native and reference whole brains differ in the APL's resistance and the KC frame, beyond
  the candidate's declared changes (Identities).
- A ratio row of A reads over acquisition, so it holds vacuously where acquisition's interval
  contains zero: the native candidate's `learn.sparing`, `learn.reversed` and `learn.return`.
  16A owns the learning rows' evidence; the verdict rule is unchanged after seeing it.
- The reference's light was solved before DPM's GABA override and delivers about one spike
  under its first-pulse calibration; the native light delivers 16.61 per pulse, outside 0.5.
