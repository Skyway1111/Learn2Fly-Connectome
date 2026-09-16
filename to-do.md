# Research execution order

## Goals and starting point

1. Reconstruct fly neural function with explicit anatomical, physiological, and biochemical
   resolution, validated by recordings and interventions across circuits.
2. Identify local mechanisms of rapid acquisition, selective updating, and retention under
   continuing experience. Fixed-representation learning is an initial experiment, not the
   full claim about how brains learn.

[Current results](research/validation/status.md) defines the starting model.
[Research](research/README.md) holds observations, useful experiment history, and sources.
[Evidence conventions](research/methods/evidence.md) and [verification](docs/simulation/verification.md) apply throughout.

## Numbered work

The numbers are the execution order. Steps 5, 6, 8, and 10 to 12 do not depend on 4 and run
alongside it, and 7's contrast benchmark runs now on the working rule; the
[review after steps 3 and 4](research/validation/research-review-2026-09-15-steps-3-4.md)
set these dependencies. Each step names its test, then what each outcome decides. "Re-evaluate"
means the roadmap changes before the next step starts, with the reason recorded in the
step's topic document. Goal 1 is met circuit by circuit, each under its own recordings with
a declared boundary, and the whole-brain run is the integration test. "Lower level than
before" means a named comparison model and a prediction it cannot make: Shiu 2024 for the
whole brain, Jiang and Litwin-Kumar 2021 and Springer and Nawrot 2021 for the mushroom body
([published models](research/methods/published-models.md)).

### 1. Establish a continuous, measurable learning circuit. Complete

Recorded in [circuit baseline](research/learning/circuit-baseline.md),
`data/conditioning-step1.log`. The gamma-4 circuit is frozen as `conditioning.FROZEN`, code
`4a0fc893834a3ea2`, graph `27e368cac915e7ba`, rules `be682e39761d9f37`. Excitatory charge is
the primary readout, because an APL shunt of 26.6 nS against 6.9 nS of excitation keeps
MBON05 silent under every commanded pattern. Charge is linear in the drive, the trial CV is
0.011, and paired equals unpaired at efficacy 1. Open: the KC-to-MBON unitary is unpinned,
and the nearest-DAN rule reaches 87.5% of MBON05's gamma-lobe contacts against the 95% committed.

### 2. Identify the causal local learning rule. Complete

Recorded in the [timing rule](research/learning/timing-rule.md), `data/learning-step2.log`.
One presynaptic rule on KC and DAN spike times, fit on Handler's rasters alone, holds every
declared held-out timing bound and receptor sign on the network and transfers Hige's forward
LTD and CS- overlap to gamma1pedc without refitting. Misses: the unpaired control couples at
5% through the 3 s KC trace, the efficacy is unbounded, and the rule potentiates gamma1pedc
under backward pairing where Hige reads a null.

### 3. Bound and localize the write, and pin the resting point. Complete

Recorded in the [bounded rule](research/learning/bounded-rule.md), `data/learning-step3.log`.
The session owns bounded strength per pair and compartment, mixed linearly at the kernel.
CRE labels preserve the gamma-lobe census, the Handler gains are refit with the ceiling floor
recorded, and `learning.TONIC` pins KC 0.1 Hz and DAN 0.888657 Hz. All 11 blocks ran without
censoring, every strength stayed bounded, the suite passes 107 tests, and the verdict is 67
of 73 with exit 1 for six declared misses. The anatomy-start labelled mean settles at 2.24
with tau 70 s; the 2.24 is a rescaling of an unpinned unitary, not a miss. The misses that
matter: a learned change relaxes within minutes, and under tonic activity every cue-only read
rewrites the cued strengths, where Hige's in-vivo CS+ holds through four reads over 40 min
([tonic writing](research/learning/tonic-writing.md)). Charge convergence needs 2 ms launches.

### 4. Separate tonic from phasic dopamine. Complete, on the fourth branch, audited

Recorded in [tonic writing](research/learning/tonic-writing.md), the plan
[2026-09-15-tonic-phasic](docs/plans/2026-09-15-tonic-phasic.md), `data/learning-candidates.log`,
`data/learning-step4.log`. `learning.OneKC` runs the kernel on one KC and N tiling cells;
`build_hige.py` digitizes Hige's Fig S2D: one 1 ms light pulse is a burst of 16 spikes over
240 ms, so a spontaneous spike is 1/16 of a pulse. The three candidates ran on the same rows:

- (a) the burst lengthens the tonic relaxation from 1.2 to 17 min and closes the first-post
  row alone; a read at rest still moves the cued strength 4 to 9% and S4 is gone by 40 min.
- (b) saturable clearance at the declared 0.1 s low-level constant, `vmax` pinned by Handler's
  1.9 s train decay, holds every Handler bound including the -6 s tail, the unpaired row, the
  five signs, the read row (0.3%) and the first-post row, with a 323 min tonic tau. It
  misses Hige forward (35% against 60%), the one-pulse CS- (4.7%) and S4 (0.65 at 40 min):
  fast clearance separates Hige's 2 Hz pulses, and gains pinned on Handler's 120 ms train
  give the sparse train a third less LTD. At 0.7 s the tail misses again. The tiling count
  changes the linear rows by under 2%.
- (c) the cooperative read on top of (b) leaves the background inert over the tested 16 h;
  (2, 0.5) brings S4 to 0.51 and the one-pulse CS- to 10% and loses the -6 s tail; (2, 1)
  and (3, 1.5) hold the tail and lose the one-pulse row.

No candidate holds every row. The best-supported reading among the tested candidates is that
the induction's transfer to gamma1pedc fails, not retention; the Handler and Hige rows also
differ in pulse calibration, initial state and observation map, so no protected second state
is filed and none is ruled out. Candidate (b) is the working rule, hash
`dfacca024c1686ca`; on the network 95 of 101 bounds hold, the misses being Hige forward at
35%, the CS- at 9.7%, the one-pulse CS- at 3.1%, the background tau through the reads, S4 at
0.64, and the 1 s LED's backward arm firing MBON05 under the burst. The dose-response the
one-pulse and S4 rows need is step 9's. Step 7 enters on this rule with the transfer gap
declared.

**Audited** ([transduction audit](research/learning/transduction-audit.md),
`data/learning-audit.log`): the burst count, the tonic rates' distribution and correlation,
and a forward sensor model are each absorbed by the two-gain refit with candidate (b) intact,
the -6 s tail flipping only at 19 spikes per commanded pulse under per-spike release; the
whole-cell map's fixed share cannot express Hige's 90% charge fall, so only the conditional
map is admissible; Hige's bounds all sit on spikes where the model predicts charge, and one
threshold fitted on his paired cells (Figs 4E and 4H) restates them without flipping a
verdict. The silent fits' start at 1 is load-bearing: Handler's two pins are unreachable from
the tonic rest at any gains under `W_MAX` 8 (4.91 of headroom against 7.25 needed), so the
start is a declared parameter of every fitted gain and the tonic-rest refit goes to step 9's
induction rows.

### 5. Test interference and selective writing on the silent background. Complete, branch 1 with a fourth outcome

Recorded in [interference](research/learning/interference.md), `data/interference-step5.log`,
69 of 69 bounds. Branch 1 at every overlap: B's gamma-4 change under A's reversal is its
synapse-weighted shared share (0.3867 and 0.6757, not the nominal cell overlaps) times A's,
and a cell that never fires keeps strength 1.0 exactly; the write is local and the
interference representation-limited, so 6 and 7 carry the measured shares. The branch set did
not name the outcome that matters: with weak activity in unintended cells the rule
potentiates them, a sparse spike reading IP3 after the burst, 46 to 1 over the intended write
at 2 Hz and compounding across stages. A constant mAChR-B gate is absorbed exactly by a gain
rescale and changes nothing at matched acquisition; the voltage-dependent gate halves the
unintended write at unchanged acquisition and leaves it 26 to 1. Shen 2023's comparator
follows cell overlap where the model follows synapse share and has no weakly active cell to
mis-write. The PN-to-KC shuffle is inert under commanded cues and ran in 6's odour-driven read.

Ran alongside 4, with 6. The silent background is Handler's explant condition, where the
rule holds.
Learn A, learn B at declared overlaps 0, 1/3 (Hige's CS-) and 2/3, reverse A, test B, on
snapshot branches for every probe, six seeds. Measure which strengths changed beside the
responses. Match initial acquisition across the dense-code APL-off, dopamine-compartment
mismatch, and PN-to-KC shuffle controls, and run the sparse associative comparator
(Shen 2023) at matched representation, exposure, and persistent-state budget. The absent,
constant, and voltage-dependent mAChR-B comparison is the main comparison, at matched
acquisition with weak activity present in unintended cells; without that a gate reads
protective by weakening all learning.

- If B's change under A's reversal equals its shared-cell share times A's change: the write
  is local and the interference is representation-limited; carry the overlap to 6 and 7.
- If B changes more than its share: the per-KC compartment map or the CS- aggregation is
  wrong; find the cause before 7.
- If B changes less than its share: name what protected it from the mAChR-B comparison's
  matched rows.

**Complete when:** the A, B, and reversal table with actual synaptic changes at three
overlaps, six seeds, beside the comparator.

### 6. Establish representation fidelity. Complete, on the third branch

Recorded in [odour representation](research/mushroom-body/odour-representation.md) and the
[APL assignments](research/mushroom-body/apl-controls.md#strength-locality-and-persistence),
`data/kenyon-step6-*.log`. Neither per-claw drive at Inada's hold nor APL locality at matched
loading brings the similar-odour correlation inside Chen's 0.48: the overlap is inherited from
the prescribed PN rates and no re-weighting of the PN-to-KC map removes it. The observation
model carries the absolute gap and not the ratio: per-ROI noise lowers both pairs together, so
similar over dissimilar stays 1.66 to 1.88 against Chen's 1.24, and only slow KC GABA-B moves
it, to 1.32 at matched recruitment, while failing Inada's post-spike offset outright. The
declared parameter for 7: 4.2% recruited on Turner's criterion, similar z 0.916 at 0.770 of its
own split-half repeat, dissimilar 0.553. At the hold, `E_I` -60 mV is refuted, since a hold at
the reversal has no driving force; Fig 5D pins the effective KC reversal at -78.4 mV
uncorrected, a `lif.py` proposal. Step 5's train on odour cues: the similar pair's measured
gamma-4 share is 1.0000, so learning B and reversing A are one write, and the degree-preserving
PN-to-KC shuffle drops it to 0.75.

Ran alongside 4 and 5. Match KC holding conditions and Inada's per-glomerulus summation
before interpreting APL. Compare strength, locality at matched loading, and slow persistence
separately. Match spike, rate, and calcium observables, windows, and populations. Measure KC
reuse, repeated-odour reliability, and overlap, with a PN timing and covariance control at
matched marginal rates.

- If per-claw drive at Inada's holding conditions brings the similar-odour r from 0.85 inside
  Chen's 0.48 bound: adopt it.
- If only APL locality at matched loading does: locality is the best-supported explanation
  among the tested candidates; record it with its loading control.
- If neither: record the overlap as a stated representation limit and carry it as a declared
  parameter of 7.

**Complete when:** physiological representation bounds are met or their limits are explicit,
and step 5's trained against unintended synaptic changes are read on an odour-driven cue.

### 7. Measure retention under tonic activity and continued learning

The contrast benchmark runs now on candidate (b) and repeats after 4's audit and 5: matched
histories ending depressed, unmodified, and potentiated, with matched state and future
inputs, under background, irrelevant cues, retrieval of the learned cue, and new learning;
the contrast's contraction after each event beside the response, on isolated snapshot probes
and on a cumulative trajectory, with acquisition reported separately. A read from rest cannot
stand in for it: the affine update holds a rest while contracting a learned difference. Then
learn A then B under `TONIC` with the reads, vary overlap and interval, then increase the
association stream at fixed parameters and total persistent-state budget, reporting
acquisition and retention against load in two accounts, independent adaptive state and
computational cost. Commanded reinforcement is the entry and
matches Aso and Rubin's optogenetic training. Then the compartment-bank test: a fast gamma
and a slow alpha compartment under one rule form with different constants, fed by the same KC
code, retaining A while learning B at matched total state, against one compartment
([representation](research/learning/representation.md)). Constraints: Hige's 40 min,
Handler's Fig S1B, Berry 2012's hours, Aso and Rubin's compartment decays.

- If one compartment at 4's transduction retains 40 min but not hours: run the bank test.
- If the bank retains A while learning B where one compartment cannot at matched state:
  compartment diversity is the best-supported explanation among the tested candidates; 9
  gets the per-compartment constants.
- If the bank does not: compare a coupled multiscale store (Benna and Fusi) at matched state
  before 9 tests a protected state; teaching, overlap, the observation map, or the tested
  constants can also fail a bank.

**Complete when:** the contrast benchmark, acquisition and retention against load, reversal,
interference, and actual synaptic changes are reported across independent stimulus sequences
at a declared budget in both accounts, six seeds, with the bank comparison.

### 8. Close the teaching loop on the frozen circuit

Runs alongside 7's benchmark. Pin the KC-to-MBON transmission or the APL-to-MBON weight so an
output cell spikes under an odour-scale cue, the open item of step 1. Drive the gamma-4 DANs
optically at the half-firing
level so their membranes integrate MBON feedback. Read the DAN response to a reinforcement
pulse before and after one pairing beside Cohn 2015. Re-expose the trained cue without
reinforcement and read whether the DANs still teach. Read the connectome's MBON-to-DAN loops
in the same and in slower compartments, Ichinose 2015's MBON-alpha1 to PAM-alpha1 first, and
whether a trained cue's expression drives them. Currents, spikes, teaching signals, and
learned state must converge together across launch lengths under matched input before the
loop is evidence; exact trace integration alone is not that.

- If the DAN response to a predicted cue's reinforcement falls through MBON feedback: 14's entry.
- If the loop reads too weak at the frozen strengths: name the missing strength and pin it before 14.
- If the DANs respond with the wrong sign: audit the MBON-to-DAN routes and transmitters before 14.

**Complete when:** the DAN response to a predicted cue's reinforcement changes through MBON
feedback under the frozen rule, or the loop reads too weak with the missing strength named.

### 9. Distinguish persistence, forgetting, and recovery

The induction rows run with 4's audit, the storage and expression rows after 7.
Per-compartment differences as hypotheses: gamma1pedc's backward null at 0.5 s
beside Aso and Rubin's relief at 20 to 60 s, against gamma4's potentiation peak at 1.2 s, as a
potentiation window per compartment; Hige's one pulse against alpha2sc's 120 as a dose
sigmoid; the tiling count as the physical difference to test before any fitted constant.
Test whether the potentiation arm under tonic dopamine at 4's transduction is Berry's
DAMB-dependent forgetting at hours, with Handler's Fig S3A explant decay as the passive
constraint. Use Zhao's interference dissociations and Yang's reminder pathways as distinct
constraints, map each molecular intervention to an operation, and test NO and thyrostimulin
when they discriminate. Recovery probes run on snapshot branches and never train the stream.

- If tonic potentiation reproduces Berry's forgetting rate and its DopR2 dependence:
  forgetting is the write rule on background; no new mechanism.
- If forgetting needs a rate the transduction forbids: a second process, Rac1 or NO, with its
  own intervention.
- If Yang's recovery needs a state the model lacks: test circuit-distributed storage against
  a slow synaptic variable at matched state.

**Complete when:** acquisition controls and timed perturbations distinguish storage from
expression and parallel encoding from transfer.

### 10. Correct the PN measurement and numerical comparison

Runs alongside 4 to 9. Use a converged coupled solver for the reduced cable. Restore the
assumed SIZ threshold's location and uncertainty. Match somatic holding current, seal
effects, and voltage frames. Compare hard and soft spike generation on the same inputs. Keep
physiological and numerical calibration separate; retain the full cable as the observation reference.

- If the converged solver fires the PN at 1 to 5 Hz under the recorded voltage SD: adopt the
  reduction as the PN family's kernel row.
- If not, and the SIZ geometry explains the somatic f-V: the spike generator is the open item.
- If neither: an active dendritic or persistent-sodium mechanism enters only with explicit
  parameter identification.

**Complete when:** time-step convergence holds and soma and SIZ voltage, waveform, and somatic
f-V comparisons distinguish recording geometry from candidate active membrane dynamics.

### 11. Identify ORN-to-PN transmission and input statistics

Constrain absolute conditioned and rested amplitudes, full trains, and recovery within matched
preparations. Test the 7 Hz discrepancy before attributing failure only to rates above 20 Hz.
Use actual per-type ORN rates, unequal weights, interval history, and both excitatory components.
Test conditional stochastic release against variance and cross-PN amplitude covariance.

- If one synapse model predicts mean, amplitude distribution, temporal structure, and
  held-out trains: adopt it.
- If the 7 Hz discrepancy persists at every setting: the ORN rate census and interval
  history are the variable, not the synapse.
- If the variance needs stochastic release: adopt conditional release with the variance and
  covariance pins.

**Complete when:** one specified synapse and input model jointly predicts mean, amplitude
distribution, temporal structure, and held-out trains. Effective event rates are not anatomy.

### 12. Test the joint antennal-lobe circuit

Separate fast excitatory and inhibitory kinetics. Compare postsynaptic GABA-A and GABA-B and
presynaptic GABA-B, individually and jointly, under a constrained reference leak. Add eLN
electrical coupling with independently justified endpoints and conductance. Retest persistent
sodium only with explicit parameter identification. Preserve a new Olsen condition as a test.

- If resting voltage, rates, fluctuations, and the sustained transform hold together under
  one inhibitory configuration: freeze it and open the reserved Olsen condition.
- If one row fails alone: a bounded failure, recorded with the configuration.
- If no configuration holds the rest: re-evaluate the reference leak and the ORN drive
  before another route enters.

**Complete when:** resting voltage, PN and LN activity, fluctuations, sustained odour
transform, lateral inhibition, weak sugar, and post-sugar return are explained together or
bounded failures remain explicit. No scalar correction or failed combination identifies a mechanism.

### 13. Resolve recurrent circuits and publish one frozen physiology row

Test central-complex resting activity, then LgAG1, WG4, FR1, and other active unresolved
loops. Use receptor atlases as priors, preserve uncertain routes explicitly, and assess
mapping coverage. A stated zero is an exclusion assumption, not physiological validation.
Every PPL1 cell is bilateral and the hemisphere rule sides it by a small majority, so a
bilateral dose is an open choice for the gamma1pedc and alpha2sc compartments.

- If a loop's resting activity is explained by its routes and atlas priors: freeze it into the row.
- If it needs a route the atlas calls absent: record the route as a hypothesis with its
  discriminating recording, never as a silent zero.

**Complete when:** one model identity accompanies the complete physiology scorecard, including
required-silencing failures, picrotoxin, nulls, and the circuits used for learning.

### 14. Test autonomous teaching signals

Its minimal form, step 8's re-exposure read, starts with 7's benchmark. The full step connects
an identified sensory reinforcement pathway to the learning circuit, entering through step
8's loop. Measure DAN responses to cues, outcomes, and omissions before and after
learning. Perturb MBON-to-DAN feedback to distinguish error coding, extinction, and
reconsolidation in the named pathways. Repeat step 7's stream with the circuit's own teacher.

- If the DANs stop teaching a predicted cue and extinction writes a parallel opposing trace
  (Felsenberg 2018): the circuit's teacher is prediction-error-like; record which pathway carries it.
- If re-encounters rewrite at full strength: the feedback is too weak or wrongly signed;
  return to 8 with the named pathway.

**Complete when:** the circuit supplies and updates its teaching signal without a trial-label
oracle, with the relevant feedback intervention predicted under the frozen rule.

### 15. Test learning in the central complex

Constrain resting ring-neuron drive and heading dynamics, then test ring-to-E-PG mapping
plasticity in a minimal closed loop against Fisher and Kim's protocols and the 12 to 20 min
exposure. Plitt 2025's octopaminergic feedback carries the postsynaptic heading onto the
presynaptic visual terminals and pairs with a cue while the heading cells are silenced, the
mushroom body's presynaptic three-factor chemistry with the postsynaptic signal in the
modulator. Add a working-memory track: Janke's leaky hDeltaG integration with its sugar reset
and Avritzer's 7 to 10 s hDeltaA trajectory memory against the pwang724 synaptic store, whose
closed-loop readout leaks the current heading. Ishida 2026's T-type calcium spikes in PFNa are
a cellular detail the LIF misses.

- If the mushroom body's rule form remaps the ring-to-E-PG weights under Plitt's pairing:
  one rule class holds across two circuits; record the constants that differ.
- If it needs a different form: the difference is a finding, recorded with its constraint.

**Complete when:** learned mappings and perturbations transfer with explicitly constrained
circuit differences. A single rule class across circuits remains a hypothesis until then.

### 16. Reconstruct sensory encoding

Map camera input to calibrated ommatidia and constrain graded optic-lobe responses before
coupling them to the main kernel. Read LC4 and LPLC2 outputs instead of imposing them. Use
the current inverse loom calculation as a conditional reference. Extend ORN and
mechanosensory inputs with documented stimulus histories and receptive-field uncertainty.

**Complete when:** new stimulus conditions predict intermediate neural activity and preserve
the downstream circuit constraints without output-specific encoder refitting.

### 17. Introduce the body for a defined control question

Select FlyGym or flybody interfaces for the required feedback, validate the Windows runtime,
and connect VNC output and sensory feedback with stated timing. Revisit the welfare policy.

**Complete when:** the selected feedback or control behaviour depends on the modelled
pathways and survives timing controls. Chemical-only GF motor output does not validate escape.

### 18. Establish the joint task suite

Score looming escape, walking, phototaxis, odour approach, grooming, and conditioning beside
the physiological recordings. Report seeded variation and appropriate anatomical controls.

**Complete when:** each task has explicit inputs, outputs, acceptance bounds, model identity,
and causal controls that distinguish the neural model from the decoder or body controller.

### 19. Search, integrate, and scale learning

The ensembles, equal-budget nulls, and budget accounts start now, at mechanism selection;
this step extends them. Search only constants not identified by recordings. Compare
equal-budget null fits and retain ensembles to expose degeneracy and choose discriminating
measurements. Extend the compartment
bank of step 7 across the whole mushroom body. Test representation drift and generalization
separately from fixed-code associative storage.

**Complete when:** gains survive new physiology and task conditions, ongoing learning remains
within a declared state and compute budget, and each claimed biological or algorithmic advance
has its own comparator. Record limits rather than treating a numerical optimum as a fly.
