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

The numbers give the default order. Representation work in 4 and the PN, ORN and
antennal-lobe steps 7 to 9 run alongside 3 to 6. Controlled learning does not wait for a
complete antennal lobe. Goal 1 is met circuit by circuit, each under its own recordings with
a declared boundary, and the whole-brain run is the integration test. "Lower level than
before" means a named comparison model and a prediction it cannot make.

### 1. Establish a continuous, measurable learning circuit. Complete

Recorded in [circuit baseline](research/learning/circuit-baseline.md),
`data/conditioning-step1.log`. Both kernels make one event of a driven cell's forced spike
on its own crossing step, a censored launch leaves `State.step` -1, and a session refuses
to continue past one. The gamma-4 circuit is frozen as `conditioning.FROZEN`, code
`4a0fc893834a3ea2`, graph `27e368cac915e7ba`, rules `be682e39761d9f37`.

Excitatory charge is the primary readout, because no commanded pattern makes MBON05 spike:
an APL shunt of 26.6 nS against 6.9 nS of mean excitation holds it below threshold, and
silencing APL gives it 100 spikes. Charge is linear in the drive, the trial coefficient of
variation is 0.011, the readout resolves an 80% efficacy loss at 16.5 standard deviations,
and paired equals unpaired at efficacy 1. Two findings stay open for step 2: the
KC-to-MBON transmission strength has no recorded unitary current to pin it, and the
nearest-DAN compartment rule reaches 87.5% of MBON05's gamma-lobe contacts against the 95%
committed before the run, so the gamma-lobe set is its plastic set.

### 2. Identify the causal local learning rule. Complete

Recorded in the [timing rule](research/learning/timing-rule.md), `data/learning-step2.log`.
The session owns one log efficacy per KC-to-MBON edge and, per KC and compartment, a calcium
trace, a dopamine trace and a two-stage IP3 trace; the rule reads spike times and the clock
between launches and both kernels apply the factor on the float32 weight. `plasticity.RULE`,
hash `f5d8dd287435ebc9`, was fit on Handler's rasters alone. On the network every declared
held-out timing bound holds, the five receptor-arm signs hold, LTD needs no MBON spike, a
launch split at a spike is invisible to the rule, and Hige's forward LTD and CS- overlap
transfer to gamma1pedc without refitting. Misses, recorded: the unpaired control couples at
5% through the 3 s KC trace, the efficacy is unbounded, and the rule potentiates gamma1pedc
under backward pairing where Hige reads a null.

### 3. Bound and localize the write, and pin the resting point. Complete

Recorded in [bounded rule](research/learning/bounded-rule.md), `data/learning-step3.log`.
The session owns bounded strength per pair and compartment, mixed linearly at the kernel.
CRE labels preserve the gamma-lobe census. The Handler gains are refit, with the ceiling
floor and sensitivity recorded. `learning.TONIC` pins KC 0.1 Hz and DAN 0.888657 Hz.
The anatomy-start labelled mean settles at 2.2387 with tau 70.3 s. The 281 zero-dose gamma2
strengths retain their starts, so other starts have different resting means.
All 11 blocks ran without censoring, and every strength stayed bounded. The 67/73 verdict
returns exit 1 for its six declared misses. The S4 read lacks retained depression from
10 to 40 min. Charge convergence requires 2 ms launches. The full suite passes 107 tests.
The tonic-write mechanism, timing candidates, and read-induced writes belong to step 10.

### 4. Establish representation fidelity and selective writing

Match KC holding conditions and Inada's per-glomerulus summation before interpreting APL.
Compare strength, locality at matched loading, and slow persistence separately. Match spike,
rate, and calcium observables, windows, and populations. Measure KC reuse, repeated-odor
reliability, and overlap, including a PN timing/covariance control at matched marginal rates.
Test absent, constant, and voltage-dependent mAChR-B with weak/unreliable activity present.
Measure which synapses changed beside the trained and untrained responses.
**Complete when:** physiological representation bounds are met or their limits are explicit,
and trained versus unintended synaptic changes distinguish coding from plasticity protection.

### 5. Measure retention under continued learning

Learn A then B, test both, reverse A while retaining B, and vary overlap and interval, at the
pinned tonic rates of step 3. Then increase the association stream at fixed parameters and
total persistent-state budget. Compare the same representations with a sparse associative
baseline. Match initial acquisition across APL, dopamine-compartment, and wiring controls.
Use snapshot branches for memory probes. Commanded reinforcement is the entry and matches Aso
and Rubin's optogenetic training. Step 12 repeats the stream with the circuit's own teacher.
**Complete when:** acquisition and retention versus subsequent learning load, reversal,
interference, and actual synaptic changes are reported across independent stimulus sequences.
Six seeds are an initial replication set; uncertainty determines additional repetitions.

### 6. Close the teaching loop on the frozen circuit

Pin the KC-to-MBON transmission or the APL-to-MBON weight so that an output cell spikes under
an odour-scale cue, the open item of step 1. Drive the gamma-4 DANs optically at the
half-firing level instead of commanding them, so that their membranes integrate MBON
feedback. Read the DAN response to a reinforcement pulse before and after one pairing beside
Cohn 2015's MBON-to-DAN responses. Then re-expose the trained cue without reinforcement and
read whether the DANs still teach.
**Complete when:** the DAN response to a predicted cue's reinforcement changes through MBON
feedback under the frozen rule, or the loop reads too weak at the frozen strengths with the
missing strength named. This is step 12's entry, not its claim.

### 7. Correct the PN measurement and numerical comparison

Use a converged coupled solver for the reduced cable. Restore the assumed SIZ threshold's
location and uncertainty. Match somatic holding current, seal effects, and voltage frames.
Compare hard and soft spike generation on the same inputs. Keep physiological and numerical
calibration separate; retain the full cable as the observation reference.
**Complete when:** time-step convergence holds and soma/SIZ voltage, waveform, and somatic
f-V comparisons distinguish recording geometry from candidate active membrane dynamics.

### 8. Identify ORN-to-PN transmission and input statistics

Constrain absolute conditioned and rested amplitudes, full trains, and recovery within matched
preparations. Test the 7 Hz discrepancy before attributing failure only to rates above 20 Hz.
Use actual per-type ORN rates, unequal weights, interval history, and both excitatory components.
Test conditional stochastic release against variance and cross-PN amplitude covariance.
**Complete when:** one specified synapse/input model jointly predicts mean, amplitude
distribution, temporal structure, and held-out trains. Effective event rates are not anatomy.

### 9. Test the joint antennal-lobe circuit

Separate fast excitatory and inhibitory kinetics. Compare postsynaptic GABA-A/GABA-B and
presynaptic GABA-B, individually and jointly, under a constrained reference leak.
Add eLN electrical coupling with independently justified endpoints and conductance, rather
than deriving electrical weights automatically from chemical contacts. Retest persistent
sodium only with explicit parameter identification. Preserve a new Olsen condition as a test.
**Complete when:** resting voltage, PN/LN activity, fluctuations, sustained odor transform,
lateral inhibition, weak sugar, and post-sugar return are explained together or bounded failures
remain explicit. No scalar correction or failed combination uniquely identifies a mechanism.

### 10. Distinguish persistence, forgetting, and recovery

Step 3's [bounded-rule record](research/learning/bounded-rule.md) measures an anatomy-start
labelled mean of 2.2387 and tonic relaxation of 70.3 s. Test a gate separating tonic from
phasic reinforcement, or a slower protected state, against the 40-minute retention constraint.
Keep the inspected short-calcium scan candidates as development data. An early read while
dopamine/IP3 persists can itself write, so compare matched washout intervals and probe branches.

Compare simple efficacy decay, interacting synaptic timescales, and circuit-distributed latent
memory. Use Aso compartment differences, Berry forgetting, Zhao interference dissociations,
and Yang reminder/context pathways as distinct constraints. Map each molecular intervention
to a specified operation. Test NO and thyrostimulin when they distinguish alternatives.
Filed from step 2 and the reviews, as hypotheses. Gamma1pedc's backward null at a 0.5 s gap
beside Aso and Rubin's relief at 20 to 60 s in the same compartment, against gamma4's
potentiation peak at 1.2 s, reads as a potentiation window per compartment, `tau_i`. Hige's
one-pulse LTD beside alpha2sc's 120 pulses reads as a dose sigmoid with a threshold and a
ceiling per compartment. PKA phosphorylation, ER calcium and Rac1 actin remodelling are
candidate effectors for a second timescale, so one scalar efficacy is a reduction to test.
**Complete when:** acquisition controls and timed perturbations distinguish storage from
expression and parallel encoding from transfer. Recovery probes do not train the main stream.

### 11. Resolve recurrent circuits and publish one frozen physiology row

Test central-complex resting activity, then LgAG1, WG4, FR1, and other active unresolved loops.
Use receptor atlases as priors, preserve uncertain routes explicitly, and assess mapping
coverage. A stated zero is an exclusion assumption, not physiological validation.
Filed from step 2: every PPL1 cell is bilateral and the hemisphere rule sides it by a small
majority, so a bilateral dose is an open choice for the gamma1pedc and alpha2sc compartments.
**Complete when:** one model identity accompanies the complete physiology scorecard, including
required-silencing failures, picrotoxin, nulls, and the circuits used for learning.

### 12. Test autonomous teaching signals

Connect an identified sensory reinforcement pathway to the learning circuit, entering through
step 6's loop. Measure DAN responses to cues, outcomes, and omissions before and after
learning. Perturb MBON-to-DAN feedback to distinguish error coding, extinction, and
reconsolidation in the named pathways.
**Complete when:** the circuit supplies and updates its teaching signal without a trial-label
oracle, with the relevant feedback intervention predicted under the frozen rule.

### 13. Test learning in the central complex

Constrain resting ring-neuron drive and heading dynamics, then test ring-to-E-PG mapping
plasticity in a minimal closed loop against Fisher/Kim protocols and the 12–20 minute exposure.
Plitt 2025's octopaminergic feedback carries the postsynaptic heading onto the presynaptic
visual terminals and pairs with a cue while the heading cells are silenced. That is the
mushroom body's presynaptic three-factor chemistry with the postsynaptic signal in the
modulator, the direct test of one rule class. Add a working-memory track: Janke's leaky
hDeltaG integration with its sugar reset and Avritzer's 7 to 10 s hDeltaA trajectory memory
against the pwang724 synaptic store, whose closed-loop readout leaks the current heading.
Ishida 2026's T-type calcium spikes in PFNa are a cellular detail the LIF misses.
**Complete when:** learned mappings and perturbations transfer with explicitly constrained
circuit differences. A single rule class across circuits remains a hypothesis.

### 14. Reconstruct sensory encoding

Map camera input to calibrated ommatidia and constrain graded optic-lobe responses before
coupling them to the main kernel. Read LC4/LPLC2 outputs instead of imposing them. Use the
current inverse loom calculation as a conditional reference. Extend ORN and mechanosensory
inputs with documented stimulus histories and receptive-field uncertainty.
**Complete when:** new stimulus conditions predict intermediate neural activity and preserve
the downstream circuit constraints without output-specific encoder refitting.

### 15. Introduce the body for a defined control question

Select FlyGym or flybody interfaces for the required feedback, validate the Windows runtime,
and connect VNC output and sensory feedback with stated timing. Revisit the welfare policy.
**Complete when:** the selected feedback/control behavior depends on the modeled pathways
and survives timing controls. Chemical-only GF motor output does not validate escape.

### 16. Establish the joint task suite

Score looming escape, walking, phototaxis, odor approach, grooming, and conditioning beside
the physiological recordings. Report seeded variation and appropriate anatomical controls.
**Complete when:** each task has explicit inputs, outputs, acceptance bounds, model identity,
and causal controls that distinguish the neural model from the decoder or body controller.

### 17. Search, integrate, and scale learning

Search only constants not identified by recordings. Compare equal-budget null fits and retain
ensembles to expose degeneracy and choose discriminating measurements. Scale plasticity across
the mushroom body after the local retention/persistence results. Test representation drift
and generalization separately from fixed-code associative storage.
**Complete when:** gains survive new physiology and task conditions, ongoing learning remains
within a declared state/compute budget, and each claimed biological or algorithmic advance
has its own comparator. Record limits rather than treating a numerical optimum as a fly.
