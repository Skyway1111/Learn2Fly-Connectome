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

The numbers give the default order. Representation work in 3 and PN instrumentation in 5
can run alongside 1–2. Controlled learning does not wait for a complete antennal lobe.

### 1. Establish a continuous, measurable learning circuit

Correct censored-session continuation and coincident forced/intrinsic CPU events.
Establish reproducible controlled KC-to-MBON responses, the dynamic range of MBON05, 21,
and 29, and explicitly timed PAM08/PAM07 activity in the relevant compartments.
Treat commanded spikes separately from optical conductance. Freeze the circuit configuration.
**Complete when:** split and snapshot runs preserve all state, censored runs cannot silently
resume, driven-event parity holds, and paired/unpaired MBON measurements have usable range.

### 2. Identify the causal local learning rule

Add session-owned KC-to-MBON efficacy and the smallest local states required to distinguish
cue/reinforcement order. Read dopamine by compartment. Supply no forward/backward trial label
or future information to the rule. Define one shot, and split Handler conditions before fitting.
**Complete when:** held-out timing and DopR1/DopR2 perturbations agree within declared bounds;
Hige current and spike responses transfer to the correctly mapped circuit without refitting.
Check LTD without postsynaptic MBON spikes and persistence across a launch-boundary spike.

### 3. Establish representation fidelity and selective writing

Match KC holding conditions and Inada's per-glomerulus summation before interpreting APL.
Compare strength, locality at matched loading, and slow persistence separately. Match spike,
rate, and calcium observables, windows, and populations. Measure KC reuse, repeated-odor
reliability, and overlap, including a PN timing/covariance control at matched marginal rates.
Test absent, constant, and voltage-dependent mAChR-B with weak/unreliable activity present.
**Complete when:** physiological representation bounds are met or their limits are explicit,
and trained versus unintended synaptic changes distinguish coding from plasticity protection.

### 4. Measure retention under continued learning

Learn A then B, test both, reverse A while retaining B, and vary overlap and interval.
Then increase the association stream at fixed parameters and total persistent-state budget.
Compare the same representations with a sparse associative baseline. Match initial acquisition
across APL, dopamine-compartment, and wiring controls. Use snapshot branches for memory probes.
**Complete when:** acquisition and retention versus subsequent learning load, reversal,
interference, and actual synaptic changes are reported across independent stimulus sequences.
Six seeds are an initial replication set; uncertainty determines additional repetitions.

### 5. Correct the PN measurement and numerical comparison

Use a converged coupled solver for the reduced cable. Restore the assumed SIZ threshold's
location and uncertainty. Match somatic holding current, seal effects, and voltage frames.
Compare hard and soft spike generation on the same inputs. Keep physiological and numerical
calibration separate; retain the full cable as the observation reference.
**Complete when:** time-step convergence holds and soma/SIZ voltage, waveform, and somatic
f-V comparisons distinguish recording geometry from candidate active membrane dynamics.

### 6. Identify ORN-to-PN transmission and input statistics

Constrain absolute conditioned and rested amplitudes, full trains, and recovery within matched
preparations. Test the 7 Hz discrepancy before attributing failure only to rates above 20 Hz.
Use actual per-type ORN rates, unequal weights, interval history, and both excitatory components.
Test conditional stochastic release against variance and cross-PN amplitude covariance.
**Complete when:** one specified synapse/input model jointly predicts mean, amplitude
distribution, temporal structure, and held-out trains. Effective event rates are not anatomy.

### 7. Test the joint antennal-lobe circuit

Separate fast excitatory and inhibitory kinetics. Compare postsynaptic GABA-A/GABA-B and
presynaptic GABA-B, individually and jointly, under a constrained reference leak.
Add eLN electrical coupling with independently justified endpoints and conductance, rather
than deriving electrical weights automatically from chemical contacts. Retest persistent
sodium only with explicit parameter identification. Preserve a new Olsen condition as a test.
**Complete when:** resting voltage, PN/LN activity, fluctuations, sustained odor transform,
lateral inhibition, weak sugar, and post-sugar return are explained together or bounded failures
remain explicit. No scalar correction or failed combination uniquely identifies a mechanism.

### 8. Distinguish persistence, forgetting, and recovery

Compare simple efficacy decay, interacting synaptic timescales, and circuit-distributed latent
memory. Use Aso compartment differences, Berry forgetting, Zhao interference dissociations,
and Yang reminder/context pathways as distinct constraints. Map each molecular intervention
to a specified operation. Test NO and thyrostimulin when they distinguish alternatives.
**Complete when:** acquisition controls and timed perturbations distinguish storage from
expression and parallel encoding from transfer. Recovery probes do not train the main stream.

### 9. Resolve recurrent circuits and publish one frozen physiology row

Test central-complex resting activity, then LgAG1, WG4, FR1, and other active unresolved loops.
Use receptor atlases as priors, preserve uncertain routes explicitly, and assess mapping
coverage. A stated zero is an exclusion assumption, not physiological validation.
**Complete when:** one model identity accompanies the complete physiology scorecard, including
required-silencing failures, picrotoxin, nulls, and the circuits used for learning.

### 10. Test autonomous teaching signals

Connect an identified sensory reinforcement pathway to the learning circuit. Measure DAN
responses to cues, outcomes, and omissions before and after learning. Perturb MBON-to-DAN
feedback to distinguish error coding, extinction, and reconsolidation in the named pathways.
**Complete when:** the circuit supplies and updates its teaching signal without a trial-label
oracle, with the relevant feedback intervention predicted under the frozen rule.

### 11. Test learning in the central complex

Constrain resting ring-neuron drive and heading dynamics, then test ring-to-E-PG mapping
plasticity in a minimal closed loop against Fisher/Kim protocols and the 12–20 minute exposure.
**Complete when:** learned mappings and perturbations transfer with explicitly constrained
circuit differences. A single rule class across circuits remains a hypothesis.

### 12. Reconstruct sensory encoding

Map camera input to calibrated ommatidia and constrain graded optic-lobe responses before
coupling them to the main kernel. Read LC4/LPLC2 outputs instead of imposing them. Use the
current inverse loom calculation as a conditional reference. Extend ORN and mechanosensory
inputs with documented stimulus histories and receptive-field uncertainty.
**Complete when:** new stimulus conditions predict intermediate neural activity and preserve
the downstream circuit constraints without output-specific encoder refitting.

### 13. Introduce the body for a defined control question

Select FlyGym or flybody interfaces for the required feedback, validate the Windows runtime,
and connect VNC output and sensory feedback with stated timing. Revisit the welfare policy.
**Complete when:** the selected feedback/control behavior depends on the modeled pathways
and survives timing controls. Chemical-only GF motor output does not validate escape.

### 14. Establish the joint task suite

Score looming escape, walking, phototaxis, odor approach, grooming, and conditioning beside
the physiological recordings. Report seeded variation and appropriate anatomical controls.
**Complete when:** each task has explicit inputs, outputs, acceptance bounds, model identity,
and causal controls that distinguish the neural model from the decoder or body controller.

### 15. Search, integrate, and scale learning

Search only constants not identified by recordings. Compare equal-budget null fits and retain
ensembles to expose degeneracy and choose discriminating measurements. Scale plasticity across
the mushroom body after the local retention/persistence results. Test representation drift
and generalization separately from fixed-code associative storage.
**Complete when:** gains survive new physiology and task conditions, ongoing learning remains
within a declared state/compute budget, and each claimed biological or algorithmic advance
has its own comparator. Record limits rather than treating a numerical optimum as a fly.
