# Learn2Fly: proposed next execution order

**Based on revision:** `85ce80cbdab6fb1553151f5e83e28bfd1d84e358`  
**Review date:** September 17, 2026  
**Status:** Proposed roadmap, not an edit to the repository.  
**Companion:** [Detailed mechanistic review](research-review-2026-09-17-source.md).

## Target milestone

One preparation-consistent sensory pathway, one functioning learning circuit, and one fixed action readout that demonstrate **one-episode acquisition, old/new/lure discrimination, selective updating, and retention during continuing experience**, under a declared state and compute budget. The final milestone uses identified neural pathways for teaching rather than experiment labels.

Keep two scorecards: **biological reconstruction** and **continual-learning performance**. Neither substitutes for the other. Preserve the history of steps 1–12; distinguish investigation executed, biological criterion met, adopted into the reference model, and transferred to an independent condition. An informative failed experiment remains complete as an investigation.

The original roadmap already says the narrow step-14 experiments and step-19 accounts start now. This proposal turns that instruction, and the unfinished step-9 branch, into explicit deliverables. Sources and technical justification are in the companion review, especially sections 3–9.

## Immediate sequence

### 0. Repair the experimental contracts before selecting a new mechanism

**Corresponds to:** step 9 and the evidence requirements across all steps.

Correct `persistence.postsynaptic_block`: the cited postsynaptic experiment pairs externally supplied acetylcholine with dopamine while bypassing KC output. The current model test supplies dopamine alone and checks for a nonzero write. Do not repair it by making dopamine alone potentiate. Represent acetylcholine and dopamine separately, preserve the negative controls, and compare the appropriate postsynaptic observable and compartment. Until supported, classify the condition as an unsupported intervention rather than a numerical criterion that chooses a replacement mechanism.

Correct `persistence.history`: cue generation currently uses `learning.RECORD`, a one-second cue, including the recovery experiment described as using one-minute reminders. Make training, reminder, and test geometries explicit. Assert their delivered durations, pulse counts, spacing, and context. Keep the present shortened protocol as a clearly named diagnostic if useful; do not call it a matched reproduction of Yang's experiment.

Record preparation and observation assumptions in executable specifications. Distinguish spike blockade, release blockade, receptor deletion, coupling-pathway inhibition, and changed expression. Archive small headline tables and logs at retrievable, versioned locations; retain hashes and model identities beside them.

**Exit:** generated events and interventions match their declared protocols; unsupported conditions cannot accidentally pass. No scientific parameter tuning is needed to satisfy these software-contract checks.

### 1. Run the preparation-consistent odor entry from step 12

**Corresponds to:** a focused **12R**, not another full antennal-lobe expansion.

Promote the consistent KC recording frame to an explicit candidate configuration and run the follow-through already owed in `to-do.md`. The recorded pathway audit restores substantial gamma-cell recruitment and odor access to MBON05's gamma-4 contacts. This must be tested in the actual learning experiment, not assumed from the recruitment result alone.

The existing roadmap names these entry commands:

```bash
python -m learn2fly.mushroom_body.kenyon --held --circuit
python -m learn2fly.learning.retention --blocks odour --odour
python -m learn2fly.validation.physiology
```

These are existing entry points, not a claim that the candidate configuration is already adopted. Print the candidate preparation and identity, and confirm the commands actually select it. Keep the old configuration as a reference and report every changed physiological row.

Measure KC class recruitment, reliability, weighted overlap, plastic contacts reached, MBON input and membrane/spike response, and any teaching-loop effect. Compare held-out odor concentrations and repeated trials without changing the encoder for each output.

**Exit:** an odor reaches a sufficiently powered plastic population in a declared physiological configuration, or the precise remaining blocker is isolated. Recruitment alone does not count as behavioral learning.

### 2. Establish a functional output and the baseline learning task

**Corresponds to:** **13A + 14A + 19A**, in parallel with causal induction work below.

Run the already proposed MBON-to-DAN sign and gain experiments. Separate direct input from the recurrent network response. Jointly constrain KC-to-MBON transmission, MBON input resistance, APL loading, and recording geometry; do not use a cross-species unitary or a current recorded in another cell type as a universal target. Verify convergence of spikes, dopamine delivery, learning state, and output together.

Create the small old/new/lure benchmark now. First test A, a similar untrained lure, B with a different outcome, A again, and a reversal. Use a fixed readout calibrated independently of the evaluated associations. Include frozen-plasticity and simple associative-learning controls. Commanded reinforcement is acceptable as a labelled diagnostic stage; it is not autonomous teaching.

**Exit:** measurable acquisition and usable discrimination, with a working neural output or an explicitly bounded output failure. Do not select a persistence mechanism solely from retained weight amplitude.

### 3. Reopen step 9 as a causal-induction experiment

**Corresponds to:** **9R-induction**.

Compare the corrected current rule with a minimal intervention-preserving replacement. Make cAMP/ER-related processes causal where the target interventions require them, or justify a reduced equivalent that predicts those interventions. Avoid adding messenger states solely to resemble measured traces.

Separate receptor availability from downstream coupling. Do not assume deletion of a receptor equals deletion of one fitted gain. Carry dopamine dose/sensor uncertainty and preparation-specific starting conditions explicitly. Predict held-out molecular interventions without a compensatory refit on each mutant.

Retest muscarinic specificity using the relevant voltage/calcium signal. Commanded terminal spikes without modeled depolarization cannot decide a voltage-switch hypothesis. Compare absent, constant, and voltage-dependent modulation at matched acquisition, with weak/unreliable-response distributions rather than only a common mean rate.

**Exit:** the candidate improves causal intervention predictions and the acquisition-specificity trade-off without hiding a baseline or retention regression. Failure should identify the unsupported operation, not trigger an unconstrained molecular expansion.

### 4. Compare persistent information with a recoverable circuit trace

**Corresponds to:** **9R-persistence + 19B**.

After separating induction defects from storage defects, compare:

| Candidate | Question |
|---|---|
| Corrected current reduction | Which failures remain when protocol mismatches are removed? |
| Causal induction without an added long-lived store | How much improvement follows from selectivity alone? |
| Local persistent/protective state | Can a local state preserve useful information and permit appropriate updating? |
| Anatomically supported latent/recovery circuit | Can another pathway retain information and make it accessible to the right reminder? |
| Combined local and circuit state | Is the combination necessary to explain constraints that either alone misses? |

Match acquisition and sensory representation; compare under declared budgets for independent adaptive state/precision, allocated bytes, and compute. Where those budgets cannot all be matched simultaneously, report the separate trade-offs rather than calling the models simply equal-budget. Retain a properly matched coupled multiscale-store comparator. An independent bank's failure on one scalar metric is not a general rejection of multiscale storage.

Separate eligibility, metaplastic protection, and memory content: they need not have the same job or timescale. Test interventions during acquisition, retention, reminders, and final expression separately. Use in-silico state swaps/deletions to determine what carries content versus merely changing susceptibility. These localize the model mechanism, not biological memory by themselves.

**Exit:** useful old memories survive new learning while new acquisition and lure specificity remain acceptable; recovery and intervention results discriminate the remaining candidates. Report the full trade-off, not just the winning parameter point.

### 5. Replace commanded reinforcement with an identified teacher

**Corresponds to:** full **14**, using the small benchmark throughout.

Connect the identified sensory reinforcement pathway. Evaluate cue, outcome, omission, and feedback responses before and after learning. Judge whether the resulting population activity writes the appropriate next update—not whether every dopamine neuron becomes a scalar prediction-error unit.

Distinguish harmless retrieval, informative omission, reversal, and reminder-driven recovery through observable inputs and internal state. Do not give the learning implementation a hidden task identity, a test/training flag that freezes memory, or an oracle specifying which memories to protect.

**Exit:** the continuous old/new/lure task works with circuit-generated teaching, targeted feedback interventions change it as predicted, and the physiological configuration remains explicit.

## Preserve, but reorder, the remaining work

| Original step | Revised placement |
|---|---|
| 13: recurrent physiology | Immediate learning-loop portion; broader unresolved loops continue on the reconstruction track. Every adopted change receives a full scorecard. |
| 14: autonomous teaching | Immediate narrow sign/gain tests; full sensory teacher after a usable output and diagnostic learning baseline exist. |
| 15: central-complex learning | A transfer test after the mushroom-body result. Distinguish working memory from associative persistence; do not assume one universal rule. |
| 16: sensory encoding | Odor variability now; full retina/optic-lobe reconstruction later or when required by a specific task. |
| 17: embodiment | Minimal action/feedback environment first. Audit controller-only and neural-ablation controls before full body integration. |
| 18: joint task suite | One meaningful learning task now; the broader behavioral catalog remains a separate integration objective. |
| 19: search and scaling | 19A baseline benchmark now, 19B budgeted mechanism selection next, 19C broader compartments and representation transfer later. |

## Conditions on every claimed learning result

Use one uninterrupted simulated individual across experiences. Report retention separately against elapsed time, retrieval count, interfering associations, and background statistics. Test old cues, new cues, novel lures, and changing contingencies. Distinguish paired-input diagnostic probes from independent sensory-variability evaluation, and snapshot probes from retrievals that truly occur in the continuing stream.

Predeclare acceptance criteria and load ranges before choosing the winner. Do not label an engineering association count as a measured fly capacity. Report acquisition, specificity, adaptation, confidence intervals, individual failures, and resource costs separately. Repeatedly consulted data become development data; reserve genuinely new protocols or interventions for transfer.

**The next success is not another fitted curve. It is a small circuit whose learning, retention, updating, and targeted failure all follow from the same explicit mechanism.**
