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

The numbers are the execution order. Steps 1 to 12 are complete, with step 6's Kenyon-cell
reversal in. What the working
rule can claim after them: it writes locally among cued cells and non-specifically across
weakly active ones at a sourced 0.5 Hz, where no activity gate on the potentiation arm holds
Handler's pins; a cue-only read holds the rest and contracts a learned contrast 1.2%, one new
pairing 25%, so interference and not decay is the loss; an independent compartment bank
averages its columns; the gamma-4 teaching loop is inhibitory and open at the frozen strengths;
and its only memory is one strength per pair, which every read writes and no reminder restores.
9's rows name what the next state has to do: **write without a KC spike, and survive a read.**
Each step names its test, then what each outcome decides. "Re-evaluate"
means the roadmap changes before the next step starts, with the reason recorded in the
step's topic document. Goal 1 is met circuit by circuit, each under its own recordings with
a declared boundary, and the whole-brain run is the integration test. "Lower level than
before" means a named comparison model and a prediction it cannot make: Shiu 2024 for the
whole brain, Jiang and Litwin-Kumar 2021 and Springer and Nawrot 2021 for the mushroom body
([published models](research/methods/published-models.md)).

The steps from 9 converge on one milestone, set by the
[review of e6fe6ae](research/validation/research-review-2026-09-16.md): **one sensory pathway,
one validated learning compartment, one functional output and one interpretable feedback
route under one frozen physiological configuration.** That circuit acquires an association from
a single declared experience, answers a lure correctly, acquires a later association without
indiscriminate rewriting, shows a predicted change under a targeted intervention, and does so
with no reset between experiences. 14's sign-and-gain rows run now,
and 19's accounts from the start. Nothing waits on 13's scorecard, and no local learning change
may degrade it unreported. Step 9's plans were
[2026-09-16-induction](docs/plans/2026-09-16-induction.md) and
[2026-09-16-persistence](docs/plans/2026-09-16-persistence.md); the state its rows call for
gets its own.

## Requirements every step from 9 carries

Each was a caveat in a completed step's record. The review made them conditions of the next
result, and a row that cannot meet one says so in its verdict.

- **Interventions are as local as their source.** A recording preparation is one family's row
  (`teaching.reversal`, `kenyon.preparation`), a network constant is a declared comparison arm,
  and every block prints the cells its change reaches
  ([evidence](research/methods/evidence.md#interventions)).
- **Pins keep their conditions.** A reversal solved from a pipette is a prediction for that
  preparation. A reversal or conductance fitted from one current at one hold is conditional on
  the other unknown. A cross-species unitary is labelled so. None enters `lif` as a measurement.
- **The closed loop converges as a loop.** Any change to the MBON-to-DAN routes, the launch
  length, or a rule read inside the loop reruns `python teaching.py --blocks launch`: currents,
  spikes, the teaching signal, the dose and the learned state together, at 10 ms and the block.
- **Retention has four axes,** reported apart: elapsed time, retrieval count, interfering
  associations, and background activity. At the measured 0.98778 per read, four reads keep 95%
  of a contrast and ninety-six keep 31%, so "40 min" says nothing without the reads.
- **Weak activity is a population, not a rate.** Every row states the fraction of cells, the
  trial reliability, the timing and the spike-count distribution it drew. The mean rate alone is
  neither a measurement nor a conservative bound in a nonlinear recurrent circuit.
- **Memory is judged by usable information.** Stores are compared on one discrimination
  criterion at matched acquisition, never on retained amplitude or a weight's survival alone.
- **Two accounts, and a capacity.** Independent adaptive state, `interference.budget`'s drivers
  and bytes, apart from the simulator's cost, and a declared association count at which the
  acquisition, retention and interference trade-off is scored.
- **Probes share their inputs.** A probe taken before and after training draws its raster from
  a named stream, `Session.run(key=...)`, so a drift control is a check and not a subtraction.
- **Every headline result is bundled.** `python model_identity.py --bundle` after the report:
  the log, the tables, their digests, the identity lines and the environment, versioned under
  `research/assets/bundles/`. Its instrument lives in the repository, never under `data/`.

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

**Carried to 7 and 11.** The overlap is an input problem before it is a KC problem: at DoOR's
1:100 scale 12 to 31% of glomeruli sit above 0.9 of Olsen's ceiling and the similar pair's
PN-rate r is 0.93 where its ORN-rate r is 0.69; at Turner's tenfold dilution the similar and
dissimilar pairs read 0.72 and 0.70, so "similar" is a concentration-dependent label on this
input and step 11's dose model precedes any further overlap reading. The per-family KC
inhibitory reversal is **done**: -78.4 mV uncorrected is a declared value in `lif.E_I_FAMILY`,
one Kenyon-cell class row read per neuron by both kernels, and nothing outside the Kenyon cells
moves. It buys the two amplitude rows, connected KCs at -1.65 to -6.31 mV against Fig 3B's about
-5 and the unconnected 500 ms offset inside Fig 3D and 3E's -1 to -9 band, where -60 gives
excitation and the pipette's -109.3 gives -18 to -30; it costs the Fig 1G slope, 0.677 to 0.654
against 0.85, leaves the PTX rows flat, and takes recruitment at the loading control from 4.22%
to 1.71% with the ratio moving away from Chen's 1.24, 1.66 to 1.89
([KC reversal](research/mushroom-body/kc-reversal.md)). Model KCs have no
spontaneous rate where Turner reads 0.1 Hz, so his criterion collapsed to any-spike, and
`learning.TONIC`'s KC rest is the same open constant. Reuse is far from uniform, 82% of KCs
silent across the bank, a saturation symptom the dose model retests.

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

### 7. Measure retention under tonic activity and continued learning. Complete, on the second branch of the gate and the third of the bank

Enters on candidate (b) with three declared parameters from 4 to 6: the fit's silent start,
the measured shares 0.3867 and 0.6757, and the representation limit, similar z 0.916 at 0.770
of its own repeat at 4.2% recruited. Every row runs with weak activity in the unintended
cells as a declared axis, 0.5, 2 and 5 Hz until a source pins the rate, because a benchmark
on silence scores retention of a memory the rule is overwriting everywhere else
([interference](research/learning/interference.md)).

**First, the potentiation arm's activity dependence**, before any retention read. The rule
potentiates on a spike that reads IP3 with no activity requirement of its own; the
voltage-dependent mAChR-B gate at Manoim's two-point EC50 halves the off-target write, and on
the one-KC toy a full, steep gate (ceiling 1, Hill 8, half-point 7 in trace units) removes it
below about 2 Hz at unchanged cued acquisition and leaves a 5 Hz cell unprotected
([the sweep](research/learning/interference.md#the-machr-b-comparison)). Test the gate as a
rule form, not an arm: refit on Handler with the gate in, hold every Handler bound, the five
receptor signs and the off-target ratio together, and read the LIF's own membrane voltage as
the gate's argument beside the calcium-trace proxy, since the switch is a voltage switch.
Source the weak rate from Turner 2008's and Honegger 2011's weak-responder spike counts.

- If a steep gate holds every Handler bound with the off-target ratio under 1 at the sourced
  rate: it enters `RULE` with its hash and the benchmark runs on it.
- If the Handler bounds and the ratio cannot both hold: the potentiation arm needs a calcium
  requirement of its own, a form change, tested the same way before the benchmark.
- If the voltage read and the trace proxy disagree: the voltage form is the candidate.

**Outcome: the second branch. The gate does not enter `RULE`, which stays `dfacca024c1686ca`**
([the record](research/learning/gate.md), `data/learning-step7-gate-forms.log`). Refit as a rule
form, the gate fails twice. The declared half-point of 7 trace units, and everything above about
4.5, reaches Handler's two pinned ratios at no gains: the -1.2 s pin fires its burst while the
cued cell's trace is still zero, so a half-point near the cue's own peak closes the potentiation
arm over most of the cue and what is left saturates against `W_MAX` before the pin. Every
half-point that does refit loses the read at rest, 0.065 to 0.271 against the trial CV 0.0155,
because the gate removes the tonic write and the resting point falls from 3.086 to the
anatomical 1.005, where a cue-only read writes hard. The sweep's premise does not survive the
refit either: at half-point 3 the gate cuts the off-target ratio 22-fold at 0.5 Hz but leaves
2 Hz unchanged, 1.194 against 1.207, since holding the backward pin raises `eta_e` 2.7-fold.
Read narrowly, the five Handler interval bounds and the ratio under 1 both hold at half-point 3,
so a narrow reading would adopt it; the read-at-rest row is what refuses it. The form change the
branch calls for was tested on the same instrument with step 4's cooperative read of dopamine,
beside the gate and alone, and nothing holds. **The weak rate is now sourced, 0.5 Hz**, from
Turner 2008's weak-responder spike counts and Honegger 2011's trial reliability, with 0.2 to
0.8 Hz the bracket and the 0.5, 2 and 5 Hz sweep kept as the sensitivity. The third branch
cannot be read on a commanded cue: every probed KC sits at or below rest at every step, so a
rectified `v - v_rest` is zero and a voltage gate is step 5's constant arm, which a gain rescale
absorbs. The voltage form waits on an odour-driven cue through `interference.train`, with
step 6's carried items.

**Then the contrast benchmark**: matched histories ending depressed, unmodified, and
potentiated, with matched state and future inputs, under background, irrelevant cues,
retrieval of the learned cue, and new learning; the contrast's contraction after each event
beside the response, on isolated snapshot probes and on a cumulative trajectory, with
acquisition reported separately. A read from rest cannot stand in for it: the affine update
holds a rest while contracting a learned difference. Then learn A then B under `TONIC` with
the reads, vary overlap and interval, then increase the association stream at fixed
parameters and total persistent-state budget, reporting acquisition and retention against
load in two accounts, independent adaptive state and computational cost. Commanded
reinforcement is the entry and matches Aso and Rubin's optogenetic training; commanded cues
at declared overlaps stay the overlap instrument. Odour-driven rows use the dissimilar pairs
or a second output: on MBON05's gamma-4 readout the similar pair's measured share is 1.0000,
so learning B and reversing A are one write, and an odour cue reaches the compartment through
3 to 6 gamma-4 synapses, so every odour-driven row reports its plastic-edge count as a power
statement and reads MBON21 and MBON29 beside MBON05. Both of 6's carried items are in. The
per-family KC reversal ([KC reversal](research/mushroom-body/kc-reversal.md)) at DoOR's pin
gives 1.71% recruited on Turner's criterion, similar z 0.889 at 0.828 of its own repeat and
dissimilar 0.470, replacing 6's 4.2%, 0.916 and 0.553; the APL strength that recruitment reads
was calibrated at `E_I` -60, so a row that depends on the recruited fraction states which. Step
11's dose model ([the dose model](research/olfaction/dose-model.md)) at `E_I` -60 gives, at
Turner's flow-corrected panel dilution, 3.98% +- 1.45% recruited, similar z 1.182 at 0.978 of
its repeat and dissimilar 0.627. The odour-driven rows run at the hold and the dilution
together, `python representation.py --bank --held --dilution turner`, whose joint parameter is
0.94% +- 0.51% recruited on Turner's criterion, similar z 1.016 at 0.946 of its own repeat,
dissimilar z 0.492 and ratio 2.07 ([the dose model](research/olfaction/dose-model.md),
`data/odour-step7-dose-bank-held.log`), below Turner's band. The APL strength that recruitment
reads is the model's `V_GRADED` 10 at the 15 MOhm loading control: `V_GRADED` 20 recruits 3.64%
inside the band, but the reversal Fig 5D pins at 10 reads -12.98 mV at 20, so 20 is a swept arm
and not a preparation ([KC reversal](research/mushroom-body/kc-reversal.md)). Without the hold
the same bank reads 1.71%, the reversal record's number reproduced on the merged tree, so the
hold costs a further 1.8 times on its own.

**The odour-driven rows ran there** ([retention](research/learning/retention.md),
`data/retention-step7-odour.log`, 1 of 5 bounds): at 0.94% recruited the two cues recruit 31
and 39 Kenyon cells whose 3 and 6 plastic edges onto MBON05 carry no gamma-4 synapse, and
MBON21 and MBON29 carry none, so there is nothing to write and the block reports the power
statement alone. At the swept `V_GRADED` 20, `data/retention-step7-odour-graded20.log`, 5 of 9
bounds, the dissimilar pair separates on MBON05, share 0.6667 against the similar pair's
1.0000, through 5 gamma-4 synapses against the commanded cue's 747: acquisition contrast
-0.059 against -1.862, unintended over intended 899.5, A retaining 0.865 after the second odour
and its reversal deepening its depression to 1.234. Any odour-driven interference row needs a
readout the cue writes more than a handful of synapses of; in the declared preparation it
writes none.

**The contrast benchmark is done**, [retention](research/learning/retention.md),
`data/retention-step7.log`, 56 of 64 bounds, exit 1. The rest holds while the contrast
contracts: one cue-only read moves the unmodified history's cued gamma-4 strength 0.00000 and
contracts the contrast 0.01224, and the per-read contraction 0.98778 reproduces step 4's fitted
34 min read-tau to 4e-5. Interference dominates decay by two orders of magnitude: 0.14% a 25 s
background or irrelevant cue, 1.2% a retrieval, 25% one new pairing at overlap 1/3. Every
history's contrast contracts by one per-edge affine factor to 3.4e-13 at the sourced 0.5 Hz
weak rate and 7.6e-6 at the 5 Hz upper bound, so the closed form is exact where the drives
match. A then B under `TONIC` costs A 0.03 to 0.47 of its acquisition by overlap and a further
0.02 at a ten minute interval; sixteen associations at fixed state leave cue 0 at 0.392. Three
carried items: step 5's share law is a silent-background law and misses under `TONIC` because a
B-only cell now fires; the off-target ratio is 0.17 to 0.20 from the tonic rest against 12.6
from strength 1 on silence, so it is not a property of the rule alone; and at 5 Hz weak
activity MBON05's charge contrast reverses the sign of the strength contrast, so the readout
reports a depressed memory as potentiated. The odour-driven rows ran in the declared
preparation, `data/retention-step7-odour.log`, 5 of 9 bounds: the dissimilar pair separates on
MBON05 at share 0.6667 where the similar pair reads 1.0000, MBON21 and MBON29 carry no gamma-4
plastic synapse from either cue, so no second output exists, and the pair reaches the
compartment through 5 and 6 gamma-4 synapses against the commanded cue's 747, so the two
step-5 bounds miss on power and not on a mechanism. Re-read on 2026-09-16
([retention](research/learning/retention.md#the-odour-driven-rows)): the recruited cells are
all alpha/beta and alpha'/beta' cells and the plastic readout is gamma-only, so the miss is a
class-specific operating point and not power. Step 12's entry.

**Then the compartment-bank test**, only after the potentiation arm is settled, since a bank
of stores that each mis-write weakly active cells measures the off-target write and not
compartment diversity: a fast gamma and a slow alpha compartment under one rule form with
different constants, fed by the same KC code, retaining A while learning B at matched total
state, against one compartment ([representation](research/learning/representation.md)).
Constraints: Hige's 40 min, Handler's Fig S1B, Berry 2012's hours, Aso and Rubin's
compartment decays.

- If one compartment at 4's transduction retains 40 min but not hours: run the bank test.
- If the bank retains A while learning B where one compartment cannot at matched state:
  compartment diversity is the best-supported explanation among the tested candidates; 9
  gets the per-compartment constants.
- If the bank does not: compare a coupled multiscale store (Benna and Fusi) at matched state
  before 9 tests a protected state; teaching, overlap, the observation map, or the tested
  constants can also fail a bank.

**The bank test is complete, on the third branch** ([the bank](research/learning/bank.md),
`data/bank-step7.log` and `-entry.log`). The entry condition holds at 40 min, 0.266 of the
write left under 25 s reads, and misses the hours side at 0.136 at 180 min, since the erasure
is read-driven and the reads stop at 40 min. With gamma4 at the adopted 100 ms clearance and
alpha1 at 30 ms, gains refit on Handler's pins, A's retention at 40 min beats one compartment
at the fast constants by 0.031, 0.025 and 0.016 at overlap 1/3, at overlap 0 and under an
erasing B, and loses to one compartment at the slow constants by 0.125, 0.097 and 0.062, at an
identical 104,979 states. Each column's retention depends on its own constants alone, so an
independent bank's readout is the average of its columns and cannot beat the better one. The
cascade at 98,700 states retains 0.12 of A's signal at 40 min on `u_1`. **9 gets no
per-compartment constants from this test.** Where a bank could still pay is teaching: the slow
column takes 0.154 of a one-pulse write against the fast column's 0.260, and this protocol's
four-pulse train is dense enough for both, so a single-pulse pairing over the same horizon is
the open experiment, beside step 9's dose-response.

**Complete when:** the gate's verdict as a rule form is recorded, and the contrast benchmark,
acquisition and retention against load, reversal, interference, and actual synaptic changes
are reported across independent stimulus sequences under weak activity at a sourced rate, at
a declared budget in both accounts, six seeds, with the bank comparison.

### 8. Close the teaching loop on the frozen circuit. Complete, on the second and third branches

Recorded in [the teaching loop](research/learning/teaching-loop.md), `data/teaching-step8.log`,
46 of 50 bounds, exit 1 for four scientific misses. **The MBON's reversal**, a prediction for
the whole-cell voltage-clamp preparation and not an intact-fly value. Hige's own voltage-clamp
pipette, 1 mM KCl against the saline's 117 mM, gives -109.35 mV in the model's uncorrected
frame, Inada's KC number to 0.05 mV, so `lif.E_I` -60 mV is refuted for this MBON at his own
hold as step 6 refuted it for KCs at Inada's. The 26.6 nS APL shunt then hyperpolarizes. On
MBON05's own family row, the seam since the review, the frozen cue takes its peak from -52.16 to
-62.80 mV, below its own rest, and the mixed clamp read at the -60 mV hold from +29.4 pC inward
to -400.5 pC outward; the network arm read -61.00 mV and -355.1 pC because it hyperpolarized
the APL too. QX-314's unnamed salt is the open item, the only reading that would put the
reversal above the hold, and the spike dataset pools cell-attached recordings whose chloride is
the cell's own.
**The pin.** Step 1's named search closes negative: no Drosophila KC-to-MBON unitary or miniature
current is published and Yamada, Davidson and Hige 2024 record the minis as too small to analyse.
Against the one sourced unitary, Cassenaer and Laurent 2007's locust 1.58 +- 1.11 mV, the model
reads 0.228 +- 0.160 mV, below its recorded minimum, and the KC-to-output level reaching it is
6.936. That level is not adopted, but it is uncalibrated rather than refuted: it puts MBON05's
peak clamp current near 1,800 pA where Hige's gamma1pedc odour EPSCs "typically exceeded
200 pA", a floor on another cell type; and MBON05's 0.208 GOhm input resistance is the anatomy
rule's output where MBON-alpha3's recorded 926 MOhm would give 1.012 mV with no route change. The APL-to-MBON weight
stays free, since no recording of it exists in any preparation.
**The loop.** Second branch: at the frozen strengths no output cell spikes under any cue tested,
so MBON05's 612 gamma-4 synapses deliver nothing and the loop is open. Third branch: the model's
gamma-4 MBON-to-DAN projection is 93.3% MBON05's glutamate and inhibitory, against Cohn 2015
Fig 3D reading the same projection as net excitatory; the audit finds GluClalpha called on 78.8%
of PAM cells, so the sign survives it, and the gene list carries no excitatory glutamate receptor
to exclude one. At the pinned level the loop closes and runs the other way from the comparison
models: MBON feedback suppresses its own DANs by 17% before learning, and one pairing **raises**
the DAN response to the next reinforcement pulse by +0.0121 spikes per cell per pulse and the
trained cue's own gamma-4 dose by 24%, both against a silenced-MBON control on the same rasters.
Currents, spikes, the teaching signal and the learned state converge together at 2 and 10 ms
launches and at the kernel's block, and not at 50 ms, where the currents and strengths converge
alone; a loop claim on this circuit needs 10 ms or shorter.

Runs alongside 7's benchmark. Pin the KC-to-MBON transmission or the APL-to-MBON weight so an
output cell spikes under an odour-scale cue, the open item of step 1. Read the MBON's
inhibitory reversal first: step 6 refuted `E_I` -60 mV for KCs at Inada's hold, and MBON05's
APL shunt is read at `HOLD_MV = E_I`, so if the MBON's chloride reversal is also below -60 the
26.6 nS shunt hyperpolarizes rather than shunts and the choice of weight to pin changes; Hige's
clamp frame pins it. Drive the gamma-4 DANs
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

### 9. Distinguish persistence, forgetting, and recovery. Complete, on the third branch

Six rows in order, the induction rows first and the storage and expression rows after them,
plans [2026-09-16-induction](docs/plans/2026-09-16-induction.md) and
[2026-09-16-persistence](docs/plans/2026-09-16-persistence.md). A protected, slow or second
state enters only on a failed row 5, or on a messenger intervention in row 2 that the fitted
gains cannot express. It never enters because a weight decays.

**Outcome: the third branch.** Rows 1 to 3 are [the induction rows](research/learning/induction.md),
`data/induction-step9.log`, 30 of 46 bounds; rows 4 to 6 are
[persistence](research/learning/persistence.md), `data/persistence-step9.log`. Row 5 finds no
state hidden in the circuit and three biological targets that need one the rule has no variable
for, and row 2's DopR1 arm cannot be refit, so both conditions for a new state are met. They
name one requirement between them: **a write that does not need a KC spike, and a store that a
read does not erase.** Neither is a decay constant. The next experiment is this step's own third
branch, circuit-distributed storage against a slow synaptic variable at matched state, with its
own plan.

**Row 1, induction.** The induction rows carry
4's audit ([transduction audit](research/learning/transduction-audit.md)): the fit's start,
since Handler's two pins are unreachable from the tonic rest under `W_MAX` 8, 4.91 of headroom
against 7.25 needed, so test a raised ceiling, a lower tonic rest through a sourced rate
distribution, and a per-preparation start, and report which Handler and Hige rows each moves;
Hige's bounds restated on charge through the paired-cell threshold, forward 69.9%, CS- 8.7 to
39.3%, one-pulse 6.1 to 28.8%, S4 0.563, beside the declared spike bounds; the conditional
whole-cell map as the admissible one; per-pulse against per-spike release, since only
per-spike at 19 spikes flips the -6 s tail; and clearance no slower than the fluorescence
e-fold, so the sensor-pinned `vmax` is the conservative bound.
Per-compartment differences as hypotheses: gamma1pedc's backward null at 0.5 s
beside Aso and Rubin's relief at 20 to 60 s, against gamma4's potentiation peak at 1.2 s, as a
potentiation window per compartment; Hige's one pulse against alpha2sc's 120 as a dose
sigmoid; the tiling count as the physical difference to test before any fitted constant.
The bank test hands 9 no fitted per-compartment constants and two measured rows instead
([the bank](research/learning/bank.md)): the dose sigmoid is where compartments separate, since
at the adopted 100 ms clearance a single pulse writes 0.260 where 30 ms writes 0.154 while the
dense train separates them by under 1%; and under step 4's cooperative read the tiling count
alone sets the resting point, 1.12 at 31 cells, 1.37 at 8 and 2.50 at 1, with retention nearly
common, so the anatomy separates operating points and not timescales.

**Row 1's outcome.** The ceiling is a scale and not headroom: the map is homogeneous of degree
one in the strength and `W_MAX` together, so from a common share of the ceiling the pinned
ratios are identical at 8, 16 and 32, and the rest is a share of whatever ceiling it is given.
The resting share is the gain ratio `eta_e / (eta_e + eta_a tau_k)`, so Vrontou's six baselines,
0.29 to 2.19 Hz, move it 0.8% while the relaxation constant tracks 1/rate: **a tonic rate sets
the clock and not the resting point.** Read from each rule's own rest, Handler's backward pin is
unreachable at every gain, best 0.99 against 2.35, because the -1.2 s pairing's own fixed point
lies below the rest in every row: a dense cue accrues more coincidence per potentiating read
than isolated tonic spikes do. The per-preparation start is the one item that moves a row, and
it moves the two preparations opposite ways: Handler's explant needs the silent start, where the
rest costs his zero crossing and drops the Spearman to 0.54, and Hige's in vivo rows improve at
the rest, forward whole-cell 35.1% to 53.3% and backward 4.39 to 1.62 against his null. The dose
is one saturating curve with no threshold and no separation between gamma1pedc and alpha2sc,
which tile with one cell each, so Hige's one pulse against alpha2sc's 120 has no expression
here; the potentiation window peaks at a 2 s lead and is exactly zero at Aso and Rubin's 20 to
60 s relief.

**Row 2, the causal chain.** [Mechanisms](research/learning/mechanisms.md#the-causal-chain-as-implemented)
names the four stages, dopamine delivery, receptor and transduction state, induction, and
expressed efficacy, and which transitions the rule models and which it fits. Depression is an
integrated coincidence and potentiation an IP3 read at a KC spike, while cAMP and ER calcium
are observables that drive no update. The test: hold Handler's rasters fixed, delete or scale
one messenger branch, the receptor arms `dopr1`, `dopr2` and `gq` and a cAMP or ER
intervention, and predict both the messenger traces and the plasticity from the wild-type
gains with no refit. A row that needs a refit under the arm names the state the reduction lacks.

**Row 2's outcome.** The DopR2 arm predicts Handler's mutant with no refit: plasticity 0.356 and
0.385 against Fig 6G's 0.425 and 0.367, and its cAMP and ER shares of wild type within
tolerance. The DopR1 arm fails three ways and no refit reaches it. Its forward ratio is exactly
1.00000 where Fig 6F reads 1.230, since the potentiation arm reads IP3 at a KC spike and
Handler's 500 ms cue ends before the train. Its backward ratio is 5.267 where Fig 6F reads
1.698, and deleting a depression gain can only raise a potentiation ratio, so the arm sits above
wild type at every gain and no pair holds Figs 6E and 6F together. Its cAMP is zero where a
quarter of the signal survives, which Himmelreich 2017 sources: DAMB couples to Gs at about half
dDA1's cAMP and reaches half its Gq response at 56.7 nM against dDA1's 0.61 uM, an eleven-fold
sensitivity gap that the kernel's single shared read of `D` cannot carry.

**Row 3, dopamine units and the sensor.** A pulse unit is a normalised population pulse, not
a concentration. Contact counts, release per spike, extracellular volume, uptake and receptor
sensitivity are not separable from it, so the tiling count's rows read as operating points and
not as doses. The fluorescence decay is dopamine through GRAB-DA1m's kinetics: fit or bracket
a sensor observation model, Sun 2018's 0.7 s in cells and about 3 s in slices, and carry the
bracket through every induction comparison instead of letting the gains absorb it.

**Row 3's outcome.** Sun's slice constant is refuted by Handler's own trace: a sensor cannot
decay faster than its off constant, so the largest that pins any clearance against his 1.9 s
train decay is 1,755 ms at a half-saturating dopamine of 0.05 pulse units and 1,796 ms at 10.
The admissible bracket is his cultured-cell 0.7 s to about 1.8 s, where clearance becomes
instantaneous. Under it the refit absorbs the sensor on every Handler bound, all three arms
holding the same 14 rows of 17, while the resting point moves 3.09 to 1.12 and the gamma1pedc
rows worsen in the direction that already misses, Hige forward 35.1% to 30.7% and S4 0.647 to
0.758. The bracket is the sensor's uncertainty on every induction row, and the adopted rule
applies no sensor model.

**Row 4, the postsynaptic side.** Pribbenow 2022's appetitive induction needs postsynaptic
nAChR alpha5, its expression alpha2 and Dlg, and plasticity traces form without KC output. One
presynaptic efficacy cannot express all of that. Map each intervention to an operation on the
model, predict which the rule can express, and declare the observation that would require a
postsynaptic state before one is added.

**Row 4's outcome.** Two of Pribbenow's six interventions map to an operation this model can
express ([persistence](research/learning/persistence.md)). The declared observation that needs
a postsynaptic state is his Fig 3h: acetylcholine paired with dopamine under TTX, with no KC
axonal calcium and no KC release, raises the M6 dendrite's response, where the model's write
from a dopamine burst with no KC spike is exactly zero. Row 2's DopR1 forward row names the
same missing operation from Handler's side.

**Row 5, state sufficiency.** Build histories with matched present efficacy and matched fast
variables, `Rule.w`, `k`, `dop`, `g` and `ip3` run out to equality, from different prior
learning, then apply one subsequent input. If a biological target needs different future
plasticity or retention across them, Zhao's interval-dependent interference, Yang's reminder
recovery, Hige's CS+ held across reads, the model lacks a state. Then localize it, at the
synapse or elsewhere in the recurrent circuit, at matched state. `persistence.py --blocks
sufficiency` is the instrument, and step 7's report stays frozen.

**Row 5's outcome: the model lacks a state, and not one hidden in the circuit.** Three histories
that differ by one shot, then take the same pairing eleven times, come within 6.4e-7 per edge of
each other from 4.73 apart, their fast variables agree exactly at every step, and one subsequent
pairing later their futures differ by 2.8e-7 and MBON05's charge by 0.11 pC. `Rule.w` carries
the whole history. Against that, three targets need what it has not got. Zhao's proactive
interference falls from 0.651 of an untrained fly's index at 0 min to 0.859 at 20 min; the model
reproduces its size, B's write 0.744 of a never-trained branch's at 0 min against his 0.651, and
loses only 0.090 of that interference by 20 min where he loses 0.596, since the only state
carrying A is a strength that relaxes at 288 min. Yang's three reminders raise a 24 h memory from 0.118 to 0.537 of
acquisition, where the model reads 0.0031 before and 0.0024 after, because every read contracts
a contrast under an affine update. Hige's CS+ holds at 0.18 to 0.35 of pre across four reads
where the model's rise to 0.548.

**Row 6, storage against expression.**
Test whether the potentiation arm under tonic dopamine at 4's transduction is Berry's
DAMB-dependent forgetting at hours, with Handler's Fig S3A explant decay as the passive
constraint. Use Zhao's interference dissociations and Yang's reminder pathways as distinct
constraints, map each molecular intervention to an operation, and test NO and thyrostimulin
when they discriminate. Recovery probes run on snapshot branches and never train the stream.

**Row 6's outcome.** Berry's operations are rates in this model and all three of his signs
reproduce: of one pairing's contrast, 3 h of background leaves 0.494, a 40 or 80 min block of
dopamine leaves 0.569 and 0.668, 5 or 20 min of drive at ten times the rate leaves 0.383 and
0.160, and the DopR2 arm leaves 0.667. **What refuses is the receptor mapping**: the arm deletes
the only branch balancing tonic depression, so its baseline falls to 0.034 of the wild-type arm
in a day and to zero in four, where Handler's DopR2 explant reads 0.827 of wild type before any
pairing and Berry's damb mutants acquire normally. Himmelreich's eleven-fold Gq against Gs
sensitivity is the sourced way out and a transduction row, not a second process. Handler's own
Fig S3A, now digitized, disagrees with the tonic rate: his explant's ten reads at 0.5 min rise
from 0.179 to 0.514 of baseline, keeping 0.592 of the depression, where the model keeps 1.000 on
a silent background and 0.892 at `TONIC`; the rate reproducing his recovery is 3.57 Hz per
tiling cell, **4.02 times `TONIC`'s**. With every output silenced through a pairing and the
interval after it, the rule's strengths are bit identical to the live arm's, so expression
drives no write here and every compartment encodes in parallel, which leaves Ichinose's 1 h
block of MBON-alpha1 inexpressible.

- If tonic potentiation reproduces Berry's forgetting rate and its DopR2 dependence:
  forgetting is the write rule on background; no new mechanism.
- If forgetting needs a rate the transduction forbids: a second process, Rac1 or NO, with its
  own intervention.
- If Yang's recovery needs a state the model lacks: test circuit-distributed storage against
  a slow synaptic variable at matched state.
- If row 5 finds no missing state and rows 2 to 4 hold: no protected state is filed.
  Forgetting is the write rule on background and interference, and 14's loop is next.

**Complete when:** acquisition controls and timed perturbations distinguish storage from
expression and parallel encoding from transfer, row 2's messenger predictions and row 5's
sufficiency verdict are recorded, and each block is bundled.

### 10. Correct the PN measurement and numerical comparison. Complete, on the third branch

**Outcome: the third branch** ([PN measurement](research/olfaction/pn-measurement.md),
`python pn.py` and `python siz.py`, `data/siz-step10.log`, bundle `siz-step10`, plan
[2026-09-17-pn-measurement](docs/plans/2026-09-17-pn-measurement.md)). The reduction is now a
star on the bifurcation with nothing fitted and an exact propagator per probe step. It tracks
the full cable on a held-out second at r 0.9998 and through a reset within 3.4% from 5 ms
on, and the cable itself converges at its 0.05 ms step. The threshold sits at the SIZ,
17.8 mV above its rest with a declared band down to 9.8. There every generator fires
0.00 Hz in all 16 probed PNs under both preparations, and under input scaled to Gouwens'
3.4 mV of somatic SD. The 1 to 5 Hz band needs 2.0 to 5.3 mV at the native SD and 5.6 to
7.2 mV at the recorded one. Under Gouwens' whole-cell protocol a 25 mV somatic sweep moves
the SIZ 0.47 of it, and no generator at any one threshold reaches his f-V or fires at
-65 mV: the hard threshold holds 1 of 6 columns, and the exponential term pinned on the
sodium rest shift holds 2 of 6 while it widens the uEPSP from 29.5 to 45 ms against a
recorded 26. A more remote SIZ does not help, since its noise falls with its coupling.
Matching Kazama's -65 mV hold closes the clamp row, 1.95 against a recorded 1.96 where a
clamp at rest read 1.65, and the uEPSC and uEPSP pair fixes no reversal between -20 and
40 mV. The measured seal accounts for 2.0 of the 10.0 mV whole-cell shift. The reduction is
not adopted as a kernel row. Step 12 inherits the identification.

Ran alongside 4 to 9. Use a converged coupled solver for the reduced cable. Restore the
assumed SIZ threshold's location and uncertainty. Match somatic holding current, seal
effects, and voltage frames. Compare hard and soft spike generation on the same inputs. Keep
physiological and numerical calibration separate; retain the full cable as the observation reference.
Fit conductance, reversal, membrane dynamics and the measurement conditions jointly where the
data allow: one current at one hold fixes neither a conductance nor a reversal.

- If the converged solver fires the PN at 1 to 5 Hz under the recorded voltage SD: adopt the
  reduction as the PN family's kernel row.
- If not, and the SIZ geometry explains the somatic f-V: the spike generator is the open item.
- If neither: an active dendritic or persistent-sodium mechanism enters only with explicit
  parameter identification.

**Complete when:** time-step convergence holds and soma and SIZ voltage, waveform, and somatic
f-V comparisons distinguish recording geometry from candidate active membrane dynamics.

### 11. Identify ORN-to-PN transmission and input statistics. Complete, no branch whole

**Outcome: no declared branch holds whole, and `lif` keeps K**
([ORN transmission](research/olfaction/orn-transmission.md), `python build_trains.py`,
`python census.py`, `data/census-step11.log`, bundle `synapse-step11`, plan
[2026-09-17-orn-transmission](docs/plans/2026-09-17-orn-transmission.md)). Kazama's supplements
and his 2009 paper are vector art, so the 7 Hz train, its recovery, the recovery after fast
trains, DM4's own 4 Hz train, the paired amplitudes and the ORN interval histogram are read at
the PDF's coordinates. The 7 Hz discrepancy was K's pin across two glomeruli: fitted on VM2
alone every form reads 7 Hz at 0.32 to 0.35 inside the recorded 0.30 to 0.46, K and Kazama
2009's own constants hold DM4's train and miss VM2's, and no form holds both, so K is DM4's
synapse. Above 20 Hz every form misses alike: the recorded amplitude reaches 0.03 by the sixth
50 Hz pulse where one resource reads 0.48, curare leaves 0.55 of the charge against 0.30 to
0.41, and the 100 ms charge holds more at 100 Hz than any form with a ceiling above it. Fig 8G
takes depleted sites, slope 1.00 against 0.93 where lowered probability reads 0.48, and that
release moves no voltage SD by 0.05 mV and lowers the pair's r. At Kazama 2009's 3.44 Hz DM4's
arrivals over the floor, 69 to 85 a second against 74.9 +- 8.6, and amplitudes hold under K,
with r at 0.40 to 0.58 against 0.64; the constant-interval control reads the contact counts'
own correlation, -0.47 and 0.21. DM1 carries 50 to 72 mV of tonic drive against 7 to 9 under every synapse, and
no rate closes it, since a depleting resource releases at most `1 / (u tau)` a second. Handed
on: the high-rate regime to a form whose peak and charge separate, on Fig 9B's traces, and
DM1's mean to 12's presynaptic route. A `lif.DEPRESSION` row per recorded ORN type is a
proposal, not a change made.

The dose model came first: DoOR's matrix is Hallem's 1:100, Turner's panel is 1:1,000, and a
linear tenfold scaling moves the similar pair's PN-rate r from 0.93 to 0.72 and the dissimilar
pair's from 0.42 to 0.70 while every glomerulus leaves saturation
([odour representation](research/mushroom-body/odour-representation.md#the-odour-bank)). Fit
Hallem 2006's dose-response per receptor, not a scalar, and hand 7 an odour bank at Turner's
and Chen's declared dilutions. If the similar and dissimilar pairs still read alike at the
recorded dilution, the odour labels' similarity is Chen's on his own rates, and the input
statistics cannot separate them without per-ORN variability.

**The dose model is complete** ([the dose model](research/olfaction/dose-model.md),
`build_hallem.py`, `data/odour-step7-dose-*.log`). Table S2, 24 receptors by 10 odorants by
four decades, is tabulated from Cell's supplement. The model puts each pair's 1:100 rate on one
saturating curve per receptor at a shared slope of 0.68 per decade, which leave-one-odorant-out
prefers to a per-receptor slope, 29.31 Hz against 30.79, and which Si 2019 reaches
independently on 21 ORNs and 34 odorants at ~0.7 for spike rates. The pairs do not read alike at the
recorded dilution, and dilution moves them apart rather than together: a decade below the pin 4
to 10% of glomeruli stay above 0.9 R_max where the linear scaling left none, the similar pair's
PN-rate r is 0.897 against that scaling's 0.721, and in the KC code its z rises from 0.916 to
1.219 at 0.983 of its own repeat while the ratio rises from 1.66 to 2.08, away from Chen's
1.24. The declared parameter for 7's odour-driven rows, Turner's panel at his flow-corrected
dilution: 3.98% +- 1.45% recruited on Turner's criterion, similar z 1.182 at 0.978 of its own
repeat, dissimilar z 0.627, ratio 1.89. Turner's 1:1,000 is an effective dilution and DoOR's
1:100 a liquid one, so the tenfold gap above counts Hallem's own air dilution twice; both axes
are reported. The model does not reach Chen's 0.52, so the branch stands: the input statistics
cannot separate the labels without per-ORN variability. Open: dilution raises the similar pair's
z while lowering recruitment, 1.102 at 4.25% to 1.219 at 3.30%, and the reading to test is that
a sparser code keeps the cells the similar pair shares. The control is step 6's matched-loading
instrument at the diluted input, recruitment returned to 4.25% before the pair z is re-read.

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

### 12. Test the joint antennal-lobe circuit. Complete, on the third branch

**Outcome: the third branch, and the failures are bounded**
([antennal lobe](research/olfaction/antennal-lobe.md), `python lobe.py`, `python traces.py`,
`python generator.py`, `data/lobe-step12.log`, bundle `lobe-step12`, plan
[2026-09-17-antennal-lobe](docs/plans/2026-09-17-antennal-lobe.md)). Every earlier lobe solved
the PN's leak under its drive, which hid the drive's excess in a leak of -81 to -117 mV. With
the leak pinned at Gouwens' rest without input, -52 mV, and the ORN route re-pinned there, the
resting voltage is an output. GABA-A with both GABA-B routes rests DM1 at -43.1 mV against
-44.8 +- 3.0 and holds its SD, 2.84 mV against 3.4, and nothing less does: GABA-A alone reads
-33.7 mV. No configuration holds all six rows or all but one. The PN median is 0 Hz in every
arm, step 10's generator and not an inhibitory failure. At the pin the LN rate holds only under
the presynaptic route, 3.37 Hz, which leaves DM1 5.5 mV high, and no arm at -47 or -57 mV holds
the voltage and the LN rate together. The transform reaches r 0.61 and RMS
91 Hz under GABA-A alone, the nearest any lobe has come, as an onset whose last 100 ms carries
0.00 to 0.12 of the peak. The lateral sign holds in every arm. **DM1's mean against the
presynaptic route:** the route scales release probability and depletion alike, so a tenfold
factor leaves 0.38 of a 28 Hz ORN's steady drive; DM1 needs 0.064 and gets 0.11, and the same
route over-inhibits the 4 to 11 Hz glomeruli. Three rows put DM1's resting ORN conductance
about three times the fly's: the excitation share 0.30, step 11's tonic mean, and Gouwens Fig
1C, now digitized, 0.88 GOhm against the loaded model's 0.34. `lif.TAU_I` separates `gi`'s
decay on both kernels and carries no row, since no PN GABA-A decay is sourced; 5 to 20 ms at
matched charge moves no verdict, and the default gate is unchanged to the digit. Electrical
coupling from Yaksi and Wilson's coefficients shifts DM1's rest about -1 mV and flips no row,
so no kernel route is built. Kazama Fig 9B is digitized: its plateau is 4.5 pA at 20 and 50 Hz
and 2.4 at 200 Hz, `lif`'s synapse carries 0.45 pA there, and neither declared form nor a
freer one fits its own development traces. Every generator reads Fig 8C's latency ratio at
0.77 to 1.16 against 2.08 with no acceleration. Persistent sodium is not identified and stays
out. Weak sugar reads 0 Hz in every arm, so it is no lobe row. Handed on: the pinned leak as a
`lif` proposal, a lower release ceiling or another presynaptic form for DM1, a generator that
also delays the first spike, and a synapse form that holds Fig 9B's four plateaus with Fig 2A's
rested charge. The Olsen magnitudes stay reserved.

**Entry, the odour pathway's audit. Complete: input physiology**
([odour pathway](research/mushroom-body/odour-pathway.md), `python pathway.py`,
`data/pathway-step12-entry.log`, bundle `pathway-step12-entry`). Step 7's declared preparation
holds the KCs at Inada's -60 mV and keeps Chen 2026's ramp thresholds, two studies' frames in
one row: a gamma cell sits 50 mV below threshold where Inada's own sat 24 and Turner's in vivo
cells 21.5. At Inada's hold with Inada's Fig 2C thresholds, nothing fitted, the bank recruits
5.60% of KCs against Turner's 6 +- 5% and 5.0% of gamma cells, and 4O:1M and PA reach 1,323 and
994 of MBON05's gamma-4 synapses at a shared share of 0.6066. The readout handed to the
milestone is MBON05's gamma-4 set, unchanged, with the KCs in one study's frame. Laterality, the
output selection and the plastic overlap are ruled out. Bounded misses remain: DoOR's `DL2d/v`
label leaves 17 PNs at rest, PN recruitment reads 0.38 against Turner's 0.59, and Inada's frame
does not hold Turner's class order, a'/b' 5.6% against 10.7% and gamma 5.0% against 2.3%. A
threshold offset is not monotone in recruitment, so no scalar is identified. Owed before any
odour-driven learning row: the frame adopted as a declared change behind `python kenyon.py
--held --circuit` and the bank, then `python retention.py --blocks odour --odour`. The record
lists the open experiments in order.

**Kazama Fig 8C. Digitized, and it is not an f-I curve**
([PN current step](research/olfaction/pn-current-step.md), `python build_kazama.py`, bundle
`kazama-step12-fig8c`). The panel is five trials of one PN at one unstated current, with the
antennal state unstated. It reads 104.3 Hz, a first-spike latency of 19.1 ms, 2.08 of the first
intervals, a rate that ends at 1.23 of its start, and an interval CV of 0.059 about the trial
mean, so input noise adds at most 5% jitter at that rate whatever the antennae. The latency
ratio needs no current value, and a point cell reset to rest reads 0.76. The same step through
each generator and Gouwens Fig 1C are in the outcome above.

Separate fast excitatory and inhibitory kinetics. Compare postsynaptic GABA-A and GABA-B and
presynaptic GABA-B, individually and jointly, under a constrained reference leak. Add eLN
electrical coupling with independently justified endpoints and conductance. Retest persistent
sodium only with explicit parameter identification. Step 10 bounds that identification
([PN measurement](research/olfaction/pn-measurement.md#what-would-identify-an-active-mechanism)):
Gouwens' f-V cannot supply it, a standing inward current widens the uEPSP, Kazama's Fig 8C
excludes slow adaptation and fixes the latency ratio above, and the data to digitize next are
Gouwens Fig 1C's rates under hyperpolarizing current. `siz.py` reads any candidate under
the same protocol. Preserve a new Olsen condition as a test.

Step 11 hands two rows on ([ORN transmission](research/olfaction/orn-transmission.md#proposals-and-open-experiments)).
DM1's tonic drive reads 50 to 72 mV against 7 to 9 under every identified synapse and at any
ORN rate, so the presynaptic route is tested against that mean first. No synapse form is
identified above 20 Hz, so digitize Kazama Fig 9B's current traces and fit a form whose peak
and charge separate before any transform row is read as the lobe's failure.

- If resting voltage, rates, fluctuations, and the sustained transform hold together under
  one inhibitory configuration: freeze it and open the reserved Olsen condition.
- If one row fails alone: a bounded failure, recorded with the configuration.
- If no configuration holds the rest: re-evaluate the reference leak and the ORN drive
  before another route enters.

**Complete when:** resting voltage, PN and LN activity, fluctuations, sustained odour
transform, lateral inhibition, weak sugar, and post-sugar return are explained together or
bounded failures remain explicit. No scalar correction or failed combination identifies a mechanism.

### 13. Resolve recurrent circuits and publish one frozen physiology row

The gamma compartments' MBON-to-DAN routes come first, since 14's loop needs them, and no
adoption from 9 or 14 lands without `python physiology.py` at the frozen identity beside it,
any moved row reported with the adoption. Then test central-complex resting activity, then
LgAG1, WG4, FR1, and other active unresolved loops. Use receptor atlases as priors, preserve uncertain routes explicitly, and assess
mapping coverage. A stated zero is an exclusion assumption, not physiological validation.
Every PPL1 cell is bilateral and the hemisphere rule sides it by a small majority, so a
bilateral dose is an open choice for the gamma1pedc and alpha2sc compartments.

- If a loop's resting activity is explained by its routes and atlas priors: freeze it into the row.
- If it needs a route the atlas calls absent: record the route as a hypothesis with its
  discriminating recording, never as a silent zero.

**Complete when:** one model identity accompanies the complete physiology scorecard, including
required-silencing failures, picrotoxin, nulls, and the circuits used for learning.

### 14. Test autonomous teaching signals

**From 8**, whose numbers are in [the teaching loop](research/learning/teaching-loop.md). 14 enters
on an uncalibrated pin: the KC-to-output level 6.936 reaches the only recorded KC-to-MBON
unitary, a locust one, and nothing refutes it, since Hige's "typically exceeded 200 pA" is a
floor on gamma1pedc odour EPSCs and MBON05's input resistance is unrecorded. Every 14 row
therefore runs at the frozen strengths beside it. The feedback is inhibitory, so 14 inherits a
rise where its branches expect a fall. Its two narrow experiments run now, plan
[2026-09-16-induction](docs/plans/2026-09-16-induction.md). **The sign test**: silence MBON05
alone against MBON21 and MBON29 alone, and read the gamma-4 DANs twice, the monosynaptic read
of their input from the silenced cell and the network read with every other cell live. That
separates Cohn 2015 Fig 3D's multisynaptic reading from an excitatory receptor the atlas gene
list omits and from a driver that recruited the cholinergic pair. **The gain test**: the
KC-to-MBON conductance, the MBON's input resistance, the APL loading and the observation
geometry, discriminated together against Hige's gamma1pedc trace at matched cell type, cue and
hold, never against 200 pA as a universal target, so that a larger synapse does not stand in
for the wrong membrane. No DAN has to be a scalar prediction-error neuron: Jiang and
Litwin-Kumar's error is a population mode, and a DAN response that rises after learning is
wrong only if the whole pattern writes the wrong next update. Probes before and after a
pairing draw one keyed raster. Felsenberg's parallel opposing trace is a gamma-5 read and
PAM01 carries the same sign question. A loop claim needs a launch length of 10 ms or shorter.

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
Start with a minimal closed environment before full embodiment. Success has to come through
the modelled sensory and motor pathways, not through a hand-authored interface that supplies
the answer.

**Complete when:** the selected feedback or control behaviour depends on the modelled
pathways and survives timing controls. Chemical-only GF motor output does not validate escape.

### 18. Establish the joint task suite

Score looming escape, walking, phototaxis, odour approach, grooming, and conditioning beside
the physiological recordings. Report seeded variation and appropriate anatomical controls.

**Complete when:** each task has explicit inputs, outputs, acceptance bounds, model identity,
and causal controls that distinguish the neural model from the decoder or body controller.

### 19. Search, integrate, and scale learning

The ensembles, equal-budget nulls, and budget accounts start now, at mechanism selection;
this step extends them. Step 6's odour-driven shuffle, share 1.00 real against 0.75 rewired on
one seed, is where the wiring ensembles start: one specimen and one seed cannot say whether
the excess is Zheng 2022's structured sampling or this graph's. Search only constants not identified by recordings. Compare
equal-budget null fits and retain ensembles to expose degeneracy and choose discriminating
measurements. Extend the compartment
bank of step 7 across the whole mushroom body. Test representation drift and generalization
separately from fixed-code associative storage.

The benchmark is behavioural
([experiments](research/learning/experiments.md#the-continual-learning-benchmark)): correct
responses to old cues, new cues and novel lures; different outcomes and contingencies; reversal
and context change; learning under sensory variability; acquisition, false associations,
retrieval errors and forgetting reported apart, at a declared capacity where the target is a
favourable acquisition, retention and interference trade-off and not zero forgetting.
Representation drift is its own criterion, since a protected weight at a moved address is not a
memory. PC-ALM ([published models](research/methods/published-models.md#credit-assignment-comparators))
is a credit-assignment comparator at the same task and budget, not a memory candidate: its
duals reset on every inference.

**Complete when:** gains survive new physiology and task conditions, ongoing learning remains
within a declared state and compute budget, and each claimed biological or algorithmic advance
has its own comparator. Record limits rather than treating a numerical optimum as a fly.
