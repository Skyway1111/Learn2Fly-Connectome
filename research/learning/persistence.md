# Step 9's persistence rows: the postsynaptic side, state sufficiency, storage against expression

Roadmap step 9's rows 4 to 6. Every number is a model result from `python -m learn2fly.learning.persistence` at
six seeds: six brains on the network, and six background draws on the one-KC instrument, whose
rows print their spread where one turns on a difference. Evidence: `data/persistence-step9.log`
and `.parquet`, bundle `persistence-step9`. Rule `dfacca024c1686ca`, the frozen circuit
`conditioning.FROZEN`, `learning.TONIC`, weak activity at the sourced 0.5 Hz. The plan is
[2026-09-16-persistence](../../docs/plans/2026-09-16-persistence.md); rows 1 to 3 are
[the induction rows](induction.md). Rerun on 2026-09-17 under the corrected contracts of the
[review of 85ce80c](../validation/research-review-2026-09-17.md), `data/persistence-contracts.log`,
bundle `persistence-contracts`: every unchanged block reproduces to the digit, and rows 4 and 5
below carry the corrected forms.

## The findings

**`Rule.w` is the model's whole memory, and the circuit adds nothing to it.** Three histories
that differ by one shot, then take the same pairing eleven times, come within 6.4e-7 per edge
of each other from 4.73 apart. Their fast variables agree **exactly** at every step, gap 0.0:
a trial ends an inter-trial interval after its cue, by which time `k`, `dop`, `g` and `ip3`
have decayed in every branch, so the match covers the whole state the rule holds and not the
strengths alone. One subsequent pairing later the futures differ by 2.8e-7, less than the
states did, and MBON05's charge by 0.11 pC against a trial CV of 1.94 pC. There is no second
store to find at matched state, in the synapse or in the recurrent circuit.

**Three biological targets need a state this model does not have.**

| Target | What the source reads | What the model reads |
|---|---|---|
| Zhao Fig 2B, proactive interference at 0 to 20 min | the index falls to 0.651 of an untrained fly's at 0 min and recovers to 0.859 by 20 min, losing 0.60 of the interference | B's write is 0.744 of the untrained branch's at 0 min and 0.767 at 20 min, losing **0.090**: the size is right and the time course is not |
| Yang Fig 1c, three reminders at 24 h | 0.118 of acquisition before them, 0.537 after | 0.0031 before, **0.0024** after with 1 s reminders, 0.0033 before and **0.0002** after at Yang's 1 min durations, falling on six draws of six either way: every reminder contracts. A reduced diagnostic: the instrument has no context input and no PPL1-alpha'2alpha2 route, so the comparison is unsupported |
| Hige Fig S4C, four reads to 40 min | the CS+ holds at 0.18 to 0.35 of pre | 0.457 rising to 0.548: the reads erase |

**Forgetting is the write rule on background in sign, and not in its receptor.** Berry's three
operations map onto the tonic rate and the potentiation arm, and all three reproduce. What
refuses is the identification of DAMB with the whole potentiation branch: without it, tonic
depression has nothing to balance it, and the model's baseline falls to 0.038 of the wild-type
rest in one day and to zero in four, where Handler's DopR2 explant reads 0.827 of wild type
before any pairing and Berry's damb mutants acquire normally.

## Row 4: the postsynaptic side

From gamma1pedc's tonic rest 3.2194, on the silent background:

| Arm | Write |
|---|---:|
| dopamine alone, no KC spike | 0.000000 |
| KC spikes alone, no dopamine | 0.000000 |
| the frozen pairing | -0.5835 |

Pribbenow 2022 pairs focal acetylcholine with optogenetic dopamine in an explant under TTX,
with no KC axonal calcium and no KC release, and reads a rise in the M6 dendrite's response
(Fig 3h, n 18, blocked by alpha2 knockdown). **The model's write there is exactly zero**: its
potentiation arm reads IP3 at a KC spike. The operations his six interventions distinguish, and
which this model has, `persistence.OPERATIONS`:

| Operation | In this model |
|---|---|
| stop KC spikes | yes: no cue is commanded |
| block KC release | yes, on the network: `Connectome.silenced` zeroes a KC's out-weights while it spikes and the rule reads it |
| apply acetylcholine | no: the model has no transmitter input apart from a presynaptic spike |
| release dopamine | yes: a commanded DAN train |
| change postsynaptic receptors | no: a scale on the output's input is a gain, not the named mechanism |

| Intervention | Needs | In this model | Expressible |
|---|---|---|---|
| KC output blocked in training, appetitive memory lost (Fig 1b) | block KC release | the rule reads spikes, so it predicts the write unchanged: a miss, not run | yes |
| KC output blocked in training, aversive memory intact (Fig 1a) | block KC release | the same prediction, which holds this row, not run | yes |
| acetylcholine and dopamine with no KC spike (Fig 3h) | stop KC spikes, apply acetylcholine, release dopamine | no acetylcholine operation | no |
| nAChR alpha5 knocked down, appetitive induction lost (Fig 2a) | change postsynaptic receptors | no postsynaptic state | no |
| alpha2 or Dlg knocked down, 3 h expression lost (Fig 2b) | change postsynaptic receptors | an output gain would stand in for the mechanism | no |
| alpha2 turnover changes after odour and dopamine (Fig 6) | change postsynaptic receptors | no receptor pool | no |

Two of six, and not the two the first record counted. Figs 1a and 1b are expressible through a
release block the network already has, with predictions 9R runs, one holding and one missing.
Fig 2b was counted expressible as "a scale on the output cell's input", which is a gain and not
the named mechanism. **Fig 3h is unsupported, not a miss.** The first record scored the
dopamine-alone zero against Pribbenow's rise with `wrote != 0`, a test a dopamine-only writer
would pass for the wrong reason ([review](../validation/research-review-2026-09-17.md)). Until
the model can apply acetylcholine, no number of its own can pass or fail that comparison, and
the row prints `n/a`. What stands: the declared observation that requires a postsynaptic state
is Fig 3h, a rise in the postsynaptic response induced with no presynaptic spike. Row 2 names
the same missing operation from Handler's side, where DopR1 flies potentiate 1.23-fold under
forward pairing and the model writes exactly 1.00000 ([induction](induction.md)). One
presynaptic efficacy read at a KC spike cannot carry either.

## Row 5: state sufficiency

**The construction.** Three histories on one cue from the tonic rest: the forward shot, the
-2000 ms shot, and no shot. Then all three take the same -1200 ms pairing until their strengths
agree, which is the rule's own contraction used as the matching instrument.

| Matching pairings | 0 | 1 | 2 | 4 | 6 | 8 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Largest per-edge gap | 4.73 | 1.48 | 0.437 | 4.29e-2 | 1.33e-3 | 7.57e-5 | 6.4e-7 |
| Largest fast-variable gap | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Zhao's intervals.** Six branches learn A at 20, 15, 10, 5 and 0.4 min before B, or never, and
B shares a third of A's cells. Every branch sees the same cues at the same times and differs
only in which slot carried the shot, so the futures match by construction.

| A's age, min | 0.4 | 5 | 10 | 15 | 20 | never |
|---|---:|---:|---:|---:|---:|---:|
| B's write, of the never-trained branch's | 0.744 | 0.747 | 0.756 | 0.757 | 0.767 | 1.000 |
| Zhao's index, of an untrained fly's | 0.651 | 0.672 | 0.727 | 0.789 | 0.859 | 1.000 |

**The size is right and the time course is not.** B's write loses a quarter to a fresh A, close
to the third Zhao's flies lose, because A's pairing depressed the cells B shares. Over 20 min
that interference falls by 0.090 of itself where his falls by 0.596, since the only state
carrying A is the strength and its relaxation constant is 288 min. Zhao's own dissociation says
the same from the other side: overexpressing CSW in gamma neurons abolishes proactive
interference while leaving single-task learning and 3 h memory intact, so the state that
carries it is not the stored strength.

**Yang's reminders, a reduced diagnostic at two declared protocols.** Yang trains a 1 min odour
with 12 shocks at 5 s intervals, then at 24 h gives three 1 min reminders 15 min apart in the
training chamber and tests about 1 h after the last. The first record ran `RECORD`'s 1 s cue and
1 s reminders throughout and read its test 30 min after the third reminder's onset, so its
reminders were sixty times shorter than the ones it was compared with. `persistence.Recovery`
declares each protocol's geometries, and the block prints what its event list delivered before
the run. One pairing at gamma1pedc's tiling, 24 h of background, three cue-only reminders,
against a mock-trained history on the same background:

| Protocol | Delivered | Acquisition | Before the reminders | After the test |
|---|---|---:|---:|---:|
| RECORD's 1 s cues, the recorded diagnostic | cue 1,000 ms at 20 Hz, 20 spikes; 4 pulses over 1,725 ms; 3 reminders of 1,000 ms; the test 30 min after the last | +1.916 | 0.00312 of acquisition | 0.00235 |
| Yang's durations | cue 60,000 ms at 20 Hz, 1,200 spikes; 12 pulses over 55,225 ms; 3 reminders of 60,000 ms; the test 61 min after the last | **-0.629** | 0.00327 | 0.00021 |
| Yang Fig 1c | | | 0.118 | 0.537 |

The recorded arm reproduces its record. Yang's durations show two things the 1 s geometry hid.
Under this rule the training nets **potentiation**: 1,200 commanded spikes read the IP3 that 12
bursts build, where a 1 s cue's 20 spikes leave the coincidence depression ahead. A KC firing at
20 Hz for a minute is `learning.minute()`'s convention and an assumption, since odour responses
are phasic, so the sign belongs to that reduction as much as to the rule. And 1 min reminders
contract the contrast fifteen-fold where 1 s reminders took a quarter, on every draw of six: the
affine erasure scales with the reminder's spikes. Both arms answer the structural question, does
any recoverable information survive the background, and both answer no. Neither reproduces Yang.
The instrument carries no training context and no PPL1-alpha'2alpha2 route, so the comparison
with his 0.537 prints unsupported, and a reproduction is 9R's.

The model forgets 40 times further than the fly by 24 h and **cannot recover at all**: under
matched drives every update is affine, so a read contracts a contrast and never restores one.
Yang's recovery needs the paired odour in the training context and PPL1-alpha'2alpha2 activity
during the reminders, and his silent trace in MBON-alpha2sc is absent 1 min after training and
present at 6 h. A trace that appears hours after training, with no input to write it, has no
counterpart in a rule whose every write is an event.

**The verdict: the model lacks a state.** Not one hidden inside the circuit, which the matched
histories rule out, but one the rule has no variable for: a store that a read does not write,
and a state with a timescale of minutes that gates a later write without changing the strength.

## Row 6: storage against expression

**Berry's operations are rates.** One pairing, then 3 h of background, and the contrast against
a mock-trained history at the end, six draws each:

| Arm | Of acquisition, kept at 3 h |
|---|---:|
| tonic, wild type | 0.494 |
| dopamine blocked 40 min | 0.569 |
| dopamine blocked 80 min | 0.668 |
| driven 5 min at ten times | 0.383 |
| driven 20 min at ten times | 0.160 |
| tonic, the DopR2 arm | 0.667 |

Berry's signs reproduce and so does his ordering: a longer block preserves more, a longer drive
erases more, and the receptor arm forgets more slowly. The rate a driven window runs at is an
assumption, ten times tonic, since Berry gives none. **The DopR2 arm's baseline is what
refuses.** The arm deletes the potentiation branch, which is the only thing balancing tonic
depression, so the resting strength decays with nothing to hold it: it keeps 0.034 of the
wild-type arm at one day, 0.001 at two and 0.000 at four, on the same background draws. Handler's
DopR2 explant reads 0.827 of his wild type before any pairing, and Berry's damb mutants acquire
normally at 1 to 6 shocks.
Himmelreich 2017 measures the way out: DAMB reaches half its Gq response at 56.7 nM dopamine
against dDA1's 0.61 uM at Gs, about eleven-fold, and DAMB drives cAMP at roughly half dDA1's
level. A branch-specific dopamine sensitivity would leave tonic dopamine reading the
potentiation arm and not the depression arm, which is a transduction row and not a second
process. It is not implemented: the kernel reads one `D` through one shared curve.

**Handler's own explant disagrees with the tonic rate.** Fig S3A's ten KC stimulations at
0.5 min after a forward pairing, digitized by `build_handler.py` as panel `S3A`, rise from
0.179 to 0.514 of baseline, so the explant keeps 0.592 of its depression over five minutes. The
model keeps 1.000 on a silent background, where reads without dopamine write nothing, and 0.892
at `TONIC`. **The rate that reproduces his recovery is 3.57 Hz per tiling cell, 4.02 times
`TONIC`'s.** Either Handler's explant runs four times above the in vivo baseline Vrontou
measures, or the model's write per read is four times too small.

**Storage and expression come apart, and encoding is parallel by construction.** With MBON05,
MBON21 and MBON29 silenced through the pairing and the interval after it, on the same keyed
rasters, the rule's strengths are **bit identical** to the live arm's and the post-read charge
is 106.36 pC in both. Expression drives no write in this model, so a timed block of the output
cannot change what is stored, and every compartment encodes in parallel. Ichinose 2015's 1 h
block of MBON-alpha1 right after training, which costs 24 h memory, has no counterpart here:
its route is the MBON-to-DAN loop that step 8 measured open at the frozen strengths.

## What step 9 licenses

The roadmap admits a protected, slow or second state on a failed row 5 or on a messenger
intervention in row 2 the fitted gains cannot express. **Both conditions are met**, and the
three rows name one requirement between them, not three: a write that does not need a KC spike
(row 2's DopR1 forward, row 4's Fig 3h), and a store that a read does not erase (row 5's
reminders and Hige's four reads). Neither is a decay constant, so neither is answered by a
slower weight. The next experiment is the roadmap's own third branch: circuit-distributed
storage against a slow synaptic variable, compared at matched state and on one discrimination
criterion.

## Limits

The 24 h and 4 day horizons run on `learning.OneKC`, where the bank's entry measured the
instrument within 0.009 of the network on one read schedule; every row under 40 min runs on the
network. Both recovery protocols command the KC at 20 Hz for the cue's whole duration, which
Yang's arm assumes for a minute. The TrpA1 drive is ten times the tonic rate, an assumption: Berry reports no rate.
Zhao's and Yang's numbers are behavioural performance indices and the model's are strengths, so
each row compares a direction and a fold change, never a unit. The matched histories use one
cue and one compartment, and a history that differs in its whole experience is a different
question. The explant row maps a GCaMP peak to a strength ratio, the same map Fig 6E's pins
use.

## Sources

Berry, Cervantes-Sandoval, Nicholas and Davis 2012, Neuron 74:530, PMC4083655: Figs 1A to 1D
for the blocked and driven windows, Fig 6A for damb retention at 3, 6 and 24 h, Fig 6C for its
intact acquisition, Fig 5 for ongoing MP1 and MV1 activity with no rate given.
Zhao 2023, eLife 12:e83516: Fig 2B's proactive interference at 0, 5, 10, 15 and 20 min, Fig 3H
for CSW in gamma neurons, Fig 2F for Rac1 in retroactive interference only.
Yang 2026, Nat Neurosci, PMC13533848: Fig 1b's forgetting to 24 h, Fig 1c's three reminders,
Figs 1d and 1e for the context requirement, Fig 2e for PPL1-alpha'2alpha2, Fig 3c for the
silent trace in MBON-alpha2sc.
Pribbenow 2022, eLife 11:e80445: Figs 1a to 1c, 2a to 2b, 3h and 6.
Himmelreich 2017, Cell Reports 21:2074, PMC6168074: Fig 3's EC50s and Fig 1B's cAMP.
Handler 2019 Fig S3A and Fig 6G. Hige 2015 Fig S4C. Ichinose 2015 for the alpha1 loop.
