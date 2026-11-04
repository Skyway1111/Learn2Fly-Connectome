# The SEZ depression's side effect

The output stage between MN9's premotors and MN9, after [the required circuit](feeding-required.md).
Logs are in `data/solver/`. Every seed here is a development seed; reserved seeds are listed in
the [contract](contract.md#verdicts). The model is the frozen `feeding-pair` identity, seeds 87
to 104.

**The premotor asymmetry** (resolved rule table). All 20 of MN9's excitatory premotors, 2,784
synapses onto MN9, sit under the SEZ cholinergic depression: release 0.388, recovery 345 ms. A
depressed sender's transmitted rate r / (1 + u r τ) saturates at 1 / (u τ) ≈ 7.5 Hz, so GNG108
going from 30 to 53 Hz raises its output by about 9%. All 29 inhibitory premotors, 2,813 synapses,
are undepressed and transmit linearly.
- **Hypothesis:** the depression's cholinergic, name-prefix scope attenuates MN9's excitation and
  leaves its inhibition's transmission linear given its spike trains.
  - Added drive into a relay with mixed outputs then nets out suppressive.
  - Silencing a relay rarely drops MN9 by a fifth while the premotors sit above the knee.
  - Removing Clavicle, itself undepressed, is what takes them below it.
- The depression is a fitted, unsourced knob ([mechanisms](mechanisms.md)). Untested.

**The output stage, replayed** (`mn9-output-stage-g2n1.log`; Astra's design). MN9 and its 348 senders
on the real kernel. The senders are forced terminals replaying their recorded spikes under their
own rule rows. The dynamic replay reproduces the live MN9 count on every seed and condition. Then
only the 20 nominated excitatory premotors, 2,784 of MN9's 3,377 excitatory synapses, carry a fixed
resource instead of their dynamic one:
- each factor is the cell's mean resource at its 250 to 800 ms spikes in the intact sugar control,
  pooled over seeds and applied unchanged to every condition;
- three premotors silent in the control keep their dynamics;
- inside the sub-network a sender projects onto MN9 only, so the override is specific to the
  premotor → MN9 edges. GNG117's reciprocal depression lives in the recorded trains.

This removes rate-dependent attenuation at a matched operating point; it is not a linearization.
Factors run from 0.13 (GNG108) to 0.39 (GNG134), and 1.0 for rarely firing DNge cells.

| Undepressed G2N-1, seeds 87 to 104 | Intact | G2N-1 silenced | Effect | Transmitted, intact / silenced | MN9 R ge, silenced |
|---|---:|---:|---:|---|---:|
| dynamic resource | 19.7 | 21.7 | −2.06 ± 0.46 | 38.4 / 39.5 | 0.175 |
| fixed factors | 19.9 | 18.7 | +1.22 ± 0.44 | 38.4 / 36.5 | 0.152 |

- The control is preserved: S 19.7 against 19.9, R ge 0.176 in both, transmission equal by
  construction.
- Under the dynamic resource, silencing G2N-1 lowers its premotors' rates and slightly raises
  their transmitted output, which is the saturation. With fixed factors the rate drop transmits
  (−5%), and G2N-1 turns net excitatory.
- **So the recorded premotor trains carry G2N-1's excitatory signal, and the output stage's
  depression hides it.** It does not reach the binding rule here (median ratio 0.91).
- The replay freezes MN9's effects on the network, so a live test is still owed.

**The original candidate's panel through the same replay** (`mn9-output-stage-original.log`; a
silenced type's own edges onto MN9 are cut, as Roundup's are; dynamic replay exact on all ten
conditions). MN9 effect, intact minus silenced, and seeds called of 18:

| Type (fly) | Dynamic | Fixed | Called | Type (fly) | Dynamic | Fixed | Called |
|---|---:|---:|---|---|---:|---:|---|
| Clavicle (req) | +8.6 | +11.6 | 18 → 18 | Usnea (req) | +1.4 | +1.4 | 1 → 0 |
| FMIn (req) | +0.4 | +0.5 | 1 → 0 | Roundup (not) | +10.4 | +13.7 | 18 → 18 |
| G2N-1 (req) | −0.3 | +0.3 | 0 → 0 | Phantom (not) | −0.4 | −0.6 | 1 → 0 |
| Rattle (req) | −2.5 | −1.3 | 0 → 0 | Bract (not) | 0 | 0 | 0 → 0 |
| Zorro (req) | −2.0 | −1.0 | 0 → 0 | | | | |

- Fixing the output stage rescues no required call. It strengthens the two hubs and halves Rattle's
  and Zorro's suppression.
- FMIn's and G2N-1's signals stay near zero, already compressed at their own depressed outputs one
  stage upstream.
- **Reading:** the fitted depression attenuates transmission at the relay and premotor-output stages.
  In the G2N-1 contrast, removing G2N-1's own depression and replacing the premotor → MN9
  attenuation with matched fixed factors reveals an excitatory effect. Neither has restored the
  required call live. The dynamic case also distorts: lower premotor rates transmitted more,
  through timing and resource history, beyond the mean-field formula.

**The live bridge** (`live-output-stage.log`, `live-output-stage-screen.log`; Astra's design).
`Connectome.edge_x` ([connectome](../../docs/simulation/connectome.md)) fixes the release factor on
the 20 premotors' edges onto MN9 alone. Every other edge, GNG117's reciprocal ones included, keeps
the sender's dynamic resource.
- **Calibration:** each premotor's factor is its mean resource at spikes in its own model's intact
  sugar control, pooled over seeds and applied unchanged everywhere. Three premotors silent in the
  control stay dynamic.
- **Crossing:** the fixed stage is crossed with G2N-1 at the SEZ depression or alone undepressed,
  with no retuning.

| Model, output stage | G2N-1 effect (seeds called) | Rattle, Zorro | Clavicle, Roundup | Weak Hz | Development read |
|---|---|---|---|---:|---|
| original, dynamic | −0.3 (0) | −2.5, −2.0 | +8.6, +10.4 | 8.3 | clean; minima Clavicle +0.2, dose +2.9; B/S 0.38 |
| original, fixed | +0.6 (0) | −1.0, −1.1 | +12.0, +14.0 | 5.3 | Clavicle +3.8, dose +8.3, B/S 0.29; screen misses |
| undepressed, dynamic | −2.1 (0) | −3.3, −2.2 | +9.4, +9.9 | 13.7 | bitter 3, dose 4, Ir94e weak 6 seeds |
| undepressed, fixed | +2.2 (4 of 18) | −1.6, −1.0 | +12.4, +13.4 | 5.2 | bitter 1, Ir94e strong 1; screen misses |

- **The recovered excitation survives live feedback.** With both stages released, G2N-1 is
  excitatory (+2.2, against +1.2 in replay) and required on 4 seeds, the first anywhere in this
  model.
- **A fixed factor is the wrong physiology for weak input.** The screen loses G2N-1's own
  activation (18 seeds called to 8, MN9 2.9 spikes to 0.5) and part of rattle's (18 to 16), and
  sheds puddle's false call (18 to 4). A briefly recruited premotor transmits its first spikes at
  full resource under depression and at 0.15 to 0.4 under the fixed factor. Weak sugar falls from
  8.3 to 5.3 Hz for the same reason.
- **The fixed stage widens the margins confirmation failed on:** Clavicle's minimum goes from +0.2
  to +3.8 Hz, dose from +2.9 to +8.3, bitter's B/S from 0.38 to 0.29.
- **Reading:** the depression supplies gain for brief, weak input and compression for sustained,
  strong input. A rate-independent factor cannot match both, so the next form must keep transmission
  high at onset and less compressive at sugar's sustained rates.

**The recovery scan** (`tau-scan.log`; Astra's design, replay with recorded histories). Arms on the
20 premotors' resources, their only edges in the replay being onto MN9:
- the dynamic (345 ms) and fixed-factor references;
- recovery τ of 150, 75 and 35 ms, unscaled (rested efficacy 1);
- each τ matched: one efficacy scale on those edges, so intact sugar's synapse-weighted resource
  over 250 to 800 ms equals the dynamic arm's, frozen across conditions.

Every arm read all 17 histories: sugar, the required panel, weak sugar, G2N-1's screen activation
with its blank, sugar + bitter, both Ir94e doses and the return trial.

| Original model | Dynamic | Fixed | 150 | 150 matched | 75 | 75 matched | 35 | 35 matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scale | 1 | 1 | 1 | 0.63 | 1 | 0.45 | 1 | 0.35 |
| Onset / late transmission (×1000) | 4.7 / 3.4 | 2.7 / 3.2 | 5.1 / 6.0 | 3.2 / 3.8 | 5.6 / 8.4 | 2.5 / 3.8 | 6.4 / 10.7 | 2.2 / 3.7 |
| S | 21.4 | 21.9 | 32.4 | 22.6 | 41.7 | 22.5 | 50.8 | 21.9 |
| Weak | 9.2 | 6.4 | 9.9 | 8.7 | 10.8 | 7.9 | 11.9 | 7.1 |
| B/S | 0.37 | 0.30 | 0.40 | 0.30 | 0.42 | 0.25 | 0.44 | 0.27 |
| G2N-1 activation called, of 18 | 18 | 10 | 18 | 18 | 18 | 18 | 18 | 13 |
| G2N-1, FMIn effect | −0.3, +0.4 | +0.3, +0.5 | +1.3, +1.0 | +0.6, +0.7 | +1.1, +1.3 | +0.9, +0.6 | +1.4, +1.4 | +0.3, +0.6 |
| Clavicle, Roundup effect | +8.6, +10.4 | +11.6, +13.7 | +13.6, +18.4 | +10.8, +14.1 | +17.8, +25.1 | +10.9, +15.3 | +23.2, +29.1 | +11.3, +14.8 |

- No arm calls a missed type required on more than one seed, in either model. Rattle and Zorro
  stay negative.
- **Unscaled,** faster recovery mostly adds drive: S more than doubles at 35 ms and the hubs grow.
  With G2N-1 undepressed, bitter's margin fails on 17 or 18 seeds at every τ of 150 ms or less.
- **Matched,** it keeps more onset than the fixed factors. G2N-1's activation stays called on 18 of
  18 at 150 and 75 ms, and B/S improves to 0.25 to 0.30. The missed types' silencing effects stay at
  +0.3 to +0.9.
- **Reading:** with the premotor trains held, output-stage kinetics are a second-order lever. The
  missed types do not produce enough premotor rate contrast for any tested transmission law to reach
  the 0.8 rule. The one live rescue (G2N-1 undepressed, fixed stage: required on 4
  seeds) needed G2N-1's own transmission and the network's feedback as well.

**The candidate, live** (`live-tau75.log`, `feeding-out-dev.log`). `solver.feeding_out` with the arm's
`@mn9out=0.452861`:
- the 20 premotors' 35 edges onto MN9 read a second resource (`edge_x` −2) spending as the first
  and recovering in 75 ms (knob `recovery2`), scaled by the declared efficacy;
- recurrent and other outputs keep the first resource. Knob groups read anatomy with that efficacy
  undone.

Checks before use: an unset selector is unchanged, and `x2` given `x`'s parameters is
spike-identical on those edges. The selector reproduces the 75 ms replay on all 17 conditions,
spike for spike, and only `release2`, `ad2` and those 35 weights differ. The committed model equals
the sentinel's graph.
- **The live sentinel** (seeds 87 to 104) matches the replay's prediction:

  | | S | Weak | B/S | Clavicle, Roundup effect | Late, onset transmission |
  |---|---:|---:|---:|---|---|
  | replay | 22.5 | 7.9 | 0.25 | +10.9, +15.3 | 3809, 2535 |
  | live | 21.8 | 7.7 | 0.28 | +10.5, +14.0 | 3706, 2519 |

  Premotor rates hold (14.4 against 14.5 Hz), with no bitter or dose violation and no blank activity.
  Only Clavicle and Roundup are called, on every seed.
- **The development read fails** (seeds 87 to 176, 90 seeds; `feeding-pair` beside it):

  | Failing seed-rows | feeding-pair | feeding-out |
  |---|---|---|
  | total | 2 | 8 |
  | Clavicle | 1 (minimum −0.9 Hz) | 0 (minimum +2.0) |
  | bitter | 0 | 5 (blocks 105, 141, 159; minimum −3.2) |
  | Ir94e weak, strong | 1, 0 | 2, 1 |

  Mean B/S improves (0.28 to 0.32 against 0.33 to 0.39) while bitter's per-seed tails widen. Weak
  sugar falls to 5.9 to 7.0 Hz, which narrows Ir94e's weak margin. Block 105's two bitter seeds fail
  readiness, so the scorecards were not run.
- **Reading:** the faster output stage makes MN9 more sensitive to premotor rates in both directions.
  Clavicle's call becomes robust, and seeds where bitter leaves premotors active now reach MN9. The
  candidate is not promoted. The failure stands without retuning its efficacy (agreed with Astra).

**Where the bitter tails come from** (`feeding-out-bitter-tail.log`; blocks 105, 141, 159). Every
failing bitter seed (5 of 5) is one where the GNG117 pair sustains under sugar + bitter, with 25 to
36 spikes over 400 to 800 ms. The pair sustains there on 16 of 54 seeds, with MN9 at 5 to 14
bitter spikes against about 6 on the rest. In `feeding-pair` the replay found 3 of 18 at the same
+0.125 mV drive. The more sensitive output stage plausibly strengthens MN9's return excitation onto
the pair ([the GNG117 pair](feeding-pair.md)), so bitter's tails are the pair-MN9 loop sustaining.

**The drive-zero variant** (`feeding-out-drive0.log`; one declared test, agreed with Astra).
`feeding-out` with only the GNG117 drive returned from +0.125 mV to 0. Everything else is fixed,
read on the same 90 development seeds. Failing seed-rows of 90:

| Output stage | GNG117 drive 0 | GNG117 drive +0.125 |
|---|---:|---:|
| original | 6 (the latch-free candidate) | 2 (`feeding-pair`) |
| faster, matched | 3 (this variant) | 8 (`feeding-out`) |

- **The interaction:** the extra drive helps under the original output stage and hurts under the
  faster one.
- **The mechanism, live and paired** (blocks 105, 141, 159; MN9 counts 250 to 800 ms; the pair's
  400 to 800 ms spikes under bitter, sustained at 6 or more):

  | Model | Sugar MN9 | Mixture MN9 | B/S | Pair sustained under bitter | Bitter failures |
  |---|---:|---:|---:|---:|---:|
  | feeding-pair | 21.8 | 8.1 | 0.37 | 9 of 54 | 0 |
  | feeding-out, +0.125 | 22.4 | 7.1 | 0.32 | 16 of 54 | 5 |
  | feeding-out, drive 0 | 21.2 | 6.0 | 0.28 | 6 of 54 | 0 |

  The declared predictions hold: fewer sustained bitter trials and lower mixture counts, with sugar
  alone not raised. Neither bitter nor Clavicle fails on any of the 90 seeds (Clavicle's minimum
  +0.9 Hz).
- **It still fails readiness on Ir94e:** weak on blocks 123 and 141, strong on 87, each at −0.9,
  one spike. Weak sugar sits at 5.9 to 6.8 Hz, so the weak margin rests on about four MN9 spikes.
- **Reading:** removing the offset closes bitter's tails. The remaining failures are Ir94e's
  one-spike margins at low counts: weak 2 against `feeding-pair`'s 1, and strong 1, which is new.
  Not promoted. No drive scan follows.

**The Ir94e failures, paired** (`ir94e-diagnostic.log`; Astra's design). Both models are at GNG117
drive 0, original output stage against the faster one. The failing seeds come from the solver's
read. Each control is the next seed in its block passing both margins under both models, fixed
before any trace. MN9 spikes over 250 to 800 ms:

| Seed | Role | Original: W, I_W, S, I_S | Faster | Δm_W = 0.5ΔW − ΔI_W | Δm_S = ΔI_S − 0.5ΔS |
|---|---|---|---|---|---|
| 132 | weak fails | 8, 3, 17, 12 | 2, 2, 20, 15 | −3.0, +1 | +3, −1.5 |
| 144 | weak fails | 11, 4, 19, 19 | 6, 4, 19, 15 | −2.5, 0 | −4, 0 |
| 104 | strong fails | 10, 0, 23, 14 | 9, 0, 22, 10 | −0.5, 0 | −4, +0.5 |
| 87 | control | 10, 2, 21, 16 | 8, 2, 21, 15 | −1.0, 0 | −1, 0 |
| 133 | control | 13, 2, 19, 13 | 10, 2, 20, 16 | −1.5, 0 | +3, −0.5 |
| 145 | control | 6, 0, 22, 18 | 6, 2, 23, 18 | 0, −2 | 0, −0.5 |

- The live counts reproduce the solver's margins: one spike is 0.91 Hz.
- **Weak:** both failures come from the control response W, not from Ir94e's suppression. The same
  loss of W appears in two controls; the failing seeds started from the smallest margins (1.0 and
  1.5 spikes). Premotor recruitment under weak sugar changes too (seed 132: 26 premotor spikes to
  16), so the loss is not transmission alone.
- **Strong:** seed 104's mixture count falls by 4, but I_S moves by −4 to +3 across the controls,
  with no distinct pair or inhibitory signature.
- A delivered-drive column in the log applies the efficacy twice and is not used.
- **Reading:** the differences are distributed, and no mechanism separates the failing seeds from
  their controls (Astra's third outcome). The faster stage lowers weak sugar broadly, and the
  failures fall where the margins were already smallest.
