# The feeding fit

Step 24's feeding rows, fitted with [the solver](solver.md) under the [candidate mechanisms](mechanisms.md).
Logs are in `data/solver/`. The held-out criterion is Shiu's model on MaleCNS ([contract](contract.md#verdicts)).

## The three-seed trap

A fit on three seeds found the feeding model's best point: MN9's excitatory premotor threshold
−4.0 mV with depression 0.20, the screen at 0.822. That point sits on a knife edge:
- at −4.5 mV nearly every negative fires MN9, and at −3.5 mV the positives drop out
  (`screen-grid.log`);
- on nine seeds the screen reads 0.746 (0.822, 0.622 and 0.794 per three), because on some seeds
  the premotor network tips into its everything-fires regime (`best-six-seeds.log`).

So results fitted on three seeds are optimistic at a critical operating point. Fits now run on six
seeds (`--seeds 6`), and a result counts once seeds the fit never saw confirm it (`--seed0`).

Fitted on six seeds (`feeding-six-seed-fit.log`, `-2.log`):
- **Runaway not penalized:** loss 0.268, but on about one seed in six 65 negatives fire MN9, and
  the screen reads 0.74.
- **Runaway penalized** (`model.premotor_regime`): no runaway seed, depression falls to 0, the
  positives drop out and the screen reads 0.624.

The earlier 0.822 relied on a bistable premotor network. Threshold, depression, tonic drive and
inhibition leave no robust window between passing the weak positives and a local runaway: step
24's silence-against-ignition window, now inside MN9's premotor circuit. Closing it needs a
stabilizing mechanism these knobs lack.

**The failing seeds, localized** (`regime-localize.log`, `cx-exclude.log`). Two of nine seeds fail,
4 and 5, where 99% and 86% of the negatives fire MN9; the other seven sit at 1 to 3%. On seed 4
a blank trial alone drives MN9 to 8 Hz, and SEZ activity climbs from 0.04 to 2 to 3 Hz and stays
there. The state is spontaneous, not stimulus-driven, and brain-wide: over 6,300 cells run 20 Hz
above the passing seed. The cells that differ most are central-complex PFN types (PFNm_a,
PFNp_b, PFNp_c) and LNOa. Sparing the central complex from the central-drive knob removes that
route, but then the brain ignites under the quiet trial. The feeding rows are blocked by
whole-brain stability, not by the feeding circuit's knobs.

**The first robust point** (`feeding-damp-fit.log`, `feeding-damp-heldout.log`). The arm is
`ref@excite=GNG642+GNG643@damp=.*\d+m:0.5`: excitatory edges among the 1,019 male-specific
central cells halved, which removes seed 4's spontaneous flip. The fit runs on six seeds with a
local runaway counted like ignition, the lobe's rows open.

| Seeds | Screen | Rows holding | Runaway seeds |
|---|---:|---:|---|
| fit, 0 to 5 | 0.705 | 113 of 125 | none |
| held out, 6 to 11 | 0.719 | 113 of 125 | none |

Every gate row holds except `bitter_margin` on one held-out seed, and Ir94e and grooming hold. The
reference reads 0.538 and Shiu's column 0.829.

Still missing:
- **Positives:** Fdg, rattle and FMIn, with G2N_1 on some seeds. More premotor excitability
  brings them back with false positives.
- **False positives:** kitty and trumpet, both on anatomically strong routes.

The window between the weak positives and permissiveness remains the feeding side's limit.

**Relay excitability** (`stall.log`, `routes.log`, `relay-paired.log`, `relay-depression.log`,
`feeding-relay-fit-2.log`, `feeding-relay-fresh.log`). At the robust point:
- **Where the positives stall:** G2N_1, Fdg, rattle and FMIn depolarize their first relays from
  about 14 mV under threshold to 3.5 to 6 mV under. The relays fire 0 to 3 Hz.
- **Anatomy alone does not separate them:**
  - clavicle passes on input-fraction routes to MN9 of the same strength as Fdg and rattle;
  - puddle, a negative, has comparable routes.
- **The window** (the knob `SEZ cholinergic threshold` lowers every SEZ cholinergic cell's
  threshold):
  - −1 mV alone breaks `quiet_mn9`;
  - −2 mV fires every reachable positive but breaks four MN9 gate rows;
  - −1.5 mV with SEZ cholinergic depression 0.3 reads 0.814 with every gate row holding.
- **The fit** from that point: descending threshold 8.66, MN9 inhibitory premotor drive 7.97,
  depression 0.275 at 345 ms. The rest are unchanged.

| Seeds | Screen | Any-spike | Rows holding | Gate |
|---|---:|---:|---:|---|
| fit, 0 to 5 | 0.821 | | 115 of 125 | every row |
| fresh, 12 to 17 | 0.808 | 0.726 | 108 of 125 | every row; Ir94e + 20 Hz on one or two seeds |

Paired differences on the fresh seeds:
- **Positives:** +3.9 spikes over the blank, positive on 65% of seed-calls.
- **Negatives:** +0.05, 4% positive against 3% negative. Handle, oink and pleco fire only on seeds
  whose blank fires, which reads as noise.

Still wrong:
- **Silent positives:** marge, phantom, tentacular and usnea (Shiu's model misses them too), and
  Fdg on some seeds.
- **False positives:** kitty (Shiu's too), puddle and trumpet.

With 9 of 13 positives, three false positives place the screen at 0.829, and two at 0.835. The
criterion is now Shiu's model on MaleCNS, 0.818 ([contract](contract.md#verdicts)). The fit seeds
pass it; the fresh seeds' 0.808 does not.

**The ridge and spontaneous MN9** (`basal-ridge.log`, `feeding-ridge-fit.log`,
`feeding-ridge-fresh-12.log`, `-18.log`, `feeding-twelve-fit.log`, `feeding-twelve-fresh.log`,
`spontaneous-mn9.log`). The ridge point: inhibitory premotor drive 10.5, MN9 drive 15, descending
threshold 9.72, depression 0.325 at 391 ms. A 12-seed fit then moved only the gate drive, to 2.34.

| Seeds | Screen | Gate | Ir94e | Seeds with blank MN9 spikes |
|---|---|---|---:|---:|
| 0 to 5 (fit) | 0.832 | every row | 1 | 0 of 6 |
| 0 to 11 (fit) | 0.83 | every row | 1 | 0 of 12 |
| 12 to 17 | holds 0.818 | every row | 0.917 | 2 of 6 |
| 18 to 23 | 0.802 | every row | 0.917 | 1 of 6 |
| 24 to 35 | holds 0.818 | `bitter_margin` misses | 0.833 | 3 of 12 |

About a quarter of seeds fire MN9 in the paired blank. On those seeds the paired call turns to
noise in both directions: on seed 19 five positives miss under a 5-spike blank. So `rest.MN9` now
reads MN9 in the paired blank against `RETURN_HZ` on every seed.

Each spontaneous event is one coordinated volley of the excitatory premotor layer. Roundup,
GNG120, GNG537, GNG513, GNG134 and GNG159 each fire once within 50 ms, and MN9 answers with a
doublet. These cells excite one another (Roundup to GNG120, 264 synapses). The fit seeds 0 to 11
had no such event, so a fit there could not see it.

**A fit on noisy seeds** (`feeding-noisy-fit.log`, `feeding-noisy-check.log`). Fitted on seeds 24 to 35:
- **The moves:** central drive 4.69, gate drive 1.41, depression 0.275 at 345 ms, inhibition
  +0.08.
- **On its own seeds:** every blank goes silent, with every gate row and Ir94e holding, but the
  screen falls to 0.795.
- **On seeds 12 to 23:** two blanks still fire, `bitter_margin` misses, and the screen reads 0.782.

The fit silenced its own seeds' events without moving the frontier. These knobs leave no robust
window: any point that passes the weak positives fires spontaneous premotor volleys on some
seeds. Separating those volleys from stimulus drive needs a mechanism the knobs lack.

**What starts a volley** (`premotor-internal.log`, `volley-upstream.log`). These are ridge-point
reads on noisy seeds 12, 17, 19, 26, 33 and 34 and quiet seeds 13, 14, 24 and 25.
- **Attenuating the excitation among the 20 premotor cells** (`matched.spec`'s `@premotor`, every
  knob frozen):

  | Factor | 1 | 0.75 | 0.5 | 0.25 |
  |---|---:|---:|---:|---:|
  | noisy seeds whose blank fires | 6 | 5 | 4 | 3 |
  | FMIn called | 0.6 | 0.2 | 0 | 0 |
  | Fdg called | 0.8 | 0.7 | 0.5 | 0.5 |
  | puddle called | 0.3 | 0.1 | 0 | 0 |

  Seeds 17, 19 and 34 keep their volleys, with the same first spike times, even at 0.25. The weak
  positives lose their excess first, so internal amplification does not separate them.
- **Tracing back from each volley's first premotor spike:** every one starts from a few coincident
  spontaneous gustatory spikes at the measured 1.5 Hz (`lif.SPONTANEOUS`, Dweck and Carlson 2023).
  - Labellar sugar neurons (LB3) run through GNG232, G2N_1's own type, onto Roundup.
  - Pharyngeal PhG1a and PhG1c run through PRW046, PRW047 and PRW055 onto GNG134 and GNG537.

Hypothesis: the volleys are the sugar pathway's own gain acting on measured receptor noise, the
gain the weak positives and `weak_mn9` need. Separating them needs integration that tells two to
four coincident receptor spikes from sustained drive. An internal premotor threshold does not.

**Necessity, assumptions and the relay's integration** (`volley-necessity.log`, `spont-bracket.log`,
`relay-kernels.log`, `relay-network.log`).
- **Necessity:** removing only the 5 to 9 traced receptor spikes from the same raster abolishes
  each volley on seeds 12, 19, 33 and 34.
- **Rates:** Dweck and Carlson measured labellar bitter neurons at 0.7 to 1.6 Hz. `lif.SPONTANEOUS`
  extends 1.5 Hz to every gustatory cell (1,428: leg 743, wing 385, labellar 165, tarsal 60,
  pharyngeal 48). That extension is an assumption, and so is the labellar sugar rate.
  - The bracket (`@spont`, non-labellar types at 1.5, 0.5 and 0 Hz) is a diagnostic, not a value.
  - At 0, seeds 12 to 35 hold every feeding row but Ir94e.
- **`rest.MN9` is pooled** (corrected after the result, Astra): one rate over every seed's blank,
  reported with its SE and the blanks with any spike. The every-seed form demanded zero spikes in
  each 500 ms window. Its 0.5 Hz bound is inherited from the outputs; no MN9 rest recording exists.
- **The relay alone** (GNG232 under the kernel's own update, rest conductances fixed from the
  network):

  | Excitation | Traced bursts fire | 20 Hz sugar | Latency | 100 Hz sugar |
  |---|---:|---:|---:|---:|
  | 5 ms (model) | 50% | 64 Hz | 17 ms | 186 Hz |
  | 20 ms, equal area | 0% | 64 Hz | 28 ms | 179 Hz |
  | 20 ms fast, weakened to the same burst peak | 0% | 42 Hz | 26 ms | 151 Hz |
  | 40 ms, equal area | 0% | 62 Hz | 41 ms | 178 Hz |

  Slower equal-area excitation removes the coincidences and keeps sustained sugar. Weakening the
  gain alone loses a third of it.
- **In the network** (`matched.spec`'s `@relay=TAU`): the 424 cells taking 20% or more of their
  input synapses from gustatory receptors integrate excitation at TAU, at equal area, with their
  inhibition unchanged. The ridge point is unfitted.

  | Excitation | Seeds | Blanks firing MN9 | Screen | Rows holding | Misses |
  |---|---|---:|---|---:|---|
  | 20 ms | 12 to 23 | 0 of 12 | holds | 115 | `bitter_margin`, Ir94e |
  | 20 ms | 24 to 35 | 0 of 12 | holds | 115 | `bitter_margin`, `dose_margin`, Ir94e |
  | 40 ms | 12 to 23 | 0 of 12 | holds | 117 | `bitter_margin` |
  | 40 ms | 24 to 35 | 0 of 12 | holds | 116 | `bitter_margin`, Ir94e |

  This is a hypothesis with a capability result. A gustatory relay's receptor decay has no
  recording here.

**The relay refit** (`feeding-relay20-fit.log`, `feeding-relay20-fresh-36.log`, `-48.log`,
`relay20-perseed.log`). With `@relay=20`, fitted on seeds 12 to 23: descending threshold 10.25,
MN9 drive 16.25, depression 0.35, inhibition +0.06.

| Seeds | Screen | Blanks firing MN9 | Misses |
|---|---|---:|---|
| 12 to 23 (fit) | holds | 0 of 12 | the calls only, 118 of 126 holding |
| 36 to 47 (fresh) | 0.830 | 0 of 12 | `bitter_margin` on seed 43, Ir94e + 20 Hz on 37 and 47 |
| 48 to 59 (fresh) | 0.829 | 0 of 12 | `bitter_margin` on 48 and 54, Ir94e + 20 Hz on 50 |

The receptor-driven volleys are gone on fresh seeds, and the screen meets the published 0.829 as
well as the MaleCNS criterion. The two remaining misses are one-spike margins:
- **`bitter_margin`:** bitter cuts MN9 by 40 to 60%, so it falls 0.45 to 0.91 Hz short on 3 of 24
  seeds.
- **Ir94e + 20 Hz:** the ratio rests on about four weak-sugar spikes.

Only one of the four six-seed blocks would pass the contract's gate.

**Fitted on the failing seeds, confirmed on new ones** (`feeding-relay20-fit42.log`,
`feeding-relay20-confirm-60.log`, `-12.log`). Refitted on seeds 42 to 59, which include the
failures: descending threshold 9.72, central drive 5.31, inhibition +0.02, depression 0.375 at
345 ms. The rest are unchanged.

| Seeds | Gate | Rest | Screen | Ir94e | Blanks firing MN9 |
|---|---|---|---|---|---:|
| 42 to 59 (fit) | every row | holds | holds | holds | 0 of 18 |
| 60 to 77 (new) | every row | holds, 0.17 Hz pooled | holds (any-spike 0.81) | holds | 1 of 18 |
| 12 to 29 (earlier) | every row | holds | holds (any-spike 0.828) | 0.972, one call on one seed | 0 of 18 |

On seeds no fit or check had seen, this is the first identity to hold every gate, rest and
aggregate row the solver reads. The calls it still gets wrong:
- silent tentacular (Shiu's model misses it too);
- kitty (his too), puddle and trumpet firing.

Not read here: the required assay, propagation and pharmacology rows, and the lobe, which stays
open.

The identity is the arm `ref@excite=GNG642+GNG643@damp=.*\d+m:0.5@relay=20` with `feeding` at
x = 9.71875, 5.3125, 0.0203, 8.4375, 10.5, 2.34375, 16.25, 0.375, 345.3125, −4, 0.46875, −1.5.


**Through the scorecard** (`solver --scorecard`, `identity-scorecard.log`, `-40.log`): the contract's
whole-brain rows (`scorecard.whole_brain`) read on the solver's identity, seeds 0 to 5.

| Rows | Reference | Relay 20 ms | Relay 40 ms |
|---|---|---|---|
| held-out against Shiu's MaleCNS model | screen 0.538 | every row at or above | every row at or above (screen 0.829, required 0.417) |
| gate, rows the reference held | held | `loom_mn9` lost on 1 of 6 seeds | every one kept |
| gate, rows it missed | `weak_mn9`, `quiet_return_hz`, `quiet_mn9`, `odour_pn_inside` | the first three now hold | the first three now hold |
| `loom.gf_r2`, `prop.is_p` | miss (0.519, 3 missed) | the same | the same |
| `pharm.picrotoxin` | 6 pairs censored | 13 | 13 |
| `prop.ba`, `prop.rho`, ignition | hold | hold | hold |

At 40 ms the identity meets step 24's rows on the contract's seeds. On new seeds 78 to 95
(`feeding-relay40-confirm-78.log`, `relay40-perseed-78.log`), with the knobs fitted at 20 ms:
- every blank is silent and the screen holds;
- `bitter_margin` misses on one seed, `dose_margin` on another, and Ir94e + 20 Hz on two, each by
  a spike or less;
- only one of three six-seed blocks would pass the gate;
- 40 ms raises `weak_mn9` to 10 to 18 Hz, which compresses `dose_margin`.

**Refitting on new failures trades margins** (`feeding-relay40-fit78.log`,
`feeding-relay40-confirm-96.log`, `identity-scorecard-40b.log`). Refitted at 40 ms on seeds 78 to
95 (central drive 5.0, inhibition −0.02), it holds every row but the calls there. On new seeds 96
to 113 it misses Ir94e (0.861). Through the scorecard it loses `bitter_margin` on one seed, Ir94e
(0.917) and `prop.rho` (0.485 against 0.496), and fails `prop.is_p` on 4 pairs.

The step-24 identity remains the 42-to-59 fit at 40 ms. `bitter_margin`, `dose_margin` and Ir94e
+ 20 Hz rest on margins of about one spike, because bitter and Ir94e cut sugar's MN9 response by
only about half. Widening those margins needs a mechanism, not another fit.

**Where step 24 stands, and the next test.**
- **The contract's scorecard on seeds 0 to 5** is a regression check. The contract also requires
  every row to hold on seeds no fit has seen (Astra).
- **On the fixed fresh set 78 to 95**, the frozen identity misses `bitter_margin`, `dose_margin`
  and Ir94e + 20 Hz, each by about one spike. Refitting on each failed set and reading a new one
  overstates robustness, so it stops here.
- **The next test, with no optimizer.** Read sugar at 20 and 100 Hz, sugar with bitter, and sugar
  with Ir94e, and trace where the model's suppression first appears.
  - **The presynaptic candidate:** 6,401 of LB3 terminals' 11,690 input synapses are GABAergic,
    and a forced terminal's inputs now have no effect on release. Chu et al. 2014 report GABA_B
    presynaptic inhibition of sweet receptors recruited by sweet and bitter alike.
  - **Its arm:** gustatory rows in `PRESYNAPTIC` and on the slow route, with their constants
    declared rather than taken from the olfactory calibration.
  - **Its control:** a replay of sugar-alone terminal inhibition during the mixture. It separates
    cross-channel suppression from feedback gain control.
- **Unresolved, and open to Matthew:** the acceptance rule. Either one strict fixed fresh set, or a
  probabilistic criterion with a declared failure probability and enough trials to estimate it.
