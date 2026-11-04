# The feeding fit

Step 24's feeding rows, fitted with [the solver](solver.md) under the [candidate mechanisms](mechanisms.md).
Logs are in `data/solver/`. The held-out criterion is Shiu's model on MaleCNS ([contract](contract.md#verdicts)).

The search for a window up to the noisy-seed fit is in [the feeding window](feeding-window.md):
the three-seed trap, the robust point, relay excitability and spontaneous MN9.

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

**Where the margins come from** (`suppression-localize.log`, `core-inhibition.log`, `bitter-path.log`,
`core-glutamate.log`, `-perseed.log`; seeds 0 to 5 and 78 to 95, which are development seeds).
- **Bitter and Ir94e suppression first appears at the premotor core**, with MN9 / sugar-alone:

  | Mixture | Terminal GABA | Second-order relays | Core | MN9 |
  |---|---:|---:|---:|---:|
  | sugar 100 + bitter | 1.00 | 0.99 | 0.68 | 0.40 |
  | sugar 20 + Ir94e | 1.10 | 1.03 | 0.14 | 0.23 |

  The GABA cells on the sweet terminals (GNG175, GNG038) fire 190 to 200 Hz under sugar, and
  bitter adds 0 to 3 Hz. A presynaptic arm would add sugar gain control here, not bitter margin.
- **Bitter's route is glutamatergic.** Scapula (GNG087, three cells) goes from 0 to 74 to 85 Hz
  and sends 506 to 648 synapses each onto the core and MN9, tripling the inhibition delivered
  there. MN9 still keeps 40% of its sugar response.
- **Inhibitory gain on the core does not widen the margin:**
  - all inhibition onto the 20 core cells (`@coreinh` ×1.5 to 3) suppresses sugar as much as
    bitter: `sugar_mn9` falls to 5.45 Hz at ×3, and `bitter_margin` narrows;
  - its glutamatergic part alone (`@coreglu`) leaves `bitter_margin`'s seed mean at 1.9 to 2.2 Hz
    from ×1 to ×3, with a minimum of −0.45 to 0.45. The ×1.5 pass on seeds 78 to 95 is seed noise.
- **Reading:** the margin is about two spikes against one spike of seed noise. MN9's own tonic
  drive (+16.25 mV) lets it answer whatever core excitation remains.

**MN9's drive against the core's** (`mn9-core-factorial.log`; seeds 78 to 95; every other knob
frozen; S is sugar-alone MN9, B is sugar with bitter). `bitter_margin`'s 0.5 factor is now
labelled a design target in the contract: Shiu Fig 3b is predicted MN9 and 3d a PER fraction,
and neither derives it.

| MN9 drive | Core drive | S Hz | B Hz | B/S (max) | Blank MN9 Hz | Weak positives |
|---|---|---:|---:|---|---:|---|
| 16.25 | 8.44 | 18.5 | 7.2 | 0.39 (0.52) | 0 | all called |
| 12 | 8.44 | 4.0 | 4.8 | 1.44 | 0 | all called |
| 8 | 8.44 | 3.3 | 3.2 | 1.15 | 0 | G2N_1 one seed in three |
| 16.25 | 12, 16 | 18 to 19 | 11 to 17 | 0.62 to 0.87 | 23 | mostly lost |
| 12, 8 | 12, 16 | 0 to 1.4 | 0 to 1 | — | 0 to 6 | lost |

- **MN9's tonic drive does real work.** Lowering it removes sugar's response faster than
  bitter's.
- **The core cannot carry it.** Raising its drive either fires MN9 spontaneously or keeps the core
  tonically active, so depression spends its outputs, as in the Roundup replay.

The thin `bitter_margin` is not an operating-point artefact of MN9's bias. Open next: whether
bitter's inhibition reaches MN9 before its residual spikes, and which cells drive them.

**The latch behind MN9's residual** (`bitter-residual.log`, `bitter-drivers.log`, `loop-latch.log`,
`loop-sentinels.log`; seeds 78 to 95).
- **The drivers:** under sugar with bitter, MN9's residual spikes follow GNG234 (220 and 142
  synapses onto MN9; 98 Hz under sugar, 93 with bitter) and GNG117.
  - GNG234's two cells excite each other and 11 AN08B113 ascending neurons, which excite each
    other and GNG234 back. Scapula sends GNG234 16 synapses.
  - Bitter also cuts GNG130 (GABAergic, 359 synapses onto MN9) from 10.7 to 1.0 Hz, as its driver
    GNG120 falls silent. MN9's R gi falls from 0.112 to 0.035, plausible withdrawn feedforward
    inhibition (Astra).
- **It persists.** A 30 ms kick of either population ignites the loop, which holds 97 and 113 Hz
  level for the 1,270 ms the read lasts; after sugar ends it holds for the 700 ms read. Depression
  has spent GNG234's synapses once it is tonic, so MN9 stays quiet. No row sees 13 cells at
  100 Hz. It is an unvalidated model prediction, neither a shown fault nor a physiological state.
- **Anatomy:** all 11 AN08B113 are "Prelim Roughly traced", with 77 to 227 input synapses
  counting untraced partners, somata in T1, and 20 to 66 GOhm under the size rule.
  - Partner filtering does not explain the small counts.
  - Incomplete reconstruction and an inadequate size proxy both remain open. Similar medians
    across trace labels, or a resistance distribution drawn from the same rule, cannot validate
    the rule.
- **Attenuating the loop's internal excitation** (`@loop=GNG234|AN08B113:F`):
  - at 0.75 and 0.5 a kick decays and sugar drives GNG234 at 6 to 8 Hz;
  - every weak positive and blank, and every gate row but the margins, stays as before;
  - at 0.75, S falls from 18.5 to 12.9 Hz and B from 7.2 to 6.5, so B/S worsens to 0.51 (max
    0.69), and `bitter_margin`, `dose_margin` and Ir94e miss;
  - at 0.5 (13.6 and 5.5 Hz), B/S is 0.41 (max 0.62), `bitter_margin` and Ir94e miss, and
    `dose_margin` holds (minimum +0.36);
  - trumpet still fires.

  The loop is not the selective bitter-resistant contribution: removing it costs sugar's response
  more than the mixture's.

**Which edges latch, withdrawn inhibition, and bitter's dose** (`loop-decompose.log`,
`gng130-replay.log`, `bitter-dose.log`; development seeds 78 to 95).
- **The necessary block:** of the loop's four excitatory blocks at ×0.75, only AN08B113 → AN08B113
  ends the persistence, and a kick then decays within 200 ms.
- **Functional test:** the persistent state lowers a later sugar pulse's MN9 response from 27.2
  to 24.4 Hz.
- **GNG130's withdrawn inhibition offsets part of bitter's suppression.** Restoring its sugar-alone
  mean conductance onto MN9 during the mixture (a constant: timing is not kept):
  - takes MN9 from 7.22 to 5.91 Hz, B/S from 0.39 (max 0.52) to 0.32 (max 0.42), and the smallest
    margin from −0.45 to +1.36 Hz;
  - at the latch-free point, takes B/S from 0.54 to 0.44, max 0.80.

  It is plausible feedforward circuitry and stays.
- **Bitter's dose at 100 Hz sugar:**

  | LB1 Hz | Scapula Hz | Core excitation onto MN9, latched | MN9 / sugar, latched | Same, latch-free | MN9 / sugar, latch-free |
  |---:|---:|---:|---:|---:|---:|
  | 0 | 0 | 73k | 1.00 | 41k | 1.00 |
  | 50 | 26 | 63k | 0.78 | 30k | 0.84 |
  | 100 | 80 | 45k | 0.38 | 17k | 0.55 |
  | 200 | 129 | 44k | 0.45 | 16k | 0.55 |

  Scapula's delivered inhibition keeps rising, while MN9 plateaus from LB1 100 Hz on.
  - With the latch, the floor is GNG234's roughly 34k.
  - Without it, the core's drive falls to 0.42 of sugar's, but MN9 holds 0.55. MN9's own
    transfer, under its +16.25 mV tonic drive and the withdrawn GNG130 inhibition, compresses the
    suppression.
