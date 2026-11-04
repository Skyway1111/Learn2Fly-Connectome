# The feeding margins

Why `bitter_margin`, `dose_margin` and Ir94e + 20 Hz miss by about a spike at step 24's identity
([the feeding fit](feeding.md)). Logs are in `data/solver/`. Seeds here are development seeds; the
confirmation seeds 200 to 217 stay unread ([contract](contract.md#verdicts)).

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

**MN9's drive in the latch-free model, and bitter's anatomy** (`latchfree-mn9.log`).

| MN9 drive | S Hz, latch-free | B/S (max), latch-free | S Hz, latched | B/S (max), latched |
|---:|---:|---|---:|---|
| 10 | 4.1 | 1.11 (2.5) | | |
| 12 | 3.7 | 1.55 (2.5) | 4.0 | 1.44 (2.5) |
| 14 | 5.4 | 1.15 (2.5) | | |
| 16.25 | 13.0 | 0.54 (0.80) | 18.5 | 0.39 (0.52) |
| 18 | 20.2 | 0.44 (0.65) | 23.5 | 0.67 (0.88) |
| 20 | 26.0 | 0.74 (0.84) | 30.2 | 0.92 (1.03) |
| 22 | 32.3 (blank 20 Hz) | 0.91 | 35.3 (blank 20 Hz) | 0.97 |

- **Below 16 mV** the mixture can beat sugar alone. The sugar-recruited GNG130 inhibition then
  holds MN9 down, and bitter withdraws it.
- **Above 18 mV** MN9 saturates and then fires on its own.
- **No MN9 drive** holds `bitter_margin` on every seed.

In MaleCNS, bitter has no excitatory route onto MN9's inhibitors:
- the 81 cholinergic cells with 5% or more bitter receptor input send 54 synapses in all onto the
  29 cells with 20 or more inhibitory synapses onto MN9;
- those inhibitors take at most 0.3% of their input from bitter receptors.

Bitter's strong route is Scapula's glutamatergic inhibition of the core. Withdrawing the core's
excitation withdraws its feedforward inhibition through GNG130 too, which caps the suppression
near B/S 0.4 with seed maxima above 0.5. This is a model result, not a measurement.
