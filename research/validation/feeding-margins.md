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
- **No tested MN9 drive** holds `bitter_margin` on every seed. Coupled settings are untested.

Within these cutoffs, bitter has only a sparse excitatory route onto MN9's inhibitors. Longer routes,
relays with weaker bitter input and inhibitors below the cutoff are not excluded:
- the 81 cholinergic cells with 5% or more bitter receptor input send 54 synapses in all onto the
  29 cells with 20 or more inhibitory synapses onto MN9;
- those inhibitors take at most 0.3% of their input from bitter receptors.

Bitter's strong route is Scapula's glutamatergic inhibition of the core. Withdrawing the core's
excitation withdraws its feedforward inhibition through GNG130 too, which caps the suppression
near B/S 0.4 with seed maxima above 0.5. This is a model result, not a measurement.

**Presynaptic inhibition of the sweet terminals** (`presyn-sweet.log`, `presyn-loop.log`,
`sweet-static.log`; seeds 78 to 95; every fitted knob frozen). `@presyn=K:TAU`:
- GABA onto the four LB3 types moves to the slow route at K times its weight;
- its conductance decays in TAU ms and divides release (`lif.PRESYNAPTIC`);
- Chu 2014 supports the receptor, and K and TAU are assumptions. Each arm settles with the
  feedback active.

| Arm | S Hz | B/S (max) | Smallest bitter margin | Weak sugar Hz | Misses |
|---|---:|---|---:|---:|---|
| none | 18.5 | 0.39 (0.52) | −0.45 | 11.1 | bitter, dose, Ir94e |
| presynaptic 1 : 100 ms | 9.4 | 0.02 (0.11) | +2.7 | 5.8 | `dose_margin`, Ir94e |
| presynaptic 1 : 563 ms | 6.8 | 0.07 (0.71) | −1.4 | 4.5 | `sugar_mn9`, bitter, weak, dose, Ir94e |
| static sweet release 0.35 | 11.4 | 0.05 (0.11) | +3.2 | 2.6 | `weak_mn9` on one seed, Ir94e |
| static sweet release 0.5 | 14.6 | 0.10 (0.40) | +1.4 | 6.2 | `dose_margin`, Ir94e |

- **Closing the loop lowers the GABA cells:** under 100 Hz sugar, GNG038 goes from 188 to 66 Hz and
  GNG175 from 199 to 93.
- **Divisive release:** 0.60 at 20 Hz sugar and 0.35 at 100 Hz.
- **Bitter adds no terminal inhibition** (gb 2.26 against 2.27 nS). Its rescue of the margin is the
  lower sugar gain, which lets Scapula win, as the static control reproduces.
- **The divisive form compresses the dose response,** hence `dose_margin`.

Sugar's gain sets a three-way window between `weak_mn9`, `dose_margin` and `bitter_margin`. In every
arm Ir94e fails at 100 Hz sugar: with less sugar gain, Ir94e suppresses strong sugar too, against
the fly's call.


**One sweet gain, and Scapula's** (`sweet-gain-grid.log`, `ir94e-path.log`, `scapula-gain.log`,
`scapula-weight.log`; seeds 78 to 95; every other knob frozen).
- **"Sweet-GRN output efficacy"** (`feeding`'s thirteenth knob): an unknown effective gain on every
  output of the LB3 types, their commanded rates unchanged. The four distinctions, as failing seeds
  of 18:

  | Efficacy | weak sugar | dose | bitter | Ir94e 20 Hz not halved | Ir94e 100 Hz halved |
  |---:|---:|---:|---:|---:|---:|
  | 1.0 | 0 | 1 | 1 | 2 | 0 |
  | 0.9 | 0 | 0 | 3 | 1 | 0 |
  | 0.8 | 0 | 0 | 14 | 0 | 0 |
  | 0.7 | 0 | 0 | 15 | 0 | 0 |
  | 0.6 | 0 | 0 | 9 | 0 | 3 |
  | 0.5 | 0 | 1 | 0 | 0 | 11 |
  | 0.35 | 2 | 0 | 0 | 0 | 17 |

  No efficacy keeps all four, with or without MN9 drive 18.
- **The routes:** Ir94e's (LB1e) runs through GNG592 and GNG147 onto the core; bitter's through
  Scapula, with five times the inhibition.
  - The model separates them: at strong sugar Ir94e leaves the core at 0.85 and MN9 at 0.97,
    bitter leaves 0.65 and 0.42.
  - A shared sweet gain moves both together.
- **Scapula's gain is saturated.**
  - Its efficacy at 0 abolishes bitter's suppression.
  - ×1.5 to 3, by release factor or by its inhibitory weights (`@scalei`), gives the same S, Ir94e
    and dose readings, with bitter's minimum at −0.91 to 0.
  - Bitter's residual comes from drivers Scapula does not reach: the latched GNG234, GNG537 and
    half of GNG117.
  - A static release factor above 1 has no effect, apparently capped at 1.

**The failing Ir94e trials, and a bounded search for bitter routes** (`ir94e-failures.log`,
`bitter-route-search.log`; the frozen efficacy-1.0 identity; seeds 78 to 95).
- **Ir94e + 20 Hz fails on seeds 86 and 91** (ratios 0.71 and 0.56) on both counts:
  - fewer weak-sugar control spikes (7 and 9 against a passing mean of 12.7);
  - more mixture spikes (5 against 2.4).

  Ir94e's inhibitors fire as usual (GNG592 74 against 78 Hz, GNG147 32 against 34), but MN9's R ge
  under the mixture stays doubled (0.058 against 0.029). The surplus spikes follow GNG120 and
  Roundup. These are tail trials: a small denominator and incomplete core suppression on those
  seeds' settled states.
- **The search, its limits fixed before reading:**
  - drivers are core cells at 10 Hz or more under sugar with bitter;
  - two levels back, the top 10 candidates per driver;
  - recruitment is a change of 5 Hz or more;
  - each path is classed by sign.
- **No candidate found within these limits.** Bitter-recruited inhibition reaches the residual
  drivers through 1 to 13 synapses each; Roundup's second cell is the exception, at 54 from
  Scapula. Specifically:
  - GNG234 gets 13 from Scapula, beside its own and AN08B113's excitation;
  - GNG117's two cells excite each other through 973 and 914 synapses, and fall from 33 to 15 Hz
    only by disfacilitation;
  - GNG537 is driven by GNG197 (116 Hz, unchanged) and GNG183, with 1 to 2 bitter-recruited
    inhibitory synapses.

**Where this leaves the strict criterion.** At the identity, development seeds 78 to 95 fail on
four seeds:
- `bitter_margin` on 1, a design target;
- `dose_margin` on 1;
- Ir94e + 20 Hz on 2, an empirical call, both tail trials.

The tested scalars trade these against one another. The bitter residual rides sugar drivers that
bitter's recruited cells barely contact within the search's limits. Untested and not excluded:
receptor allocation, compartments, population mapping, and the stimulus and readout assumptions.

**Ir94e's route** (`ir94e-route-gain.log`; seeds 78 to 95; `@scalei=GNG592|GNG147>.*:F` on the
inhibitory output of Ir94e's two glutamatergic relay types):

| Route gain | Ir94e + 20 Hz, max ratio | Ir94e + 100 Hz, min ratio | Failing seeds |
|---|---:|---:|---|
| 1 | 0.71 (2 fail) | 0.76 | bitter 1, dose 1, Ir94e 2 |
| 1.5 | 0.57 (1 fail) | 0.75 | bitter 1, dose 1, Ir94e 1 |
| 2 | 0.29 | 0.82 | bitter 1, dose 1 |
| 3 | 0.29 | 0.82 | bitter 1, dose 1 |

At ×2 Ir94e halves weak sugar on every seed and spares strong sugar, so both held-out calls hold.
It does not create the modest suppression at strong sugar that the PER readout asks for. Left:
- `bitter_margin` on one seed (−1.8 Hz), whose replacement is unresolved;
- `dose_margin` on one seed (−0.18 Hz). Its 0.9 factor is a "dose bound" in the contract with no
  stated derivation.

At route gain ×2 (`ir2-perseed.log`, `per-protocol-ir2.log`, `per-calibration-ir2.log`):
- **The remaining misses, as MN9 spikes** (two cells, 250 to 800 ms):
  - seed 81: sugar 20, sugar with bitter 12, where `bitter_margin` allows 10;
  - seed 92: 100 Hz sugar 22, 20 Hz sugar 20, where `dose_margin` allows 19.8.
- **Strong-sugar Ir94e:** MN9 runs 17.5, 15.7 and 15.4 Hz over the three presentations, against
  18.5 alone (17.3, 16.4 and 16.3 at ×1). The higher single-trial ratio was seed noise.
- **The PER calibration,** same partition: θ is supported from 2.7 to 11.8 Hz, 1 M + bitter stays
  0 to 18 of 18, and 1 M + Ir94e stays 18/18 against 20/26 (p 0.028, conditional on the prior,
  readout and protocol).
- **Status:** the gain is a fitted effective transmission strength of GNG592 and GNG147, a declared
  candidate. It repairs the weak-sugar Ir94e calls and keeps the strong-sugar ones, and it does not
  produce the behavioural suppression at strong sugar.

**A fit with development margins** (`solver --margin`, `feeding-margin-fit.log`, `margin-check-96.log`,
`margin-scorecard-0.log`). The fit raises named gate rows' lower bounds and never applies to an
acceptance read. Fitted on seeds 78 to 95 with +1.5 Hz on both margins, from Ir94e route ×2:
- **The moves:** MN9 inhibitory premotor drive 9.56, depression 0.40, inhibition −0.04, gate drive
  1.875. Sweet efficacy stays 1.0.
- **On its seeds:** every gate row holds with the margins.
- **Seeds 96 to 113, true bounds:**
  - bitter, dose and Ir94e hold on every seed;
  - `loom_mn9` misses on one seed, though every blank is silent.
- **Scorecard, seeds 0 to 5:** every gate row holds but `odour_pn_inside`.
  - `heldout.required` falls to 0.403 against 0.417: G2N-1 and FMIn silencing calls replace the
    earlier Roundup misses.
  - So `heldout.mean` reads 0.808 against 0.809.
  - `prop.is_p` misses 4 pairs (3 before).

Required compares at Shiu's exact 0.417, so one extra wrong call on one of six seeds fails it.

**The loom miss, required's margins, and the knob that trades them** (`loom-mn9.log`,
`required-margins.log`, `inh105-check.log`).
- **`loom_mn9` on seed 104:** the loom trial's seven MN9 spikes (827 to 862 ms) match its paired
  blank to the millisecond. It is a spontaneous receptor-driven volley, not a loom effect; the
  only extra cell in the 60 ms before is one LPLC2. The screen's paired calls read only to 600 ms,
  and the absolute loom bound counts it.
- **Required, as signed margins** (0.8 × control − silenced MN9 Hz, seeds 0 to 5):
  - Clavicle is the one required type both candidates call right, and it is thin: +0.18 to
    +9.6 Hz before the margin fit, −0.73 to +3.3 after it.
  - FMIn, G2N-1, Rattle, Usnea and Zorro are missed by 1 to 9 Hz in every candidate, and Roundup
    is called required against the fly.
- **One knob decides it.** Restoring only MN9's inhibitory premotor drive from 9.56 to 10.5 puts
  Clavicle at +2.4 to +3.8 Hz on every seed. On the development blocks that costs `dose_margin`
  on one seed (−1.64 Hz) and leaves `bitter_margin`'s minimum at 0, with seed 104's volley still
  failing `loom_mn9`.

The next fit holds that drive at 10.5 and sweet efficacy at 1 (`solver --freeze`), and buffers
bitter and dose by 1.5 Hz. Its seeds, 87 to 104, include seed 92's dose miss and seed 104's volley.

**The frozen fit** (`feeding-freeze-fit.log`, `freeze-check.log`). MN9's inhibitory premotor drive
is held at 10.5. The moves: descending threshold 10.25, central drive 5.0, depression 0.375, gate
drive 1.41. Weak sugar falls to about 5.9 Hz, so `dose_margin`'s minimum rises to +7.5 to +8.3 Hz.

| Seeds, true bounds | Gate, rest, aggregate | bitter min | Ir94e + 20 Hz |
|---|---|---:|---|
| 87 to 104 (fit) | Ir94e misses | +0.91 | not halved on one seed (0.67) |
| 105 to 122 | every row holds | 0.00 | every seed |

The smaller weak-sugar response makes the Ir94e ratio's denominator noisy. The next fit adds a
development margin of 0.1 on that ratio's cut (`--margin ir94e=0.1`), which counts an Ir94e call
right only beyond 0.4 or 0.6.

**A line between the two points** (`line-scan.log`, `alpha05-checks.log`). The second frozen fit
stalls after one move (`feeding-freeze-fit-2.log`). The scan runs from the restored-drive point
(α 0) to the frozen fit (α 1), reading both blocks with true bounds:

| α | seeds 87 to 104 | seeds 105 to 122 |
|---:|---|---|
| 0.25 | `loom_mn9` | every row (bitter min +0.91) |
| 0.5 | every row (bitter min +1.36, dose min +7.1) | every row (bitter min +1.36, dose min +4.4) |
| 0.75 | bitter, Ir94e | Ir94e |

α 0.5 fails beyond those blocks:
- `bitter_margin` misses on one seed of 123 to 140 (−1.82 Hz);
- Clavicle's required margin falls to −0.36 and −0.91 Hz on seeds 3 and 4, so `heldout.required`
  reads 0.389. Clavicle depends on the other knobs too, not only the inhibitory drive.

Every other scorecard row holds as before. The candidates sit within about a spike of the
boundary on several sparse every-seed rows at once, and a fit or scan clears one at another's
expense.

**Three candidates on one development set** (`broad-candidates.log`; seeds 87 to 140, each 18-seed
read sliced into the contract's six-seed blocks and scored by `constraints`). `solver --silenced
Clavicle` adds required's surrogate: the gate's sugar trial against the same seeds with Clavicle
silenced from settling, 0.8 × control − silenced MN9 on every seed.

| Candidate | Blocks passing | Failing seeds |
|---|---:|---|
| α 0.5 | 6 of 9 | Clavicle on 2, bitter on 1 |
| restored drive | 3 of 9 | Clavicle on 5, dose on 2, loom on 1 |
| frozen fit | 2 of 9 | Clavicle on 9, Ir94e at 20 Hz on 3 |

Failures rarely share a seed, and Clavicle dominates in every candidate. This is development
evidence on candidates chosen with these seeds. The joint fit below adds Clavicle to the
objective and rotates blocks.

**The joint fit selects reshuffles** (`feeding-joint-fit-1.log`, `ln-audit.log`; seeds 87 to 104,
from α 0.5, with the Clavicle surrogate and development margins).
- **Its only accepted move:** LN drive, the antennal lobe's local neurons, from 0.47 to 0. The
  loss fell from 0.269 to 0.132.
- **The audit:**
  - a repeated read is identical, spike for spike;
  - the knob moves only the 420 LNs' rest, and no rule value elsewhere;
  - the perturbation reaches the SEZ through the network, first diverging there at about 200 to
    260 ms, and moves MN9 by ±1 to 2 spikes per seed.
- **So:** the improvement was a trajectory reshuffle that favoured these seeds, finite-seed
  selection rather than a feeding mechanism. Earlier fits' trades between blocks are at least
  partly this. α 0.5's six passing blocks are partly selection too: α was chosen on 87 to 122, and
  123 to 140 checked it once.

**A staged robust search** (`robust-search.log`, an ad hoc script).
- **The margins:** signed rate margins per seed (bitter 0.5S − B, dose 0.9S − W, Clavicle 0.8S − C,
  Ir94e weak 0.5W − Iw, Ir94e strong Is − 0.5S), on scales fixed at the start (seed SD, floor 1 Hz).
- **The objective, in order:** no regression elsewhere, fewer violations, a higher worst-row
  (mean − 2 SD) / scale.
- **The transfer check:** a move proposed on seeds 87 to 104 had to beat the incumbent, read on
  the same block, on 105 to 122.
- **Frozen:** LN drive and sweet efficacy.

From α 0.5, seven moves improved block A, and each worsened block B, five of them by adding true
violations. None was kept: the tested local search found no move that improved both blocks.

That rule is stricter than pooled evidence. Pooling the seven moves' existing reads
(`robust-pooled.log`), premotor gate drive −0.234 takes the 36 seeds from 1 violation to 0. Its
worst-row deficit improves on A (0.91 to 0.69) and worsens on B (0.84 to 1.01). At gate 1.41
(`gate141-checks.log`):
- the Clavicle surrogate misses on a seed of 123 to 140;
- the scorecard on seeds 0 to 5 loses `bitter_margin` on one seed;
- the full required assay holds, Clavicle at +0.18 to +7.45 Hz.

α 0.5 fails on 3 of 54 development seeds (`confirmation-odds.log`). Read as a binomial, that is
about 5.6% per seed (95% interval 1.2 to 15%), which would give an 18-seed confirmation 80% down
to 5% on these rows. The plug-in is illustrative: the seeds partly chose the candidate, and the
full acceptance procedure has more rows.

**Clavicle's failures and the latch** (`clavicle-localize.log`, `broad-latchfree.log`; α 0.5, seeds
87 to 140).
- **Clavicle itself does not differ:** its two cells (ANXXX462a) fire about 157 Hz under sugar on
  failing and passing seeds alike. They have no synapses onto MN9 and 17 onto the core.
- **No settling difference:** the core is silent before sugar either way.
- **The failure is in the silenced run.** MN9 keeps 15.0 Hz against 11.6 on passing seeds
  (correlation with the margin −0.95), and the core's drive onto MN9 stays 50.8k against 41.5k
  synapse × Hz (r −0.85).
- **The cause is the latch.** With Clavicle silenced, the GNG234 pair stays at 91 to 99 Hz on
  failing seeds, as in the control, but drops to 66 to 73 on passing ones. Whether the
  GNG234-AN08B113 loop holds without Clavicle varies by seed, and when it does it carries sugar's
  drive to MN9 without Clavicle.
- **The same latch sets bitter's residual floor.**
- **Breaking it unfitted** (AN08B113 → AN08B113 ×0.75) passes none of the nine blocks: bitter and
  Clavicle fail widely. The latch carries much of the operating point's sugar drive.

