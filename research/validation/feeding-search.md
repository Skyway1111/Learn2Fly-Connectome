# The feeding search

The development search for an identity that meets step 24's strict acceptance, after the margins were
localized ([the feeding margins](feeding-margins.md)). Logs are in `data/solver/`. Every seed here is a
development seed; the confirmation seeds 200 to 217 stay unread ([contract](contract.md#verdicts)).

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

**Rebuilding without the latch** (Matthew's choice; `latchfree-grid.log`,
`latchfree-mn9-refine.log`). The arm adds `@scale=AN08B113>AN08B113:0.75`, which ends the loop's
persistence. The rest is frozen at α 0.5.

| MN9 drive, core drive | S Hz | B/S | Violating seeds of 54 | Other misses |
|---|---:|---:|---|---|
| 16.25, 8.44 (block 87 to 104 only) | 13.0 | 0.50 | bitter 7, dose 1, Clavicle 10 in 18 | none |
| 17.25, 8.44 | 19 | 0.35 | Clavicle 3, Ir94e weak 1, Ir94e strong 1 | none |
| 18, 8.44 | 21 to 22 | 0.34 to 0.38 | Clavicle 6, bitter 1 | none |
| 18.75, 8.44 | 23 | 0.48 to 0.49 | bitter 18, Clavicle 9, dose 2 | none |
| 16.25 to 19.5, core 10 or 11.5 (block 87 to 104) | 19 to 30 | 0.45 to 0.81 | nearly every row | spontaneous MN9, rest, screen |

- **Without the latch,** MN9 drive about 17.25 restores sugar's response through suppressible
  routes (B/S 0.35, bitter's minimum +0.5 on every block).
- **Clavicle** still fails a few seeds by 0.5 to 2.4 Hz.
- **Raising the core's drive at all** brings back spontaneous MN9.

The staged search continues from MN9 drive 17.25, now with pooled acceptance: a move proposed on
87 to 104 is kept when its read over 87 to 122 beats the incumbent's. Seeds 123 to 140 are held
for the check.

**The latch-free candidate** (`robust-latchfree.log`, `latchfree-candidate-checks.log`,
`clavicle-latchfree.log`, `gng117-pair.log`).
- **The search:** from MN9 drive 17.25, the pooled staged search accepts two moves, both on the
  descending threshold (10.05 to 11.11). On its 36 seeds the violations fall from 5 to 0.
- **Block 123 to 140, held out of this search but used before:** bitter (−0.5 Hz) and Clavicle
  (−1.1 Hz) fail on one seed each, where the start had none. So the search improved its own seeds
  (5 to 0) and worsened the check block (0 to 2). The pooled 5 to 2 includes the seeds that
  selected the moves. Both latch-free points stay candidates.
- **Scorecard on seeds 0 to 5:** every gate row holds but `odour_pn_inside`, as do the screen
  (0.829), grooming and Ir94e. `heldout.required` reads 0.403, because Clavicle's margin is
  −0.18 Hz on seed 0.
- **Clavicle without the latch:** on its failing seed the sugar control is small (MN9 14.5 Hz
  against 19.2). The GNG117 pair, whose two cells excite each other through 973 and 914 synapses,
  fires 12.7 Hz there against 26.7.
  - The margin's correlation with the control (r 0.78) is partly built into 0.8S − C.
  - GNG117's under-recruitment is a candidate explanation, not yet a cause.
- **Damping that pair** (`@loop=GNG117:F`) at 0.75 or 0.5 gives 5 and 7 failing seed-rows. That
  rearranges the tails rather than removing them.

**Why the GNG117 pair varies** (`gng117-localize.log`, `gng117-undepressed.log`, `gng117-retune.log`;
the latch-free candidate, seeds 87 to 140).
- **Its rate:** in the sugar control GNG117 runs 21 to 36 Hz on most seeds, with a tail of five at
  12.7 to 16.4 Hz (92, 94, 114, 132, 134).
- **Not from settling:** the pair is silent before sugar on every seed.
- **Same onset:** both groups burst identically at 225 to 275 ms, with the same external drive
  (GNG218 about 40 Hz).
- **The difference is sustain.** After about 300 ms the high seeds keep firing and the low ones
  stop. What differs is the pair's input from itself (973 and 914 synapses); inhibition is if
  anything lower on the low seeds.
- **Depression holds it at the edge.** With GNG117's outputs undepressed (static release 1), the
  pair runs away: MN9 saturates near 99 Hz under sugar, bitter cannot suppress it, and `quiet_mn9`
  fails. Whether it keeps reverberating at that edge varies by seed: a weaker version of the
  AN08B113 latch.
- **Damping it and re-tuning** (`@loop=GNG117:0.5`, MN9 drive 17.75 to 18.75) leaves 6 or more
  failing seed-rows in 54, mostly Clavicle, against the latch-free candidate's 2. Clavicle fails in
  every configuration tried, by 0.2 to 1.8 Hz.

**The silencing matrix, and a Clavicle gain** (`silencing-matrix.log`, `clavicle-gain.log`; the
latch-free candidate).
- **The matrix** (seeds 87 to 104; C/S is MN9 with the type silenced over MN9 unsilenced; the
  depression parameter is `release`):

  | Type | Fly | Fires under sugar | Depression | C/S | Model's call |
  |---|---|---:|---:|---:|---|
  | Clavicle | required | 159 Hz | 0 | 0.63 | required, 18/18 |
  | Roundup | not | 32 Hz | 0.39 | 0.49 | required (wrong) |
  | FMIn | required | 111 Hz | 0.39 | 1.01 | not |
  | G2N-1 | required | 150 Hz | 0.39 | 1.00 | required on 2 of 18 |
  | Usnea | required | 201 Hz | 0 | 0.98 | required on 2 of 18 |
  | Rattle | required | 46 Hz | 0.39 | 1.15 | not |
  | Zorro | required | 134 Hz | 0.39 | 1.11 | not |
  | Phantom | not | 215 Hz | 0 | 0.99 | right |
  | Bract | not | 0 | 0.39 | 1.00 | right |

  At this operating point Clavicle and Roundup have large net effects on MN9. The other silencing
  effects are small or net suppressive (Rattle's and Zorro's removal adds GNG117 or GNG234 drive),
  which is compensation. This disagrees with several of the fly's required labels and is
  unresolved; required's aggregate holds only through Clavicle's call.
- **A fitted Clavicle output efficacy** (`@scale=…,ANXXX462a>.*:F`; everything else frozen):

  | Gain | S Hz | Weak Hz | Failing seed-rows of 54 |
  |---|---:|---:|---:|
  | 1 | 18.8 to 19.6 | 8 to 9 | 2 |
  | 1.25 | 16.6 to 17.0 | 10 to 11 | 22 |
  | 1.5 | 15.5 to 16.5 | 14 | 69 |

  A stronger Clavicle output lowers MN9's sugar response, raises weak sugar's, and worsens
  Clavicle's own silencing margin: its added output recruits inhibition faster than excitation.
  The gain is rejected.
