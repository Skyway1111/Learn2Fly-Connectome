# The GNG117 pair

The pair behind the latch-free candidate's tails, after [the latch-free feeding model](feeding-latchfree.md).
Logs are in `data/solver/`. Every seed here is a development seed except the confirmation read
recorded below; reserved seeds are listed in the [contract](contract.md#verdicts).

**The GNG117 pair as the object.** The pair's fragile sustain sits behind Clavicle's tails and part
of Rattle's net suppression. The investigation, agreed with Astra:
1. Locate the first divergence at full temporal resolution on several strong-effect and
   weak-effect seeds: voltage, the resource before each spike, accepted external and reciprocal
   arrivals, refractory intervals, MN9 feedback.
2. A pair replay from recorded external arrival streams, crossing onset and later histories.
3. If onset history controls sustain, a resource-state swap as an artificial intervention.

**Where Rattle first touches the pair** (`pair-divergence.log`; the three strongest and three
weakest Rattle seeds of 87 to 104).
- **When:** the first GNG117 spike that differs between Rattle intact and silenced comes 37 to
  62 ms after sugar onset (236.6 to 262.1 ms) on every seed.
- **What precedes it:** in the 30 ms before, the external arrivals onto the pair differ by
  scattered single spikes from many senders (GNG173, MN2Da, GNG002, GNG585, occasionally one GNG218
  spike), each worth a few hundredths to 0.7 nS. No single input carries it.
- **How it ends:** the sustained outcome differs in either direction.

  | Seed | Rattle's effect on MN9, spikes | GNG117 spikes 200 to 800 ms, intact | silenced |
  |---:|---:|---:|---:|
  | 92 | −7 | 17 | 37 |
  | 102 | −6 | 34 | 42 |
  | 94 | −5 | 25 | 33 |
  | 99 | −1 | 39 | 38 |
  | 101 | −1 | 36 | 26 |
  | 88 | +2 | 35 | 41 |

- **Hypothesis:** the GNG117 pair is a fragile amplifier. Whether it sustains depends on fine
  spike timing at onset, so any upstream perturbation becomes a large, seed-dependent change in
  its output. Rattle's mean suppression through the pair, and Clavicle's tails, would be that
  amplification averaged over seeds. GNG130's added inhibition is the systematic part. The replay
  test is next.

**The pair replay** (`pair-replay-validate.log`, `pair-crossover.log`).
- **The sub-network:** the GNG117 pair plus all 467 cells synapsing onto it (682 edges), on the
  real kernel, each cell with its resolved rule row.
  - The senders are forced terminals replaying their recorded spikes, so their own depression
    shapes what they deliver.
  - The pair's reciprocal edges and depression run live.
- **Validation:** under Rattle intact and silenced, on four seeds, it reproduces every pair spike
  time to the end of the trial, 16 of 16 cell-trajectories.
- **Crossed histories:** the boundary is fixed from the traces before any outcome, at 300 ms, with
  275 and 325 as checks. The readout is the pair's spikes over 400 to 800 ms.

  | Seed | Intact | Silenced | Intact onset, silenced after | Silenced onset, intact after |
  |---:|---:|---:|---:|---:|
  | 92 | 0 | 20 | 18 | 0 |
  | 94 | 4 | 18 | 20 | 9 |
  | 102 | 15 | 25 | 23 | 18 |
  | 101 | 15 | 9 | 9 | 17 |
  | 99 | 20 | 19 | 19 | 20 |
  | 88 | 20 | 21 | 11 | 18 |

- **The sustained outcome follows the external input after the boundary,** not the onset
  history, on five of six seeds at every boundary. On seed 88 both crossovers fall below either
  original, an interaction.
- **So** the pair is not a memory of its onset; its sustained firing tracks continuing input.
  The onset-history hypothesis is rejected for these seeds. That input includes MN9, which the
  replay forces as a sender, so it is not independent of the pair (see the bitter route below).

**The pair's response map, and its live test** (`pair-map.log`, `gng117-drive-live.log`).
- **The map** (replay, six seeds, the pair's spikes 400 to 800 ms; settings, perturbations and
  metrics fixed before reading):

  | Reciprocal edges | Drive | Spikes | Jitter, 90th pct | ±5% strength, 90th pct | Clavicle effect | Rattle effect |
  |---:|---:|---:|---:|---:|---:|---:|
  | ×0 | 0 | 1.5 | 0 | 1.0 | 1.5 | −0.7 |
  | ×1 (current) | 0 | 12.3 | 0 | 9.7 | 12.3 | −6.3 |
  | ×0.75 | 0 | 12.5 | 2.8 | 11.0 | 12.5 | −0.2 |
  | ×1 | +1 mV | 33.5 | 1.0 | 2.0 | 11.5 | +0.8 |

  - Recurrence is necessary for the pair's sustained firing in this replay.
  - The tested ±1 ms jitter barely matters, while ±5% external strength moves the current pair by
    up to about 10 spikes: strong local sensitivity to input strength (not shown to be
    bistability).
  - Reconciled, with silenced = intact − effect:

    | Reciprocal edges, drive | Intact | Clavicle silenced | Clavicle's fractional effect |
    |---|---:|---:|---:|
    | ×0, 0 | 1.5 | 0 | 100% |
    | ×0, +1 mV | 11.5 | 4.2 | 64% |
    | ×0.75, 0 | 12.5 | 0 | 100% |
    | ×0.75, +1 mV | 25.3 | 20.7 | 18% |
    | ×1, 0 | 12.3 | 0 | 100% |
    | ×1, +1 mV | 33.5 | 22.0 | 34% |

    An earlier reading called ×1 at +1 mV a Pareto improvement. It is not: it nearly triples the
    intact output and cuts Clavicle's fractional effect to 34%, already in replay (Astra's
    correction).
- **Live, with external input free:**

  | GNG117 drive | Bitter failing seeds of 54 | Clavicle failing | Other misses | Clavicle-silenced MN9 |
  |---|---:|---:|---|---|
  | +0.5 mV | 25 | 1 | `loom_mn9` on one block | 11.2 to 11.4 Hz |
  | +1 mV | 0 | 20 | `heldout.screen` on every block, `loom_mn9` | 13.8 to 14.8 Hz |

  Live, as in replay, the more excitable pair sustains without Clavicle, so Clavicle's effect
  shrinks. The failure was already in the replay; live feedback is not needed to explain it. The
  replay's response-preserving alternative is recurrence ×0 with +1 mV: intact 11.5, strength
  sensitivity 1.0, Clavicle's effect 64%, Rattle's −0.5. That is a diagnostic intervention,
  read live below.

**Without reciprocal edges at +1 mV, live** (`gng117-norecip-live.log`, `pair-live-vs-replay.log`).
- **Rows, seeds 87 to 140:** bitter 12, dose 8, Clavicle 6 and Ir94e weak 7 failing seed-rows of
  54. `rest.MN9`, `heldout.screen`, `bitter_mn9` and `loom_mn9` miss on every block.
- **The replay predicted the live pair** (seeds 88, 92, 94, 99, 101, 102; pair spikes 400 to
  800 ms):

  | Condition | Reference, live | ×0 +1 mV, replay prediction | ×0 +1 mV, live |
  |---|---:|---:|---:|
  | sugar | 12.3 | 11.5 | 11.5 |
  | Clavicle silenced | 0 | 4.2 | 3.8 |
  | sugar + bitter | 0.5 | 10.3 | 10.8 |
  | blank | 0 | 8.0 | 8.0 |

  Replaying the live run's own input reproduces its pair on every seed and condition.
- **Reading:** feedback is not the failure. Without recurrence at +1 mV the pair fires on its own,
  8 spikes in every blank and through bitter. Its low strength sensitivity was insensitivity to
  input. The map read neither the blank nor bitter, so it could not see this.

**Can a pair-local setting classify the conditions?** (`pair-separability.log`; reference
histories, seeds 87 to 104, replayed with reciprocal edges ×0.5 to ×1.25 and drive −1 to +1.5 mV in
0.125 mV steps; the batched replay reproduces the live pair on all 90 seed-conditions.)
- **The least drive at which each seed's pair sustains** (6 or more spikes over 400 to 800 ms),
  reciprocal edges ×1:

  | Condition | Range, mV |
  |---|---|
  | sugar | −0.375 to +0.125 |
  | sugar + bitter | +0.125 to +0.375; one seed also at −0.5, not at −0.375 to 0 |
  | weak sugar | +0.5 to +1.0; one seed −0.5 |
  | Clavicle silenced | +0.625 to +0.75 |
  | blank | +1.0 |

- Clavicle silenced and the blank sit at least 0.5 mV above sugar. Sugar and sugar + bitter touch
  at +0.125 mV.
- Recurrence ×0.5 to ×1 leaves the thresholds nearly unchanged; ×1.25 overlaps bitter more.
- At +0.125 mV every sugar seed sustains and 3 of 18 bitter seeds do. At 0, 16 of 18 sugar seeds
  and no bitter seed.

**What carries bitter onto the pair** (`pair-bitter-route.log`; the replay at +0.125 mV, seeds 87
to 104).
- **Bitter's input change, 400 to 800 ms:** excitation −380 synapse × spikes, chiefly GNG218 −218,
  MN9 −70; GNG231's glutamatergic inhibition up (−63).
- **Single-type swaps between the sugar and sugar + bitter histories:**
  - only MN9's changes the outcome. Sugar with MN9's bitter-condition spikes sustains on 8 of 18
    seeds; sugar + bitter with MN9's sugar-condition spikes, on 18 of 18;
  - GNG218's 456 synapses change nothing alone (18 and 2 of 18). It is cholinergic inside the SEZ
    depression's prefix scope; its resource here is not measured.
- **The anatomy:** MN9 sends 11 synapses onto the pair (10331 → 11755: 5, → 10849: 2; 16949 →
  11755: 4). They are cholinergic, with no depression (release 0). The pair sends 413 onto MN9,
  and MN9 has 717 central output synapses in all.
- **Reading:** the pair's sustain is a loop through MN9, the measured output. Bitter suppresses MN9
  directly, MN9's undepressed feedback falls, and the pair stops. Sugar seeds where the loop does
  not ignite give a low S, which fails the ratio rows. Whether MN9's central outputs act in the fly
  as the model's fast cholinergic synapses is untested (assumption).

**The window, live** (`gng117-smalldrive-live.log`, `gng117-0125-scorecard.log`,
`gng117-0125-unseen.log`; every other knob frozen).

| GNG117 drive | Failing seed-rows, 87 to 140 | Unseen 141 to 176 |
|---|---|---|
| 0 | 2 | 4: Clavicle 3, Ir94e weak 1 |
| +0.0625 mV | 6: bitter 3, Clavicle 3 | |
| +0.125 mV | 0 | 2: Clavicle 1 (−0.9 Hz), Ir94e weak 1 (−0.9) |
| +0.1875 mV | 6: bitter 4, Clavicle 2 | |

- +0.125 mV was the replay's window before the live read, but its neighbours fail on different
  seeds. Part of its 0 of 54 is selection.
- **Scorecard, seeds 0 to 5:** every step-24 row holds, including `heldout.required` 0.417 against
  0.417, screen 0.829, grooming and Ir94e 1.000, `heldout.mean` 0.811. It misses `odour_pn_inside`,
  `loom.gf_r2`, `prop.is_p` (4) and `pharm.picrotoxin` (13 censored), none held by the reference.

**The MN9 return edge, cut alone** (`mn9-return-edge.log`; Astra's test; `@scale=MN9>GNG117:F`
scales only the 11 contacts, MN9's other outputs intact; the pair read live on seeds 87 to 104, the
rows on 87 to 176).

| MN9 → GNG117 | Drive | Pair sustains, sugar / sugar + bitter | MN9 sugar Hz | Failing seed-rows of 90 | Of the unseen 36 |
|---|---|---|---:|---:|---:|
| ×1 | 0 | 16 / 0 | 19 to 20 | 6 | 4 |
| ×1 | +0.125 mV | 18 / 2 | 19 to 20 | 2 | 2 |
| ×0.5 | 0 | 5 / 1 | 18 | 9 | 6 |
| ×0.5 | +0.125 mV | 17 / 3 | 19 to 20 | 3 | 2 |
| ×0 | 0 | 1 / 1 | 17.5 to 18 | 6 | 5 |
| ×0 | +0.125 mV | 4 / 9 | 18 | 5 | 3 |

- **The return makes the pair sugar-selective.** Without it, feedforward input recruits the pair
  under sugar + bitter more often than under sugar.
- **The loop is not the source of the residual tails.** It adds about 1 to 2 Hz to MN9's sugar
  response, and cutting it leaves the failure count unchanged at drive 0. One block-159 seed fails
  Ir94e at weak sugar in every setting, where the pair is never recruited.
- No setting beats the eligible identity, so it goes to confirmation under the recorded rule
  (agreed with Astra).

**Where step 24 stands.**
- **The readiness rule is met** by the latch-free candidate plus GNG117 drive +0.125 mV: the
  scorecard's step-24 rows and the 54-seed development check.
- **Unseen development seeds** still fail 2 of 36 seed-rows, each by one spike.
- **The frozen identity** (`solver.feeding_pair`; graph `9274df498ca941da`, rules
  `12acf26c22fe4561`):

  ```sh
  python -m learn2fly.validation.solver --model feeding-pair --scorecard --seeds 18 --seed0 200 \
    --base 'ref@excite=GNG642+GNG643@damp=.*\d+m:0.5@relay=40@scalei=GNG592|GNG147>.*:2@scale=AN08B113>AN08B113:0.75' \
    --x 11.11328125,5.15625,-0.040625,8.4375,10.5,1.640625,17.25,0.3875,345.3125,-4.0,0.46875,-1.5,1.0,0.125
  ```

- **The confirmation rule, declared before the read:** read once on seeds 200 to 217. It passes
  when every `heldout.*` row stands at or above Shiu's model on MaleCNS, and every `gate.*`,
  `loom.*`, `prop.*` and `pharm.picrotoxin` row the reference holds is kept on every seed. The
  reference misses `weak_mn9`, `quiet_return_hz`, `quiet_mn9`, `odour_pn_inside`, `loom.gf_r2`,
  `prop.is_p` and `pharm.picrotoxin` ([the feeding fit](feeding.md)). Every row is reported.

**The confirmation read fails** (`confirmation-200.log`, `confirmation-200-bitter.log`; seeds 200 to
217, read once, 2026-11-04).
- **`gate.bitter_margin`** holds on 17 of 18 seeds. Seed 213 misses by 0.45 Hz, about a quarter
  spike (sugar 17.3 Hz); seed 203 sits at exactly 0.
- **`heldout.required`** reads 0.407 against 0.417. Clavicle is called right on every seed. Phantom
  is falsely called required on seed 209 (0.77 of control against the 0.8 cut). No development
  check read Phantom.
- **Holding:** every other gate row, the screen 0.829, grooming and Ir94e 1.000, `heldout.mean`
  0.809 against 0.809, `loom.lc4_decay`, `prop.ba` 0.675, `prop.rho` 0.531, ignition. The misses
  `odour_pn_inside`, `loom.gf_r2`, `prop.is_p` and `pharm.picrotoxin` are the reference's too.
- **Structure of the misses:** the candidate's required calls equal Shiu's MaleCNS model's, so
  `heldout.required` ties at 0.417 and one extra wrong call on any seed fails it (seed 209 reads
  0.25, the mean 0.407). The row has no slack until the model calls some of the five missed
  required types right.
- Under the contract, work returns to development. The failure does not choose the next set.

The required circuit's investigation continues in [the required circuit](feeding-required.md).
