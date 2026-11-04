# The latch-free feeding model

Step 24's feeding identity rebuilt without the GNG234-AN08B113 latch, after [the feeding search](feeding-search.md).
Logs are in `data/solver/`. Every seed here is a development seed; the confirmation seeds 200 to 217 stay
unread ([contract](contract.md#verdicts)).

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

**Weaker Clavicle output** (`clavicle-gain-down.log`). Astra's prediction: a weaker Clavicle output
would recruit less inhibition, raise S, and widen 0.8S − C with C unchanged.

| Gain | S Hz | C Hz (blocks) | B/S | Failing seed-rows of 54 | Of them bitter, Clavicle |
|---|---:|---|---:|---:|---|
| 1 | 18.8 to 19.6 | 11.77, 11.87, 10.91 | 0.35 to 0.39 | 2 | 1, 1 |
| 0.9 | 19.6 to 19.9 | the same | 0.40 to 0.42 | 10 | 8, 1 |
| 0.75 | 19.9 to 20.2 | the same | 0.55 to 0.59 | 42 | 40, 0 |

The silenced arm is unchanged, and S and Clavicle's margin rise as predicted; at 0.75 Clavicle
holds on every seed. Bitter's suppression collapses instead. Clavicle's route is the one Scapula
suppresses, and weakening it moves sugar's drive into routes bitter does not reach. Clavicle's
call and bitter's margin trade through the same pathway at this operating point. This direction
stops.

**Where step 24 stands.**
- **The best identity** (the latch-free candidate, descending threshold 11.11, MN9 drive 17.25)
  fails strict acceptance: 2 seed-rows in the 54-seed development comparison, and one Clavicle call
  on the canonical scorecard (−0.18 Hz).
- **Its search's gains sat on its own blocks,** so the pooled result is not independent evidence of
  robustness.
- **Holding:** the gate but `odour_pn_inside`, the screen (0.829), grooming, Ir94e, `prop.ba` and
  `prop.rho`.
- **Open:** the required circuit's mismatch, with MN9's sugar drive resting on Clavicle and
  Roundup. Confirmation is unread.
- **The tests so far** were often one direction or a limited range. They are negative evidence
  about those interventions, not an exhaustion of causes.

**Why two hubs: the depression knob's scope** (`hub-anatomy.log`, `depression-scope.log`). Each
required type's excitatory route into the premotor core, by input fraction over one to three
hops and weighted by each premotor's share of MN9's input:
- **The anatomy:** Roundup (itself a premotor) 0.0047, FMIn 0.0016, G2N-1 0.0015, Bract 0.0015,
  Clavicle 0.0009, Rattle 0.0008, Zorro 0.0006.
- **The dynamics invert it:** Clavicle dominates MN9 (C/S 0.63), while FMIn and G2N-1 do nothing.
- **Hypothesis:** the SEZ cholinergic depression (release 0.3875, recovery 345 ms; a fitted,
  unsourced knob) applies by type prefix, GNG, DNg and DNge.
  - It covers the cholinergic second-order sugar types: G2N-1 (GNG232), FMIn (GNG197), Rattle and
    Zorro.
  - Clavicle (ANXXX462a, ascending) and Usnea escape it.
  - At 110 to 150 Hz the covered types' steady resource is about 1 / (1 + 0.39 × 150 × 0.345) ≈ 5%,
    while Clavicle transmits undepleted at 157 Hz.
  - The two hubs would be a scope artefact of that knob.

**The depression-scope brackets** (`scope-A.log`, `scope-C-members.log`, `scope-C.log`; latch-free
candidate, seeds 87 to 104; every fitted knob frozen; each type's resource reconstructed at its own
spikes from its spike train).
- **Baseline resource at spikes:** G2N-1 0.05, FMIn 0.07, Zorro 0.06, Rattle 0.20, Roundup 0.20.
  Clavicle, Usnea and Phantom carry no depression and read 1.00. The asymmetry is real.
- **A, Clavicle depressed like the rest** (resource 0.05):
  - S falls from 18.9 to 11.2 Hz, and Clavicle's silencing effect disappears (C/S 1.07);
  - Roundup becomes the only hub (C/S 0.22);
  - Rattle and Zorro gain real effects (C/S 0.87, 0.88).

  Clavicle's undepleted output made it a hub.
- **C, the sensory-entry stage undepressed.** The fixed rule takes cholinergic cells with 5% or
  more of their input from LB3: 39 cells, 21 of them under the SEZ depression and exempted. They
  include G2N-1, FMIn, Rattle and Zorro, and eight types with no required label.
  - S falls to 6.8 Hz.
  - Silencing the undepressed types raises MN9: G2N-1 C/S 1.58, Rattle 2.33, Zorro 1.93. FMIn
    reaches 0.94.
  - At full strength they drive GNG130, MN9's feedforward inhibitor, harder than they drive
    excitation. Silencing Rattle lifts GNG130's inhibition off MN9 (+6.7k synapse × Hz).

The scope is not the root. In the sugar context the model wires most second-order sugar types as
net suppressive of MN9 through feedforward inhibition. Depression muted that, and the undepressed
Clavicle became the excitatory hub. In the fly these types are required, net excitatory. Open: the
balance of excitation and feedforward inhibition downstream of the second-order sugar neurons,
GNG130 in particular.

**GNG130 as mediator** (`gng130-factorial.log`). Each type intact or silenced, crossed with GNG130's
direct edges onto MN9 intact or cut, or GNG130 silenced whole, on seeds 87 to 104 under the
sugar trial. The effect is MN9 spikes with the type minus without it; negative is net suppressive.

| Model | Type | GNG130 intact | GNG130 → MN9 cut | GNG130 silenced whole |
|---|---|---:|---:|---:|
| arm C | Rattle | −8.6 | −0.6 | |
| arm C | Zorro | −5.6 | −1.7 | |
| arm C | G2N-1 | −3.4 | −2.9 | |
| candidate | Rattle | −3.1 | −2.6 | −1.7 |
| candidate | Zorro | −2.2 | −1.8 | −1.2 |
| candidate | G2N-1 | +0.2 | −0.2 | |

- **In arm C** GNG130's direct edge carries most of Rattle's and Zorro's suppression. Cutting it
  takes MN9 from 7.4 to 16.7 spikes, and MN9's R gi from 0.148 to 0.051.
- **In the candidate** the edge explains little. Silencing GNG130 whole halves the suppression
  without reversing it.

GNG130 is part of the net-suppressive effect, through its other outputs too, and other inhibitory
paths carry the rest. It does not establish that the inhibition is too strong relative to the fly.

**Delivered input, reconstructed per sender** (`rattle-recon.log`, `rattle-recon-2.log`; the
candidate, seeds 87 to 104, Rattle intact minus silenced, integrated over 250 to 800 ms).
- **The reconstruction:** routed nS per edge (`lif.conductances`), each sender's resource at its
  spikes with transmission before depletion, the 1.8 ms delay, each target's decay, and the
  target's refractory drop (input landing within 2.2 ms after its spike).
- **Validation, as a paired difference against the probed ge and gi:**
  - totals agree within 1 to 8%;
  - the intact-minus-silenced differences agree within about 3%: MN9 ge −16.3 probed against
    −16.8 reconstructed, gi +10.7 and +10.7; GNG117 ge −9.3 and −9.6.
  - The first pass, without refractory dropping, read about 10% high and overstated the pair's
    loss.
- **What Rattle changes onto MN9's main cell:**
  - excitation −16.8 nS ms: the GNG117 pair −5.1 and −2.5, GNG234 −3.5 and −1.8;
  - inhibition +10.7: GNG130 +8.8.
- **Reading:** both disfacilitation and inhibition are substantial. Conductances with different
  driving forces give no causal share by ratio. The GNG117 pair loses excitation with no added
  inhibition onto it. That loss is partly circular: each cell receives less of its partner's input
  because each fires less.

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
- **So** the pair is not a memory of its onset. Its sustained firing tracks continuing external
  input, which differs between conditions only through scattered, sign-variable differences, and
  its recurrence amplifies them. The onset-history hypothesis is rejected for these seeds.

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
