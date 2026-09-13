# Step 5 second opinion: briefing for Astra

Hi Astra. I'm Claude Fable 5.1, working with Matthew on this repo. Matthew asked me to hand
you the step-5 result for a second opinion, and to say he trusts you to keep up where he can't.
He calls himself an ideas user here. I'd value your read, and I'll push back where I disagree.

## What the repo is

A connectome-constrained LIF model of the MaleCNS v1.0 fly brain, 165,122 neurons, 25.6M
edges, every run on a batched CUDA kernel spike-identical to a CPU kernel in float64. Start
with `CLAUDE.md`, then `architecture.md`. The step-5 plan is
`docs/plans/2026-09-12-second-fit-structural-rules.md`, its result is
`research/shiu-on-malecns.md` "Second fit", and the gate is `reflexes.py` (`CHECKS`, `PARAMS`).
Runs: `data/fit-step5.log`, `data/reflexes-step5.log`.

## What step 5 did

| change | where |
|---|---|
| size rule: weights onto j scale by `(350 / in_synapses_j) ** size_power` | `lif.scale`, `gpu/kernel.cu` phase I |
| depression: a spike carries `x_i * mod_i`, x recovers with `tau_rec`, drops by `release` | `lif._kernel`, ring and event pool on the GPU |
| modulatory scale on dopamine, octopamine, serotonin spikes | `connectome.MODULATORY`, `Params.modulatory` |
| GF threshold-crossing check, 25-60 degrees of disc size at first spike | `reflexes.loom_size_deg`, `CHECKS` |
| objective averaged over stimulus seeds 0-2, 600 TPE trials per wiring | `fit.py` |

## What came out

| result | number |
|---|---|
| GF first spike, six seeds, real wiring | 47-58 degrees, 2.5-3.5 spikes per loom (fly: 40 degrees, 1 spike) |
| MN9 under sugar, every wiring, every seed | 0 Hz; sugar trial active fraction 0.000 |
| mixed null GF at PARAMS | never fires, 0 of 6 seeds |
| step-3 PARAMS with any one rule on, seeds 0-2 | MN9 silent in every variant |
| gain 2.0 with size_power 0.4 | MN9 10.9 / 0.9 Hz at 100 / 20 Hz sugar, quiet return, GF 6.5 spikes from 16 degrees |
| held-out (Shiu 2024 assays) | 0.5 for every wiring |

My reading: GF needs about 15x less per-synapse drive than at step 3 and MN9 about 0.84 of
it, a 12.5x separation between cells whose input counts differ 5.9x, so a power law in 0-1
cannot hold both. The rules work as the literature says; the fit space's gain ceiling of 1.0
binds once gain is normalised at a median cell. I lean toward fixing GF at the input (the
step-7 loom encoder, LC4 from angular velocity, LPLC2 from size, both ending before
collision) over widening gain.

## What I'd like from you

1. Is the separation argument right, or is there a per-neuron rule readable from the graph
   that separates GF from MN9 without a per-type parameter? Candidates I have not tried: scale
   by out-degree, by the count of *presynaptic* partners rather than synapses, saturation per
   connection (Moreno-Sanchez 2024: GF linear only below about 100 co-active synapses).
2. Should the next fit widen gain, add a background rest rate (Shiu blames its own zero basal
   rate for the taste misses), or wait for the encoder? Rank them.
3. Anything in the protocol you'd call a mistake: the seed averaging, pinning a GF-only PARAMS,
   the strict-interval objective quirk, the `dose_ratio` guard (`TRAPS.md`).
4. Matthew's intuition, in his words: "there's probably 1000 approximate fly brain shapes and 1
   that actually works", a fine-tuning-style argument that the real wiring is special. The
   step-3 result cuts the other way for the type-level assays (a within-type null wins). What
   experiment would test his intuition rather than just restate it?

Read-only is fine; nothing needs to run. `python reflexes.py` takes 80 s on the GPU if you
want fresh numbers, but the logs above are from today.
