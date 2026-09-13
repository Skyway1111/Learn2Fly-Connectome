# Where ignition lives and where the taste path dies

Probes run 2026-09-12 after step 5, on the full graph through `parallel.run_many` (GPU, f32),
`connectome.load()` sign convention unless stated. Shiu constants means `lif.Params(gain=g)`:
`drop`, `inh_ratio` 1, tau 20 and 5 ms, refractory 2.2 ms. "Step-3 PARAMS" is gain 0.999,
`inh_ratio` 3.77, tau_m 15.1, tau_s 7.3, refractory 4.9, `accumulate`. Sugar trial: LB3a-d
at 100 Hz for 200-800 ms, rates over 250-800. Ignition trial: sugar 200-700 ms, 2,000 ms
total, network Hz over 1700-2000, "hot" is at least 3 Hz over 1000-2000. Hops are shortest
excitatory-edge paths from the sugar GRNs. The probe scripts were throwaway; every setting
needed to repeat a row is in the row.

## The question

After Astra's correction (`research/missing-mechanisms.md` "Correction to row 1") the model's
unitary EPSP is 0.043 mV at `w_syn`, so gain 0.49 is 0.021 mV per synapse, ten times below a
fly PN's 0.22 mV, and the network still ignites into a self-sustaining 2.6 Hz state from gain
0.50. Something structural was being compensated by a tiny gain. Two traces: where the sugar
signal stops, and what the ignited state is made of.

## The taste path

Second-order sugar neurons are the Shiu 2022 cells found by `synonyms`: Clavicle (ANXXX462a),
G2N-1 (GNG232), Zorro (GNG215) cholinergic; Usnea (GNG175), Phantom (GNG229) GABAergic; Fudog
(DNg67). Each gets 380-870 synapses from the 77 GRNs.

| setting, seed 0 | hop 1 active of 569 | hop 2 active of 25,826 | hop 3 active of 114,693 | Clavicle, G2N-1, Zorro Hz | Usnea, Phantom, Fudog Hz | MN9 Hz |
|---|---|---|---|---|---|---|
| Shiu constants, gain 0.49 | 97 | 87 | 0 | 96 / 91, 69 / 60, 62 / 51 | 115 / 104, 102 / 93, 80 / 73 | 10.9, 0 |
| step-3 PARAMS | 131 | 1,018 | 1,128 | 0, 0, 0 | 158 / 151, 151 / 147, 124 / 120 | 16.4, 0 |
| step-3 PARAMS, Usnea and Phantom silenced | 130 | 2,521 | 2,229 | 0 / 11, 0, 0 | 160, 155, 131 | 5.5, 0 |
| step-3 PARAMS with `inh_ratio` 1 | 270 | 8,584 at 73 Hz | 11,942 at 63 Hz | 107 / 122, 87 / 66, 67 / 47 | 166, 156, 138 | 166, 62 |
| step-3 PARAMS with `inh_ratio` 2 | 196 | 4,859 at 49 Hz | 5,789 at 38 Hz | 16 / 35, 4 / 0, 0 | 162, 153, 133 | 66, 0 |
| step-5 PARAMS | 1 | 0 | 0 | 0 | 0 | 0 |
| step-3 PARAMS + `size_power` 0.4 | 63 | 46 | 0 | 0 / 15, 0, 0 | 136, 136, 115 | 0 |
| step-3 PARAMS + `size_power` 0.4, gain 2.0 | 143 | 792 | 224 | 0, 0, 0 | 158, 158, 136 | 21.8, 0 |

- **The step-3 optimum never used the canonical taste circuit.** At `inh_ratio` 3.77 the
  three cholinergic relays are silent and MN9's 16 Hz comes through GNG117 (35 Hz). Silencing
  Usnea and Phantom does not free them: Clavicle's inhibition (780 inhibitory input synapses
  against 1,179 excitatory) comes from many GNG interneurons at 40-170 Hz. At `inh_ratio` 1 all
  six relays fire and the network runs away during the stimulus. The fitted inhibition is a
  global brake on ignition, and the brake silences the circuit the held-out assays test. That
  is why silencing Clavicle, Zorro or G2N-1 left MN9 unchanged in the step-3 "required" assay.
- **The step-5 optimum dies at hop 1**: one of 569 direct GRN targets spikes. Depression
  (`release` 0.13, `tau_rec` 156) leaves the GRN synapses at a third and gain 0.25 does the rest.
- **The size rule kills the path at hop 2**, downstream of the relays, since the cells there
  carry thousands of synapses; gain 2.0 restores MN9 but again through the side route.

## The ignited state

Shiu constants, gain 0.55, seed 1 (seed 0 does not ignite at this gain; seed 2 does):

| | value |
|---|---|
| network after sugar | 2.56 Hz, 4.7% of neurons active, 127,038 spikes in 300 ms |
| hot neurons | 7,635 at a mean 55 Hz, median 749 input synapses against 349 for all |
| by superclass | cb_intrinsic 6,671 (21% of that superclass), vnc_intrinsic 341, descending 143, ol_intrinsic 51 (0%) |
| by type | KCg-m 1,332, KCab-m 371, KCab-s 309, KCab-c 268, PAM08 49, EPG 46, PAM01 44, Delta7 41 |
| Kenyon cells | 2,311 of 4,064 hot, mean 31.5 Hz; APL at 350 Hz; MBONs at 95 Hz; DANs at 46 Hz |
| recurrence | a hot neuron gets a median 71% of its excitatory input synapses from other hot neurons |
| inhibition | hot neurons' inhibitory-to-excitatory input ratio 0.40 against 0.62 for the graph |

The optic lobe takes no part. The state is the mushroom body and the central complex, and
its first Kenyon-cell spikes come at 468 ms, 270 ms into the sugar stimulus. Kenyon cells get
1,153,845 of their 1,836,268 excitatory input synapses from other Kenyon cells (63%), and
225,127 from DANs; APL returns 196,200 inhibitory synapses onto them.

### What stops it

Same trial, seed 1 at gain 0.55 unless stated. Silencing zeroes a set's output weights.

| silenced or changed | network Hz after sugar |
|---|---|
| nothing | 2.56 |
| all 4,064 Kenyon cells | 1.71 |
| all 340 DANs | 1.92 |
| `modulatory` 0 (the 541 dopamine, octopamine, serotonin neurons) | 1.64 |
| APL | 4.38 |
| `inh_ratio` 2 | 0.00 |
| the 3,602 neurons with no transmitter call (`consensus_nt` unclear or missing) | 0.00 |
| the same, gain raised to 0.565 to restore the excitatory synapse total | 0.00 |
| the same at gain 0.65, 0.80 (seed 0), 0.55 (seed 2) | 0.00, 0.00, 0.00 |
| the same at gain 1.0 (seed 0) | 0.19, a VNC motor state of 784 neurons |
| 3,602 random neurons sampled by output synapses, 12.3-12.8% of excitatory synapses, three draws | 3.39, 0.00, 4.09 |
| the 8 / 20 / 50 largest unclear neurons by output | 1.80 / 1.80 / 1.26; at gain 0.65 seed 0: 2.91 / 2.86 / 2.52 |
| the 200 largest unclear neurons, 1.35% of excitatory synapses | 0.00 at gain 0.55, 0.65 and 0.80 |
| the 67 unclear antennal-lobe local neurons (`class` ALLN), 231,000 synapses, 0.30% of excitatory | 0.00, 0.01, 0.61 at gain 0.55, 0.65, 0.80 |
| the 833 unclear neurons FlyWire predicts GABA or glutamate for, 0.82% of excitatory | 0.00, 0.00, 0.05 |

**The bistability is carried by the neurons with no transmitter call, treated as excitatory
by Shiu's convention, and within them by the antennal-lobe local neurons.** Removing 0.3% of
excitatory synapses at the right place stops it; removing 12% at random does not. In the fly
AL local neurons are the antennal lobe's gain control, GABAergic with a glutamatergic minority.
Here they excite the projection neurons and each other, the projection neurons drive the
Kenyon cells, and the Kenyon cells' 63% self-input closes the loop.

### Signing them from data

The 3,602 have no `consensus_nt`. 1,624 have a `flywireType`; FlyWire v783's majority `top_nt`
per `cell_type` gives 1,381 of them a transmitter: glutamate 686, serotonin 215, acetylcholine
163, GABA 147, dopamine 141, octopamine 29. The largest by output are OA-AL2i1 (octopamine),
v2LN30 (glutamate), lLN2F_a (GABA), each 17,000-28,000 synapses. The 2,221 without a FlyWire
type are mostly VNC and untyped (superclass none 479, vnc_sensory 575, vnc_motor 390), median
192 output synapses. Signing the 833 with a FlyWire GABA or glutamate call as inhibitory, the
rest left excitatory, is "unclear signed by FlyWire" below.

## The gain window, re-measured

`reflexes.measure_many`, Shiu constants, seeds 0-2. Red checks other than the two GF checks,
which are red at every gain on every graph (GF at 50-67 spikes per loom from 15 degrees, the
loom drive of `research/missing-mechanisms.md` row 4).

| gain | real: MN9 100 / 20 Hz, net Hz after, other red | unclear silenced | unclear signed by FlyWire |
|---|---|---|---|
| 0.45 | 0.9 / 0, 0; sugar and weak MN9 | 0 / 0, 0; sugar and weak MN9 | 0.9 / 0, 0; sugar and weak MN9 |
| 0.50 | 10 / 0, 0; weak MN9, quiet on a seed | 5.5 / 0, 0; weak MN9 | 4.5 / 0, 0; sugar and weak MN9 |
| 0.55 | 30 / 0, 0; weak MN9, quiet on a seed | 10 / 0, 0; weak MN9 | 8.2 / 0, 0; weak MN9 |
| 0.60 | 37 / 0, 3.2; weak MN9, quiet | 20 / 0, 0; weak MN9 | 16 / 0, 0; weak MN9 |
| 0.70 | 40 / 0.9, 4.0; quiet | 36 / 0.9, 0; weak MN9 on a seed | 34 / 0.9, 0; none |
| 0.80 | 65 / 1.8, 5.5; quiet | 43 / 0.9, 0; none | 25 / 1.8, 0; none |
| 1.00 | overflow | 38 / 4.5, 0.19; none | 26 / 4.5, 0.62; quiet |

With the unclear neurons silenced, every check except the two GF checks passes on three seeds
at gain 0.8 and 1.0, with 0.9-1.4% of neurons active under sugar and the network at rest
afterwards. The feeding-reflex window is 0.7-1.0 and wider instead of 0.48-0.495. Signed by
FlyWire, 0.7-0.8. The unsigned 2,221 still carry 1.28M excitatory synapses, so the FlyWire
signing is a floor on the effect, not the full fix.

### Against the nulls

Unclear silenced, Shiu constants gain 0.8, seeds 0-2:

| wiring | MN9 100 Hz | MN9 20 Hz | net Hz after sugar | red other than GF |
|---|---|---|---|---|
| real | 43, 45, 41 | 0.9, 6.4, 0.9 | 0, 0, 0 | none |
| mixed null, `rewired(0)` | 0, 0, 0 | 0 | 0.93, 0.93, 0.89 | sugar MN9, weak MN9, GF under sugar, quiet |
| within-type null | 23, 29, 27 | 0, 3.6, 0 | 0, 0, 0 | weak MN9 on seeds 0 and 2 |

The wiring carries the reflex at every gain in the window; the type-level null keeps the
100 Hz response and loses the dose response on two seeds, the pattern of steps 2 and 3.

## What followed

Step 6 (`docs/plans/2026-09-12-transmitter-sign-and-gate-corrections.md`) put the FlyWire sign
into `build_graph.py` as `neurons.nt`, so `connectome.load()` now signs the 833 as inhibitory,
and refit under the corrected gate. Every table above was measured on the graph before that
change; "unclear signed by FlyWire" is the graph the repo loads now. Results in
`research/shiu-on-malecns.md` "Third fit".

## What this says

- One structural error, Shiu's "unknown transmitter is excitatory" applied to 3,602 MaleCNS
  neurons, explains the 3%-wide gain window, the bistable band, the fitted 3.8x inhibition, and
  through that brake the silence of the canonical taste relays at the step-3 optimum. Fixing
  the sign is a data step, not a fit dimension: FlyWire signs 1,381 of them today, and the AL
  local neurons that carry the loop are among them.
- With the sign fixed the step-1 model, Shiu's constants and one gain, meets every non-GF
  check across a two-fold gain range. The remaining failure is the loom drive, which is the
  step-7 encoder. Neither the size rule nor depression is needed for the taste path; whether
  they are needed for anything is a question to ask after the sign and the encoder.
- The gate needs one more provenance line: the six second-order relays' rates under sugar.
  MN9 alone cannot tell the canonical circuit from a side route, and the held-out "required"
  assay silences those relays.
