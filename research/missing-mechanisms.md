# What the LIF model class is missing

Researched 2026-09-12, prompted by the step-3 fit: the real wiring meets every gate check only
with gain at the top of its range (1.0, which is Shiu's unscaled 0.275 mV per synapse on a graph
with 1.8x more synapses per neuron), inhibition at 3.8x excitation and a 4.9 ms refractory
period. Three of five continuous dimensions at their bounds says the model class is
compensating for something. Every number below was fetched from the paper named; nothing is
recalled. Ranked by how directly each mechanism explains the fit.

## Ranked

| # | Missing | Evidence | What it explains | Cheapest model change |
|---|---|---|---|---|
| 1 | Per-synapse strength scales with cell size and saturates | Tobin, Wang, Wilson 2017 eLife: uEPSP tracks synapse count within a cell (r 0.99), about 0.22 mV per synapse in PNs, but normalises across cells by input resistance. Moreno-Sanchez, von Reyn, Ausborn 2024 eLife 99277: DNp01 (GF) 0.045-0.061 mV per synapse, linear only below about 100 co-active synapses, sublinear above by shunting | GF gets 11,224 loom synapses at 5x its real unitary strength, two orders of magnitude into saturation: 22 spikes per loom. The 3% gain window: one mV per synapse cannot fit cells whose input resistance spans 50 MOhm (GF) to 5 GOhm (T4) | Done in step 5: `lif.Params.size_power`, weights onto j scale by `(SIZE_REF / in_synapses_j) ** size_power`, `lif.scale`. A per-connection saturation is not modelled |
| 2 | Inhibition is shunting, not a current | Wilson and Laurent 2005 J Neurosci: GABA-A reversal at rest, -55 to -60 mV. Groschner 2022 Nature: glutamate drops T4 input resistance 25%. Shiu's own inhibition sweep spans 0.5-1.5x; our fitted 3.8x is 2.5x beyond it | A current-based increment under-weights inhibition near rest and over-weights it near threshold; the fit inflates `inh_ratio` globally to compensate | Conductance-based synapses with reversal potentials: a second per-neuron state in the kernel. `inh_ratio` stays as the proxy until then, reported as one |
| 3 | Short-term synaptic depression | Nagel, Hong, Wilson 2015: ORN to PN depression fraction 0.78, tau 893 ms. Nagel and Wilson 2016: LN 0.75, tau 1.6 s. Shih and Lo 2019: depression with tau over 125 ms removed runaway firing in a connectome LIF, and a randomised graph could not be stabilised at any tau up to 1 s | Ignition above gain 0.5 (step 1's bistable band) and the dose response, since depression makes 100 Hz drive saturate while 20 Hz does not. Wiring-specific stabilisation widens the real-versus-null gap instead of draining it | Done in step 5: `lif.Params.release` and `tau_rec`, one resource `x` per neuron carried with the spike, no per-edge state |
| 4 | The loom drive is a pulse shaped by inhibition | von Reyn 2017 Neuron and Ache 2019 Curr Biol: GF sums LC4 angular-velocity excitation plus LPLC2 angular-size excitation minus a size-tuned tonic hyperpolarisation and an off-transient inhibition that survives silencing LC4, LPLC2 and LC11. von Reyn 2014: one spike at a 40 degree size threshold. Mu 2014 J Exp Biol: 600 pA gives no spike, 640 pA one; no sensory stimulus alone spiked GF. Augustin 2025: GF follows trains to 180 Hz, so refractoriness is not the limiter | Our ramp is monotonic to collision and drives LC4 by size, not velocity, so the net drive never decays and GF crosses threshold repeatedly. The refractory period at 4.9 ms is standing in for the missing decay | Step 6's encoder: LC4 rate from angular velocity, LPLC2 from size, both ending before collision. The tonic and off inhibition are network effects the connectome may carry once the drive is right |
| 5 | Rest is about 2 Hz, not 0 | Wilson and Laurent 2005: 2.3 Hz spontaneous in AL local neurons. Shiu 2024 names its zero basal rate as the cause of its own wrong predictions (Tentacular, Phantom, Usnea). Lappalainen 2024 fits rest per type; Pospisil 2024 adds Gaussian noise | The `rest_net_hz` and `quiet_net_hz` checks force a regime that only strong inhibition reaches. The sugar plus bitter check passes trivially at 0 | Keep the checks as divergence guards. A background Poisson input as a `Params` field is the honest alternative, gated by whether the fit still finds a quiescent state |
| 6 | Half the graph is graded | Mu, Ito, Bacon, Strausfeld 2012: lobula outputs with axons under 0.5 um do not spike, medulla relays are graded, long-axon neurons spike. On our graph 54.1% of traced neurons are `ol_intrinsic` and 38% of synapses touch one. Groschner 2022 and Gruntman 2018: T4 is passive, 5.3 GOhm, no spikes. Zheng 2006: lamina monopolar cells are graded. Spiking is established for PNs (4.6 Hz spontaneous), Kenyon cells (0.1 Hz), central-complex P-EN and E-PG, and descending neurons at over 50 Hz in flight (Turner 2008, Turner-Evans 2017, Fisher 2019, Ache 2019 Nat Neurosci). Lappalainen 2024 is graded for this reason | Not the reflex failures, which run through central-brain spiking neurons, but every optic-lobe number the model prints | A hybrid, graded optic lobe and spiking central brain, once step 6 drives the optic lobe from images |
| 7 | Gap junctions | Ache 2019 and the hemibrain: LC4 and LPLC2 make 3,808 chemical synapses on GF's lateral dendrite, 98% of its optic-lobe input, no published electrical component. Electrical synapses sit on GF's output side, GF to TTMn and PSI (Allen 2006, Phelan 2008), and on its auditory and GFC inputs (Pezier 2016, Kennedy 2018). FlyWire and MaleCNS resolve no gap junctions | Not the GF overshoot. The escape motor output is under-driven in any chemical-only graph, so never score the escape path on a motor neuron | None for step 3. Step 12 adds shakB-based coupling where innexin expression is known |
| 8 | Spike-frequency adaptation | No Drosophila central-neuron paper reports an adaptation time constant and fraction; the fly numbers are all presynaptic depression (row 3). Locust LGMD, a loom detector: tau 8-42 ms, steady 18-30% of peak, and "an LIF with refractory period cannot fit" it (Gabbiani and Krapp 2006). No fly AdEx fit exists | Would be a first, not a standard. Row 3 has fly numbers; this does not | None until a held-out target demands it |
| 9 | Neuromodulators as excitatory | Eckstein 2024: serotonin prediction accuracy 33-38% against 91-97% for ACh, GABA and glutamate. On our graph 2.6% of synapses come from neurons outside the four signed transmitters | Small on the reflex paths. The plan's unspecified dimension, zeroing them, stays cheap | Done in step 5: `lif.Params.modulatory` scales spikes from the 541 `connectome.MODULATORY` neurons 0-1; the 3,100 unclear and 502 untyped stay excitatory (step 10) |

## Row 0, found after step 5: the transmitter sign of the unclear neurons

Not a missing mechanism but a wrong one. Shiu's convention signs every neuron outside
{ACh, GABA, glutamate, histamine} as excitatory, and on MaleCNS that is 3,602 neurons with no
`consensus_nt` plus the 541 modulators. Those 3,602 carry the bistable band: silencing them
stops the self-sustaining state at every gain to 0.8, silencing 12% of excitatory synapses at
random does not, and the 67 unclear antennal-lobe local neurons alone carry most of it. With
them silenced the step-1 model meets every non-GF gate check across gain 0.7-1.0 on three
seeds, so the 3% window, the bistability, the fitted 3.8x inhibition and the silent taste
relays at the step-3 optimum all trace to this sign. Done in step 6: `build_graph.py` writes
`neurons.nt`, FlyWire v783's `top_nt` through `flywireType` for 1,381 of the 3,602, and the
graph is signed by it. The 2,221 without any call, mostly VNC, stay excitatory. Rows 2 and 5
are re-measured after it. `research/ignition-and-taste-path.md`.

## What Shiu's own robustness table says

Shiu 2024 Supplementary Table 11, fetched: baseline 150 of 164 predictions correct. w_syn
-30%: 139, with sugar GRNs re-driven at 150 Hz. w_syn +30%: 144, re-driven at 30 Hz. Inhibition
-50%: 144. Inhibition +50%: 146. Glutamate excitatory: 123. Two readings. The w_syn sweeps
re-tuned the stimulus rate, so gain and input rate trade off directly, which is the degeneracy
our fit meets. Glutamate as inhibitory is the one load-bearing sign assumption, and Liu and
Wilson 2013 PNAS and Molina-Obando 2019 both find only inhibitory glutamate in the central brain.
w_syn 0.275 mV was chosen so that 100 Hz sugar gives about 80% of maximal MN9, so the
anatomy-implied 0.553 and the behavioural 0.49 are the same kind of number. Shiu also writes that
"absolute firing rate predictions are unlikely to be accurate"; the GF spike count is a quantity
the source model disclaims.

## Correction to row 1, after step 5

Row 1 compared GF's modelled unitary EPSP, 0.045-0.061 mV (a passive compartment model,
TRAPS.md), with Shiu's `w_syn` of 0.275 mV as
if both were voltages. `w_syn` increments the synaptic variable `g`; the voltage it produces
peaks at `w * tau_s / (tau_m - tau_s) * max(e^(-t/tau_m) - e^(-t/tau_s))`, 0.157 of `w` for
20 and 5 ms, so Shiu's unitary EPSP is 0.043 mV, at GF's modelled value, not five times it.
The "0.42-0.45" size exponent inferred from that ratio is unsupported. The mismatch runs the
other way for small cells: Tobin's 0.22 mV per synapse in PNs is five times the model's.
GF's over-firing under the loom is a drive problem, 311 cells ramping to 150 Hz into 11,224
synapses, which is row 4, not row 1. Found by Astra (OpenAI gpt-6-astra) in the step-5 review,
`docs/handoffs/2026-09-12-step5-second-opinion-astra.md`.

## Corrections to earlier notes

Liu and Wilson 2013 is PNAS 110:10294, not J Neurosci. Ache 2019 is Curr Biol and paywalled;
Moreno-Sanchez 2024 eLife 99277 is the open source for GF input scaling. A 2025 whole-brain LIF
with Shiu's parameters (Chen and Xi, bioRxiv 2025.12.14.694122) reports GF above 150 Hz to loom,
the same failure as ours.

## Sources

Tobin 2017 https://elifesciences.org/articles/24838. Moreno-Sanchez 2024
https://elifesciences.org/articles/99277. Groschner 2022 https://pmc.ncbi.nlm.nih.gov/articles/PMC8891015/.
Wilson and Laurent 2005 J Neurosci 25:9069. Liu and Wilson 2013 PNAS 110:10294. Molina-Obando
2019 https://elifesciences.org/articles/49373. Eckstein 2024 Cell 187:2574. Nagel, Hong, Wilson
2015 https://pmc.ncbi.nlm.nih.gov/articles/PMC4289142/. Nagel and Wilson 2016
https://pmc.ncbi.nlm.nih.gov/articles/PMC4829653/. Shih and Lo 2019
https://pmc.ncbi.nlm.nih.gov/articles/PMC6335393/. von Reyn 2014 https://www.nature.com/articles/nn.3741.
von Reyn 2017 Neuron 94:1190. Ache 2019 https://doi.org/10.1016/j.cub.2019.01.079. Mu 2014
https://journals.biologists.com/jeb/article/217/12/2121/12086. Augustin 2025 PLoS Biol
https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3003553. Allen 2006, Phelan
2008, Pezier 2016 https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0152211,
Kennedy 2018 https://www.eneuro.org/content/5/6/ENEURO.0346-18.2018. Mu, Ito, Bacon, Strausfeld
2012 https://pmc.ncbi.nlm.nih.gov/articles/PMC3358351/. Gouwens and Wilson 2009
https://pmc.ncbi.nlm.nih.gov/articles/PMC2709801/. Lappalainen 2024
https://pmc.ncbi.nlm.nih.gov/articles/PMC11525180/. Pospisil 2024
https://pmc.ncbi.nlm.nih.gov/articles/PMC11446844/. Shiu 2024
https://pmc.ncbi.nlm.nih.gov/articles/PMC11446845/, supplementary xlsx in `data/shiu-2024/`.
Gabbiani and Krapp 2006 https://pmc.ncbi.nlm.nih.gov/articles/PMC1995006/. Peron and Gabbiani 2009
https://pmc.ncbi.nlm.nih.gov/articles/PMC2662764/.
