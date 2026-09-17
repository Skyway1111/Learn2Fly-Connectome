# Olfactory experiment interfaces and unresolved mechanisms

Reference for `operating.py`, `kazama.py`, `pn.py`, the receptor builds and the route audit.
Historical result tables retain their model labels and actual outputs.
Later corrections constrain their interpretation without changing old simulation records.
Current project ordering and the whole-brain scorecard live in the [research index](../README.md).

## Reference preparation and boundaries

| Interface | Meaning |
|---|---|
| `operating.bounded(c, inside)` | Induced circuit plus every outside presynaptic cell as a silent boundary. Boundary input edges are zeroed; anatomical denominators remain the full graph's. |
| `operating.antennal_lobe(c)` | ALPN, ALLN, ALIN, ALON and olfactory ORNs. The baseline uses the spontaneous-rate table. |
| `lif.reference_leak` | Intrinsic leak derived on the reference graph under a parameter/rule configuration. Acute silencing, blockers and cropping retain that cell's reference leak. |
| `kazama.preparation(c)` | A new reference preparation. DM4 ORNs 4 Hz, VM2 7 Hz, other ORNs at class mean 10.7 Hz. `reference=None` permits a new leak solve. |
| `operating.probe_graph` | Every ORN silent, with reference leak retained. Separates an acute no-input intervention from a new preparation. |
| `lif.terminals` | Sensory-superclass cells and cells with spontaneous rates. Central input cannot create their sensory spikes. |
| `Stimulus.driven` | Optogenetic drive on a central spiking cell, retaining its threshold and natural spike generation. |
| `Stimulus.conductance_ns` | Light represented as conductance at `E_E`, used for graded APL. |
| `Stimulus.cut` | Removes stimulus windows from one background raster without redrawing the remaining background. |

The older induced-subgraph resistance change and reference-leak intervention change were distinct defects.
Keeping `in_synapses` repairs the anatomical denominator; keeping the reference leak repairs intrinsic physiology.
One earlier forced ORN at about 49 GOhm fired at 15.9 Hz under a 10.7 Hz instruction.
The terminal rule removed its unintended central-input spikes.
Unforced sensory afferents were another case: about 3,400 cells at 45 to 180 GOhm fired at 70 to 190 Hz,
carrying one quarter of resting spikes at 3/8 of the historical physiological gain.

## Observations and calibration

| Interface | Readout or artifact |
|---|---|
| `Spikes.g` | `ge`, `gi`, `gs`, `gb`, shape probes x 4 x steps, written after the step's conductance decay. |
| `lif.clamp_current(g, hold_mv)` | Current from recorded conductances at a stated hold, inward negative. This is a point-cell read, not a spatial voltage-clamp solve. |
| `operating.unitary_waveform` | One ORN spike's conductance and PN voltage from its leak, at rested resources. |
| `operating.physiological_gain` | Gain solving the two-component DM6 EPSP to `EPSP_MV`, with the leak and route solved consistently. |
| `operating.epsc_train` | Individual VM2 currents at -65 mV. Conditioning 7 Hz for 4 s, then 20 Hz for 500 ms. Each peak uses a local baseline and a 0.6 ms peak window. |
| `operating.kazama_synapse` | Fits fast release and recovery to the DM4 4 Hz ratio and normalized VM2 20 Hz train, with uncertainty weights. |
| `operating.transform` | Peak 100 ms PN rate with baseline included against total ORN rate, not added drive. |
| `operating.scalar_rows` | Rows without train time or holding potential in `resting.parquet`. |
| `kazama.detect` | At 1 ms sampling, one `[1,2,1]/4` pass, falling-run derivative below -1 pA/ms, amplitude at least 1.71 pA. |
| `kazama.arrivals` | Connected ORN event rates, cognate and all, distinct from detected events. |
| `build_kazama.py` | Kazama Fig 2A, 2C, 4A, 4B, 8F, S2; Gouwens 7A, 7C. Outputs `data/kazama-2008/resting.parquet`, `traces.parquet`, `digitized.png`. |
| `build_receptors.py` | Figure traces, exponential fits and protocol-dependent increment shares in `data/receptors/gabab.parquet` and `digitized.png`. |
| `build_bhandawat.py` | Fig 6a fit curves, odor points and overlay in `data/bhandawat-2007/`. |
| `build_nagel.py` | Fig 2f first-spike, 10 Hz and 50 Hz drug charge remainders in `data/nagel-2015/charge.parquet`. |

`operating.print_pins` checks the fast-resource fit and `lif.ORN_PN_GAIN`.
`setting(c, name, tau_m)` temporarily changes the ORN resource and PN membrane constant,
then re-derives the route gain. `routes` restores the route table after an experiment.
`MECHANISMS` contains fast, postsynaptic, presynaptic and all.

The detector is a reduced observation rule. Kazama's supplement also used second derivatives,
template matching and visual inspection for miniature EPSCs, then five smoothing passes for kinetics.
Applying the same reduced rule to two traces controls implementation differences;
it does not recreate the original experiment's noise, bandwidth or event selection.
Five binomial passes at 0.1 ms have smoothing SD about 0.158 ms.
One pass at 1 ms has SD about 0.707 ms, so those operations are not bandwidth-equivalent.
Gouwens Fig 7A was read by the bottom of each image column to suppress spikes.
That envelope is not an electrophysiological low-pass filter or an unbiased raw-voltage sample.

## Controller semantics and historical contract

`iterate` runs rest, sugar and odor mixtures across seeds and updates only recorded families.
`targets` is NaN outside PN, LN, KC, ring and DN; `held` retains all other threshold distances.
The rate uses unstimulated windows and the observed duration before censoring.
The outer-loop constants are `ETA`, `BOUNDS_MV` and `TOLERANCE`; no controller state enters the kernel.
Outcomes are `converged`, `bound`, `alternation`, `ignited` and `budget`.
Convergence requires rate agreement away from parameter bounds.
`fixed_point` caches only convergence in `data/operating/<tag>-<key>-g<gain>.npy`.
`Params.operating` selects the cached distances through `lif.OPERATING` and `rules`.
`regulated_null` computes a null's own fixed point at the same constants and budget.

The original 9c contract included threshold-distance and inhibitory-scale controllers as separate alternatives.
One mean rate cannot identify both simultaneously, and threshold distance is not input resistance.
The mixture excluded loom and bitter and read zero evoked share in its objective.
Initial targets assigned the 3.45 Hz recorded-family median to roughly 157,000 unknown neurons.
That unsupported target and the 100 Hz censor substitution were later removed.
Original acceptance required rest-rate agreement, MN9 above 5 Hz under 100 Hz sugar,
and six-seed gate success at gain 0.3 to 3, followed by perturbations and regulated nulls.
The fixed point was not reached; the unused downstream tests were not passed.
The inhibitory-scale controller's bounds remained unspecified.

The APL perturbation contract compared six iterations of over-activation and silencing.
Its score was final rate error divided by initial error, after a fixed-point baseline.
A symmetric controller predicts compensation in both arms; the recorded compensation is asymmetric.
No successful perturbation result follows from failed convergence.
The inhibition routes coexist biologically. Failure of each alone does not exclude their interaction.
A fixed confirmatory gain grid does not prohibit separately labeled exploratory measurements.

## Earlier route-isolation probes

These probes precede the seven instrument corrections. They used two seeds on the lobe alone.
They are not measurements of the later frozen model.

| Fraction of old physiological gain | Control PN, LN Hz | eLNs silenced | eLN-to-PN and eLN-to-eLN cut | Thresholds spread 30% | `E_I` -70 mV |
|---|---|---|---|---|---|
| 1/8 | 0.3, 1.3 | 0.3, 1.2 | 0.3, 1.2 | 23, 71 | 0.3, 1.1 |
| 1/4 | 48, 108 | 1.4, 2.2 | 1.3, 2.7 | 54, 113 | 26, 89 |
| 3/8 | 67, 136 | 3.5, 3.7 | 2.8, 4.4 | 74, 140 | 35, 110 |
| 1/2 | 83, 157 | 4.9, 5.3 | cell missing in source table | 88, 160 | 41, 127 |
| 1 | 121, 204 | 8.0, 10.0 | 6.7, 11.2 | 122, 205 | 60, 170 |

Cutting eLN-to-PN alone left LNs at 126 to 187 Hz.
The eLN-to-eLN block contained 7,297 edges and about 250,000 contacts.
The eLN-to-PN block contained 23,380 edges and about 223,000 contacts.
Thirty-percent threshold heterogeneity advanced ignition; `E_I` -70 and a 5 ms PN membrane did not rescue it.
The original source table is damaged at the 1/2 both-routes cell, so that number is not inferred.
Probe artifacts include `data/review-9-routes.log`, `data/review-9-fable-lobe2.log`,
and `data/review-9-fable-*.log`; initial temporary scripts were under
`C:/Users/skywa/AppData/Local/Temp/learn2fly-review/`.

Of 420 ALLNs, 150 were labeled cholinergic; 47 had ground-truth acetylcholine labels.
Sixty-two were below 0.6 confidence. The lLN1_bc block had 30 cells, confidence 0.77,
and over 2,400 classified contacts each. The 36% cholinergic fraction exceeds the 18 to 27%
FAFB estimate in Eckstein 2024; local-neuron hemilineages complicate a one-transmitter interpretation.
Each eLN received roughly 28% of input from eLNs and 28% from PNs in these probes.
These uncertainties do not turn an electrical connection into a nicotinic conductance.

## Source distinctions and unresolved candidates

| Constraint or candidate | Evidence and unresolved question |
|---|---|
| Family membrane fits | Somatic resistance, specific `R_m C_m`, integration constant and synaptic transfer resistance are different observables. `neuPrint.size` is voxel volume, not membrane area. |
| Resistance normalization | The 13 family entries are calibration, not 13 independent animal replicates. Anatomical homeostatic compensation may already be present in synapse counts. |
| Operating voltage | Junction potentials depend on recording solutions. Adding Gouwens' 13 mV to every corrected study is a declared model convention, not a universal physical conversion. |
| PN threshold | Gouwens assumes -40 mV at the SIZ; it is not a measured soma threshold. See [PN mechanisms](pn-mechanisms.md). |
| LN inhibition | At rest -57.5 mV, `E_I` -60 gives only 2.5 mV hyperpolarization, but at threshold -39 it supplies 21 mV opposing excitation. Near-rest shunting can still inhibit. |
| Presynaptic kinetics | Nagel 2015 suppresses transmission and depletion together, with a 25 ms filter. A borrowed postsynaptic 563 ms GABA-B decay is not that measurement. |
| LN diversity | Nagel and Wilson 2016 measure heterogeneous dynamics, intrinsic rebound and slow, facilitating LN-to-LN inhibition. |
| Local nonspiking LNs | Schenk and Gaudry 2023 measure adult nonspiking LNs with spatially restricted activity. Their specific contribution to this model's rest remains untested. |
| Persistent sodium | Rest shift constrains DC current; activation midpoint, slope, maximum conductance and location require additional constraints. Somatic f-V does not uniquely identify a sodium activation curve. |
| Electrical eLN-to-PN drive | Yaksi and Wilson 2010's soma coupling coefficients underestimate local coupling, with stronger depolarizing transfer. A held resting contribution and increased odor drive are predictions to test. |
| Terminal release noise | The graph's missing variance does not uniquely imply release noise. Mean-preserving binomial sampling and covariance constraints are in [input statistics](input-statistics.md). |
| Joint inhibitory state | Fixed no-input leak, GABA-A, GABA-B, presynaptic inhibition and stochastic release are a proposed combined experiment. Conductance shunting can lower voltage variance. |

The gain searches establish the observed stability-responsiveness tradeoff, not an empty feasible set.
The model already contains saturation, inhibition, reset, refractoriness and depression.
Controller cycles cannot identify absence of a graded state, intrinsic noise or adaptation.
Removing a recurrent route identifies a lever; matched physiological predictions identify its mechanism.
Development data include any condition that selected the model, even without a numerical fit.
The reserved Olsen condition remains an independent test only until it informs selection.

## Reproduction and source links

- [Gouwens and Wilson 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2709801/).
- [Kazama and Wilson 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2429849/).
- [Nagel, Hong and Wilson 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4289142/).
- [Nagel and Wilson 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4829653/).
- [Yaksi and Wilson 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2954501/).
- [Schenk and Gaudry, nonspiking LNs](https://www.eneuro.org/content/10/1/ENEURO.0109-22.2022).
- [Tobin, Wilson and Lee 2017](https://elifesciences.org/articles/24838).

`pn.py` parses `data/papers/gouwens-wilson-2009/modeldb/dm1_morph_2.hoc` into passive segments.
`conductance_matrix`, `input_resistance` and `attenuation` give DC reads.
`march` is backward Euler on the tree by Hines elimination, with a clamp at any node.
`unitary` rides it with local synaptic driving force, free or clamped from a hold's steady profile.
`reduce` solves a star on the bifurcation from the DC reads, the areas and `R_M C_M`. It fits nothing.
`prepare` gives each probe step's exact propagator. `fire` marches the leak, the electrode and a generator.
`siz.on_tuft` scales tuft area by input-count ratio and input by matched somatic unitary amplitude.
A probe's conductance is its record over the step's decay factor. `tests/test_siz.py` holds the replay that proves it.
The reduction and the threshold assumption remain outside the network kernel.
[PN measurement](pn-measurement.md) holds the results.

`routes.py` ranks loops with `loops`, `LICENCES`, `PREFIXES` and `MIN_SYNAPSES`.
`build_routes.py` streams receptor genes from Davie's matrix and joins Ozel's adult cluster averages.
`data/routes/receptors.parquet` stores atlas, cluster, gene, mean, fraction and cells.
`ATLAS_TO_MALECNS` supplies a type regex or family key; `print_feasibility` reports coverage.
An atlas absence is a prior affected by sampling and compartment localization, never a measured zero.

## Additional calibration failures retained from implementation checks

An alternate `--tau-m 5` run initially retained the gain calibrated at 21.6 ms.
It produced an 11.5 mV unitary EPSP and about fourfold higher lobe activity.
`operating.setting` now re-derives the gain under each membrane and resource setting.
The default's pinned gain is not an invariant under changed dynamics.
The LN's -57.5 mV rest and `E_I` -60 cannot produce its 10.9 mV GABA-pulse target at any fast conductance.
`build_receptors` therefore uses the PN pulse's fast conductance for the LN and fits its 2% slow remainder.
That is an explicit cross-family assumption, not an independent LN amplitude calibration.
The older PN 0.1727 slow increment with 5/563 ms decays gave slow/fast area 23.5, about 96% slow.
The corrected pulse fit gave approximately 12 nS fast and 0.24 nS slow, share 0.0193.
A snapshot or continuation check must retain pending slow/modulatory inputs as well as the delayed event ring.
Those state details and their tests live in [simulation state](../../docs/simulation/state-and-integration.md).

## Cross-species and published-model candidates

The locust LGMD provides an adaptation comparison: the retained source summary gives
adaptation time constants 8 to 42 ms and steady firing 18 to 30% of the initial peak.
These are current-dependent locust values, not Drosophila PN or whole-brain parameter pins.
[Gabbiani and Krapp 2006](https://pmc.ncbi.nlm.nih.gov/articles/PMC1995006/) compare the
recordings with adaptation models and reject a simpler LIF description for that neuron.
[Peron and Gabbiani 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2662764/) connect LGMD
adaptation to a calcium-dependent potassium conductance and test its role in stimulus selectivity.
A fly current-step or repeated-stimulus target is needed before transferring this mechanism.

[Huang et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6335393/) report a Flysim model
with 20,089 neurons and 1,044,020 inferred synapses. Short-term depression around and above
125 ms suppressed hyperactivity in its reconstructed graph, while its randomized graph
remained unstable with recovery constants up to 1,000 ms.
This is a published model result under its own graph, randomization and dynamics.
It motivates a matched real-versus-null stability experiment; it is not a measured fly
depression constant or evidence that every randomized fly model must remain unstable.
