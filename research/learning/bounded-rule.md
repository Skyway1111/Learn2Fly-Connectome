# Bounded compartment strengths and resting activity

Step 3 uses `Rule.w`, one strength per KC-to-MBON pair and labelled compartment.
The exact event map preserves `[0, W_MAX]` and launch-split invariance.
This is a model result under declared rates and doses, not a measured physiological ceiling.
The contract is [the plan](../../docs/plans/2026-09-15-bounded-write.md).
Step 2 remains the historical [timing-rule record](timing-rule.md).

## State and observation

Strength starts at one. Between events it decays by `exp(-eta_a integral(k D dt))`.
At a KC spike the headroom `W_MAX - w` decays by `exp(-eta_e I)`.
Each launch composes an affine map in event order. `Rule.apply` applies and resets that map.
Summing drives before a bounded update changes their order and makes launch splits visible.

The kernel receives `1 + sum_c share_c (w_c - 1)` per edge.
Unlabelled contacts retain factor one. Half the contacts at strength 0.1 gives factor 0.55.
The state count includes calcium, dopamine, G, IP3, and every labelled strength.
The frozen circuit carries 60,467 such states per replicate.
Affine coefficients are integration state. cAMP and ER release remain observables.
The map is per KC and compartment, so every output edge a KC makes in one compartment moves
identically. The plasticity is presynaptic by construction, Hige's heterosynaptic result, and
a write selective to one postsynaptic cell is outside this state.

The fit reads the synapse-weighted strength of cued gamma-4 contacts on MBON05 as Handler's
dendritic fluorescence ratio. Reports also give network whole-cell excitatory charge.
These observation models differ because the whole cell includes undosed contacts.
The plan's approximate whole-cell probe required a ceiling near 12.6, compared with
about 4.05 for the compartment read. That probe was not the exact refit below.

## Assumptions and refit

| Assumption | Value and source |
|---|---|
| Ceiling | `W_MAX = 8`, a declared model ceiling. No recording pins it |
| KC background | `TONIC["kc_hz"] = 0.1`, Turner 2008, 0.1 +/- 0.4 Hz, n 71, held at -58 mV |
| DAN background | `TONIC["dan_hz"] = 0.888657`, Vrontou 2021 Fig 4Q CS- before training, mean over -1 to 0 s |
| Rate transfer | One gamma1pedc PPL1 rate applied per cell to every tiling DAN, including PAM, on both sides |
| Dose | One commanded spike per pulse, uniform `1/N` per cell. Anatomical dose is a reported comparator |
| Fit observable | Gamma-4 contact strength stands for the gamma-4 MBON dendritic dF/F ratio |

`build_vrontou.py` calibrates every time axis from its own ticks and each row's rate scale
from the printed ticks. It records all six PPL1 types, pre-training CS-/CS+ traces and
baselines, and the isopentyl-acetate and shock traces. The overlay checks the extracted curves.
The 400 ms moving average and one-second pre-valve baseline are the paper's conventions.
The shock time axis cannot inherit the odor axis's pixel offset.

Berry 2012 and Cohn 2015 establish ongoing and state-dependent dopamine activity without
providing spike rates. Placais 2012 reports sustained calcium oscillations associated with
memory consolidation. Neither calcium oscillations nor activity per second pins a spike rate.
[Vrontou 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8612741/),
[Placais 2012 abstract](https://pubmed.ncbi.nlm.nih.gov/22366756/).

Time constants and `beta` stay frozen. `python -m learn2fly.learning.learning --fit` refits two gains on the
same six-seed Handler rasters and two development ratios. Rule hash: `f2b7d5b8990682a9`.
Evidence: `data/learning-fit-step3.log`.

| Gain | Step 2 | Bounded refit | Ratio to step 2 |
|---|---:|---:|---:|
| `eta_a` | 3.15117e-5 | 2.15428e-5 | 0.683644 |
| `eta_e` | 0.0836971 | 0.0277321 | 0.331339 |

The exact saturated backward floor is 4.085357. The ceiling exceeds 1.5 times that floor,
6.128035. The predicted pinned ratios are 0.356481 and 2.349686.
The fit exits successfully only when its rounded constants equal `RULE`.

| Ceiling | `eta_e` | Steady-D approximate `w*` | Approximate tau, min |
|---:|---:|---:|---:|
| 6 | 0.047558 | 2.682786 | 0.966286 |
| 8 | 0.027732 | 2.534369 | 1.154790 |
| 16 | 0.010653 | 2.389375 | 1.396989 |
| 32 | 0.004800 | 2.334885 | 1.507445 |

## CRE contacts and dose coverage

The CRE tree uses PAM08/PAM07 for gamma4 and PAM01 for gamma5.
Every existing gamma-lobe label reproduces bit for bit. The selected MBON05 has soma L
and right KC inputs. Its 12,213 gamma4 contacts in gL remain unchanged.
CRE adds 2,783 gamma4 and 123 gamma5 contacts, bringing its whole-cell gamma4 share to
14,996 / 17,180, or 87.2875%. MBON11 retains 2,438 unlabelled central-brain contacts.
The circuit has 9,703 labelled edge-compartment strengths over 5,662 plastic edges.
Evidence: `data/build-mb-synapses-step3.log` and the [circuit reference](../mushroom-body/circuit.md).

The existing majority-soma-side DAN assignment leaves 281 labelled right gamma2 strengths
without any dose. They retain their initial values under every background raster.
The labelled population has a family of resting points, not one common attractor.
The hemisphere rule is preserved. Network initialization uses the anatomy-start fitted mean
on reachable labelled strengths, with inaccessible strengths at one, then a two-minute run-in.

## Resting experiment and rate grid

Evidence: `data/learning-rest.log`, `data/learning-rest.json`, and `data/learning-rest.parquet`.
Each seed draws about 1.142 million Poisson events over 60 minutes on the full compartments.
The same affine maps advance starts 1, 0.340735, and 8. The second start is the paired
record arm's depressed gamma4 strength. Each start has its own fitted asymptote and tau.

| Start | Fitted labelled mean `w*` | Tau, s |
|---:|---:|---:|
| 1 | 2.238724 | 70.305 |
| 0.340735 | 2.219730 | 70.744 |
| 8 | 2.440412 | 71.862 |

The steady-D isolated-event approximation gives post-KC `w* = 2.534370` and tau 69.287 s.
It is not the exact Poisson mean: dopamine fluctuates, depression acts during each calcium
tail, and some strengths have zero dose. An isolated regular KC train with frequent small
dopamine pulses agrees with the corresponding pre-KC closed form within 5%.

For `D = r_DAN tau_d`, with time units converted to seconds, the approximation is
`w* = W_MAX (1 - exp(-eta_e D)) / (1 - exp(-(eta_e + eta_a tau_k) D))` and
`tau = 1 / (r_KC (1 - exp(-(eta_e + eta_a tau_k) D)))`.
The 40-minute contour is an e-fold relaxation criterion, not complete memory retention.

| DAN Hz | KC Hz at tau 40 min | Product, Hz squared |
|---:|---:|---:|
| 0.1 | 0.023965 | 0.002396 |
| 0.3 | 0.008129 | 0.002439 |
| 1.0 | 0.002590 | 0.002590 |
| 3.0 | 0.001018 | 0.003055 |

The grid spans DAN 0.1, 0.3, 1, 3 Hz and KC 0.01, 0.03, 0.1, 0.3 Hz.
Its largest sampled product with tau at least 40 minutes is 0.001 Hz squared.
The tonic product 0.088866 Hz squared predicts relaxation on a minute scale.
That does not reproduce Hige's retained depression at 40 minutes or explain Berry's
hour-scale behavioral forgetting. Those measurements also use different observables.

## Kinetic scan

`data/learning-scan.log` and `data/learning-scan.parquet` hold 20 refits with each rule hash,
six Handler changes, withheld bounds, unpaired coupling, and approximate rest values.
The grid uses `tau_d` 700, 1000, 1400, 1899 ms and `tau_k` 1000, 1500, 2000, 3000, 5000 ms.
Sun 2018's sensor kinetics motivate the dopamine grid. Sensor decay does not independently
identify clearance. Gains refit at every point. Frozen time constants remain unchanged.
All four `tau_k = 1000 ms` candidates put unpaired coupling below 1e-3.
These inspected rows are development candidates for step 4.
The plan predicted that every scan point would retain the Handler bounds. The scan instead
shows a broad backward tail at longer dopamine constants, including the frozen constant.
At 700/1000 ms and 1000/1000 ms, the shorter calcium candidate also retains the timing bounds.

## Network report

The order is frozen, Handler, record, receptor arms, reversal, mismatch, Hige, alpha2sc,
background, S4, and launch. Each block returns declared bounds.
A failed or missing block and every missed declared bound produce exit 1.
Predictions, including backward Hige, alpha2sc, S4 retention, and saturation counts, never gate.
Raw cue-window spikes guard silence. Baseline-subtracted spikes remain available separately.
The `g4_strength` column always reads gamma4 contacts. Hige's primary result is whole-cell
charge; its gamma1pedc or alpha2 response must not be inferred from the gamma4 column.
DAN counts outside pulse windows include the prescribed background. The launch comparison
also separates endogenous spikes from that prescribed raster.

Evidence: `data/learning-step3.log`, six seeds, 2 ms heads, code `c112253ab14cc37e`.
All 11 blocks ran without censoring. All strengths stayed bounded. The verdict is 67/73,
exit 1. Misses are the Handler -6 s tail, Hige forward LTD, background tau and silence,
and both 50 ms charge-convergence rows. Predictions never gate.

| Read | Step 2 | Step 3, six seeds |
|---|---:|---:|
| Silent cue-only | Factor one, 29.3 pC | Every strength exactly one, 29.31 +/- 1.17 pC |
| Frozen paired whole-cell ratio | 0.249 | 0.430 +/- 0.027, factor 0.438 |
| Unpaired whole-cell ratio | 0.939 | 0.953 +/- 0.041, factor 0.978 |
| Handler -6 s change | +0.207, whole-cell charge | +0.606 on gamma4 contacts, misses the 15% tail bound |
| Handler forward/backward pins | 0.363 / 2.404, whole cell | Gamma4 0.358 / 2.342; whole cell 0.457 / 2.173 |
| Record whole-cell changes at six ISIs | +0.41, +0.55, -0.44, -0.71, -0.76, -0.22 | +0.946, +0.560, -0.092, -0.474, -0.627, -0.187 |
| Receptor signs | 5 of 5 | 5 of 5 |
| DopR1 backward whole-cell ratio | 5.5 | 4.020 |
| Reversal, forward then backward | 0.363 then 0.768 | 0.457 then 1.973 |
| Ten-second odor, forward/backward whole-cell ratio | Near zero / runaway, 438 output spikes | 0.154 / 3.390, zero output spikes |
| Ten-second odor saturated strengths | Unbounded flags | Forward 684, backward 0 |
| Gamma5 mismatch, MBON05/21/29 depression | 3.4% / 9.4% / 23% | 1.2% / 9.7% / 19.9% |
| Hige forward whole-cell depression | 79% | 53.8%, misses 60% |
| Hige CS- whole-cell depression | 23% | 15.4%, within 10 to 45% |
| Hige backward whole-cell ratio | 6.0 | 2.406, reported |
| Hige anatomical dose, forward/backward ratio | 0.30 / runaway | 0.466 / 1.736, zero output spikes |
| Hige anatomical saturated strengths | Unbounded flags | Forward 103, backward 1 |
| Hige one pulse whole-cell ratio | 0.581 | 0.697 |
| Hige threshold removal | Efficacy bit-identical | Strengths bit-identical, zero output spikes |
| Alpha2sc four-pulse whole-cell ratio | 0.166 | 0.392 |
| Alpha2sc 120-pulse whole-cell ratio | 0.017 | 1.585, factor 2.222; the early read writes again |

Changing the observation model and gains reduces Hige's whole-cell LTD. PPL101 reaches
about 78% of MBON11's KC contacts. The undosed remainder stays at one. The bounded rule's
headroom still gives a broad backward tail under Handler's frozen dopamine decay.

The 60-second alpha2sc trial exceeds the 25-second intertrial interval. Its first post cue
therefore begins 2.1 seconds after cue offset, while dopamine and IP3 persist. The read
itself becomes backward conditioning. A CPU replay on the actual compartments and six
experience seeds reproduces factor 2.221821926, compared with 2.222 in the network log.
Without that read the factor is 0.073654 at 2.1 seconds and 0.060499 at 25.1 seconds.
The early read raises the factor to 2.70148. Delaying the first read by 25 seconds instead
gives a two-read mean factor of 0.060512. The four-pulse replay also reproduces factor
0.372860. Evidence: `data/learning-alpha2-read-probe.log`.
This classifies the discrepancy as read-induced writing, not a lost pulse or a retained
high equilibrium. The declared network protocol remains unchanged. Matched washout and
unprobed retention trajectories are open controls under step 4.

The background cue trend is -13.963 pC against two trial SDs of 20.314 pC. The fitted
charge tau is 11.483 s, but its first-post deviation, 7.731 pC, is below that noise bound.
Agreement with the rule-alone tau is not established. MBON21 fires once across 30 resting
cue windows, 0.024 Hz averaged over those windows, so the silence bound also misses.
The pre trials' gamma4 strength reads 3.0 to 3.4 at the end of each probed head against the
2.24 rest, and the pairing trial's 1.67 reads 3.04 at the next trial. Under tonic activity
each cue-only read is itself a write. [Tonic writing](tonic-writing.md) measures it.

| S4 time, min | Model CS+ charge/pre | Model CS- charge/pre | Hige CS+ spikes/pre, approximate | Hige CS- spikes/pre, approximate |
|---:|---:|---:|---:|---:|
| 10 | 1.075 | 1.159 | 0.18 | 0.71 |
| 20 | 1.013 | 1.110 | 0.19 | 0.75 |
| 30 | 1.004 | 1.086 | 0.21 | 0.85 |
| 40 | 1.080 | 1.178 | 0.35 | 0.98 |

The model lacks retained depression at these reads. Probes branch from an unprobed trajectory.
Hige recorded in vivo, so his 40 min retention with four odour reads happened under his
flies' own PPL1 activity, which he did not report as a rate. The transferred rate is Vrontou's.

| Launch, ms | MBON05 charge, pC | MBON21 charge, pC | MBON05/21 spikes per read | Endogenous DAN spikes |
|---|---:|---:|---:|---:|
| Whole head | 335.434 | 76.306 | 0 / 31.000 | 13.167 |
| 50 | 696.021 | 135.691 | 0 / 91.000 | 13.333 |
| 10 | 704.460 | 136.242 | 0.167 / 91.833 | 13.333 |
| 2 | 721.516 | 139.201 | 0.167 / 94.333 | 13.333 |

The head row expresses nothing during the trial. The finer rows express the cue's own
potentiation under tonic IP3 before the pulses arrive, which doubles the charge, and then the
depression, so the final strengths agree. A read's charge under tonic activity therefore
depends on launch resolution until [tonic writing](tonic-writing.md)'s step closes.

## Numerical verification and runtime findings

The SciPy oracle agrees within 1e-9. Direct and session launch splits agree within 1e-12.
The bound reaches exactly zero and eight under a million-unit dose. The circuit locality,
state-count, raw-spike, flat-relaxation, and failed-verdict tests pass.
Independent source, numerical, and report audits found and verified fixes for alpha-type
identity, separate right-hand time axes, raw spike counts, and unidentifiable relaxation.

The first report's S4 run exposed a pre-existing raster allocation bug. `_raster` formed
the full time-by-cell probability matrix before selecting its sparse branch, requesting
33.8 GiB for the 120-second run-in. Constant rates now form one probability row first.
A 500-cell, 2-second regression case drops peak allocation from 80,529,055 to 533,191 bytes
and preserves the raster SHA256 exactly. `tests/test_rules.py` pins both properties.

The 2 ms run also exposed repeated intrinsic-table construction, 35.06 ms per launch on
the 16,157-cell circuit. Sessions now prepare this unchanged GPU table once per experience,
then resolve it again for the next experience. The table SHA256 and f64 split-session
parity remain identical. Each launch uploaded the current learned factors until the
[GPU plan](../../docs/plans/2026-09-15-gpu-design.md)'s milestone 1 made the efficacy
resident, scattered per launch from the touched pairs alone.

The full suite passes 107 tests. Four final GPU checks also pass. The report takes 2,136 s.
The six-seed physiological gate takes 32 s and retains its four recorded failing categories.

The near-threshold launch comparison required `FINE_MS = 2 ms`. At 50 ms, MBON05 charge
differs by 3.533% from the 2 ms reference, above its 1.552% trial CV. At 10 ms it differs by
2.364%, also above that CV. Mean log strengths agree within 1e-3. The original 50 ms bounds
remain declared misses. The kernel's one-launch lag can matter before final strengths differ.

## Limits and next mechanism

The resting mean of 2.24 is a rescaling, not a miss: the naive strength is not the contact
count, and the KC-to-MBON unitary is unpinned. Its cost is the operating point, 109 pC of
resting charge against 29 and MBON21 firing under the resting cue. The misses are the
relaxation and the reads. Under tonic activity this one-state rule relaxes a learned change
within minutes and rewrites the cued strengths on every cue-only trial, where Hige's in-vivo
CS+ stays depressed through four reads over 40 min. [Tonic writing](tonic-writing.md) records
the cause, a tonic dopamine trace at 0.56 of the trace at Handler's backward cue, and the
transduction candidates the roadmap's step 4 tests. The unpaired tail and the
compartment-specific timing misses remain distinct experiments. Changing a bound after
observing a miss is not validation.
