# Loom input and anatomical recruitment

`encoders.py` supplies LC4 and LPLC2 input constrained by Ache 2019's GF recordings.
The constants below are calibration evidence. They do not measure LC4 or LPLC2 spike rates.
[GF protocol](gf-protocol.md) and [versioned results](gf-results.md) distinguish reconstructed
drive from full-network prediction.

## The stimulus

A dark disc on white expands as `theta(t) = 2 atan((r/v) / t)`, with `t` the time to virtual
contact at 180 degrees and r/v the half size over approach speed (Ache 2019 STAR Methods).
The disc starts at 5 degrees for free flies, 10 for tethered flies, expands to 90 and then
holds at 90. It never reaches contact. At r/v 40 ms the disc reaches 90 degrees 40 ms before
contact and 42 degrees 104 ms before, and it leaves 5 degrees 916 ms before, so expansion
lasts 876 ms. Angular velocity `2 (r/v) / (t^2 + (r/v)^2)` peaks at the end of expansion:
1,432 deg/s at 90 degrees for r/v 40, 369 deg/s at 42 degrees. The disc sits at 50 degrees
azimuth and 11 elevation, in one eye, and the recorded GF is ipsilateral. Ache 2019 used r/v
10, 20, 40 and 80 ms, von Reyn 2014 used 8 to 140.

## What each input contributes to the GF

Ache 2019 recorded the GF with one input type silenced to isolate the other's contribution.
A weighted sum of the two reproduces the intact response, R2 0.78 to 0.86 over r/v 10 to 80
(Fig 4C). The table gives each component in mV of GF depolarisation, with `theta` in degrees
and `theta_dot` in deg/s, both read 19 ms before the GF. That delay is the measured latency
from disc appearance to the GF transient.

| component | form | constants | source |
|---|---|---|---|
| LC4, velocity | `C1 * theta_dot` | C1 0.0002567 mV per deg/s, a line through the origin with R2 0.66 (Fig 3B); weight 1.62 | Ache eq 3 and 7 |
| LPLC2, size | `C2 * exp(-(ln theta - ln C3)^2 / (2 C4^2))` | C2 1.7 mV, C3 42 degrees, C4 0.52; weight 1.45 | Ache eq 4, von Reyn 2017 Table S1 |
| tonic hyperpolarisation, neither LC4 nor LPLC2 | sigmoid in size | `-0.53 + 0.59 / (1 + exp((theta - 66) / 11))`, weight 2.27, delay 37.5 ms, about -1.1 mV at 90 degrees | Ache eq 5, Fig 2J |
| LC4-dependent dip | Gaussian in size | -0.52 mV at 26 degrees, sigma 7.8, delay 11 ms | Ache eq 6 |

The weighted LPLC2 component peaks at 2.47 mV at 42 degrees. The weighted LC4 component is
0.42 mV per 1,000 deg/s, so 0.6 mV at the end of an r/v 40 loom and 2.4 mV for r/v 10. The
intact GF peak is 3.3 to 4.9 mV across r/v, N 6, SEM about 0.6 (Fig 2E), and 0.5 to 1 mV
with LPLC2 silenced. Jang 2023, with r/v 10 to 80 and expansion to 63 degrees, reports 2 to
8 mV per fly, N 10, peaking at the end of expansion. The intact peak falls between the size
time at 42 degrees and the velocity time at the end of expansion: 65 ms before contact at r/v
40, about 63 degrees (Fig 4B). LC4 silencing moves the peak to the size time, LPLC2 silencing
to the velocity time.

LPLC2 needs motion. A static disc of any size gives no response, nor does a disc that darkens
without expansion (Klapoetke 2017 Fig 2e, ED Fig 4h). Its calcium response peaks at the end
of expansion and decays after (ED Fig 10d). Under constant-velocity expansion its response
peaks at 40 to 50 degrees and halves by 80 (ED Fig 3e), which is the Gaussian above. LPLC2 is
selective for the loom centre: a disc that expands from 60 to 80 degrees 10 to 20 degrees off
a cell's receptive-field centre gives 0 to 30% of the on-centre response (ED Fig 10b, c).

The GF spike, when it comes, is one spike at the peak of the depolarisation (Ache Fig 2C). In
tethered flies most looms stay below threshold: 10 flies of 43 spiked in von Reyn 2014 Supp
Fig 5, and Jang 2023 reports no GF spikes. In free flies the GF spike is the short-mode
takeoff, 21 to 37% of takeoffs at r/v 40 to 8 ms (von Reyn 2014 Fig 5a), at a size threshold
of about 40 degrees. The escape answer is probabilistic. A check that demands one GF spike on
every trial is stricter than the fly.

The encoder leaves out the pop-on transient when the disc appears, which is LC4-dependent and
1 to 5 mV (Jang Fig 2G), the two inhibitory components, and the off transient when the disc
disappears. The inhibitory components need visual input that the graph's optic lobe does not
receive yet.

## Retinotopy from the wiring

MaleCNS assigns hex column coordinates, `assignedOlHex1` and `assignedOlHex2`, to 23,720
optic-lobe intrinsic neurons and to no visual projection neuron. Each LC4 and LPLC2 receives
15 to 84 of those as inputs, from Tm4, Tm2 and Tm20, 3 to 18% of its input synapses. Their
synapse-weighted centroid is the cell's receptive-field centre in columns and their weighted
spread is its width; `build_graph.py` writes both to `neurons.parquet` (`rf_x`, `rf_y`,
`rf_sd`) for the 95,929 neurons with a hex-assigned input. The two hex axes sit at 120
degrees: in the plane x = hex1 - hex2 / 2, y = hex2 * sqrt(3) / 2 each eye is round (aspect
1.15) where the 60-degree reading stretches it 3.3 to 1, and neighbouring columns are one
unit apart. Measured 2026-09-13 in that plane:

| type, side | cells | hex-assigned inputs per cell, median | RF sd in columns, median and range | nearest-neighbour centre distance, median |
|---|---|---|---|---|
| LC4 R | 55 | 84 | 2.6, 2.2 to 4.7 | 2.8 |
| LC4 L | 71 | 30 | 2.4, 1.9 to 4.2 | 2.2 |
| LPLC2 R | 91 | 33 | 1.8, 1.2 to 2.9 | 2.1 |
| LPLC2 L | 94 | 15 | 1.5, 1.0 to 2.6 | 2.1 |

`rf_sd` is the radial RMS distance of the inputs from the centroid, `sqrt(2)` times the
per-axis sigma of an isotropic Gaussian, and `encoders.recruitment` uses it as the Gaussian's
sigma, so the weighting is broader than moment matching. The hex-assigned inputs are 3 to 18%
of a cell's synapses, so the centroid is a proxy for the receptive-field centre and the spread
a proxy for its width.

The centres span the whole eye, 892 columns per side. A loom at one point recruits the cells
whose centres sit within a few columns of it: at the right population's centroid, under a
Gaussian weight at each cell's own width, 4.0 effective LC4 cells (18 above 1%) and 3.2
effective LPLC2 cells (16 above 1%), not the 311-cell population (`python -m learn2fly.vision.encoders`).
That recruitment needs no degrees-per-column constant because centres, widths and distances
are all in columns. Synapses onto the ipsilateral GF: LC4 R 2,580, 21 to 86 per cell; LPLC2 R
2,220, 1 to 64 per cell. Nothing crosses to the other GF.

## Sources

Ache 2019 Curr Biol 29:1073, https://doi.org/10.1016/j.cub.2019.01.079, CC BY; cell.com
blocks fetchers (TRAPS.md). von Reyn 2017 Neuron 94:1190, paywalled; its supplement Table S1
carries the same constants. Klapoetke 2017 Nature 551:237, PMC7457385. von Reyn 2014 Nat
Neurosci 17:962, paywalled, figure legends open. Jang 2023 J Exp Biol 226:jeb244790,
PMC10263144. Dombrovski 2023 Nature 613:534, PMC9849133: LC4 receptive fields about 40
degrees, no anterior-posterior gradient onto the GF. Moreno-Sanchez 2024 eLife 99277: GF
unitary EPSP 0.045 to 0.061 mV and linear below about 100 co-active synapses, both in a
passive compartment model at a 0.27 nS literature conductance, not recorded. No paper reports a
spike rate for LC4 or LPLC2. All their physiology is calcium imaging.

## Implemented inverse and input identity

`Loom(r_v_ms, start_deg, end_deg, t0_ms)` exposes `size_deg`, `velocity_deg_s`, `t_at` and
`t_end`. Velocity is zero outside expansion. `components` returns weighted GF voltage.
`rates(loom, p)` deconvolves through `GF_TAU_M` and the candidate's synaptic decay,
clips negative rates and divides by `ONTO_GF` times the per-synapse linear drive.
`DELAY_MS` is 19 ms for LC4 and 0 for LPLC2, minus synaptic delay and a one-ms EPSP lag.

`ONTO_GF` is pinned on real wiring. Nulls keep the anatomical receptive fields, recruited
cells and input rates. `stimuli` places recruitment weights in `Stimulus.scale`.
`direct_drive_mv` includes delay and the complete post-stimulus convolution tail.
It uses mean depression, conductance, resistance and driving force at rest. It excludes
threshold and recurrent effects. Modulatory senders add no direct voltage.
The historical tail/delay repair changed the LC4 peak by 0.9%.

`residual` and `RESIDUAL` report reconstruction by this clipped inverse.
Clipping an unconstrained inverse is not nonnegative least squares.
These values are not proven lower bounds over every nonnegative input.
`python -m learn2fly.vision.encoders` checks `ONTO_GF` and `RESIDUAL` and exits nonzero on drift.
GF spike count never calibrates the encoder. Candidate-dependent inverse rates remain
conditional input estimates rather than an independently identified physiological encoder.

## Alternative recruitment hypothesis

The current recruitment function has no time or `Loom` argument. It cannot follow an edge
across receptive fields. A proposed LC4 alternative uses anatomical weights `a_ij` over
mapped columns and newly darkened pixels:

`r_i(t) proportional to sum_j a_ij * max(I_j(t-dt)-I_j(t), 0) / dt`.

This is an untested OFF-edge model. Edge speed already enters the changing image.
Multiplying by angular velocity again would need a separate justification.
LPLC2's centre-sensitive recruitment remains a separate question.

A 90-degree disc has a 45-degree radius. Column-to-angle registration is required to place
its edge. Neither the anatomical centroid nor its RF proxy has been registered to the
experiment's 50-degree azimuth and 11-degree elevation.
Low inferred LC4 rates alone do not prove small recruitment: amplitude calibration trades
rate against effective recruited cell count.

## Escape probability

The 21 to 37% figure is the fraction of takeoffs using short mode, not jumps per loom.
For a matched GF-spiking assay, count valid-spike trials separately from stray spikes.
Zero successes in six trials has a one-sided 95% upper probability bound about 0.393.
A true probability 0.21 gives zero of six with probability 24.3%. At 0.37 it gives 6.3%.
Six stimulus seeds cannot establish silence or reproduce animal-state variability.
Ache's subthreshold analysis excludes trials containing GF action potentials.
It cannot identify escape probability.

## Registration sensitivity

The erroneous 60-degree hex interpretation inflated inferred RF widths and centre distances
about 25%. The 120-degree transform is an anatomical correction.
The remaining radial-RMS versus Gaussian-sigma mismatch is a separate modeling choice.

## Electrical paths and omitted inputs

The source hemibrain analysis counted 3,808 LC4/LPLC2 chemical contacts, 98% of GF optic-lobe
input. That is a different connectome from MaleCNS's gate counts.
The cited work did not establish an electrical LC4/LPLC2-to-GF component.
GF's outputs to TTMn and PSI have electrical transmission, Allen 2006 and Phelan 2008.
A chemical-only graph therefore cannot validate the escape path from motor-neuron firing alone.

Electrical auditory/GFC inputs are separate from the LC4/LPLC2 chemical input:
[Pezier 2016](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0152211)
and [Kennedy 2018](https://www.eneuro.org/content/5/6/ENEURO.0346-18.2018).
The chemical adjacency used here does not supply their gap-junction conductances.

Mu 2014's tested protocol reported no spike at 600 pA and one at 640 pA.
[Augustin 2025](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3003553)
reports GF following trains to 180 Hz. These motivate separating intrinsic excitability
from termination of visual drive; a long refractory period is not an identified explanation
for one spike per loom. Mu source: [J Exp Biol 217:2121](https://journals.biologists.com/jeb/article/217/12/2121/12086).
