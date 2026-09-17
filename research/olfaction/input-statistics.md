# PN input statistics and release noise

Reference calculations at revision `895fbe9`, followed by arithmetic and source checks.
These are analytical and single-trace experiments, not reruns of the network.
[Step 11](orn-transmission.md#the-input-model) runs the census with per-type rates, contact
weights, interval history, both components and conditional release, against Kazama 2009's
covariance and event rate.
The [PN cable results](pn-mechanisms.md) retain the actual step-3 outputs.

## Additive shot-noise calculation

For independent Poisson events with identical peak amplitude `a`, define
`q(t) = exp(-t / 21.6 ms) - exp(-t / 9.3 ms)` and `h(t) = q(t) / max_s q(s)`, for nonnegative time.
The raw shape `q` has area 12.3 ms. The normalized shape `h` has unit peak.
Its integrals are `A = integral h = 40.8 ms` and `A2 = integral h^2 = 27.0 ms`.
Campbell's theorem gives `mean = lambda a A` and `variance = lambda a^2 A2`.
Thus `lambda = (mean / SD)^2 A2 / A^2`, with `A2/A^2 = 1/[2(21.6 + 9.3) ms]`.
This ratio is 16.1812 per second.

| Assumed tonic mean, mV | Assumed SD, mV | Inferred identical events/s | Peak per event, mV |
|---|---|---|---|
| 7.2 | 3.4 | 73 | 2.43 |
| 8.0 | 3.4 | 90 | 2.19 |
| 9.0 | 3.4 | 113 | 1.94 |

At a fixed 8 mV mean:

| Events/s | SD, mV |
|---|---|
| 3,100 | 0.578 |
| 2,000 | 0.720 |
| 1,000 | 1.018 |
| 500 | 1.439 |
| 128 | 2.844 |
| 100 | 3.218 |

The earlier attribution of 0.7 mV to 3,100 events/s was arithmetic error.
The 0.72 mV value belongs to 2,000 events/s.
Scaling every identical event changes mean and SD together; it cannot change their ratio.

These identities do not identify the number of biological events uniquely.
The kernel includes conductance-dependent shunting, two excitation time courses,
unequal connection strengths, and release resources dependent on previous spike intervals.
The additive, fixed-amplitude calculation omits those effects.
For unequal independent amplitudes, the relevant rate is
`lambda_eff = (sum lambda_i a_i)^2 / sum lambda_i a_i^2`.
Temporal dependence and correlated excitation and inhibition require covariance terms.
The 3.4 mV voltage SD and the 7.2 to 9.0 mV tonic scale also have different recording provenance.
Their measurement limits are in [PN rest](pn-rest.md).

## DM1 input census

`connectome.load()` at the reviewed graph identifies DM1 lPN rows 159 and 189,
body IDs 10176 and 10208. Subgraph row numbers in `pn.py` differ.
Each incoming graph edge joins one presynaptic neuron to this PN.

| Input | Cell 159 count | Contacts | Cell 189 count | Contacts |
|---|---|---|---|---|
| All input contacts | 478 presynaptic cells | 12,574 | 493 presynaptic cells | 13,177 |
| ORNs | 121 | 6,839 | 106 | 6,851 |
| Cholinergic ALLNs | 55 | 2,399 | 64 | 2,624 |
| GABAergic ALLNs | 33 | 1,287 | 38 | 1,281 |
| Cholinergic ALPNs | 38 | 206 | 36 | 211 |

Median contacts per ORN are 56 and 78. Median contacts per GABAergic LN are 41 and 27.
The ORN population is heterogeneous:

| ORN type | Cell 159 count, contacts | Cell 189 count, contacts |
|---|---|---|
| DM1 | 71, 6,608 | 74, 6,776 |
| DM2 | 16, 54 | 19, 39 |
| DM3 | 1, 1 | 4, 10 |
| DM4 | 29, 121 | 7, 14 |
| VA4 | 1, 49 | 1, 11 |
| VM7d | 2, 2 | 1, 1 |
| DC4 | 1, 4 | 0, 0 |

`data/spontaneous.parquet` gives ORN_DM1 28.44 +- 2.08 Hz, n 5, Dweck and Carlson 2023 Fig 2D.
Applying this rate to every connected ORN incorrectly gives about 3,100 arrivals/s.
Using each type's rate gives 2,544.31 and 2,429.75/s.
The cognate DM1 contributions are 2,019.24 and 2,104.56/s.
Weighting the simplified calculation by contacts gives effective rates 1,821 and 1,960/s.
Also weighting by the static fast-resource mean `1/(1 + U tau lambda_i)` gives 1,876 and 1,980/s.
These calculations do not include interval-dependent resource fluctuations or the slow component.

## Monte Carlo crossing experiment

Every row ran 300 s at dt 0.5 ms and seed 0.
Poisson counts were convolved with the same `h`; levels are above the trace's mean.
All rows have net tonic mean 8 mV. E and I labels below state each component's mean, not event peak.

| Input | SD, mV | Crossings/s at 6 mV | At 8 | At 11 | At 17.8 |
|---|---|---|---|---|---|
| E 2,000/s, mean 8 mV | 0.73 | 0.00 | 0.00 | 0.000 | 0.000 |
| E 500/s, mean 8 mV | 1.45 | 0.01 | 0.00 | 0.000 | 0.000 |
| E 100/s, mean 8 mV | 3.23 | 2.51 | 0.94 | 0.167 | 0.000 |
| E 2,000/s, mean 12 mV; I 300/s, mean -4 mV | 1.43 | 0.00 | 0.00 | 0.000 | 0.000 |
| E 2,000/s, mean 16 mV; I 300/s, mean -8 mV | 2.35 | 0.38 | 0.02 | 0.000 | 0.000 |
| E 2,000/s, mean 20 mV; I 100/s, mean -12 mV | 5.17 | 5.47 | 2.80 | 0.583 | 0.000 |

The table does not establish 1 to 5 Hz at an 11 mV threshold and SD near 3 mV.
That row gives 0.167 upcrossings/s. Even the 5.17 mV SD row gives 0.583/s at 11 mV.
Upcrossings omit spike reset, refractoriness and active membrane dynamics.
The 11 mV conversion is itself unsupported, as [the threshold audit](pn-mechanisms.md) records.

## Binomial terminal release

For `K ~ Binomial(N,p)` vesicles per independent Poisson arrival,
replacing deterministic amplitude `Np` by `K` preserves its mean and changes the voltage SD by
`sqrt(E[K^2]/E[K]^2) = sqrt(1 + (1-p)/(N p))` under the additive model.

| Release probability per site | SD multiplier over N = 30 to 90 sites |
|---|---|
| 0.04 | 1.13 to 1.34 |
| 0.79 x 0.04 = 0.0316 | 1.16 to 1.42 |
| 0.26 | 1.02 to 1.05 |
| 0.79 | 1.0015 to 1.0044 |

An SD doubling requires `p = 1/(3N+1)`, about 0.0037 to 0.011 over this site range.
The statement that the stated terminal model doubles SD is unsupported.
Resource availability, release probability, active zones and postsynaptic anatomical contacts
need an explicit mapping before this calculation becomes a biological prediction.
`lif.py` already varies `x` with random spike history; it is a conditional mean-release model,
not a resource fixed permanently at its population mean.
Independent release at each connection would introduce noise not shared by other target PNs.
One draw shared across all outputs instead introduces perfectly shared release fluctuations.

## Covariance and joint-mechanism constraints

[Kazama and Wilson 2009](https://www.nature.com/articles/nn.2376) identify shared ORN input
as the main source of correlated homotypic PN activity. Heterotypic PNs are weakly correlated.
The paper's DM4 ORNs have irregular, mutually independent spike trains.
Short-term depression driven by those intervals correlates EPSC amplitudes across target PNs.
Fig 5's example correlation is 0.64. Removing direct ORN input greatly reduces fluctuations.
Reciprocal PN connections contribute additional correlation.

These observations constrain global shared-noise proposals but do not uniquely locate missing variance
at terminal release. Intrinsic amplification can remain ORN-dependent.
Cross-PN EPSC covariance is a discriminator for added independent terminal noise.
Independent additive inhibition lowers mean and raises variance; conductance inhibition can also
shunt excitation and shorten integration. Correlated excitation and inhibition can cancel variance.
Stochastic release, postsynaptic inhibition, presynaptic inhibition and active membrane dynamics
are competing or interacting candidates, not an established joint resting-state solution.

## Reproduction record

The original calculations ran outside the repository in
`C:/Users/skywa/AppData/Local/Temp/learn2fly-fable-review/shot_noise.py` and `dm1_inputs.py`.
The independent checks used `C:/Users/skywa/AppData/Local/Temp/learn2fly_fable_pn_checks.py`.
The equations, graph body IDs, data table, seed, duration, sampling interval and amplitudes above
preserve the calculation if those temporary files disappear.
All reported Monte Carlo rows were reproduced; no network benchmark was rerun.
