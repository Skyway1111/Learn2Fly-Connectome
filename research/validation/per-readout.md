# Bitter and Ir94e as PER fractions

Matthew chose to replace `gate.bitter_margin`'s underived 0.5 with a target from Shiu 2024's
behaviour. This is the observation model for that, step 24.

## The measurement

Observation: Shiu 2024 Supp Table 9A (`data/shiu-2024/supp_tables.xlsx`) gives flies extending the
proboscis over flies tested. Methods, "Ir94e and Gr66a optogenetic activation": flies "were water
satiated, then presented with either 50 mM sucrose or 1 M sucrose three times to the proboscis,
and the number of flies that extended at least once was recorded". Light timing, light duration
and the interval between presentations are not stated.

| Sucrose | Line | Light off | Light on |
|---|---|---:|---:|
| 50 mM | Gr66a > Chrimson (bitter) | 26/30 | 3/30 |
| 1 M | Gr66a > Chrimson | 30/30 | 5/30 |
| 50 mM | Ir94e > Chrimson | 24/26 | 3/26 |
| 1 M | Ir94e > Chrimson | 25/26 | 20/26 |

The endpoint is per fly over three presentations, not one response window. Under independent
presentations, 5/30 is about 0.06 per presentation, and independence is itself unestablished.

## The observation model (assumptions declared)

`per.py` was an ad hoc script; `per-protocol.log` is its record.
- **One seed is one simulated individual**, a stochastic trajectory of one connectome. Flies also
  differ in anatomy, state and expression.
- **The protocol:** three presentations in one continuing session, the state kept between them.
  - Each presentation is the gate's 1000 ms trial: stimulus 200 to 800 ms, read 250 to 800 ms.
  - An interval of 2 s follows each, with 5 s as the sensitivity check.
  - The light is on during each stimulus.
- **The mapping:** 1 M sucrose is LB3 at 100 Hz and 50 mM is LB3 at 20 Hz; Gr66a activation is LB1
  at 100 Hz, and Ir94e activation is LB1e driven at 100 Hz.
- **The readout:** a presentation counts as PER when MN9's mean rate over the read window reaches
  θ, and the individual counts if any presentation does. θ is an assumption and is scanned.

## The identity's predictions

The relay-40 identity, seeds 78 to 95, fraction of individuals with PER:

| θ Hz | 1 M | 1 M + bitter | 50 mM | 50 mM + bitter | 1 M + Ir94e | 50 mM + Ir94e |
|---:|---:|---:|---:|---:|---:|---:|
| fly | 1.00 | 0.17 | 0.87 | 0.10 | 0.77 | 0.12 |
| 3 | 1.0 | 1.00 | 1.00 | 0 | 1.0 | 0.89 |
| 5 | 1.0 | 1.00 | 1.00 | 0 | 1.0 | 0 |
| 7.5 | 1.0 | 0.22 | 1.00 | 0 | 1.0 | 0 |
| 10 | 1.0 | 0.06 | 1.00 | 0 | 1.0 | 0 |
| 15 | 1.0 | 0 | 0.22 | 0 | 1.0 | 0 |

At a 5 s interval the table barely moves: 50 mM + Ir94e is 0.17 at 5 Hz, and 50 mM is 0.94 at
10 Hz.
- **What θ is constrained by:** the sugar controls admit θ up to about 12 Hz, and Ir94e at 50 mM
  needs θ of at least 5.
- **Bitter at 1 M is not identified.** Over that range its fraction falls from 1.0 at 5 Hz to
  0.06 at 10 Hz, and it matches the fly near 7.5 to 10 Hz. Per presentation, MN9 under 1 M with
  bitter runs 2.7 to 10 Hz, mean 5 to 7: the suppressed response sits at the readout's edge.
- **Ir94e at 1 M disagrees at every θ:** MN9 goes from 18.5 to 16 to 17 Hz, against the fly's
  drop from 25/26 to 20/26.

Identifying the bitter row needs an independent MN9-to-extension mapping. Until one is found, the
row stays reported and `gate.bitter_margin` keeps its verdict.
