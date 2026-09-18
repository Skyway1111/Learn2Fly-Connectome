# Fig 9B's currents and the PN's generator rows, step 12

The two hand-offs step 12 took from [step 11](orn-transmission.md#proposals-and-open-experiments)
and [step 10](pn-measurement.md#what-would-identify-an-active-mechanism). Model results from
`python -m learn2fly.olfaction.traces` and `python -m learn2fly.olfaction.generator`, logs `data/traces-step12.log` and
`data/generator-step12.log`, bundle `lobe-step12`. The
[plan](../../docs/plans/2026-09-17-antennal-lobe.md) holds decisions 7 to 9 and predictions 7 to
9, and [antennal lobe](antennal-lobe.md#predictions-against-outcomes) scores them. Nothing here
enters `lif`.

## The synapse above 20 Hz, on Fig 9B's traces

Observation, `build_trains.fig9b`: four averaged VM2 currents after 7 Hz for 4 s, read by
colour. The peaks are 6.8, 9.6, 11.9 and 11.8 pA at 20, 50, 100 and 200 Hz. The mean current
over 300 to 500 ms is 4.53, 4.50, 3.59 and 2.41 pA: it falls with the rate above 50 Hz. At 50 Hz
the ripple is gone by about 150 ms, by eye, while 4.5 pA flows. That is 90 pA ms a spike, about
half of a rested event's 162, Fig 8D's 8.62 pA at Fig 2A's 18.8 ms, read across cells. The
traces' charges land on Fig 9D. On Fig 9C, 20 and 50 Hz read 0.30 and 0.78 against 0.20 and
0.66, outside the plan's bar. The panel averages each cell's ratio and the traces are averaged
first, a hypothesis for the gap.

`traces.py` fits each form on the 20 and 100 Hz traces by least squares in pA, 16 starts, with
the rise bounded under 3 ms and the latency under 5. K frees only the amplitude, the latency
and the rise. F1 adds a release resource and a desensitization of the fast component. F2 adds
a ceiling on the slow current. T3 is not in the plan: it frees the slow component's resource,
weight, decay and a facilitation, and the traces selected it.

| Form | rms, pA, at 20, 100, then 50 and 200 Hz held out | Plateau at 20, 50, 100, 200 Hz |
|---|---|---|
| Recorded | | 4.53, 4.50, 3.59, 2.41 |
| K | 2.47, 0.85, 2.04, 1.58 | 2.45, 3.07, 3.21, 3.17 |
| F1 | 1.98, 1.02, 1.52, 2.13 | 2.55, 3.48, 3.62, 3.54 |
| F2 | 1.62, 1.05, 1.35, 1.49 | 3.36, 4.09, 4.11, 4.06 |
| T3 | 1.40, 0.89, 1.08, 1.38 | 3.53, 3.68, 3.61, 3.60 |

| Held-out set, share of rows inside 2 SEM and the mean residual in SEM | K | F1 | F2 | T3 |
|---|---|---|---|---|
| Fig 8F 15 Hz | 1.00, -1.29, miss | 0.86, -0.99, holds | 0.00, -3.80, miss | 0.14, -3.78, miss |
| Fig 8F 50 Hz | 0.25, +3.47, miss | 0.38, +3.02, miss | 0.54, +2.05, miss | 0.58, +1.64, miss |
| Fig 9C at the rates no trace fitted | 0.40, +3.66, miss | 0.40, +3.32, miss | 0.00, +4.58, miss | 0.00, +4.07, miss |
| Fig 9D at the rates no trace fitted | 0.60, +0.26, miss | 0.40, -0.36, miss | 0.60, +1.00, miss | 0.40, +1.47, miss |
| Nagel's curare remainders | 0.50, -3.44, miss | 0.50, -3.46, miss | 0.00, -6.00, miss | 0.00, +8.93, miss |
| Fig 2A's rested charge over peak | holds | holds | holds | +29.9, miss |

- **No form fits its own development traces.** The residual is 0.9 to 2.5 pA on currents of 2.4
  to 4.5 pA. Every fitted plateau rises or stays flat with the rate. The recorded one falls from
  4.5 pA at 50 Hz to 2.4 at 200 Hz, and a release resource's steady output cannot fall with its
  rate.
- **`lif`'s synapse is ten times too small for the plateau.** At Fig 8D's rested 8.62 pA with
  nothing fitted it carries 0.45 pA at 50 Hz, 0.35 of it slow, against 4.50. The fits reach
  3 pA only by a rested amplitude of 51 to 341 pA. T3 closes the gap with a 309 ms slow decay
  at 0.47 of the fast amplitude, and then a single rested EPSC carries 30 SEM too much charge
  against Fig 2A. The sustained current has to grow during a train and be absent from one
  rested event.
- **Hypothesis.** The slow current builds with activity and its receptors desensitize, or the
  nerve fails to follow 200 Hz. Neither is tested. The constraint stands for any future form:
  hold the four plateaus, Fig 2A's 18.8 ms and the vanishing 50 Hz ripple together.
- The rise sits at its 3 ms bound in every fit, so the bound is active and the kernel is not
  the recorded EPSC's.

## The generator rows

**Fig 8C's step.** The current is solved to the recorded 104 Hz on the star, whole-cell.

| Read | Recorded | Every generator, both distances, antennae removed | Antennae intact |
|---|---|---|---|
| Current, pA | unstated | 59 to 164 | 81 to 178 |
| First-spike latency, ms | 19.1 +- 0.1 | 7.3 to 10.0 | 9.7 to 10.9 |
| Latency over the first three intervals | 2.08 +- 0.04 | 0.77 to 1.06 | 1.02 to 1.16 |
| Last over first rate | 1.23 +- 0.03 | 1.00 | 1.00 |

The cable's load lifts the ratio from a point cell's 0.76 to about 1.1 and no further. A
recorded first spike takes two intervals. No generator here delays it, and none accelerates.

**Persistent sodium is not identified.** A Boltzmann conductance at the SIZ on the DC star,
fitted on the TTX-sensitive 3.5 +- 0.8 mV shift and Fig 1C's three voltages at +- 5.2 mV:

| Arm | Shift, mV | Voltages at 0, -20, -40 pA | chi-square |
|---|---|---|---|
| Recorded | 3.5 | -46.9, -65.7, -82.0 | |
| Passive | 0.00 | -55.9, -62.7, -69.4 | 28.3 |
| Fitted: 0.76 nS, half-activation -57.7 mV, slope 0.90 mV | 3.69 | -46.9, -66.2, -73.0 | 3.03 |

Inside chi-square plus one the conductance spans 0.45 to 1.28 nS, 2.8-fold. The slope spans
its 0.5 mV floor to 3.6 mV, open at the grid's upper edge. Only the half-activation closes,
-57.7 to -50.2 mV. It is a place and not a scale, so the plan's factor of two is read as 10 mV.
The fit is a switch near -58 mV. It cannot reach -82.0 mV, because the model's loaded cell is
2.6 times stiffer than the recorded one below any activation. The datum that would identify
it is a current-voltage curve with the antennae removed. It stays out, and the held-out rows
stay unopened.
