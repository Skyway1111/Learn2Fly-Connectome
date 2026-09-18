# Kazama and Wilson 2008 Fig 8C, digitized

[PN measurement](pn-measurement.md#what-would-identify-an-active-mechanism) named Fig 8C's
current steps the first data to digitize for the PN's spike generator. This record holds the
read and what it identifies. Every number is an observation read from the figure unless labelled.

Run: `python -m learn2fly.build.build_kazama`, `data/kazama-step12-fig8c.log`, bundle `kazama-step12-fig8c`.
Spike times: `data/kazama-2008/raster.parquet`, columns `panel`, `trial` and `t_ms`. Summary
rows: `data/kazama-2008/resting.parquet`, observables that start with `current step` and `odour`.
Source: Elsevier's 2,075 px figure, `data/papers/kazama-wilson-2008/gr8_lrg.jpg`
([acquisition](../data/acquisition.md)). One pixel is 0.93 ms.

## Fig 8C is a raster and not an f-I curve

The panel shows five trials of one PN under one 500 ms somatic current step. The paper states
neither the current nor the glomerulus. The panel has no current axis, so it fixes no rheobase
and no gain. The text's 104.2% final over initial rate is a mean over eight cells, and the
figure shows one of them.

The paper does not state whether the antennae were intact for this panel. The methods sever the
antennal nerves just before the recording for the stimulation experiments, and Figs 8A and 8B
need intact antennae. The raster's silence outside the step does not settle it: Fig 8B's
PN, with intact antennae, is equally silent in the 250 ms before the odour.

The antennal state matters little at this rate. The intervals' spread about the five trials'
shared profile is 0.059 of the mean interval, 0.6 ms, and the pixel grid alone gives 0.4 ms.
Input noise therefore adds at most about 5% interval jitter at 104 Hz. The mean current sets
the read, with or without ORN input.

## The read

| Observable, mean +- SEM over 5 trials | Current step, 8C | Odour, 8B's PN row |
|---|---:|---:|
| Spikes per trial | 50.0 +- 0.5 | 32.4 +- 1.2 |
| Mean rate over the train, Hz | 104.3 +- 1.1 | 109.2 +- 1.4 |
| First-spike latency, ms | 19.1 +- 0.1 | 145.7 +- 2.2 |
| Latency over the mean of the first 3 intervals | 2.08 +- 0.04 | not meaningful |
| Rate over the last 10 intervals over the first 10 | 1.228 +- 0.027 | 0.325 +- 0.022 |
| Interval CV about the trial mean | 0.059 +- 0.002 | not meaningful |

Fig 8B's odour row is the reader's positive control: the same read sees its decline to 0.33.
The builder's gate checks the step's rate above the text's 100 spikes/s, no decline across the
step, and the odour row's decline. The overlay `data/kazama-2008/digitized.png` marks every
read spike above its tick.

The step's intervals are not flat. In all five trials the first three intervals read 8 to 9 ms,
the intervals lengthen to 11 to 12 ms by 100 ms, and then shorten to 8.5 ms by the step's end.
Spikes per 100 ms read 8, 9, 10, 11 and 12. This one cell speeds up 23%, where the eight-cell
mean is 4.2%.

Read by eye from Fig 9A's dotted line on `gr9_lrg.jpg`, not by the builder: the mean maximum
rate a PN sustains over a 500 ms step is about 165 spikes/s, n 8. Olsen's R_max is 165 Hz.

## What it identifies

1. **No slow adaptation**, which pn-measurement.md already cited from the text. The read adds
   that the example cell accelerates.
2. **The latency over the first intervals, 2.08, needs no current value.** A point
   integrate-and-fire cell that resets to its rest reads below 1 at any current: its latency is
   the interval less the refractory time, 0.76 at 9.2 ms and `reflexes.PARAMS`' 2.2 ms. A ratio
   of 2 needs a first charge much longer than a recharge. Two candidates are a reset that leaves
   the SIZ near threshold, and the cable load of the star in `pn.reduce`, whose slowest decay is
   16.4 ms. Hypothesis, untested.
3. **A generator must sustain 104 Hz regularly, and 165 Hz on average at most.** No row of
   pn-measurement.md tests a generator above 57 Hz, its read under 45 pA.
4. **Nothing about rheobase or gain.** The f-I curve with the antennae removed stays the
   discriminating data, and this paper does not hold it.

## Both open experiments ran in step 12

[Traces and generator](traces-and-generator.md#the-generator-rows) holds them. `python -m learn2fly.olfaction.generator` solves
the step's current on the star per generator: the latency ratio reads 0.77 to 1.16 against 2.08
and no generator accelerates, so the cable's load is not the first spike's delay. Gouwens Fig
1C is digitized for its three voltages. Its spikes are not countable at 9 ms a pixel.
