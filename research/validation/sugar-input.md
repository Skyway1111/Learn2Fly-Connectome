# The sugar input in biological units

A literature-informed sensitivity analysis of the sugar input, not a unique conversion from
sucrose concentration to commanded rate (Astra's ordering: source the boundary before adding a
state mechanism; Astra's corrections). Values are read by eye from the published figures, about ±5
spikes/s, not digitized into an asset. L-type labellar sensilla; genotypes as labelled.

| Sucrose | Tip, wild type +TCC (Dweck and Carlson 2023 Fig 4F, G; 0 to 500 ms) | Base, *ppk28*, no water response (Fig 4G; 0 to 500 ms) | Base, wild type, water response included (Fig 4F; 0 to 500 ms) | Jiao et al. 2007 (tip; 200 to 700 ms) |
|---|---|---|---|---|
| 3 mM | about 3 | about 48 | about 85 | |
| 10 mM | about 30 | about 85 | about 98 | threshold at or below 10 mM |
| 30 mM | about 47 | about 92 | about 120 | |
| 100 mM | about 90 | about 115 | about 138 | at least 60 (Fig 1d); 85.8 ± 8.5, n = 9 (Fig 5c) |

- **Windows differ.** Dweck and Carlson count from onset and include the phasic response; Jiao
  counts 200 to 700 ms. 50 mM is interpolated, giving roughly 55 to 100 spikes/s across methods
  from 0 to 500 ms. 100 mM gives roughly 85 to 140; the upper end is wild-type base recording with
  the water response, Fig 4F.
- **Method dependence is large.** By tip recording 20 Hz sits near 5 to 10 mM; by base recording
  in *ppk28* it sits below 3 mM. No single concentration corresponds to 20 Hz.
- **Time course** (Jiao): "a high rate of initial firing, followed by a quick decay in firing rate
  over the course of 100 ms; the rate then showed a sustained period of firing that decreased in
  rate only gradually". The model's constant command omits the onset.
- **Preparations:** Jiao recorded males, 5 to 10 days old; Dweck and Carlson mated females, 5 to
  7 days old. Neither states feeding state for these recordings.
- **Population caveat:** one rate commanded on every modelled sugar receptor assumes uniform
  recruitment and exposure. L-sensillum rates may not hold for I- and S-type sugar neurons, and
  studies that keep sensilla by sugar responsiveness (for example Chen and Amrein 2013) bias rates
  upward.
- **Reading:** silence at the contract's 20 Hz command is not established as a failure to respond
  to a biological sucrose stimulus (`gate.weak_mn9` is unsourced). The required row's 100 Hz
  command lies inside the 50 mM bracket: its mapping was undocumented and remains uncertain, not
  shown wrong.

Sources: [Dweck and Carlson 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10656072),
[Jiao et al. 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC2096712/),
[Chen and Amrein 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3710667/).

**The light audit** (`sourced-input-panel.log`, part 1; the frozen baseline, seeds 87 to 104; one
type lit at a time, neutral against +4 mV on that type). The lit cells' own rate in Hz per cell /
MN9 spikes:

| nS | G2N-1 | Clavicle |
|---:|---|---|
| 0.1 | 11/0 → 34/0 | 0/0 → 0/0 |
| 0.25 | 73/0 → 81/0 | 21/0 → 38/0 |
| 0.5 | 130/0 → 136/0 | 82/0 → 89/0 |
| 1 | 205/0 → 208/0 | 145/17.5 → 151/18.3 |
| 2 | 283/15 → 285/15 | 229/55 → 233/53 |

- The +4 mV shift changes the lit cells' own firing: G2N-1 triples at weak light.
- **The change is lost downstream.** G2N-1 alone reaches MN9 only near 280 Hz. Activating G2N-1
  alone elicits extension in the fly, though its Chrimson-driven rates are unrecorded.
- **Reading:** a high modelled recruitment threshold worth explaining, not proof that the pathway
  is biologically too weak. The earlier "inert" central excitability was a restricted test, not
  an exclusion.

**The required panel across the literature-informed input range** (part 2; the frozen baseline; seeds called of 18;
* required by the fly at 50 mM).

| Commanded rate | Clavicle* | FMIn* | G2N-1* | Rattle* | Usnea* | Zorro* | Bract | Phantom | Roundup | DNge080 |
|---|---|---|---|---|---|---|---|---|---|---|
| 55 Hz | 18 | 15 | 17 | 3 | 0 | 1 | 0 | 0 | 18 | 16 |
| 75 Hz | 18 | 2 | 15 | 0 | 0 | 0 | 0 | 0 | 18 | 17 |
| 100 Hz | 17 | 5 | 8 | 0 | 0 | 0 | 0 | 0 | 18 | 18 |
| 140 Hz | 11 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 17 | 18 |

- A phasic onset (twice the rate for 100 ms) changes little.
- **At 55 Hz** the baseline calls three of the six required types and two of the three
  non-required, a balanced accuracy near 0.58. That is not comparable with the 0.417 measured at
  100 Hz under the contract's protocol, since the protocol differs too. Necessity falls as input
  rises, the fly's direction.
- **Strong input, inverted.** The fly requires Rattle and Usnea at 100 mM. At 100 to 140 Hz the
  model requires neither, Usnea being net suppressive, and keeps Clavicle.
- **Required at every input:** Roundup, which the fly does not require, and DNge080.

**G2N-1's activation threshold, localized** (`g2n1-threshold-map.log`; the frozen baseline, seeds 87
to 104; Astra's transmission map).

| Condition | G2N-1 Hz | GNG041 Hz | DNge080 / GNG108 Hz | Excitatory premotors Hz | MN9 spikes | MN9 R ge / R gi |
|---|---:|---:|---|---:|---:|---|
| G2N-1 light 1 nS | 205 | 106 | 0 / 0 | 0.1 | 0 | 0.002 / 0.015 |
| G2N-1 light 2 nS | 283 | 142 | 21.5 / 4 | 3.8 | 15 | 0.156 / 0.047 |
| Clavicle light 1.5 nS (Clavicle 194 Hz) | 0 | 118 | 36 / 29 | 11.8 | 38 | 0.595 / 0.267 |
| G2N-1 driven, 205 Hz | 206 | 103 | 7 / 2 | 1.2 | 5 | 0.048 / 0.029 |
| sugar 20 Hz alone | 27 | 25 | 0 / 0 | 0.3 | 0 | 0.008 / 0.010 |
| G2N-1 driven, 205 Hz, with sugar 20 Hz | 206 | 134 | 34 / 24 | 10.5 | 33 | 0.463 / 0.196 |

The blank is silent, and MN9 falls silent by 800 to 1000 ms in every condition.
- **The first stage that changes sharply** is G2N-1's direct premotor targets: DNge080 (140
  synapses) and GNG108, Roundup (114). They stay silent at 205 Hz and fire at 283.
- **Not direct inhibition from GNG041.** G2N-1 recruits it hard (106 Hz), but GNG041 sends DNge080
  and GNG108 two synapses each. Its other outputs may still affect recruitment.
- **Distance and share.** Neither cell has a recorded threshold (`lif.FAMILIES`), so each starts from
  the generic 20 mV above rest (`THRESHOLD_ABOVE_REST`):
  - DNge080's 24.5 mV is 20 + 11.11 − 5.11 (descending offset after the scoped relief) − 1.5 (SEZ
    threshold);
  - GNG108's 13.3 is 20 − 5.16 (central drive) − 1.5.

  Both are assumptions and fitted offsets, not measurements. G2N-1 is about 3.6% of DNge080's
  excitatory synapses and 2% of GNG108's. Their inhibitory synapse counts are similar, which says
  nothing about balanced current, since the driving forces differ.
- **Convergence.** A 20 Hz sugar background, silent on MN9 by itself, raises prescribed G2N-1's
  5 MN9 spikes to 33, with broad premotor recruitment. Convergent input greatly enhances
  transmission. It is not strictly necessary under this protocol, and the matched spike train is
  checked below.
- Clavicle recruits the premotors through a concentrated intermediary (GNG585), with 17 direct
  premotor synapses against G2N-1's 298.
- Prescribed Poisson spikes at 205 Hz reach MN9 a little (5 spikes) where light-driven firing at the
  same mean rate does not. The trains also differ in minimum interval, synchrony and history, so
  irregularity is not isolated.

**What the background supplies, and a local depolarization** (`g2n1-target-depolarization.log`;
Astra's design; seeds 87 to 104).
- **Matched train:** G2N-1's prescribed 205 Hz train is identical with and without the sugar
  background on 15 of 18 seeds (226.4 against 226.6 spikes).
- **At the targets** (mean driving-force currents, nS × mV; 250 to 800 ms):

  | Target | G2N-1 alone, excitatory / inhibitory | G2N-1 with sugar 20 Hz |
  |---|---|---|
  | DNge080 (2 cells) | +18 to +23 / −0.1 | +40 to +44 / −3 |
  | GNG108 (2 cells) | +13 to +14 / −0.1 | +30 to +37 / −3 |

  With G2N-1 alone the targets receive almost no inhibition. The background roughly doubles their
  excitation; it does not withdraw inhibition.
- **A local depolarization does not rescue.** Under the failing light the targets' 99th-percentile
  voltage sits 2.25 mV (DNge080) and 3.52 mV (GNG108) below threshold. Depolarizing either by 0.5
  or 1.0 times that distance, the rule fixed before reading, brings the target to 0 to 1.1 Hz and MN9
  to at most 0.9 spikes. Blanks stay silent, and Roundup's and DNge080's ratios at 55 Hz sugar are
  unchanged (0.33 to 0.36, 0.61 to 0.67).
- **Reading:** the background supplies substantially more excitation at the targets and increases
  recruitment. This compares two operating conditions; it does not measure the minimum current
  needed. The tested offsets, which shift the leak's rest, do not rescue, which rules out those
  interventions, not local excitability generally (Astra). What the fly adds remains open: stronger
  or broader G2N-1 activation under Chrimson, concurrent drive, or premotors nearer threshold.

**What the offset delivered, and the matched seeds** (`g2n1-depol-checks.log`; Astra's checks).
- **The offset is a shift of the leak's rest, and conductance input attenuates it.**

  | Target, failing light | Median v to threshold | 99th percentile to threshold |
  |---|---:|---:|
  | DNge080, no offset | 4.23 mV | 2.25 mV |
  | DNge080, rest +2.25 mV | 3.22 | 0.63 |
  | GNG108, no offset | 4.20 | 3.52 |
  | GNG108, rest +3.52 mV | 2.18 | 1.44 |

  The tested offsets never brought the 99th percentile to threshold (realized 1.6 and 2.1 mV), so
  the negative is weaker than it read: it covers rest shifts of that size, delivered through a
  conductance-loaded membrane.
- **The three unmatched trains** each carry one or two extra G2N-1 spikes with the background,
  intrinsic spikes that `driven=True` permits, not a different random draw.
- **On the 15 exactly matched seeds:** MN9 goes from 4.9 to 32.5 spikes. Excitatory current goes
  from 20.6 to 42.2 nS × mV at DNge080 and from 13.5 to 33.3 at GNG108.

**The premotor physiology search** (time-boxed, 2026-11-04; Astra's priority). Three searches for
the resting potential, spike threshold or input resistance of SEZ feeding premotor or proboscis motor
neurons found no recordings of these types or of justified homologues.
- DNge080's and GNG108's operating points stay uncertain model parameters: the generic 20 mV gap
  plus fitted offsets.
- **Related leads:** in vivo whole-cell recordings of insulin-producing and DH44 neurons across
  feeding states (eLife reviewed preprint 98514). Those cells latch in the uncompensated baseline,
  so they may constrain that state later. A split-GAL4 collection covers 138 SEZ cell types
  (Sterne et al. 2021), which is anatomical but gives genetic access.
