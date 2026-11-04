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
