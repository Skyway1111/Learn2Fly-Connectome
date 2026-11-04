# The sugar input in biological units

What commanded sugar-receptor rate a sucrose concentration supplies (Astra's ordering: source the
boundary before adding a state mechanism). Values are read by eye from the published figures,
about ±5 spikes/s, and are not yet digitized into an asset. L-type labellar sensilla, wild type.

| Sucrose | Tip, +TCC (Dweck & Carlson 2023 Fig 4F, G; 500 ms from onset) | Base, ppk28 with no water response (Fig 4G) | Jiao et al. 2007 (tip; 200 to 700 ms) |
|---|---|---|---|
| 3 mM | about 3 | about 48 | |
| 10 mM | about 30 | about 85 | threshold at or below 10 mM |
| 30 mM | about 47 | about 92 | |
| 100 mM | about 90 | about 115 | at least 60 (Fig 1d); 85.8 ± 8.5, n = 9 (Fig 5c) |

- **The bound:** 50 mM gives about 55 to 100 spikes/s sustained and 100 mM about 85 to 140,
  depending on method. Base recording is more sensitive, and TCC suppresses the water response.
- **Time course** (Jiao): "a high rate of initial firing, followed by a quick decay in firing rate
  over the course of 100 ms; the rate then showed a sustained period of firing that decreased in
  rate only gradually". The model's constant command omits the onset.
- **Preparations:** Jiao recorded males, 5 to 10 days old; Dweck and Carlson mated females, 5 to
  7 days old. Neither states feeding state for these recordings.
- **Population caveat:** one rate commanded on every modelled sugar receptor assumes uniform
  recruitment and exposure. The L-sensillum rates may not hold for I- and S-type sugar neurons.
  Some studies keep sensilla by sugar responsiveness (for example Chen and Amrein 2013), which
  biases rates upward.
- **Reading:** the contract's weak sugar, 20 Hz commanded, corresponds to roughly 5 to 10 mM. The
  required labels' 50 mM sits near 55 to 100 Hz, where the neutral baseline already responds. Its
  silence at 20 Hz fails an engineering bound (`gate.weak_mn9`, unsourced), not an established
  biological response.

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
- **The change is lost downstream.** G2N-1 alone reaches MN9 only near 280 Hz, while in the fly
  activating G2N-1 alone elicits extension.
- **Reading:** the model's G2N-1 → MN9 pathway is near silent short of extreme activation, so the
  earlier "inert" central excitability was a restricted test, not an exclusion.

**The required panel under the sourced inputs** (part 2; the frozen baseline; seeds called of 18;
* required by the fly at 50 mM).

| Commanded (≈ sucrose) | Clavicle* | FMIn* | G2N-1* | Rattle* | Usnea* | Zorro* | Bract | Phantom | Roundup | DNge080 |
|---|---|---|---|---|---|---|---|---|---|---|
| 55 Hz (≈ 50 mM, low) | 18 | 15 | 17 | 3 | 0 | 1 | 0 | 0 | 18 | 16 |
| 75 Hz | 18 | 2 | 15 | 0 | 0 | 0 | 0 | 0 | 18 | 17 |
| 100 Hz (≈ 100 mM) | 17 | 5 | 8 | 0 | 0 | 0 | 0 | 0 | 18 | 18 |
| 140 Hz (≈ 100 mM, high) | 11 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 17 | 18 |

- A phasic onset (twice the rate for 100 ms) changes little.
- **At the 50 mM-equivalent input** the baseline calls three of the six required types and two of
  the three non-required, a balanced accuracy near 0.58, against 0.417 for the frozen identity and
  Shiu's MaleCNS model. Necessity falls as input rises, the fly's direction.
- **The 100 mM pattern is inverted.** The fly requires Rattle and Usnea there; the model requires
  neither, Usnea being net suppressive, and keeps Clavicle.
- **Required at every input:** Roundup, which the fly does not require, and DNge080.
