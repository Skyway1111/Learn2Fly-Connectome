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
