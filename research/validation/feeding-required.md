# The required circuit

Why the feeding identity misses five of Shiu, Sterne 2022's required sugar types, after
[the GNG117 pair](feeding-pair.md) and its failed confirmation. Logs are in `data/solver/`. Every
seed here is a development seed; reserved seeds are listed in the [contract](contract.md#verdicts).
The model is the frozen `feeding-pair` identity, seeds 87 to 104, sugar at 100 Hz.

**The output-branch factorial** (`branch-factorial.log`; Astra's design). Each source's output edges
are cut by recipient class (`Connectome.scaled(source, class, 0)`), the source and network live.
A recipient's class is the sign of its routed fast output in the resolved model; default-signed
cells (no consensus or FlyWire transmitter) are kept apart as ambiguous. The table gives MN9's sugar
spikes over 250 to 800 ms, both cells, against 21.4 intact; mean change over 18 seeds, SE about
0.5.

| Source (fly) | Excitatory recipients cut | Inhibitory cut | Silenced | Interaction |
|---|---:|---:|---:|---:|
| Clavicle (required; model right) | −12.6 | +3.0 | −8.6 | +1.1 |
| Rattle (required; model wrong) | +1.4 | +0.7 | +2.5 | +0.3 |
| Zorro (required; wrong) | +1.3 | −0.3 | +2.0 | +0.9 |
| FMIn (required; wrong) | +0.1 | −0.1 | −0.4 | −0.4 |
| G2N-1 (required; wrong) | −0.6 | +0.4 | +0.3 | +0.6 |

- No blank fired and no arm saturated MN9 (maximum 27).
- No interaction is detected at this resolution (each within about 1.5 SE).
- **Clavicle's** effect is excitatory and sits in one recipient type: cutting it onto GNG585 alone
  costs 8.2 spikes.
- **Rattle's and Zorro's** excitatory branches suppress MN9. Cutting either onto GNG029 alone gives
  +1.9, about the whole branch's effect; in a recurrent network that does not make GNG029 the only
  route.
- **FMIn and G2N-1** reach MN9 with almost no effect either way, at 114 and 152 Hz under the SEZ
  depression (resource 5 to 7%, [the latch-free model](feeding-latchfree.md)).
- The missed positives therefore have at least two causes, not one shared GNG130 explanation.

**Where recruitment may fail** (sugar rates over 250 to 800 ms; gap is v_th − v_rest, the resting
distance, not the voltage reached under sugar; projections in
synapses onto MN9's excitatory and inhibitory premotors, cells with 20 or more onto MN9):

| Recipient | Fed by | Hz | Gap mV | Onto excitatory / inhibitory premotors |
|---|---|---|---:|---|
| GNG585 | Clavicle | 30 to 57 | 13.3 | +1215 / +64 |
| GNG143 | Rattle, FMIn | 1.5 to 4.6 | 13.3 | +486 / +140 |
| GNG029 | Rattle, Zorro | 0.2 to 0.4 | 13.3 | +77 / +583 |
| DNge173 (Bract) | Rattle | 0 | 29.6 | +368 / +309 |
| DNge023 | Rattle | 0 | 29.6 | +3 / +9 |
| GNG108, GNG120 | GNG585 | 16 to 34 | 0.9 | premotors: +381, +443 onto MN9 |

- Most third-order targets of the second-order sugar types rest 13 mV (central) or 30 mV
  (descending, under the fitted descending threshold of +11.1 mV) below threshold and stay near
  silent; how near sugar brings them is read below. Clavicle, undepressed at 157 Hz with 178 synapses onto GNG585, is the one source that
  clears its gap.
- GNG029 is cholinergic in MaleCNS at 0.946 (type-level confidence over 1,519 predictions), and
  DNge051 and GNG130 are GABAergic at 0.88 and 0.86. A sign error is not a supported explanation
  for Rattle's and Zorro's suppression.
- **Hypothesis:** the required circuit's mismatch is a recruitment failure at the third-order
  layer. The fitted thresholds and the SEZ depression leave one route, Clavicle → GNG585 → GNG108
  and GNG120, able to carry sugar to MN9. Untested; Usnea's peptide hypothesis is separate.
