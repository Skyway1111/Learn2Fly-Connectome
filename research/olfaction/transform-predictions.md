# Committed ORN-to-PN transform predictions, step 9b

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## The Bhandawat 2007 prediction, committed before the figure is digitized

Bhandawat 2007 Fig 6a is withheld: seven glomeruli's PN firing rate against ORN firing
rate. The model's prediction is the PN peak 100 ms rate above its own rest when the
glomerulus's ORNs are forced at 0 to 300 Hz for 500 ms, per mechanism at the physiological
gain and at a quarter of it, as `operating.transform` computes it. The score, fixed now: over
the 56 (glomerulus, ORN rate) points, the Pearson correlation between the predicted and the
digitized PN rate, and the RMS error in Hz; a mechanism passes the withheld check with a
correlation above 0.8 and an RMS error under a third of the digitized range. The prediction
itself: under the fast and the presynaptic route the PN rest is already 120 Hz, so the
increment is small and flat, and under the postsynaptic route the PNs are silent, so the
increment is near zero. Every mechanism is expected to fail this check; the tables are the
record.

**Bhandawat transform under fast at the physiological gain, 0.1767.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 1.7 | 4.2 | 5.8 | 7.5 | 8.3 | 9.2 | 7.5 | 7.5 |
| DM1 | 5.0 | 6.7 | 6.7 | 6.7 | 8.3 | 6.7 | 5.0 | 5.0 |
| DM2 | 7.5 | 15.0 | 19.2 | 20.8 | 21.7 | 20.0 | 21.7 | 21.7 |
| DM3 | 9.2 | 10.0 | 9.2 | 10.0 | 9.2 | 9.2 | 10.8 | 10.8 |
| DM4 | 5.8 | 8.3 | 8.3 | 10.8 | 8.3 | 6.7 | 9.2 | 9.2 |
| VA2 | 18.3 | 46.7 | 60.0 | 66.7 | 66.7 | 65.0 | 55.0 | 55.0 |
| VM2 | 3.3 | 21.1 | 37.8 | 47.8 | 54.4 | 53.3 | 48.9 | 46.7 |

**Bhandawat transform under fast at a quarter of it, 0.0442.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 4.2 | 10.0 | 13.3 | 15.8 | 15.8 | 16.7 | 16.7 | 15.0 |
| DM1 | 1.7 | 5.0 | 6.7 | 11.7 | 11.7 | 10.0 | 8.3 | 10.0 |
| DM2 | 6.7 | 22.5 | 30.8 | 35.8 | 35.0 | 33.3 | 33.3 | 28.3 |
| DM3 | 4.2 | 10.0 | 12.5 | 13.3 | 13.3 | 14.2 | 13.3 | 12.5 |
| DM4 | 3.3 | 5.0 | 7.5 | 5.8 | 6.7 | 8.3 | 7.5 | 7.5 |
| VA2 | 3.3 | 16.7 | 31.7 | 36.7 | 38.3 | 35.0 | 36.7 | 33.3 |
| VM2 | 3.3 | 5.6 | 13.3 | 25.6 | 27.8 | 27.8 | 27.8 | 26.7 |

**Bhandawat transform under postsynaptic at the physiological gain, 0.1767.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VA2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Bhandawat transform under postsynaptic at a quarter of it, 0.0442.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DM4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VA2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| VM2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Bhandawat transform under presynaptic at the physiological gain, 0.1767.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 2.5 | 3.3 | 4.2 | 3.3 | 3.3 | 3.3 | 2.5 | 2.5 |
| DM1 | 10.0 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 | 8.3 |
| DM2 | 8.3 | 6.7 | 8.3 | 10.0 | 6.7 | 7.5 | 8.3 | 9.2 |
| DM3 | 10.0 | 10.0 | 9.2 | 8.3 | 6.7 | 10.8 | 13.3 | 13.3 |
| DM4 | 7.5 | 7.5 | 7.5 | 6.7 | 6.7 | 6.7 | 6.7 | 7.5 |
| VA2 | 10.0 | 6.7 | 6.7 | 10.0 | 11.7 | 5.0 | 6.7 | 6.7 |
| VM2 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 | 4.4 |

**Bhandawat transform under presynaptic at a quarter of it, 0.0442.** PN peak 100 ms rate above its rest, Hz, seed mean.

| glomerulus | ORN 0 Hz | ORN 25 Hz | ORN 50 Hz | ORN 100 Hz | ORN 150 Hz | ORN 200 Hz | ORN 250 Hz | ORN 300 Hz |
|---|---|---|---|---|---|---|---|---|
| DL1 | 8.3 | 7.5 | 5.8 | 6.7 | 6.7 | 7.5 | 6.7 | 5.8 |
| DM1 | 10.0 | 10.0 | 8.3 | 10.0 | 8.3 | 8.3 | 6.7 | 6.7 |
| DM2 | 10.8 | 10.8 | 10.0 | 13.3 | 10.8 | 15.0 | 11.7 | 9.2 |
| DM3 | 5.8 | 4.2 | 6.7 | 5.8 | 5.8 | 5.0 | 6.7 | 5.8 |
| DM4 | 5.8 | 5.0 | 5.8 | 5.0 | 4.2 | 5.0 | 4.2 | 4.2 |
| VA2 | 6.7 | 8.3 | 8.3 | 8.3 | 6.7 | 6.7 | 8.3 | 8.3 |
| VM2 | 4.4 | 3.3 | 3.3 | 3.3 | 4.4 | 3.3 | 3.3 | 3.3 |

## Comparison status

These six committed tables use the original model's baseline-subtracted output and nominal stimulus rate.
The later figure read showed total peak 100 ms rates on both axes and a plotted range ending at 250 Hz.
The scored observation therefore has 49 points, while these predictions retain the original 56-point grid.
The subsequent background and baseline corrections are in [instrument retests](instrument-retests.md).
[Local results](inhibition-local-results.md) retain the digitized curves and original comparison scores.
Improvement on this now-opened dataset is development evidence, even if it was not an optimizer target.
The source figure is `data/papers/bhandawat-2007/nihms175728f6.jpg`.
The reconstructed curves and odor-point spread remain in `data/bhandawat-2007/transform.parquet`.
