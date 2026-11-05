# The receptor boundary: sugar and water cells under sucrose

A boundary hypothesis for the [joint model](joint-model.md), not adopted: the LB3 cells every
sucrose stimulus drives include water receptors, which feed Usnea, Phantom and Fudog. The cell
calls and their checks are in [held-out](heldout.md#mapping-into-malecns).

## Encoding (sources and assumptions)

- **Water receptors under sucrose:**
  - Cameron 2010, tip recordings of L-type sensilla (observation): water 12.0 ± 0.9 spikes/s,
    *ppk28* 0.8 ± 0.1. At 100 mM sucrose, control 58.9 ± 3.3 against *ppk28* 46.9 ± 2.6, not
    significantly different, so the water component is 0 to about 20.
  - Dweck and Carlson 2023, base recordings (by eye): wild type less *ppk28* gives about 37, 13,
    28 and 23 at 3, 10, 30 and 100 mM ([sugar input](sugar-input.md)).
  - Arms: 12 Hz per water cell at 50 mM (Cameron) or 26 (Dweck and Carlson, interpolated).
- **At 1 M:** Cameron's imaging shows sucrose suppressing the water cells with concentration, but
  gives no rate. Zero evoked increment is the limiting arm (assumed), 3 Hz the residual arm.
- **The sugar rate** stays the sugar component: `r50`'s 55 to 100 bracket is the tip and *ppk28*
  range, so water is not counted twice.
- **By protocol:** natural sucrose (silencing, required, calcium) drives sugar and water cells. A
  sugar-receptor driver drives sugar cells alone, and a central activation screen keeps its type.
  The commanded-LB3 benchmarks stay as versioned comparators.

## Read with central parameters fixed

`boundary-4a0.log`: joint-4a's trial 0, seeds 87 to 90. Calcium protocol: 1 M sucrose for 6.25 s,
24 h state, rate change and GCaMP6s-filtered area (assumed kernel). Factorial at 50 mM through
the fitted readout, GtACR1 at 5.0 nS. Every relay is silent at rest.

| Arm | Usnea, 1 M | Phantom, 1 M | Clavicle, 1 M | G2N-1, 1 M | MN9 at 50 mM | −Usnea, −Phantom (ratio) | Sugar cells alone at 100 Hz, MN9 |
|---|---|---|---|---|---|---|---|
| all LB3 sugar | +44 Hz (225) | +42 (218) | +11 (56) | +17 (86) | 11.9 | 1.05, 1.11 | 60.6 |
| LB3a water, 12 Hz | +36 (186) | +29 (148) | +7 (34) | +18 (89) | 1.2 | 11.5, 8.0 | 34.4 |
| LB3a water, 26 Hz | as above | | | | 6.9 | 1.00, 2.82 | 34.4 |
| fingerprint water, 12 Hz | +24 (121) | +4 (19) | +1 (5) | +19 (97) | 13.1 | 1.05, 0.62 | 15.0 |
| fingerprint water, 26 Hz | as above | | | | 16.9 | 0.44, 0.59 | 15.0 |

Flies: Usnea does not respond to 1 M; Phantom, Clavicle and G2N-1 do. Usnea is required at 50 mM
and Phantom is not.
- **Usnea:** the split removes at most half of its sugar response. The labelled sugar cells give it
  4% of their output (FlyWire), as much as G2N-1, so the boundary alone does not silence it.
- **Phantom and Clavicle:** the full split nearly abolishes their 1 M responses, against the flies.
  LB3a alone keeps them partly.
- **Necessity at 50 mM:** only the full split with Dweck and Carlson's rate makes Usnea necessary
  (0.44), and it makes Phantom necessary too (0.59).
- **The sugar cells' drive:** alone, they drive MN9 a quarter as hard as all of LB3 does. Much of
  the fitted sugar drive came through LB3a.
- **The readout:** every factorial arm reads PER 0.8 to 0.96 at trial 0's readout, so the rates are
  compared. The readout's spike sensitivity is audited in the [joint model](joint-model.md#results).

**Reading:** the boundary changes Usnea's and Phantom's recruitment as predicted, and fixes neither
calcium pattern alone with central parameters fitted to all of LB3. It enters the joint fit as a
membership × encoding uncertainty, refitted, with the relays' calcium responses as a declared
development proxy.

## The development relays' calcium responses (observation)

`build_shiu2022_calcium`, `calcium-dev.parquet`: Shiu, Sterne 2022 Fig 3 source data, the five
development types only; dF/F area over frames 20 to 25 (1.2 s frames) less the frame 9 to 18 mean.

| Type | Sugar, 1 M | Water | Bitter | Flies |
|---|---|---|---|---|
| G2N-1 | +10.2 ± 5.6 | −0.7 ± 1.4 | −0.2 ± 0.3 | 6 |
| Clavicle | +2.0 ± 2.2 | +0.2 ± 0.5 | +0.2 ± 0.3 | 9 |
| Zorro | +1.5 ± 1.3 | +0.1 ± 0.3 | 0.0 ± 0.3 | 6 |
| Phantom | +1.0 ± 0.3 | +1.2 ± 0.7 | 0.0 ± 0.2 | 5 |
| Usnea | 0.0 ± 0.3 (all ≤ +0.45) | +2.5 ± 2.2 | 0.0 ± 0.4 | 7 |

- **Usnea's sugar null is confident:** seven flies sit near zero while water drives the same cells
  to +6.3. G2N-1 dominates the sugar responses.
- **The model inverts the order:** at trial 0, Usnea's and Phantom's filtered areas lead (225 and
  218 Hz s), with G2N-1 at 86. Areas compare across types only under a shared calcium gain, which
  is an assumption; each type's sugar against water needs none, once water is a stimulus.