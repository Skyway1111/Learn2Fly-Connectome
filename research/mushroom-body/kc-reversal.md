# The Kenyon cells' inhibitory reversal

Step 6's carried item, one of step 7's two prerequisites for its odour-driven rows. It turns the
reversal Fig 5D pins into a declared model value and retests the rows that read the old one.
Entry, and the -60 mV refutation it follows from:
[odour representation](odour-representation.md), "What Fig 5D pins". Plan:
[2026-09-16-kc-reversal](../../docs/plans/2026-09-16-kc-reversal.md). Instrument: `lif.E_I_FAMILY`,
`kenyon.preparation`, `representation.py`, `data/record_step7_ei.py`, `build_receptors.py`,
`data/probe_step7_graded.py`, `data/probe_step7_graded_pair.py`,
`data/probe_step7_apl_output.py`. Logs: `data/kenyon-step7-*.log`.

## The declared value

Assumption. `lif.E_I_FAMILY[("class", "Kenyon_Cell")] = -78.4` mV uncorrected, -91.4 corrected.
It is one equation in two unknowns, Inada's Fig 5D saturation of -10 mV, solved at the model's
APL conductance on step 6's network-wide scan, where the saturation is linear in the reversal at
0.42 mV per mV of driving force. It is a preparation value, not a measurement of a Kenyon cell's
chloride. One current at one hold fixes neither a conductance nor a reversal: -78.4 is conditional
on the model's APL conductance, and a second hold or a measured conductance is step 12's joint fit.

Declared arm, not adopted. The pipette's -109.3 mV, Nernst at 25 C for 1 mM KCl against 117 mM,
`kenyon.INADA_E_I_MV`. It reaches Fig 5D's -10 mV only with the APL-to-Kenyon-cell conductance
3.6 times weaker. `kenyon.py --held --e-i -109.3` runs it.

Refuted, retained. `lif.E_I` -60 for a Kenyon cell at Inada's hold: the hold sits at the
reversal, so no conductance produces a 10 mV dip.

## Scope

The value is a class row, so it covers all 4,064 Kenyon cells of the graph, 3 more than the
4,061 the hold reaches, since three cells carry no Kenyon-cell type label and so take no
`FAMILIES` operating point. Every other neuron keeps the network `E_I` -60 and its solved leak. `IN_VIVO` is ALPN, ALLN and EPG, none of them Kenyon cells,
so the whole-brain gate cannot see the change. `tests/test_kenyon.py` pins this exactly, where
step 6's arm moved 13 cells by up to 0.049 mV because it patched the network constant.

## The seam

`lif.rules` gains an `"e_i"` column, so the reversal is per-neuron table field 17 that the CPU
step, the CUDA kernel and the Brian2 oracle all read from the neuron's own row. `Consts::e_i`
is deleted rather than shadowed. `clamp_current` takes the probed cell's reversal and
`depolarisation` reads the per-neuron array. `reference_leak`'s cache key carries `E_I_FAMILY`.
Field order and the hand-packed struct are in
[state and integration](../../docs/simulation/state-and-integration.md) and
[GPU findings](../../docs/simulation/gpu-findings.md).

Model identity. `model_identity`'s `rules=` digest hashes every uppercase `lif` name, so the
value is in every report's identity line. At `reflexes.PARAMS` on the full graph the digest
moves from `24e4731c7d3c314e` to `c2885fefe5649580`, and to `38c6320a9edfc7b7` with the KC
GABA-B route pinned at the hold below.

## The Inada rows at the hold

The rows below are the mixed frame's, `kenyon.preparation(frame="mixed")`. At Inada's own frame,
the declared one, Fig 5D reads the same -9.755 mV and Fig 2B's rates move
([KC frame](kc-frame.md)).

Model result, `python -m learn2fly.mushroom_body.kenyon --held --circuit`, seed 0, the bounded circuit at the 120 MOhm
reference APL. Logs: `data/kenyon-step7-ei-inada.log` at the declared value,
`data/kenyon-step7-ei-60.log` and `data/kenyon-step7-ei-109.log` at the two arms.

| Row | Recorded | KC -60 | KC -78.4 | KC -109.3 | Step 6, network -109.3 |
|---|---:|---:|---:|---:|---:|
| Fig S1G peak, max over 220 probes, mV | 0 to 15 | 30.66 | 26.26 | 19.05 | 21.12 |
| Fig S1G, max of 9 drawn KCs at 150 Hz | 15 | 24.6 +- 2.9 | 17.9 +- 3.7 | 7.2 +- 5.0 | 9.7 +- 4.9 |
| Fig 1G summation slope, all KCs | 0.85 | 0.677 | 0.654 | 0.607 | 0.612 |
| Fig 5D saturation, mV | -10 | -2.484 | -9.755 | -21.967 | -23.32 |
| Fig 5C PTX share | 0.61 +- 0.05 | 1.310 | 1.319 | 1.321 | 1.266 |
| Fig 5C PTX plus CGP share | 0.26 +- 0.05 | 0.042 | 0.011 | 0.005 | 0.004 |
| Fig 3D, 3E unconnected KCs inhibited | 0.5 | 0.000 | 0.983 | 1.000 | 1.000 |

Fig 3, the Mz19 PNs at 200 Hz, mean over probed KCs, mV. Fig 3B records a connected KC settling
to about -5 mV under the strongest light; Fig 3D and 3E record about half of 19 unconnected KCs
between -1 and -9 mV at 500 ms after light off, the rest near 0.

| Cells and window | Recorded | KC -60 | KC -78.4 | KC -109.3 |
|---|---:|---:|---:|---:|
| Connected, during, a'/b', a/b, g | about -5 (Fig 3B) | 7.81, 10.14, 8.31 | -6.31, -1.65, -5.58 | -30.02, -21.46, -28.92 |
| Unconnected, 500 ms offset | -1 to -9 in half (Fig 3D, 3E) | 1.97, 3.26, 2.47 | -9.31, -4.83, -8.58 | -28.25, -18.42, -27.12 |

Model result, the reversal's own rows. The two amplitude rows land at the declared value and
fail at both arms. Connected KCs read -1.65 to -6.31 mV against Inada's about -5, where -60 mV
gives 7.81 to 10.14 mV of excitation with no inhibition at all and -109.3 gives -21 to -30. The
unconnected KCs' 500 ms offset reads -4.83 to -9.31 mV inside Inada's -1 to -9 band, where -60
gives a positive offset and -109.3 reads -18 to -28.

Model result, the rows the reversal does not fix. The inhibited fraction is bracketed and
reaches neither end, 0.000 at -60 and 0.983 at -78.4 against 0.5: the model inhibits every
unconnected cell or none, where Inada's k-means splits them in half. The PTX share is flat in
the reversal, 1.310 to 1.321 against 0.61, and the PTX-plus-CGP share stays near zero against
0.26, confirming step 6's reading that these are receptor-selectivity failures, not
driving-force ones.

Model result, a bounded failure. The Fig 1G summation slope moves away from Inada's 0.85, from
0.677 at -60 to 0.654 at -78.4. Step 6's passive algebra makes the slope a falling function of
the single-input peak, so a smaller peak should raise it; it falls instead. Inhibition with
driving force is recruited by the summed drive, so the summation becomes more sublinear as the
reversal drops. Fig 1D and Fig 1G stay one constraint on the drive amplitude, and the reversal
does not reach it.

Assumption, the realized deviation. Fig 5D reads -9.755 mV at -78.4, not -10. The saturation is
linear in the reversal on this instrument too, 0.395 mV per mV of driving force against the
network-wide scan's 0.42, so the value that solves Fig 5D exactly here is -79.0 mV. The declared
-78.4 is carried unchanged with its 2.5% shortfall recorded, because it is pinned by one figure
and refitting it to itself on a changed instrument buys 0.6 mV.

Model result, the scope matters. A KC-family -109.3 is not step 6's network-wide -109.3: the
same nominal value reads 19.05 against 21.12 mV of peak and -21.97 against -23.32 mV of
saturation. Under the network arm the APL was itself inhibited harder and suppressed the Kenyon
cells less. Step 6's scan rows stay as run, and the per-family column is the instrument from here.

## Step 1's loading table

Model result, `python data/record_step7_ei.py`, `conditioning.apl_rows` through its public
surface, six seeds, both patterns, the three APL arms,
`data/kenyon-step7-ei-loading.log`, no run censored. `conditioning.HOLD_MV` is `lif.E_I` -60, the
MBON's hold, and it does not move: the MBON's own reversal is step 8's.

| Pattern | Arm | MBON05 charge, pC, -78.4 | at -60 | Peak, mV | Mean inhibition, nS | Spikes |
|---|---|---:|---:|---:|---:|---:|
| 5% at 20 Hz | reference | 29.387 +- 1.422 | 29.387 +- 1.422 | -52.156 | 6.222 | 0 |
| 5% at 20 Hz | silenced | 29.422 +- 1.409 | 29.422 +- 1.409 | -44.549 | 0.000 | 0 |
| 5% at 20 Hz | 15 MOhm | 29.387 +- 1.422 | 29.387 +- 1.422 | -47.286 | 0.946 | 0 |
| 20% at 100 Hz | reference | 577.949 +- 5.836 | 577.949 +- 5.836 | -38.526 | 26.588 | 0 |
| 20% at 100 Hz | silenced | 448.531 +- 4.203 | 449.023 +- 4.772 | -31.78 | 0.36 | 100.7 |
| 20% at 100 Hz | 15 MOhm | 576.735 +- 5.860 | 576.735 +- 5.859 | -31.917 | 10.235 | 1.0 |

Model result. MBON05's charge under the commanded cue does not move: four of the six rows are
identical to the printed precision, peak and mean inhibition with them. The cue is commanded,
so no inhibition can change it, and the charge readout holds at the MBON's own reversal, which
nulls the GABA term. This is the invariance the step owed, and it is exact rather than within
the trial CV.

Model result, what does move. Only the APL-silenced arm at 20% and 100 Hz, where Kenyon cells
actually fire: 100.667 +- 1.211 spikes against 100.833 +- 1.329 and 448.531 against 449.023 pC,
0.11%, inside the trial spread. With APL gone, the mushroom body's remaining GABAergic feedback
onto Kenyon cells is what gained driving force. The reference and 15 MOhm arms do not move at
all because under the resting PN drive no uncommanded Kenyon cell fires at either reversal, so
the extra driving force has nothing to act on.

Hypothesis, off this step's question, from the same table. The 22% charge fall on APL silencing
at 20% and 100 Hz is read in [circuit baseline](../learning/circuit-baseline.md) as the other
Kenyon cells APL also suppresses. The arithmetic fits the MBON's own refractory input drop
instead: 100.667 spikes times the 2.2 ms refractory over the 1,000 ms cue is 22.1% of the input
dropped under `refractory_input="drop"`, against the 22.39% fall. A probe of MBON05's `ge` trace
with the refractory windows marked would separate the two.

## The odour representation at the reversal

Model result, `python -m learn2fly.mushroom_body.representation --bank --apl`, 25 stimuli, six trials, 4,061 KCs,
`data/kenyon-step7-ei-bank.log`, no run censored, at the KCs' native rest and not Inada's hold.
Step 6's column is the same command at the network `E_I` -60, `data/kenyon-step6-bank.log`.
"Similar z" is the Turner-binary axis.

| Arm | Recruited, -78.4 | step 6 | Similar z | step 6 | Dissimilar z | step 6 | Reuse excess | step 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole APL, 120 MOhm | 0.0000 +- 0.0000 | 0.0001 +- 0.0004 | undefined | undefined | undefined | undefined | 0 | 331 |
| Whole APL, 15 MOhm, the loading control | 0.0171 +- 0.0073 | 0.0422 +- 0.0152 | 0.889 | 0.916 | 0.470 | 0.553 | 19.5 | 10.3 |
| 16 APL nodes, 120 MOhm each | 0.0296 +- 0.0106 | 0.0521 +- 0.0183 | 0.980 | 0.982 | 0.525 | 0.593 | 14.4 | 8.9 |
| APL silenced | 0.3488 +- 0.1381 | 0.3494 +- 0.1385 | 1.193 | 1.190 | 0.830 | 0.828 | 2.0 | 2.0 |
| 15 MOhm, `V_GRADED` 5 | 0.0020 +- 0.0017 | 0.0112 +- 0.0045 | 0.812 | 0.814 | 0.382 | 0.488 | 89.4 | 29.2 |
| 15 MOhm, `V_GRADED` 20 | 0.0572 +- 0.0216 | 0.0889 +- 0.0310 | 0.842 | 1.095 | 0.545 | 0.665 | 7.8 | 5.9 |
| 15 MOhm, KC GABA-B in force, the route pinned at the hold | 0.0096 +- 0.0042 | 0.0415 +- 0.0147 | 0.709 | 0.859 | 0.381 | 0.651 | 29.8 | 10.4 |

Model result, the internal control. The APL-silenced arm does not move, 0.3488 against 0.3494
recruited and z 1.193 against 1.190. With no APL there is no GABA on a Kenyon cell, so the
reversal is inert there by construction, and its equality is the check that the change acts
through inhibition alone.

Model result, the declared parameter for step 7's odour-driven rows. At the loading control:
1.71% recruited on Turner's criterion against step 6's 4.22% and Turner's 6 +- 5%, similar z
0.889 against 0.916 at 0.828 of its own split-half repeat of 1.075, dissimilar 0.470 against
0.553, ratio 1.89 against step 6's 1.66 and Chen's 1.24. Reuse is more concentrated, 89.6% of
Kenyon cells silent across the bank against 82.1% and an excess over the equal-usage null of
19.5 against 10.3.

Model result, what moved and in which direction. Recruitment falls by 2.5 times and stays inside
Turner's 1 to 11% band at its lower edge. The similar pair is nearly unmoved, 3% lower. The
dissimilar pair falls 15%, so the similar-over-dissimilar ratio moves away from Chen's 1.24, to
1.89. Stronger inhibition sharpens the code without decorrelating it, which is step 6's finding
restated at a second inhibitory strength: the overlap is inherited from the prescribed PN rates
and inhibition does not remove it.

Model result, a step 6 conclusion that does not survive. Slow KC GABA-B was the only arm that
lowered the ratio, to 1.32 at matched recruitment. With the route pinned at the hold it reads
1.86 at 0.96% recruited, more inhibition and not less overlap. No arm approaches Chen's 1.24.

## The route pin at the hold

The KC row of `lif.GABA_B_ROUTES` was solved at `lif.E_I` -60 and the a/b rest, since a hold
at -60 left GABA-A no driving force. `build_receptors.hyperpolarisation` reads the family's own
reversal and the KC protocol runs under `kenyon.preparation`, Inada's -60 mV hold at -78.4. The
slow increment share moves from 0.000576 to 0.00832, fast 0.013 nS and slow 0.0001 nS per
light event; the PN and LN rows do not move. `python -m learn2fly.mushroom_body.representation --bank --apl` at the
rebuilt pin, `data/kenyon-step7-gabab-bank.log`: the six arms that do not read the row reproduce
`data/kenyon-step7-ei-bank.log` to the printed precision, and the arm that does moves.

| KC GABA-B in force | pin at -60 and the rest | pin at the hold and -78.4 |
|---|---:|---:|
| Recruited, 15 MOhm | 0.0175 +- 0.0068 | 0.0096 +- 0.0042 |
| Similar z, dissimilar z | 0.918, 0.451 | 0.709, 0.381 |
| Fig 5D saturation at 120 MOhm, mV | -9.476 | -9.347 |
| Fig 5C PTX share | 1.319 | 1.465 |
| Fig 4C offset, mV per spike, all classes | -0.001 | -0.009 |
| Fig 1G slope | 0.742 | 0.718 |
| Fig S1G peak, max over probes, mV | 27.28 | 23.50 |

Model result. Fourteen times the slow share reads as more inhibition, 1.71% to 0.96%
recruited, and Fig 4C's post-spike offset moves from -0.001 to -0.009 mV per spike against
Inada's -1.1, -0.2 and -0.1. Slow inhibition at its pinned strength does not supply the offset,
and every unconnected KC stays inhibited.

## The APL's output scale is not a strength knob

Model result, `python data/probe_step7_graded.py`, `data/kenyon-step7-graded.log`, Fig 5D at
the hold on the reference cell, where the reversal is pinned at `lif.V_GRADED` 10 and step 7's
odour rows had declared 20 ([dose model](../olfaction/dose-model.md)).

| `V_GRADED`, KC reversal | 10, -78.4 | 20, -78.4 | 20, -109.3 | 20, -72.7 |
|---|---:|---:|---:|---:|
| Fig 5D saturation, mV | -9.755 | -12.983 | -29.273 | -9.978 |

Doubling the output scale deepens the light-driven dip by a third where it weakens
odour-driven inhibition at the loading control, 1.71% to 5.72% recruited, so the reversal Fig 5D
pins at 10 does not hold at 20. The value that does is -72.7 mV, where the held bank at Turner's
dilution recruits 4.27% +- 2.10%, inside Turner's band, similar z 1.108 at 0.877 of its repeat,
dissimilar 0.503, ratio 2.20 (`data/probe_step7_graded_pair.py`, `-graded-pair.log`).

Model result, the mechanism, `python data/probe_step7_apl_output.py`,
`data/kenyon-step7-apl-output.log`: the two APL cells and 60 KCs probed under the 64 nS light.

| `V_GRADED` | APL output factor, pre-light, light | KC gi, nS | KC v, mV |
|---|---|---|---|
| 10 | 0.196, 4.546 | 0.161, 3.630 | -67.77, -77.53 |
| 20 | 0.099, 2.287 | 0.081, 1.826 | -63.76, -76.74 |

The APL's output and the Kenyon cells' inhibitory conductance halve, as the scale says. Under
the light either conductance, 18 or 36 times the cell's 0.1 nS leak, holds the Kenyon cell
within 2 mV of its reversal, so the saturated level moves 0.8 mV; the pre-light baseline, which
tonic APL output sets, moves 4 mV, and Fig 5D's dip is the difference. So Fig 5D at saturation
pins the reversal 10.6 mV below the pre-light potential and reads the APL through that baseline.

Assumption, and the open item this exposes. The model's hold is a leak shift to -60 mV, and
tonic inhibition sits the Kenyon cell at -67.8 mV before the light, where Inada's holding
current put the measured potential near -60. A hold at the measured potential keeps the 10.6 mV
and pins the reversal near -70.6 mV uncorrected; -72.7 at `V_GRADED` 20 is the same statement
at a weaker tonic output. The declared -78.4 stands at `V_GRADED` 10 with this recorded. The
specific experiment: `kenyon.preparation` with the injected current solved for the measured
potential, then Fig 5D, Fig 3 and the loading table rerun there.

The declared parameter, resolved. Step 7's odour rows run at the model's `V_GRADED` 10, the
scale the reversal is pinned at, and report the loading control's 0.94% at the hold as a miss of
Turner's band; 20 is a swept arm. The pair 20 and -72.7 is a joint fit of two declared values to
Fig 5D and Turner's band, and adopting it needs the other Inada rows and the loading table
rerun as its held-out test.
