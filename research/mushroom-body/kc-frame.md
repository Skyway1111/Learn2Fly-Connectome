# The KC frame, step 12R: Inada's hold under his own thresholds

Step 12R's record. Step 12's entry audit classified the declared odour preparation as two studies'
frames, Inada 2017's -60 mV hold under Chen 2026's ramp thresholds
([odour pathway](odour-pathway.md)). This step declares Inada's own frame as the candidate,
`kenyon.FRAME = "inada"`, keeps the mixed frame as the reference arm, and tests the entry it gives
an odour. Plan: [2026-09-17-kc-frame](../../docs/plans/2026-09-17-kc-frame.md). Instrument:
`kenyon.preparation(frame=...)`, `kenyon.FRAMES`, `pathway --entry`. Every number is a model result
at six trials unless labelled. Bundle `kc-frame-12r`, seven logs, code `8eb5e7dd4c92edd3`.

## The verdict

**The first exit.** At Inada's frame and Turner's dilution both cues write MBON05's gamma-4 set,
4O:1M through 169 plastic edges and 2,062 synapses, PA through 129 and 1,586, and the pair
separates at a synapse-weighted share of 0.7062. `retention --blocks odour --odour` runs its
sequence there, so the odour-driven rows of 7 and 9R run on this frame. Turner's class order does
not hold: the frame recruits a/b 20.6%, a'/b' 11.1% and g 10.3% of each class against his 4.1%,
10.7% and 2.3%, and 15.0% +- 4.3% of every KC against his 6 +- 5%. The a'/b' share lands on his.
The a/b share is five times his, and the excess is 13A's APL loop and Fig 2B's per-class slopes,
as the roadmap's third exit names.

## The frame

A KC frame is one study's hold with that study's thresholds ([evidence](../methods/evidence.md)).

| Frame | Rest | Threshold, a/b, a'/b', g | Reset | tau_m |
|---|---:|---|---:|---|
| `inada`, declared | -60, the hold | -39, -44, -36, Inada Fig 2C | -60, the hold | Chen's 187, 130, 127 ms |
| `mixed`, the reference arm | -60, the hold | -20, -32, -8, Chen Fig 3 shifted 13 mV | Chen's rest, -52, -42, -48 | the same |

Assumption. The reset is the hold, as every `lif.FAMILIES` row resets to its rest. Chen's a'/b'
rest, -42 mV uncorrected, sits above Inada's -44 mV a'/b' threshold, so an a'/b' cell that reset
there fired again after each 2.2 ms refractory period. Step 12's audit arm "Inada's hold, Inada's
thresholds" carried that reset: its APL took 29 to 39 nS of excitation under a cue against 3.7 to
4.3 in the mixed arm, and the bank read 5.60% recruited. That number is a historical result of a
frame with its reset above one class's threshold, not of Inada's frame, and it is corrected here
without rerunning the archived log. With the reset at the hold the APL takes 7.7 to 8.5 nS and
the same bank reads 15.0%. `lif._KC` is not edited: Chen's rows stay the cells' native operating
point, and tau_m is a passive constant of the cell rather than a protocol fact.

The commands select the frame and print it: `kenyon --held --circuit`,
`representation --bank --held --dilution turner`, `pathway` and `retention --odour` run at
`kenyon.FRAME`, and `--frame mixed` is the reference arm. The frame moves the KC `FAMILIES` rows
for the block, so the `rules=` digest differs between frames, `d3aa8afed8f5dbc9` against
`385cc99f4faa7ba7` on the Inada figures.

## The Inada figures at both frames

`kenyon --held --circuit`, seed 0, the bounded circuit at the 120 MOhm reference APL. The mixed
column reproduces `kenyon-step7-ei-inada.log` to every printed digit.

| Row | Recorded | mixed | inada |
|---|---:|---:|---:|
| Fig 2B rate at -30 mV, Hz, a/b, a'/b', g | 8, 14, 4 | 0.0, 4.3, 0.0 | 4.4, 9.9, 4.8 |
| Fig 2B rate at -20 mV, Hz | 20, 22, 17 | 0.0, 12.3, 0.0 | 7.1, 14.6, 8.4 |
| Fig 2C threshold, mV | -38.8, -43.7, -35.9 | -20, -32, -8 | -39, -44, -36 |
| Fig S1G peak, max over 220 probes, mV | 0 to 15 | 26.26 | 23.46 |
| Fig S1G, max of 9 drawn KCs at 150 Hz | 15 | 17.9 +- 3.7 | 16.9 +- 3.0 |
| Fig 1G summation slope, all; a/b | 0.85; 0.89 | 0.654; 0.659 | 0.619; 0.538 |
| Fig 3B connected, during, a'/b', a/b, g, mV | about -5 | -6.31, -1.65, -5.58 | -6.57, -1.96, -5.86 |
| Fig 3D, 3E unconnected at 500 ms, mV | -1 to -9 in half | -9.31, -4.83, -8.58 | the same |
| Fig 3D, 3E unconnected KCs inhibited | 0.5 | 0.983 | 0.983 |
| Fig 4C offset, mV per spike, a'/b' | -1.1 | no row: the reset fired the cell on | 0.000 |
| Fig 5D saturation, mV | -10 | -9.755 | -9.755 |
| Fig 5C PTX share; PTX plus CGP | 0.61; 0.26 | 1.319; 0.011 | 1.319; 0.025 |

Model result. The Fig 2B rates, solved at Chen's thresholds as zeros and one a'/b' pair, land
within a factor of two of every recorded value in Inada's frame, with his class order at -30 mV,
a'/b' above g above a/b. The rows the light and the Mz19 drive read do not move where the cells
stay subthreshold: Fig 5D, the PTX share, the unconnected offset and the inhibited fraction are
the mixed frame's, so the -78.4 mV reversal solved there holds in this frame with nothing refit.
The Fig S1G peak and the summation slope fall, since the 150 Hz drive now crosses threshold in
the probed cells and a spike clips the peak. The KC GABA-B route pin reproduces at the frame,
`python -m learn2fly.build.build_receptors`, share 0.00831522.

## The bank at Turner's dilution

`representation --bank --held --dilution turner`, 25 odours, six trials, the 15 MOhm loading
control, `V_GRADED` 10. DoOR's `DL2d/v` label is split onto `DL2d` and `DL2v` in both columns,
so the 17 PNs answer their receptor; on the mixed frame the split moves recruitment from 0.94% to
0.91% and PN recruitment from 0.38 to 0.40 +- 0.15.

| Row | mixed | inada | Recorded |
|---|---:|---:|---|
| Recruited on Turner's criterion, mean +- SD across odours | 0.0091 +- 0.0045 | 0.1500 +- 0.0429 | 0.06 +- 0.05 |
| Per class, a/b, a'/b', g | 0.0084, 0.0313, 0.0000 | 0.2056, 0.1114, 0.1026 | 0.041, 0.107, 0.023 |
| Called cells' reliability, responding trials of 6 | 0.79, 0.81, none | 0.90, 0.81, 0.81 | |
| Silent KCs across the bank; excess over the equal-usage null | 0.928; 27.5 | 0.442; 3.04 | |
| Repeat z, binary split-half; count | 1.064; 1.398 | 1.205; 1.698 | |
| Similar z, binary; over repeat | 1.016; 0.955 | 1.156; 0.959 | Chen 0.52 |
| Dissimilar z, binary; over repeat | 0.492; 0.462 | 0.574; 0.476 | Chen 0.42 |
| Similar over dissimilar | 2.07 | 2.01 | 1.24 |
| Chen's axis at SNR 2, similar; dissimilar | 0.673 on 0.88 of draws; 0.302 on 0.94 | 0.916; 0.499 | 0.52; 0.42 |

Model result. The frame recruits 16 times the mixed arm and reads above Turner's band. The pair
z values hold their ratio near 2, step 6's finding restated at a third recruitment: the overlap
is the prescribed PN rates' and no operating point removes it. Reuse spreads, from 93% of cells
silent across the bank to 44%. The reliability rises with the drive, 0.90 of trials in a/b.

## The entry at held-out concentrations

`pathway --entry`, `pathway-12r-entry.log`, 98 s, no run censored. Each frame at Turner's
dilution, a decade either side of it and Chen's protocol, the bank at six trials, then the two
Chen pairs and the outputs and DANs probed under 4O:1M, 1O:4M and PA.

| Frame, dilution | Every KC | a/b, a'/b', g | Similar z / repeat | Dissimilar z / repeat | MBON05 share | g4 synapses, 4O:1M, PA | MBON05 charge, pC, 4O:1M, 1O:4M, PA |
|---|---:|---|---:|---:|---:|---|---|
| inada, turner - 1 decade | 0.1078 | 0.145, 0.087, 0.073 | 0.991 / 1.206 | 0.650 / 1.208 | 0.6841 | 1,550, 1,168 | 10.4, 9.4, 5.7 |
| inada, turner | 0.1500 | 0.206, 0.111, 0.103 | 1.156 / 1.135 | 0.574 / 1.142 | 0.7062 | 2,062, 1,586 | 13.3, 12.5, 7.5 |
| inada, turner + 1 decade | 0.1794 | 0.241, 0.135, 0.127 | 1.191 / 1.120 | 0.548 / 1.102 | 0.5856 | 2,447, 2,032 | 15.2, 15.5, 9.1 |
| inada, chen | 0.1498 | 0.205, 0.111, 0.103 | 1.141 / 1.112 | 0.676 / 1.174 | 0.8519 | 2,275, 1,168 | 14.5, 13.7, 5.7 |
| mixed, turner - 1 decade | 0.0078 | 0.006, 0.031, 0 | 0.683 / 1.148 | 0.545 / 1.132 | none | 0, 0 | 0.06, 0.08, 0.02 |
| mixed, turner | 0.0091 | 0.008, 0.031, 0 | 1.016 / 0.996 | 0.492 / 1.024 | none | 0, 0 | 0.03, 0.04, 0.04 |
| mixed, turner + 1 decade | 0.0098 | 0.009, 0.034, 0 | 1.014 / 1.160 | 0.353 / 0.954 | none | 0, 0 | 0.03, 0.02, 0.03 |
| mixed, chen | 0.0091 | 0.008, 0.032, 0 | 1.151 / 1.158 | 0.425 / 1.022 | none | 0, 0 | 0.03, 0.02, 0.02 |

Model result, concentration. In Inada's frame recruitment rises about 3.5 points per decade,
10.8% to 17.9%, and reaches Turner's upper edge a decade below his own dilution. The dissimilar
pair's share on MBON05 falls with concentration, 0.68 to 0.59, and Chen's protocol, where PA is
delivered a decade weaker than the blends, raises it to 0.85. The mixed frame reads 0.8 to 1.0%
at every dilution with no gamma cell and no gamma-4 synapse, so its zero is the operating point's
and not the dose's.

Model result, the outputs. MBON05 takes 7.5 to 15.5 pC at the -60 mV clamp under an odour in
Inada's frame, against 29.4 under the commanded 5% cue at 20 Hz
([KC reversal](kc-reversal.md), the loading table) and 0.03 in the mixed frame. Its APL shunt
reads 1.5 to 2.5 nS against 1.1 mixed. The free cell peaks at -38 to -48 mV and fires no spike
at any dilution. MBON21 takes 1.8 to 4.8 pC and MBON29 1.0 to 2.5. No gamma-4 DAN and no other
loop DAN fires under a plain cue: the gamma-4 PAM cells take under 1 pC each, and the largest
DAN input is PPL103's, the gamma-2 cell, 3.9 to 8.1 pC at a peak of -40 to -47 mV. There is no
teaching-loop effect of an odour at the frozen strengths, the open loop of
[teaching loop](../learning/teaching-loop.md) read on an odour-driven cue.

## The odour-driven retention rows at the frame

`retention --blocks odour --odour`, six seeds, 56 s, 7 of 9 declared bounds,
`retention-12r-odour.log`. The pair is 4O:1M against PA at Turner's dilution, 679 and 777 cells,
439 shared, delivered as `interference.Cue`s through `sequence_block` under `TONIC` with 628
weak cells of the 764 pattern-side gamma cells at 0.5 Hz.

| Stage | 4O:1M contrast | retained | PA contrast | retained |
|---|---:|---:|---:|---:|
| learn_a | -0.30189 | 1.00000 | 0.00000 | |
| learn_b | -0.26248 | 0.86945 | -0.18085 | 1.00000 |
| reverse_a | -0.27373 | 0.90673 | -0.13398 | 0.74084 |

Model result. An odour writes a sixth of the commanded cue's contrast, -0.302 against -1.862,
through 2,062 gamma-4 synapses against the commanded cue's 747, since the odour drives each cell
at its own rate and reliability rather than at 20 Hz on every trial. A retains 0.869 after PA is
learned, and PA 0.741 under A's reversal. The unintended over intended gamma-4 change is 0.30
under this background, against 899.5 on the swept `V_GRADED` 20 arm where five synapses carried
the cue. Two bounds miss and both are step 5's share law under `TONIC`: B's gamma-4 change under
A's reversal is +0.01505 where the share predicts -0.00748, and with B never learned A's reversal
moves the shared and the A-only groups 0.0029 apart, local to within 1% of A's own -0.044 but
outside 5% of B's small change. [Retention](../learning/retention.md) records that the share law
holds only on a silent background.

Model result, the readout under the sequence. MBON05 reads 81 to 83 pC at every trial and fires
0.67 to 0.72 spikes per trial under the odour on the tonic background, where the plain cue above
gave 13 pC and no spike: the tonic 0.1 Hz on every KC and 0.5 Hz on the weak set supplies the
difference. The learned strength moves MBON05's charge by under 1 pC between branches, inside
the trial spread, so the frame delivers a written state and not yet a read that separates it.

## The class order against the APL arms, step 13A

Step 13A owns the frame's APL loop. Model result,
`representation --bank --held --dilution turner --apl` and `--claws`, 25 odours at six trials,
`data/representation-13a-apl.log` and `data/representation-13a-claws.log`. The share is each
class's cells called on Turner's criterion, averaged over the bank.

| Arm | a/b | a'/b' | g | every KC |
|---|---:|---:|---:|---:|
| Turner 2008 | 0.041 | 0.107 | 0.023 | 0.06 +- 0.05 |
| the declared arm, 15 MOhm, `V_GRADED` 10 | 0.2056 | 0.1114 | 0.1026 | 0.1500 |
| the reference cell, 120 MOhm | 0.0070 | 0.0014 | 0.0003 | 0.0035 |
| 16 APL nodes at 120 MOhm | 0.1864 | 0.1842 | 0.0667 | 0.1402 |
| APL silenced | 0.6970 | 0.6984 | 0.6703 | 0.6870 |
| 15 MOhm, `V_GRADED` 5 | 0.1005 | 0.0422 | 0.0362 | 0.0659 |
| 15 MOhm, `V_GRADED` 20 | 0.3137 | 0.2043 | 0.1981 | 0.2507 |
| 15 MOhm, KC GABA-B in force | 0.1569 | 0.0865 | 0.0760 | 0.1139 |
| per-claw drive, 15 MOhm | 0.2158 | 0.1560 | 0.0580 | 0.1451 |

**No APL strength sets the order.** Every whole-cell arm holds a/b above a'/b' by 1.5 to 5 times,
where Turner reads a'/b' 2.6 times a/b. The APL's resistance and its output scale move the level,
from 0.35% to 68.7% of KCs, and leave the order. Locality at 16 nodes raises a'/b' to a/b's share,
1.01 to 1, and does not lower a/b. Per-claw drive brings g to 0.058, near Turner's 0.023, and
leaves a/b at 0.216.

**The a/b excess follows the APL's own anatomy under a point cell.** Each a/b KC takes 33.6 APL
synapses against 64.7 on a'/b' and 58.1 on g, so one APL voltage inhibits a/b about half as much:
Fig 3B's connected row reads -1.96 mV on a/b against -6.57 and -5.86. The drive is not the
account. Each g KC takes 106.0 PN synapses against a/b's 81.7 and a'/b''s 69.4, and a'/b' sits
nearest threshold at the hold, 16 mV against 21 and 24.

**A point APL cannot give one KC its own feedback.** Inada Fig 4C reads -1.1 mV per spike on
a'/b', -0.2 on a/b and -0.1 on g. The model reads -0.009 on all three under the slow route at the
reference cell, and 0.000 at the frame, since one KC of 4,061 moves a whole-cell APL by nothing.
Until the model reproduces Fig 4C per class, its class order rests on contact counts alone. The
measurement that decides it is a per-class odour IPSP, or picrotoxin read per class, beside Fig 4C.

## What moved, and what did not

- Moved by the frame: Fig 2B's rates, Fig S1G's peak, Fig 1G's slope, the bank's recruitment and
  reuse, the pair z values, the readout reached, MBON05's input under an odour.
- Unmoved by the frame: Fig 5D's -9.755 mV and the -78.4 mV reversal, the PTX shares, the
  unconnected offsets and the inhibited fraction, the KC GABA-B pin, the similar-over-dissimilar
  ratio near 2, the mixed frame's own rows, which reproduce their archived logs to the digit.
- Moved by the `DL2d/v` split alone: recruitment 0.94% to 0.91% on the mixed frame, PN
  recruitment 0.38 to 0.40.

## Open experiments

1. The class order. 13A's arms leave it open and localize it: no APL strength changes the order,
   the a/b excess follows a/b's 33.6 APL synapses per cell, and a point APL reads Fig 4C at -0.009
   mV per spike against Inada's -1.1 on a'/b'. A local APL that reproduces Fig 4C per class is the
   candidate, and a per-class odour IPSP is the measurement.
2. A read that separates the learned state. 13A's gain test fixed the KC-to-MBON level at
   `loop.LEVEL` 6.381, where MBON05 fires 2.0 to 3.7 spikes per odour trial
   ([loop physiology](../learning/loop-physiology.md)). Whether that read separates the learned
   branches is 19A's row.
3. The tonic-background spikes. MBON05 fires under the odour on `TONIC` and not on a plain cue,
   so 19A's baseline reads the output with and without the background.
