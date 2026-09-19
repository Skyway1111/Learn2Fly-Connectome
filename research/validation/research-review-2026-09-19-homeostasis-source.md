# Review after step 14: addresses, operating points and the memory system

Reviewed revision `805d24d`, 2026-09-19, as recommendations that change no model, record or
`to-do.md`. Every model number is a runtime probe on that revision, listed under Reproduction,
unless it cites a record, and every source was read this session. The [concurrent review of the
same date](research-review-2026-09-19-mechanistic-source.md) covers the teacher's contracts and induction chemistry.
The two agree on forced tonic spikes, and this one does not repeat the other's items.

## Verdict

Steps 1 to 14 are sound investigations with honest records, and every outcome I reran reproduced.
The remaining order is wrong for both goals. The largest 19A failures are not synaptic. The model
creates hub cells, KCs that answer most odours, so every write lands on the same cells and every
new odour reads them. Homeostatic calibration of each cell's operating point removes most of this,
and a connectome cannot show it. With KC excitability calibrated on odours the benchmark never
uses, the unchanged rule's sparing rises from 0.08 to 0.85 and novel lures fall from 0.54 to 0.14
of acquisition, both passing for the first time. The same run exposes the next constraint, a write
of about 10% per episode where one pairing in the fly removes 80 to 90%. Applied to DANs and MBONs,
the same principle removes the structural block on omission signals that step 14 met. The last gap
is scope. Continual learning in the fly is a property of about fifteen interacting compartments,
and the benchmark makes 2 output types plastic and reads 2. The roadmap's next step is the central
complex. It should be these three.

## 1. The KC code has hub cells

Model result, `benchmark.codes` at the declared preparation, reproducing `benchmark-19a-codes` to
the digit. A recruits 16.7% of KCs, and A's cells hold 13.2% of MBON05's gamma-4 synapses. That is
the share an unrelated odour would have with A by chance. The lure shares 0.825 and B 0.638, 4.8
times chance. The other 20 bank odours share 0.26 to 0.72, median about 0.5. 15.5% of KCs answer at
least 10 of the 25 odours. A distribution with Turner's per-KC moments, 6 +- 12% of odours, puts
about 3% there.

| KCs, by bank odours that call them | n | `a/b` share | PN synapses | input from the 14 broadly driven glomeruli | APL synapses |
|---|---:|---:|---:|---:|---:|
| 0 | 1,794 | 0.37 | 61 | 0.21 | 50.6 |
| 3 to 6 | 634 | 0.46 | 112 | 0.34 | 48.9 |
| 13 to 25 | 411 | 0.72 | 123 | 0.56 | 38.6 |

Within every class, PN synapse count predicts how many odours call a KC, Spearman 0.64 to 0.70.
The model turns contact count into conductance at one gain per class, so a KC with twice the
synapses is twice as driven, and nothing compensates. `kenyon.pn_rate` implements Olsen's Eq 1
without its lateral term, and that adds a common input. 14 of 50 glomeruli sit above half R_max for
at least half the bank, DM2 for 92%. The transform raises the bank's mean pairwise cosine from 0.31
at the ORNs to 0.53 at the PNs.

Stronger global inhibition sparsens the code without decorrelating it, because hub cells are the
last to fall silent.

| `lif.V_GRADED` | A's KCs | B's MBON05 share with A | chance | ratio |
|---|---:|---:|---:|---:|
| 10, declared | 16.7% | 0.638 | 0.132 | 4.8 |
| 5 | 6.7% | 0.484 | 0.043 | 11 |
| 3 | 1.9% | 0.833 | 0.011 | 76 |

This explains why no APL arm in steps 6, 12R or 13A moved the pair ratio. Restoring Olsen's Eq 2
does no better. On the declared KCs it lowers A's code to 12.8% and raises B's share to 0.811
against a chance of 0.100, 8.1 times. The fix has to act per cell, not on the input or globally.

## 2. Homeostatic calibration removes the hub cells

Model result, a declared reduction of intrinsic homeostasis. Each KC's threshold moves by 20 mV
times its per-trial response probability minus 0.06. The ensemble is 96 DoOR odorants disjoint from
every benchmark odour, each with at least 20 receptors measured, drawn at seed 7, two trials each.
Offsets are bounded to -15 and +40 mV, and eight passes converge to 5.7% per trial, every class
between 5.3 and 6.1%. Offsets average +1.7 mV with SD 7.2 mV and track anatomy. Within each class,
Spearman with PN synapses is 0.68 to 0.78, from -6.6 mV in the lowest-input quintile, 22 synapses,
to +6.4 mV in the highest, 152. This is Abdelrahman 2021's compensatory variability, produced by a
set point instead of imposed. The 10% of KCs still silent average 6 PN synapses and are unreachable.

Threshold offsets are one mechanism, and they have a cost. The class means move +3.1 mV for `a/b`,
+1.4 for `a'/b'` and +0.2 for `g`, so the `a/b` row of Inada's Fig 2C, -39 mV, would read near -36.
PN-to-KC synaptic scaling carries the same compensation without moving thresholds, and it is the arm
that decides between the two. A per-cell set point also absorbs the population-wide hold that the
concurrent review questions, since each offset is solved against the cell's own activity.

The 25-odour bank is held out. The table sets it beside the declared code and global sparsening.

| Code | KCs per odour | `a/b`, `a'/b'`, `g` | silent on the bank | answer 10 or more | z A-lure | z A-B | B share over chance |
|---|---:|---|---:|---:|---:|---:|---:|
| declared | 15.0% | 20.6, 11.1, 10.3% | 44% | 15.5% | 1.16 | 0.57 | 4.8 |
| `V_GRADED` 5 | 6.6% | 10.1, 4.2, 3.6% | 65% | 5.1% | 1.10 | 0.52 | 11.2 |
| homeostatic | 8.7% | 11.1, 6.7, 6.8% | 29% | 1.3% | 0.96 | 0.13 | 3.0 |
| recorded | 6 +- 5% | 4.1, 10.7, 2.3% | | about 3% | 0.54 | r 0.11 to 0.15 | |

The recorded row is Turner 2008, Chen 2026's normal-sleep similar z on calcium over all ROIs, and
Campbell 2013's dissimilar population r. The calibrated dissimilar r, 0.12, lands in Campbell's
range untargeted. The similar pair stays input-limited, section 3, item 6. The class order needs
class set points or Inada's excitability order, since one set point for every KC cannot produce it.

The benchmark's own comparators ran 19A's schedule on each code. The declared rows reproduce 19A's
comparator table exactly.

| Code | Shen 2023 sparing, novel lures, lure | Coupled store 1 deep, the same three |
|---|---|---|
| declared | 0.36, 1.72, 0.84 | 0.03, 0.99, 0.96 |
| `V_GRADED` 3 | 0.51, 1.19, 0.79 | 0.18, 0.52, 0.91 |
| homeostatic | 0.76, 1.44, 0.78 | 0.43, 0.48, 0.89 |

On the network, twelve individuals ran the full stream against frozen twins, with the readout
recalibrated and the level re-solved on Hige's development bar as `benchmark.level_block` does.

| Metric | Declared, rerun | Homeostatic | 19A's bound |
|---|---:|---:|---|
| KC-to-MBON level solved at the rest | 2.002 | 4.819 | Hige's 244.8 pC |
| acquisition, A's Delta d | 0.608 [0.41, 0.86] | 0.447 [0.28, 0.62] | above 0 |
| discrimination | 0.099 [-0.14, 0.35] | 0.158 [-0.01, 0.33] | above 0 |
| lure, of A | 0.837 [0.53, 1.31] | 0.646 [0.44, 1.02] | at most 0.5 |
| outcome, B | -0.633 [-0.83, -0.44] | -0.102 [-0.16, -0.05] | below 0 |
| sparing | 0.082 [-0.35, 0.51] | 0.853 [0.46, 1.66] | at least 0.8 |
| reversed within 4 | 0.333 | 0.750 | at least 0.5 |
| extinction | 0.116 | -0.113 | at least 0.2 |
| novel lures at 16 | 0.544 [0.24, 0.86] | 0.139 [0.01, 0.30] | at most 0.5 |
| stream odours under one naive MBON05 spike | 3 | 1 | none |

The declared rerun matches 19A's recorded candidate on every metric, largest gap 0. Under
calibration, sparing and novel lures pass for the first time and the lure improves. B's punishment
costs A's MBON11 drive 3%, where the declared code cost 23%.

Two numbers fall, and they locate the next constraint. B's punishment lowers B's own MBON11 drive
10%, 14.42 to 13.00 spikes, where the declared code lost 36%, because the declared write landed on
the hub cells that drive MBON11 hardest. B's aversion, -0.10, sits inside the 0.15 SD that one read
moves, so the reversal count is noise and not learning. Acquisition falls for the same reason. On
private addresses a write of about 10% per episode is small, which is item 3 of section 3.
Extinction still fails, since no omission signal exists.

## 3. What is missing for continual learning

Ranked by what limits the benchmark, not by biological completeness.

1. **Operating points set by homeostasis, not by pins.** Every step since 10 met an
   operating-point failure. PNs were silent at the SIZ, DM1 was driven five to eight times, KCs ran
   at 15% in the wrong class order, MBON11 needed six times the anatomy rule, and MBON05 fired 4
   spikes. Each got a pin fitted to one figure. Biology sets these by control toward activity
   targets. The MB compensates imposed APL inhibition by raising KC excitation and lowering APL
   drive (Apostolopoulou and Lin 2020), and equalized KC activity keeps representations separable
   (Abdelrahman 2021). Connectivity alone does not constrain dynamics, while a few recorded
   activities do (Beiran and Litwin-Kumar 2025). Set points are that constraint, at almost no cost.
   Outside the KCs, forced DAN tonic spikes survive any inhibition, so no DAN can dip, defect 1.
   MBONs are silent at rest, though Hige subtracted a spontaneous rate. Non-plastic MBONs run at 31%
   of the calibrated drive, defect 2.
2. **The memory system is the compartment array.** Gamma1pedc keeps one odour and decays within
   a day. Alpha1 keeps at least two and is the hardest to overwrite (Aso and Rubin 2016). Updating
   writes a new opposite trace elsewhere and leaves the old one. Aversive extinction needs PAM DANs
   and the M4b' and M6 MBONs, whose activation excites gamma-5 DANs. It keeps MVP2's depression
   and adds one in M6 (Felsenberg 2018). Appetitive extinction runs through V2 MBONs and PPL1
   (Felsenberg 2017). An MBON-alpha1 to PAM-alpha1 loop consolidates in the first hour (Ichinose
   2015). In the larval connectome, feedback carries over half the input of many DANs, and in
   models removing it degrades extinction and second-order learning (Eschbach 2020, Jiang and
   Litwin-Kumar 2021). The benchmark writes only KC-to-MBON05 and KC-to-MBON11, 4 of 97 MBON cells.
   It never labels the beta, beta' and alpha' compartments, so their DANs never dose, and it reads
   two outputs. 9R's "a spared association needs a readout or circuit change" names this gap.
3. **A write the size of one shot.** One pairing removes 80 +- 5.7% of a gamma1pedc MBON's odour
   spikes and 90 +- 3.7% of its charge, for at least 40 min (Hige 2015). The working rule transfers
   35% there, step 4. A 19A episode removes about 10% of the cued gamma-4 strength, mean log
   -0.108. Part of the gap is `benchmark.GEOMETRY`. Its 500 ms odour ends before three of its four
   bursts, at +700, +1,200 and +1,700 ms. Handler's explant pins and Hige's in-vivo LTD are two
   preparations, and the rule was fit on one and scored on the other. A sparse code wants a
   near-saturating write.
4. **The APL's geometry and state.** 84.5% of APL-to-KC contacts sit in the lobes and peduncle,
   yet each inhibits the KC's only spiking compartment. In the calyx alone, `a/b` and `a'/b'` take
   5.3 and 5.5 contacts per KC. The `a/b` excess that [the KC frame](../mushroom-body/kc-frame.md)
   attributes to "33.6 APL synapses against 64.7" therefore comes from the point reduction. APL
   activity is local, with a space constant near 50 um (Amin 2020). Sleep loss raises the similar
   pair from z 0.54 to 1.05, which Chen 2026 attribute to an SK afterhyperpolarization in the APL,
   with KC excitability unchanged. Blocking the APL raises the similar-pair correlation from about
   0.57 to 0.69 (Lin 2014). The model's 1.16 is the sleep-deprived value, and no global APL arm
   moves it.
5. **Neuromodulation beyond the write.** Dopamine acts only on plasticity here. Four operations
   with recorded effects are absent. PPL1 dopamine suppresses the APL through DD2R during pairing,
   and learning needs it (Zhou 2019). Octopamine reinforces short-term sweet memory through OAMB on
   PAM cells (Burke 2012), and step 14's census found an octopaminergic cell, OA-VUMa2, among the
   largest two-hop intermediates, with no OAMB operation to use it. DPM releases GABA and 5-HT and
   not dopamine (Haynes 2015), but MaleCNS types it dopaminergic, so its 32,795 KC synapses carry
   nothing. Dopamine-driven forgetting depends on arousal and sleep (Berry 2012, 2015).
6. **The input front end, which limits the lure.** `kenyon.pn_rate` omits Olsen's Eq 2 term,
   s = 10.63 times the summed ORN rates over 190. DoOR's untested pairs enter as 0 Hz, and A and the
   lure share their unmeasured set. Blends are dose-added, and sister PNs draw independently. Eq 2
   removes the saturation but neither the hub cells, section 1, nor the similar pair, whose MBON05
   share with A rises to 0.883 under it.

Another slow variable per synapse, replay, protein synthesis and a body are not missing yet. 9R
measured the first, and its gains are small beside the code's.

## 4. Defects

| # | Where | Defect | Consequence |
|---|---|---|---|
| 1 | `learning.tonic_stimuli` with `driven=True`, `lif.py:944`, the forced branch of `kernel.cu` | Tonic DAN spikes are forced and survive inhibition | No dip below tonic, so step 14's missing omission signal is partly built in |
| 2 | `loop.level_table` | Every KC-to-MBON edge runs at 2.002, and the rest efficacy near 3.27 lifts only the 4 plastic cells | 93 MBON cells, MBON01's gamma-5 extinction path among them, run at 31% of 13A's calibrated drive |
| 3 | MaleCNS `consensus_nt` | DPM is typed dopaminergic | DPM's 32,795 synapses onto KCs and 3,521 onto the APL carry nothing |
| 4 | the point KC | Lobe APL input inhibits the spiking compartment | The KC class order is an artifact |
| 5 | `benchmark.GEOMETRY` | A 500 ms odour with bursts to +1.7 s | Three of four bursts arrive after the odour |
| 6 | `lif.py:966` | `V_GRADED` is read as a global inside `@njit(cache=True)` and in spawned workers | Any `--graded` arm without a card silently runs at 10 |
| 7 | `validation/heldout.py` | Held-out balanced accuracy is 0.516 to 0.522 against chance at 0.5. Shiu's own model scores 0.829 on the same screen under the repository's rules | Track A's integration test sits below its comparison model |
| 8 | `build_heldout.py:61` | `startswith("Yes")` calls "Yes (Flood 2013) No (Shiu, Sterne 2022)" required | A contested label is scored as required |
| 9 | `teacher.py:514`, `benchmark.py:907` | Mean log strength counts edges with no gamma-4 synapse at `W_START` | teacher.md's 2.84 against 3.19 is diluted. The synapse-weighted -0.108 is not |
| 10 | `data/learning-rest.json` | Three starts give w* 3.268, 3.248 and 3.588 | The rest is identified only to about 10% |

## 5. How to-do should change

Keep steps 1 to 14, both scorecards and the requirements. Replace "13B next" with this order.

| Order | Step | Work | Complete when |
|---|---|---|---|
| 1 | **20, operating points** | Set KC excitability to a lifetime-sparseness set point on an ensemble disjoint from every benchmark odour, frozen during experiments, with class set points and PN-to-KC scaling as arms. Split APL-to-KC input into calyx and lobe. Give DANs membrane-generated tonic activity and MBONs their recorded spontaneous rates, with one level for every KC-to-MBON edge. Add Olsen's Eq 2, mask DoOR's gaps and correct DPM's transmitter | Turner's rows, Campbell's dissimilar r and a DAN that dips under inhibition, all held out. 19A and the physiology scorecard rerun, with Shiu's screen as a floor |
| 2 | **21, the compartment array**, 19C moved forward | Label every compartment and make it plastic, dose from every DAN type, read every MBON through Aso 2014b's valences, keep feedback live | Aso and Rubin's retention and capacity, Felsenberg 2018's two traces and Ichinose's window as development and held-out rows. 19A's sparing, reversal and extinction |
| 3 | **22, the one-shot write** | Fit Hige's in-vivo LTD beside Handler's pins as two preparation contracts, and give each episode an odour that spans its reinforcement | One pairing within Hige's 80 to 90%, with each acquisition reported beside its write |
| 4 | **14R and 14C** from the concurrent review, on step 20's DANs | Acute feedback forks, dopamine on the APL, octopamine on PAM | Outcome and omission responses predict the next write |
| 5 | 19B, then 16's context input, 17 and 18 | As written | As written |
| parallel | 13B and 15 | Reconstruction and transfer, on step 20's set points brain-wide | The whole brain at or above Shiu's own screen before "lower level" is claimed |

This is the fastest route. Step 20's KC half exists in outline here and costs minutes on the card.
Step 21 reuses the rule and the kernel, step 22 is a refit, and 14R needs step 20's DANs.

## 6. The single recipe, an opinion

The mushroom body, the cerebellum, the electrosensory lobe and the octopus vertical lobe share one
plan. They expand input into many sparse units, write with a gated local rule onto a few outputs,
run several outputs at different speeds, and let outputs teach the teachers. One-shot learning comes
from a large write on a private address. Continual learning comes from addresses that stay private,
and from contradictions written beside old traces instead of over them. The part a connectome
cannot show is the upkeep that keeps addresses private. That upkeep is homeostasis on the fast
scale and sleep on the slow one, and Chen found that sleep loss removes the APL-dependent separation
of similar odours. Silicon poses no obstacle to any of it. The model lacks a controller, not a
molecule.

## Reproduction

The scripts sit outside the repository in `%TEMP%/l2f-review/` and import `learn2fly` at `805d24d`.

- `codes_at.py <v>` runs `benchmark.codes` at `lif.V_GRADED` v, on the GPU only, see defect 6.
  `codes_eq2.py` runs it with `representation.rates` replaced by Olsen's Eq 2.
- `pn_stats.py` and `hubs.py` measure the PN common input and the hub cells' anatomy.
- `ensemble.py` draws the 96 odorants. `homeo.py calib h06` runs one calibration pass and
  `homeo.py eval h06` the held-out bank. Both wrap `lif.rules` to add per-KC threshold offsets.
- `compare.py` replays 19A's schedule through `benchmark.replay` and `benchmark.summary`.
- `net.py none 2.002` reproduces 19A's candidate to the digit, and `net.py h06` runs the
  calibrated arm. Offsets apply to every graph with the circuit's neuron count, since
  `benchmark.configured` derives new graph objects.

## Sources

Hige 2015 Neuron 88:985. Aso and Rubin 2016 eLife 5:e16135. Felsenberg 2017 Nature 544:240 and
2018 Cell 175:709. Ichinose 2015 eLife 4:e10719. Eschbach 2020 Nat Neurosci 23:544. Jiang and
Litwin-Kumar 2021 PLoS Comput Biol 17:e1009205. Turner 2008 J Neurophysiol 99:734. Honegger 2011 J
Neurosci 31:11772. Campbell 2013 J Neurosci 33:10568. Lin 2014 Nat Neurosci 17:559. Chen 2026 Curr
Biol 36:1633. Amin 2020 eLife 9:e56954. Inada 2017 Neuron 95:357. Olsen 2010 Neuron 66:287.
Apostolopoulou and Lin 2020 PNAS 117:16606. Abdelrahman 2021 PNAS 118:e2102158118. Beiran and
Litwin-Kumar 2025 Nat Neurosci 28:2561. Zhou 2019 PNAS 116:5118. Haynes 2015 eLife 4:e03868. Burke
2012 Nature 492:433. Berry 2012 Neuron 74:530 and 2015 Cell 161:1656. Shiu 2024 Nature 634:210.
