# The learning loop's physiology: Cohn's sign and Hige's gain, step 13A

Roadmap step 13A's record. Every number is a model result from `python -m learn2fly.learning.loop`
at six seeds unless labelled. Evidence: `data/loop-13a.log` and its tables, the launch rerun
`data/teaching-13a-launch.log`, the scorecards `data/physiology-13a.log` and
`data/physiology-13a-candidate.log`, and the digitizer's `data/build-hige-13a.log`, bundle
`loop-13a`. Plan: [2026-09-17-loop](../../docs/plans/2026-09-17-loop.md). The odour rows run at
`kenyon.FRAME`, Inada's frame, at the 15 MOhm loading control
([KC frame](../mushroom-body/kc-frame.md)).

## The verdict

**The third branch, answered.** No arm moves the DANs at the frozen strengths, and the gain test
names the missing strength: the KC-to-MBON level. Hige's gamma1pedc charge fixes it at **6.381**,
with the APL-to-MBON weight at 0.5 and the APL at its loading control, the one loading that
reaches his inward current. The candidate holds four of five held-out charge rows, and at that
level MBON05's unitary EPSP reads 1.42 mV, 0.90 of Cassenaer's locust mean, the second
observable. Step 8 pinned that locust number alone at 6.936, 1.09 times this level. The candidate
is `loop.LEVEL` with `loop.APL_AT`, applied by context. `lif.ROUTES` and the anatomy do not change.

**The loop has an output, and the receptor sets its direction.** At the candidate MBON05 fires
2.0 to 3.7 spikes per odour trial at the frame, where the frozen circuit fires none. MBON05's
feedback alone moves the gamma-4 DANs, and MBON21 and MBON29 move nothing. On the frozen
inhibitory route one pairing raises the DANs' response to reinforcement by 0.024 spikes per cell
per pulse, step 8's backwards loop at a calibrated level. On the excitatory route, the one Cohn's
gamma-4 sign supports, the same
pairing lowers that response by a third, and the trained cue's DAN drive falls from 74.8 spikes to
5.0. That is the direction the published models predict.

**Two failures, each localized with its measurement.**

- **The resistance.** Hige's spike count needs MBON11 about six times as excitable as the anatomy
  rule makes it, at every threshold within 10 mV of the hold. A spike count reads resistance and
  threshold together. MBON-gamma1pedc's input resistance or threshold at Hige's hold decides it.
- **The sign.** No arm reproduces Cohn Fig 3D's four compartments. The frozen glutamate route
  inhibits gamma-4 in every read, and the whole brain live does not reverse it. The excitatory
  alternative gives gamma-4 and gamma-5 Cohn's sign and misses gamma-2 and gamma-3. MBON-gamma4
  activation with GluClalpha removed from the gamma-4 PAM cells decides the route.

## Sources

Observation, Cohn 2015 (PMC4732734) and its supplement's genotype table,
`data/papers/cohn-2015/mmc1.pdf`. Fig 3D drives `R53C03(gamma4 MBON)-LexA > LexAOP-P2X2`, injects
2 mM ATP "focally" onto the MBON's axons in vivo, and reads the DANs by sytGCaMP under TH and
DDC. The text: "multisynaptic interactions functionally link extrinsic neurons innervating
different compartments." Fig 3A drives the gamma-4 and gamma-5 DANs through R58E02 and inhibits the
gamma-2 and gamma-3 DANs. The paper does not state which cells besides MBON05's type R53C03 labels.

Observation, Hige 2015. MBON-gamma1pedc in vivo, OCT and MCH diluted "down to 2%" for 1 s, charge
and spontaneous-subtracted spikes over 0 to 1.4 s, held at -70 or -60 mV. `build_hige.py` now reads
Fig 3D and every bar's SEM from its upper cap. Fig 4's values are unchanged to the digit.

| Bar | Pipette | Chloride reversal, model frame | OCT, the CS+ | MCH, the CS- |
|---|---|---:|---:|---:|
| Fig 3D charge, pC, n 5 | cesium, KCl 1 and QX-314 | -109.35 mV | 248.5 +- 39.5 | 273.0 +- 46.0 |
| Fig 4H charge, pC, n 6 | potassium, CaCl2 0.1, both modes | -150.70 mV | 244.8 +- 26.0 | 229.0 +- 26.0 |
| Fig 4E spikes, n 6 | the same cells in current clamp | -150.70 mV | 115.1 +- 11.0 | 110.1 +- 11.5 |

The digitized Fig 3D has OCT's charge falling 89.9%, against the text's 90% +- 3.7%.

## The gain test

The gain test reads MBON11, the gamma1pedc output of the `learning.HIGE` circuit, under Hige's
odours through the dose model at his 2% plus `HALLEM_FLOW`. The clamp arms remove MBON11's
threshold, as QX-314 and his 100 Hz filter do. The charge is the mixed current at the hold over his
window, less the pre-window's. L is one route row on every KC-to-MBON edge. A scales every
APL-to-MBON edge.

Model result, L solved on Fig 4H's OCT bar at -60 mV for each A, and the held-out charge rows in pC:

| A | L | 3D OCT | 3D MCH | 4H MCH | gap OCT | gap MCH | MBON11 unitary, mV |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 8.331 | **367.5** | 252.3 | **175.4** | **124.1** | 76.9 | 0.82 |
| 0.5 | 6.381 | 312.9 | 214.7 | **173.6** | 68.6 | 41.0 | 0.63 |
| 0.2 | 5.205 | 280.6 | 191.4 | **171.9** | 34.9 | 19.5 | **0.52** |
| 0.0 | 4.412 | 257.9 | **175.9** | **171.0** | 12.6 | 4.9 | **0.44** |

Bold marks a miss. A charge row holds within 2 SEM of its bar, and the unitary holds inside
Cassenaer's 0.55 to 4 mV. The gap is Fig 3D less Fig 4H at one cue: 3.7 +- 47.3 pC for OCT and
44.0 +- 53.0 for MCH. Resistance does not enter a clamp read, so the charge rows choose A. A 0.5
and A 0.2 hold every row but Fig 4H's MCH, and A 1 and A 0 fail two or three. The tie-break, fixed
after the first run, takes the weight nearer the anatomy, 0.5, with 0.2 as its bracket.
Hige's holds are a second bracket. At -70 mV the four levels are 6.595, 5.129, 4.247 and 3.657,
so the declared level spans 5.129 to 6.381 across his two holds.

**The APL loading is the third candidate, and it is decided.** At Chen's recorded 120 MOhm APL,
Hige's odours activate under 1% of each KC class in his window, against 16 to 28% at the loading
control. MBON11 then carries an outward -288.8 pC for OCT at L 1 and -283.7 at L 8. No level
reaches Hige's inward trace at the recorded APL, so the level holds only at the loading control.

**At the frozen level the model records the wrong current.** With A at the anatomy and L at 1,
MBON11's charge under Hige's potassium pipette is -166.8 pC for OCT and -103.3 for MCH. That is an
outward current where he recorded 245 and 229 pC inward. The APL shunt at that pipette's chloride
outweighs the excitation.

**MCH misses on the representation.** L cancels in the MCH to OCT ratio. The model reads 0.711 on
Fig 4H against Hige's 0.935, and 0.686 on Fig 3D against 1.098. Fig 4H's MCH row misses by 2.1 SEM
at every A. The dose model keeps DoOR's merged consensus for 4-methylcyclohexanol, which Hallem
never screened ([the dose model](../olfaction/dose-model.md)), so the ratio belongs to the entry.

**The spike row reads the resistance and the threshold together.** MBON11 is held at -60 mV under
the potassium pipette. CS+ spikes at each solved level, against Hige's band of 93 to 137:

| Resistance | Threshold, mV | A 0 | A 0.2 | A 0.5 | A 1 |
|---|---:|---:|---:|---:|---:|
| anatomy rule, 0.155 GOhm | -40, the rule's 20 over the hold | 26.2 | 22.0 | 18.0 | 15.0 |
| anatomy rule | -45 | 48.5 | 43.5 | 36.0 | 31.5 |
| anatomy rule | -50 | 79.7 | 72.3 | 65.0 | 57.0 |
| Hafez 2023, 926 MOhm | -40 | 149.7 | **130.0** | **105.7** | 81.2 |
| Hafez 2023 | -45 | 178.7 | 163.7 | 142.7 | **116.5** |

Bold marks a count inside the band. The anatomy rule reaches at most 80 spikes at any threshold
within 10 mV of the hold. The recorded MBON's 926 MOhm reaches the band at the rule's own
threshold at A 0.5 and A 0.2, and its unitaries, 3.55 and 2.94 mV, stay inside the locust range.
That transfer contradicts the rule its own recording anchors. MBON-alpha3's R x N is 5,582 GOhm.syn
against the pinned mean of 4,295, so the rule nearly holds there. MBON11's 0.155 GOhm comes from its
27,730 input synapses, and MBON-alpha3's R x N puts it at 0.209 GOhm. The spike count therefore
identifies no resistance. It says MBON11 is about six times as excitable as the point unit under
either anchor, at every threshold the arm tests.

Assumption, conditional on the frame. The KC drive is the frame's, 15.0% of KCs recruited against
Turner's 6%, and L scales against that drive. At Turner's recruitment the level would be higher.
Unsupported: the recording site. A point unit has no dendrite. An imperfect space clamp only lowers
a recorded charge, so on that account the level is a floor.

## The sign test

The sign test forces spikes at 20 Hz for 1 s on every cell of each driver's types. The read is the
DANs' mean voltage over the drive less the pre-window's, called where it clears 2 SE. The
monosynaptic arm silences every other output. The circuit arm runs `kenyon.mushroom_body` live, and
the brain arm runs the whole graph live.

Model result, calls per compartment on the whole brain, against Cohn's g2 -, g3 -, g4 +, g5 +:

| Driver | MBON05's DAN route | g2 | g3 | g4, mV | g5 | Cohn's signs held |
|---|---|---:|---:|---:|---:|---:|
| MBON05 | inhibitory, the frozen GluClalpha route | - | - | -0.163 | - | 2 of 4 |
| MBON05 | excitatory, the alternative | + | + | +1.062 | + | 2 of 4 |
| MBON21 and MBON29 | either route | + | +, 1.07 mV | +0.076 | + | 2 of 4 |
| all three | inhibitory | + | + | -0.075 | - | 0 of 4 |

The monosynaptic arm gives the frozen route -0.154 mV on gamma-4, and the brain live gives -0.163.
The network deepens the inhibition and does not reverse it. At 50 Hz every call keeps its sign.

Model result, the census. MBON05 supplies -9.2e-3 of the gamma-4 DANs' input directly and -1.8e-3
through one intermediate. The largest intermediate is the gamma KCs, whose axons take MBON05's
glutamate, at -1.8e-3. The largest excitatory one is MBON30, a disinhibition, at +3.2e-4. The pair's
largest share is direct and excitatory onto gamma-3, +9.25e-3. If R53C03 labelled the pair, the
gamma-3 DANs would be excited, and Cohn reads them inhibited.

Unsupported: Cohn Fig 3A. A dopaminergic spike lands on the modulatory state that only the
plasticity rule reads, `lif`'s event loop, so no DAN changes another cell's membrane. The gamma-4
and gamma-5 PAM cells reach PAM12 through 44 synapses and PPL103 through 4. Cohn's Fig 3A pattern
together with the excitatory route would give all four signs, and the model has no operation to
test that pair on.

## The loop at the candidate

The loop runs on step 8's teaching arm: the 5% cue at 100 Hz with the 2 nS optical probe, now
keyed. `Runner.trial(stream=...)` draws one raster per segment for the two probes and another for
the two cue reads. A shared raster does not share the start state, since the pairing's 25 s leave
the network in another state. The all-silenced arm reads that drift, and every move is read
against it.

Model result, spikes per gamma-4 DAN per pulse, and the DAN set's spikes under the cue alone:

| Configuration | Silenced | Probe before | Probe after | Through feedback | Cue untrained | Cue trained |
|---|---|---:|---:|---:|---:|---:|
| frozen | any arm | 0.708333 | 0.709677 | 0 | 8.67 | 8.67 |
| candidate | none | 0.654570 | 0.676075 | +0.024194 | 1.00 | 5.00 |
| candidate | MBON05 | 0.681452 | 0.676075 | -0.002688 | 5.17 | 5.00 |
| candidate | MBON21 and MBON29 | 0.654570 | 0.676075 | +0.024194 | 1.00 | 5.00 |
| candidate | all three | 0.678763 | 0.676075 | 0 | 5.17 | 5.00 |
| candidate, excitatory route | none | 1.002688 | 0.676075 | **-0.323925** | **74.83** | 5.00 |
| candidate, excitatory route | all three | 0.678763 | 0.676075 | 0 | 5.17 | 5.00 |

At the frozen strengths every arm moves by the same 0.00134, the drift, and nothing moves through
feedback. At the candidate, silencing MBON05 raises the DANs' untrained cue response from 1.0 to
5.2 spikes, and their inhibitory conductance falls from 0.143 to 0.091 nS. Silencing the pair
changes neither. After the pairing the cued strength is depressed and MBON05's feedback is gone in
every arm. The reinforcement response rises 0.024 spikes per cell per pulse through feedback.

On the excitatory route MBON05 drives the DANs instead of holding them down. Before the pairing
every gamma-4 DAN fires on every pulse, 1.003 spikes per cell, and the untrained cue alone drives
the set to 74.8 spikes in the read window. The pairing depresses the cued strength, so the trained
cue drives 5.0 spikes and the reinforcement response falls 0.324 spikes per cell per pulse through
feedback, thirteen times the inhibitory route's move and of the opposite sign. The untrained cue's
own DAN drive is a cost: before any reinforcement the cue releases dopamine, so the rule would
write on cue-only reads under this route. Step 14 has to read that write.

Model result, the outputs under 12R's odours at the frame and Turner's dilution, spikes per trial:

| Configuration | MBON05, 4O:1M, 1O:4M, PA | MBON21, 4O:1M | MBON29, 4O:1M | gamma-4 DAN peak, mV |
|---|---|---:|---:|---:|
| frozen | 0.00, 0.00, 0.00 | 0.00 | 0.00 | -38.1 |
| candidate | 3.67, 2.83, 2.00 | 7.83 | 1.67 | -41.0 |
| candidate, MBON05 at 926 MOhm | 21.83, 18.67, 7.50 | 6.50 | 1.50 | -42.8 |

No DAN fires under a plain odour in any configuration. Under the candidate the gamma-3 cell's peak
rises 5 mV through the pair's direct route.

Model result, launch convergence at the candidate. At 10 and 50 ms every column equals the 2 ms
arm: the teaching signal of 0.649194 spikes per cell per pulse, the dose, and the charge within the
trial CV of 0.014. The device block differs by one DAN spike over the batch, 0.00269 per cell per
pulse and 0.41% of the dose. The exact bounds score that as two misses. At step 8's level the block
matched. At this level MBON05 fires 103 spikes per read, and a rule schedule 0.2 ms finer flips one
DAN spike. A loop claim at the candidate rests on the host arms.

## The scorecard

The candidate applies by context, so `lif` does not change and the frozen scorecard is the
model's. `python -m learn2fly.validation.physiology`, and the same command with `--candidate`,
which puts the level on every KC-to-MBON edge of the whole graph and the weight on every
APL-to-MBON edge, print one row at six seeds.

| Scorecard | Gate failures | Held-out BA | GF R2 | LC4 decay, ms | Propagation BA | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| frozen | 17 | 0.522 | 0.52 | 10 | 0.723 | 0.529 |
| 13A's candidate | 17 | 0.522 | 0.52 | 10 | 0.723 | 0.529 |

Both also read 3 IS-P misses, 6 of 6 picrotoxin runs censored, and no E-PG or P-EN2 ignition,
against LC4's recorded 9 ms. No column moves at printed precision, so the candidate costs the
whole-brain gate nothing. The held-out 0.522 is HEAD's before this step, where step 3 recorded
0.516 at its own revision.

## Open experiments

1. MBON-gamma1pedc's input resistance and threshold at Hige's -60 mV hold. A current step in his
   current-clamp preparation decides between the anatomy rule and a transfer.
2. The MBON05-to-PAM-gamma4 receptor. Drive MBON-gamma4 with GluClalpha knocked down in the gamma-4
   PAM cells, or with GluCl blocked. Excitation that survives or appears is the alternative route.
3. The DAN-to-DAN route of Cohn Fig 3A. It needs a dopamine operation on a membrane before it can
   be tested.
4. The APL-to-MBON weight rests on different cells in two figures, at 2 SEM. One cell recorded at
   both chlorides would fix it.
5. MCH's rates. A Hallem-style dose series for 4-methylcyclohexanol would move the MCH row from the
   entry's account to the gain's.

The level is conditional on the efficacy it was solved at, every strength 1. Under `TONIC` at the
rule's rest it reads Fig 4H's CS+ at 990 pC, and the same row solved there gives 2.002,
`benchmark.REST_LEVEL`, which holds three of the four bars ([the benchmark](benchmark.md)).
