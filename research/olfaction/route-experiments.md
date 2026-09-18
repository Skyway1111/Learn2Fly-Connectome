# Electrical-route exclusions and gain experiments, step 9f

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## The lobe alone with the eLN rows in

`data/run_9e.py`, phase 3, `data/operating-9e.log` (the rest rates) and
`data/operating-9e-local.log` (the probe columns on the masked background draw, [method constraints](methods-and-candidates.md)),
three seeds, every 9e instrument in place, the physiological gain 0.1130. The transform, the
withheld check, ran on the recording's axes at 3/8, 1/2 and 1 of it.

| gain | fraction | PN Hz | PN median | in 1-5 | active | LN Hz | EPSP mV | 10th | PN mV |
|---|---|---|---|---|---|---|---|---|---|
| 0.0035 | 1/32 | 0.00 | 0 | 0 | 0 | 0.00 | 0.07 | 0.59 | -44.8 |
| 0.0071 | 1/16 | 0.00 | 0 | 0 | 0 | 0.00 | 0.13 | 0.59 | -44.7 |
| 0.0141 | 1/8 | 0.00 | 0 | 0 | 0 | 0.00 | 0.27 | 0.59 | -44.6 |
| 0.0282 | 1/4 | 0.04 | 0 | 0.01 | 0.01 | 0.00 | 0.52 | 0.59 | -44.5 |
| 0.0353 | 5/16, exploratory | 0.06 | 0 | 0.01 | 0.02 | 0.01 | 0.64 | 0.59 | -44.5 |
| 0.0424 | 3/8, exploratory | 0.11 | 0 | 0.02 | 0.03 | 0.05 | 0.75 | 0.59 | -44.4 |
| 0.0565 | 1/2 | 0.24 | 0 | 0.02 | 0.04 | 0.15 | 0.98 | 0.59 | -44.3 |
| 0.1130 | 1 | 1.45 | 0 | 0.02 | 0.10 | 1.63 | 1.79 | 0.61 | -45.3 |

With the two cholinergic eLN limbs zeroed the lobe never ignites, at no gain up to the
physiological one, where 9e's phase 2 had it at PN 126 and LN 224 Hz: the loop the audit
named is the ignition, on the repaired instruments as on the old ones. The retained configuration has low PN activity. The cholinergic PNs' mean reaches the recorded 1 to 5 Hz only at the
physiological gain (1.45), and there the median is 0, 2% of the PNs rest inside 1 to 5 and 10%
fire at all; the LNs rest at 1.6 Hz against 2.3 to 4.6. The pre-correction runs on the old
instruments had PN 6.7 and LN 11.2 at the physiological gain; the leak solved down under the
ORN drive takes that away, since a PN now sits 23 mV under its recorded rest with the drive
adding the 23 back, and fluctuations alone carry it to threshold. The per-PN score the plan
asked for fails at every fraction, as predicted: the mean was carried by a tenth of the PNs on
the old instruments and by a tenth on the new.

The transform, r 0.41, 0.42 and 0.57 at 3/8, 1/2 and 1 with RMS 154, 149 and 138 Hz against
the bar of 0.8 and 87 Hz: the PN rises with the ORN rate from 50 Hz of input and saturates,
the recording's shape, at 20 to 50 Hz where the recording sits at 140 to 260. Three to five
times too weak at every gain, as the audit read it on the old axes. The two candidates the
plan names for this case are the section after the full graph.

## The full graph: the static read and the gate

`data/run_9f.py`, `data/operating-9f.log`. The static read over the grid and the two
exploratory fractions, three seeds, the class defaults with no fitted field beside gain, the
sensory afferents as terminals (the unforced denominator 149,210 of 165,122):

| gain | fraction | net Hz | PN | LN | KC | ring | DN | MN9 sugar | return | censored of 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0035 to 0.0282 | 1/32 to 1/4 | 0.000 | 0.00 to 0.01 | 0.00 | 0 | 0 | 0 | 0.00 | 0.000 | 0 |
| 0.0353 | 5/16, exploratory | 0.000 | 0.03 | 0.00 | 0 | 0 | 0 | 0.00 | 0.000 | 0 |
| 0.0424 | 3/8, exploratory | 0.000 | 0.06 | 0.02 | 0 | 0 | 0 | 0.00 | 0.000 | 0 |
| 0.0565 | 1/2 | 0.003 | 0.15 | 0.14 | 0.00 | 0.00 | 0.00 | 81.8 | 0.241 | 0 |
| 0.1130 | 1 | censored | | | | | | | | 9 |

The gate on six seeds with both nulls at 5/16, 3/8 and 1/2. At 5/16 and 3/8 the brain is
silent and MN9 never fires: red on the two MN9 floors. At 1/2, the absolute gain 0.0565 the
pre-correction 5/16 of the old anchor was, the real wiring passes 13 of 15 checks on every seed:
rest 0.002 to 0.004 Hz, MN9 78 to 85 Hz under sugar, 0 under bitter, the GF drive 2.58 mV with
no stray spike, the network under 0.01 Hz under the loom, the return within 0.24 Hz. The two
misses: the weak-sugar dose, MN9 at 0 Hz under 20 Hz sugar on every seed, the miss the audit
predicted; and the sugar-plus-bitter margin, which passes on five seeds and reads -1.8 Hz on
seed 4. The mixed null fails every MN9 reflex on every seed and the GF drive (0 to 0.2 mV); the
within-type null feeds (MN9 49 to 93 Hz) with the weak dose and the drive red, the type-level
result of step 3 again. The antennal lobe at rest reads cholinergic PN 0.12 to 0.36 Hz, GABA LN
0.16 to 0.52 and glutamate LN 0.03 to 0.14 against the fly's 1 to 5 and 2.3 to 4.6: the lobe
is quiet by a factor of ten where 9b's was ignited by a factor of thirty, and the gain the
network rests at is half the gain calibrated to the PN unitary EPSP. That is the landscape 9g's
controller was asked for: between 1/2 and 1 the network goes from 0.003 Hz to censored, and
the recorded families sit under their targets at the greenest gain.

The plan's success criterion for 9f, the gate green on six seeds at a grid gain with the
nulls red, is not met: 13 of 15 at 1/2, the weak-sugar dose and one seed's bitter margin
short. The nulls are red. Two exploratory reads above 1/2 (`data/run_9g.py`,
`data/operating-9g.log`, three seeds, no nulls) locate the window's top. At 5/8 (0.0706) the
brain rests at 0.006 to 0.044 Hz and the weak dose passes on two seeds (MN9 34 to 43 Hz), but
sugar ignites the network (5 Hz through the trial, 11 to 13 Hz above rest after it ends, MN9
28 to 38 Hz a second later) and bitter fires MN9 at 41 to 47 Hz. At 3/4 (0.0847) the rest
itself is ignited at 16 to 17 Hz, with the cholinergic PNs at 1.9 to 2.6 Hz and the GABA LNs
at 0.5 to 0.6. The window with the brain at rest and MN9 firing is 1/2 to under 5/8 of the
physiological gain, 0.057 to 0.07, and the weak dose and the bitter margin trade against the
return inside it.

### At the frozen model

`reflexes.PARAMS` is the class defaults at gain 0.0565 since 15a's phase B, on the phase A
kernel with its 1 s baseline. `python -m learn2fly.validation.reflexes`, six seeds, both nulls,
`data/reflexes-15a-B.log`, 140 s: the real wiring passes 14 of 15, the weak-sugar dose the
one miss (MN9 0 Hz on every seed); the bitter margin now passes on all six (6 to 20 Hz), so
9f's one red seed was seed spread. Rest 0.001 to 0.003 Hz, MN9 81 to 89 Hz under sugar, 0
under bitter, the GF drive 2.58 mV with no spike, the return within 0.25 Hz, the cholinergic
PNs 0.07 to 0.29 Hz and the GABA LNs 0 to 0.42 at rest. The mixed null fails every MN9 and
GF check on every seed; the within-type null feeds (the MN9 drive on six seeds) and fails
the rest. `python -m learn2fly.vision.polarity` (`data/polarity-15a-B.log`) reads the wiring's 0.741 against
the permutation null's 0.499, p 0.002, unchanged: it runs no kernel.

## The transform's two candidates, on the lobe alone

`data/run_9f_candidates.py`, `data/operating-9f-candidates.log`, three seeds, the transform
withheld from both.

- **A, the ORN-to-PN route's own constant.** Kazama and Wilson 2008's unitary EPSP fixes the
  ORN-to-PN synapse at the physiological gain; with the network at 3/8, that route carries a
  `ROUTES` share of 8/3. The lobe rests at PN 0.05 and LN 0.00 Hz; the transform lifts to 30
  to 75 Hz at 100 Hz of ORN input and above, r 0.55 and RMS 129 Hz against the bars of 0.8
  and 87: fails, though nearer than any run at a single gain.
- **B, the depression constants against their train.** On the probe, Nagel 2015's (0.22, 893
  ms) read the tenth over first at 0.61 where Kazama and Wilson's 10 Hz train gives 0.34; a
  grid of five pairs reads 0.54 at best (0.50, 400 ms), with the 0.35 and 0.60 pairs above 1,
  since a PN firing at 1 Hz under the probe puts spikes in the difference trace. At (0.50,
  400) the transform falls to 10 to 25 Hz, r 0.52 and RMS 152: fails, and worse.

Joint interpretation. At 100 Hz of ORN input one release resource with Nagel's
constants settles at 5% of the synapse within 45 ms, so 40 ORNs at 100 Hz make 12 mV of steady
drive against a threshold 18 mV above rest, and the PN's peak 100 ms rate is the onset burst
alone. The recording's PN holds 150 to 250 Hz through that window. Nagel 2015's own model
rejects the single resource for the same reason and carries the sustained drive on a second,
curare-resistant component that barely depresses (r 0.0073, tau 33 s), beside presynaptic
inhibition that slows the fast component's depression. That is the named candidate for the
transform, a two-component ORN synapse with Nagel's constants, an addition to the class with a
recording beside it and a prediction it was not built on, and it is not in step 9's scope.
