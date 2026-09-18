# Instrument corrections and controller retests, steps 9e and 9g

Reference to the named historical models. Simulation outputs remain as run.
[Interpretation and unresolved tests](methods-and-candidates.md).

## After 9e: the seven instruments, the prediction before the rerun

The instruments as built, each with its test
in `tests/test_lif.py` or `tests/test_rules.py`:

| defect | fix | what changed in the numbers |
|---|---|---|
| a censored trial read as 100 Hz | `operating.rates` reads the record to the censor time and counts the flag; `iterate` returns `converged`, `bound`, `alternation`, `ignited` or `budget`, convergence only off the bounds | none until 9g |
| the PN's leak at its recorded rest | `lif.depolarisation`: for `IN_VIVO` (PN, LN, E-PG) the kernel's rest field is the recorded rest minus the forced drive's mean-field depolarisation, per neuron; the reset and the threshold stay on the recorded rest | the PN's leak sits 10 to 15 mV under -44.8 at the physiological gain, so the unitary EPSP is read from the leak and the physiological gain moves |
| the GABA-B share a voltage fraction at rest | `build_receptors.increment_share` runs Wilson and Laurent's pulse and Inada's light through the kernel's step and solves the two increments | PN slow share 0.0193 (was 0.1727): 0.24 nS at 563 ms against 12 nS at 5 ms; LN 5.4e-5 (was 0.0036), pinned at the PN's fast conductance since the LN rests 2.5 mV above `E_I`; KC 5.8e-4 (was 0.1376) |
| a spike zeroed `ge` and `gi` | the reset leaves them, and they decay through the refractory period on both kernels and in the Brian2 oracle; Shiu's `model.py` zeroes `g` in its reset, a current-synapse convention | a 1,500-synapse impulse fires the chain cell three times where it fired once |
| presynaptic inhibition divided release alone | the factor scales release probability: the spike carries `x f` and depletes by `release f` (Nagel 2015) | an inhibited terminal keeps more resource |
| the Bhandawat prediction above rest, the ORN rate added to 10.7 Hz | `transform` reads the peak with the rest inside it; `lif.forced` cuts the spontaneous background under any stimulus on the same cell, so a forced rate is the cell's rate | the committed tables gain their rest and lose 10.7 Hz of ORN drive |
| 157k unrecorded neurons at a 3.45 Hz target | `targets` is nan outside PN, LN, KC, ring and DN; `held` keeps everyone else | none until 9g |

Beside them: `by_family` applies rows by specificity with conjunction keys; the gate prints
PN and LN by transmitter and the unforced count; `print_static` drops censored quiet trials
from its return column; `propagation.readout` carries the censored flag as a lower bound;
`Stimulus.driven` keeps a central cell's threshold under an optogenetic drive
(`propagation.train`, the Kenyon light and current stimuli, the held-out activations).

**The prediction, committed before `data/run_9e.py` runs.** The rerun is 9b's local experiment
with the eLN rows held out of `ROUTES`, so the lobe is 9b's lobe on the repaired instruments.

- The reset change alone (phase 1): the ignition wall moves down by at most one grid step,
  since a kept conductance is more excitation per spike, and the ignited rates rise; the quiet
  rows change under 20%.
- All seven (phase 2): the postsynaptic route leaves the PNs firing, since the slow
  conductance-time on a PN falls from 23 times the fast to 2.2 times, so its PN row reads
  within a factor of two of the fast row at every gain. The fast and presynaptic rows still
  ignite from a quarter of the physiological gain, since the eLN loop is untouched here. The
  physiological gain falls, since the EPSP is read from the leak with 10 to 15 mV more driving
  force. No mechanism passes the per-PN score. The transform on the recording's axes reads
  100 Hz and above under fast and presynaptic at the physiological gain, the ignited rest
  inside it, and fails the r bar under every mechanism.
- 9f (phase 3, the eLN rows in): the lobe rests graded over the grid as the audit found, PN
  mean 0.3 to 7 Hz; the PN median stays under 1 Hz at every fraction, since the leak change
  lowers every PN and the mean was carried by a tenth of them; the transform rises with the
  ORN rate and saturates but stays two to four times under the recording, r under 0.8.

### Results, phase 1: the reset and refractory change alone

`data/operating-9e.log`, three seeds, the leak at the recorded rest, 9b's shares, the eLN
rows out; the physiological gain stays 0.1767. The columns: the cholinergic PNs' mean, median
and fraction inside 1 to 5 Hz and firing at all, the LN mean, the probed DM6 PN's mean
voltage over the 100 ms before its EPSP probe (the recorded rest -44.8). This phase's EPSP and
tenth columns were read on the split background draw ([method constraints](methods-and-candidates.md)) and are not reported.

| mechanism | gain | PN Hz | median | in 1-5 | active | LN Hz | PN mV |
|---|---|---|---|---|---|---|---|
| fast | 0.0055 | 0.00 | 0.00 | 0.00 | 0.00 | 0.21 | -43.7 |
| fast | 0.0110 | 0.03 | 0.00 | 0.00 | 0.01 | 0.78 | -42.9 |
| fast | 0.0221 | 0.28 | 0.00 | 0.01 | 0.02 | 1.45 | -41.5 |
| fast | 0.0442 | 75.7 | 43.3 | 0.02 | 0.59 | 158 | -29.6 |
| fast | 0.0883 | 127 | 158 | 0.02 | 0.67 | 217 | -28.5 |
| fast | 0.1767 | 170 | 234 | 0.02 | 0.69 | 266 | -30.9 |
| postsynaptic | 0.0055 to 0.0442 | 0.00 to 0.03 | 0 | 0 | 0.01 | 0.2 to 1.5 | -46.7 to -78.9 |
| postsynaptic | 0.0883, 0.1767 | 0.00 | 0 | 0 | 0 | 113, 137 | -83.8, -84.2 |
| presynaptic | 0.0055 to 0.0221 | 0.00 to 0.27 | 0 | 0.01 | 0.02 | 0.09 to 0.56 | -43.9 to -43.3 |
| presynaptic | 0.0442 to 0.1767 | 72 to 166 | 25 to 225 | 0.02 | 0.55 to 0.68 | 155 to 263 | -30.2 to -28.7 |

Against the prediction: the wall stays between 1/8 and 1/4, as predicted; the ignited rates
rise by a third (fast at the physiological gain, PN 170 against 124, LN 266 against 204),
more than the "under 20%" the quiet rows were given, though the quiet rows themselves move
by 0.1 Hz (PN 0.28 against 0.17 at 1/8, LN 1.45 against 1.23). The postsynaptic route at 9b's
shares still holds the PNs at 0 Hz with the probed PN at -84 mV, near `E_K`, the conversion
the audit named. The probed PN's rest sits 1 mV above -44.8 at the quiet gains, the ORN
drive's depolarisation on a leak that already equals the recorded rest.

### Results, phase 2: all seven instruments, the eLN rows still out

The leak solve moves the anchor: the DM6 PN's leak at the physiological gain is -67.8 mV, 23
mV under its recorded rest, and the unitary EPSP read from that leak reaches 6.19 mV at gain
0.1130 (was 0.1767), so the grid's absolute gains fall by 36%. Gouwens and Wilson's PN rests
near -65 corrected, -52 uncorrected, once ORN input is removed; the model's -67.8 uncorrected
says the model's spontaneous ORN drive depolarises the PN by 23 mV where the fly's does 7, the
same factor of three the audit's Bhandawat read found. The check the instrument was built
for holds: the probed PN's mean voltage at the quiet gains reads -44.8 to -44.5, within 1 mV
of the recording, under every mechanism.

The probe columns are `data/operating-9e-local.log`'s, read on the masked background draw.

| mechanism | gain | PN Hz | median | in 1-5 | active | LN Hz | EPSP | 10th | PN mV |
|---|---|---|---|---|---|---|---|---|---|
| every mechanism | 0.0035 to 0.0282 | 0.00 to 0.04 | 0 | 0 to 0.01 | 0 to 0.01 | 0.00 | 0.07 to 0.52 | 0.59 | -44.8 to -44.5 |
| fast | 0.0565 | 83.4 | 39.3 | 0.03 | 0.58 | 171 | 0.32 | 2.92 | -29.9 |
| fast | 0.1130 | 126 | 140 | 0.01 | 0.63 | 224 | 0.55 | 4.41 | -29.4 |
| postsynaptic | 0.0565 | 0.00 | 0 | 0 | 0 | 125 | 0.40 | 2.20 | -55.5 |
| postsynaptic | 0.1130 | 0.00 | 0 | 0 | 0 | 163 | 0.82 | 2.37 | -57.0 |
| presynaptic | 0.0565 | 76.4 | 8.7 | 0.02 | 0.53 | 165 | 0.01 | 1.00 | -30.3 |
| presynaptic | 0.1130 | 118 | 119 | 0.02 | 0.59 | 219 | 0.01 | 66.8 | -29.9 |

The probed EPSP at the quiet gains is 0.29 of the closed form, the terminal's steady release
under its own 10.7 Hz (Nagel's 0.22 and 893 ms give 0.32), and the train's tenth over first is
0.59 against Kazama and Wilson's 0.34 at every quiet gain, as 9b read it; on an ignited lobe
both columns are noise.

Against the prediction. The wall sits between 1/4 and 1/2 of the new physiological gain,
0.028 to 0.057, the same absolute gains as 9b's 1/8 to 1/4, so the leak solve did not move
it. Below the wall the lobe is dead, LN 0.00 at every quiet gain, since the LN's leak is
solved down under its ORN drive as the PN's is. The prediction that the postsynaptic route
would leave the PNs firing was wrong: at the ignited gains the LNs run at 125 to 163 Hz under
the eLN loop, and a 2% slow share at 563 ms under that rate still holds every PN at -56 mV, 30
mV under threshold. The three mechanisms cannot be told apart on this lobe until the loop
that ignites it is out, which is phase 3's question. The transform on the recording's axes
fails under every mechanism as predicted: under fast and presynaptic at the physiological
gain the PNs read 200 to 280 Hz flat across the ORN rate, the ignited rest inside them (r
-0.18 and -0.29, RMS 108 and 116 Hz); at a quarter of it nothing fires below 150 Hz of ORN
input but DM1, a step to 150 Hz (r 0.00, RMS 156); under postsynaptic every entry is 0.

Phase 3 with the eLN exclusions is recorded in [route experiments](route-experiments.md).

## 9g: the controller on the recorded families, the commitment before the run

The controller moves `d_i` for PN, LN, KC, ring and DN alone toward their recorded rates, the
other 157k neurons, the terminals and the graded cells at their static distance, and reports
its outcome, `converged` only off the bounds. It runs at the grid gain with the highest 9f gate score and its neighbours, `ETA` 0.5 first. The perturbation keeps 9c's committed direction: APL
over-activated for `PERTURB_ITER` iterations lowers the KC rate under its 0.1 Hz target, the
controller lowers the KC distance and the rate climbs back; on release the KCs overshoot and
the distance rises again; APL silenced lifts the KC rate and the controller raises the
distance. The rule is symmetric, so the model reproduces the fly's over-activation arm and
fails the fly's asymmetry, compensating for the loss Apostolopoulou and Lin 2020 found little
compensation for. The score per arm is the KC rate's distance from target at the last
iteration over its distance at the first; the fly's pattern is a ratio well under 1 for
over-activation and near 1 for silencing. The regulated nulls run beside it, each to its own
fixed point.

### 9g at ETA 0.5: the budget runs out, no trial censored

`data/run_9g.py`, `data/operating-9g.log`, 1/2 of the physiological gain (0.0565), six
seeds, 25 iterations. No trial censors at any iteration: the landscape the controller was
asked for is there. The families do not settle. From the static point (PN 0.20 Hz, LN 0.16,
KC 0.00, ring 0.00, DN 0.67) the first step takes the PNs to 15.8 Hz and the LNs to 30.9, and
from then on the PN mean moves between 7 and 50 Hz around its 4.6 target and the LN mean
between 11 and 64 around 3.45, while the KCs sit near their 0.1 (0.02 to 0.30) and the DNs at
0. The largest interior step stays near 2, a factor of seven, at every iteration, and the
cells pinned at a bound grow from 0 to 3,900 of the 7,600 moved. The two withheld rows read
MBON-a3 0 and WL-L 0 to 4 Hz against 12 and 31. The outcome is `budget`: neither the
whole-brain alternation 9d cycled in nor a bound with the interior settled, but per-cell
overshoot, a silent cell's distance falling by 0.2 in one step and a firing cell's rising by
3, on a family whose rate is a steep function of its distance. The plan's next setting,
ETA 0.25, follows.

### 9g at ETA 0.25: the budget runs out again, the families moving

`python -m learn2fly.olfaction.operating --controller --perturb --nulls --fraction 0.5 --seeds 6 --eta 0.25`,
`data/operating-9g-eta0.25.log`. No trial censors. The silent fraction per family, printed from
this run on, shows what the means hid: the PNs go from 93% silent at 0.20 Hz to 9% silent at
8.2 Hz over 25 iterations (target 4.6), the LNs from 91% silent at 0.16 to 28% at 9.6 (target
3.45), the KCs from 100% silent to 79% at 0.07 (target 0.1), the DNs to 0 (target 0), and the
ring neurons stay 91% silent at 0.24 Hz (target 5). The largest interior step falls from 1.3
to 0.8, a factor of 2.2 per iteration for the cell that moves most, never near the 0.03 the
tolerance asks; the cells at a bound rise to 1,100 of the 7,600 moved, the ring neurons among
them at the 2 mV lower bound, silent, since no input reaches them at rest and the class has
no intrinsic drive to make a distance matter. The outcome is `budget`. The landed distances
are kept beside the cache (`data/operating/9c-<key>-g0.0565-budget-eta0.25.npy`) for a resume.

**9g's verdict.** On the landscape 9f leaves, the controller on the recorded families runs
without ignition at both step sizes, moves the PNs, LNs and KCs toward their recorded rates
and does not reach a fixed point within the plan's budget: the PN and LN means settle two to
three times above target with a tenth of the cells silent, and the ring neurons are
infeasible within the bounds, a target with no drive behind it. The perturbation and the
regulated nulls have no fixed point to run at, so Apostolopoulou and Lin's asymmetry stays
withheld. The next run is a longer budget from the landed state at ETA 0.25 or 0.1, and the
ring target set aside until the central complex has a resting drive (`routes.py`'s open row).
