# The mAChR-B gate as a rule form

Roadmap step 7's first block: test the voltage-dependent gate as a form of the rule rather than
as an experimental arm, and source the weak rate the whole step runs on. Step 5 left the gate a
setting a caller hands `Rule.new`
([the mAChR-B comparison](interference.md#the-machr-b-comparison)); the plan is
[2026-09-16-gate](../../docs/plans/2026-09-16-gate.md). Evidence: `data/probe-gate-voltage.log`
and the five `data/*step7-gate*` logs. The working rule is unchanged, `dfacca024c1686ca`.

## The verdict

**The roadmap's second branch. The gate cannot enter `RULE`.** Two independent failures, both
model results from `python -m learn2fly.learning.interference --gate`, `data/learning-step7-gate-forms.log`:

1. At the roadmap's half-point, 7 trace units, and anywhere above about 4.5, **the two-gain refit
   cannot reach Handler's two pinned ratios at any gains.** At `gate_n` 8 and `gate_k` 7 the best
   residual is 0.525 in log strength, at `gate_k` 5 it is 0.161.
2. Where the refit does succeed, `gate_k` 4 and below, **every form loses the read at rest.** A
   cue-only read moves the strength 0.065 to 0.271 against the trial CV 0.0155, where candidate b
   holds it at 0.0033.

The gate does cut the off-target write at the sourced rate, by 22 to 49 times. It does not cut it
at 2 Hz once both gains are refit, and it costs the resting point.

## The weak rate

**0.5 Hz, with 0.2 to 0.8 Hz as the bracket its sources support**, `interference.WEAK_HZ`. The
0.5, 2 and 5 Hz sweep stays the declared sensitivity, and step 5's record keeps its unsourced 2.0.

Observations, Turner, Bazhenov and Laurent 2008, `data/papers/turner-2008/main.txt`:

| Quantity | Value | Where |
|---|---|---|
| The reliable-responder criterion | firing rate above "3.5 SD of baseline firing rate in a window 0-2 s after odor onset on at least half of the trials (typically 3 of 6 trials)" | Methods |
| Why that criterion exists | "KC baseline firing rates are very low: one trial with several spikes could potentially qualify as a response" | Methods |
| A response's spike count | "rare and comprised small numbers of spikes (sometimes as few as one per trial)" | Results, Figs 1E to 1H |
| A reliable responder's count | 4.9 +- 3.0 spikes per odour response in alpha'/beta' KCs, 2.2 +- 1.2 in alpha/beta | Results, Fig 2E |
| The threshold sample | "odor responses that contained four or fewer action potentials" | Methods |
| The odour pulse | "The valves controlling odor flow were opened for 500 ms" | Methods |

Observations, Honegger, Campbell and Turner 2011,
[PMC3180869](https://pmc.ncbi.nlm.nih.gov/articles/PMC3180869/):

| Quantity | Value | Where |
|---|---|---|
| The reliability criterion | peak dF/F "2.33 SD (alpha = 0.01) greater than the baseline mean within a window 0.5-4.5 s after odor onset, on at least half of odor presentations" | Results |
| The weak responders | trial counts "bimodally distributed, with some cells responding to only one or two of the five total odor presentations", 121 KCs, 5 odours, 5 trials | Fig 2H |
| Their amplitude | "Cells exhibiting a larger evoked dF/F also showed more reliable responses" | Fig 2I |
| Active on one trial | "On any given odor trial, ~20% of KCs may be active" | Figs 2A to 2C |
| Reliable per odour | "each of these odors activates 9% of KCs on average" | Fig 7A |
| The odour pulse | "Odor delivery valve opens at t = 0 s and closes at t = 1 s" | Fig 1D |

**The conversion,** a model assumption built on those observations. A weak responder fires on 0.2
to 0.4 of trials, Honegger's one or two of five. On the trials it does fire it sits at the bottom
of Turner's count distribution, one to two spikes, since a weak responder's dF/F is below a reliable
one's and a reliable alpha/beta responder averages 2.2. Over the model's 1 s cue the trial-average
is therefore 0.2 to 0.8 spikes, and `WEAK_HZ` takes the middle of that bracket.

**Assumption, and it runs one way.** The model draws Poisson at `WEAK_HZ` on every unintended
pattern-side KC through the whole trial. In the animal about 11% of KCs are weak responders to a
given odour, Honegger's 20% active against 9% reliable, and they fire during the odour rather than
for 17 s. Spreading one weak responder's rate over the whole unintended population overstates the
off-target write by roughly nine times, so every network row here is conservative in the same
direction.

## The gate on the one-KC instrument

Model results, `python -m learn2fly.learning.interference --gate`, 47 s, `data/learning-step7-gate-forms.log`.
Each row is `learning.candidate_rows` at that gate's constants, so both gains are refit on
Handler's two pinned ratios with the gate in, and every declared row is read at the refit gains.
The silent start stays 1, a declared parameter of every fitted gain
([audit item 5](transduction-audit.md)). `ratio` is the one-KC weak cell's mean log strength change
over the cued cell's, 48 Poisson draws through the frozen forward pairing's trial.

| Gate, ceiling 1 | eta_a | eta_e | rows held | ratio 0.5 Hz | ratio 2 Hz | ratio 5 Hz | rest | read at rest | S4 at 40 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| absent, candidate b | 5.470e-5 | 0.0381 | 14 of 17 | 0.298 | 1.207 | 1.982 | 3.086 | 0.0033 | 0.647 |
| n 8, k 3 | 9.055e-5 | 0.1016 | 14 | 0.014 | 1.194 | 2.579 | 1.005 | 0.0652 | 0.947 |
| n 4, k 3 | 9.574e-5 | 0.1055 | 14 | 0.063 | 1.266 | 2.510 | 1.519 | 0.0380 | 0.745 |
| n 12, k 3 | 8.905e-5 | 0.0993 | 14 | 0.006 | 1.155 | 2.577 | 1.002 | 0.0641 | 0.937 |
| n 8, k 2 | 6.909e-5 | 0.0602 | 13 | 0.074 | 1.322 | 2.226 | 1.385 | 0.0263 | 0.741 |
| n 8, k 4 | 1.350e-4 | 0.4365 | 12 | 0.031 | 4.760 | 10.415 | 1.003 | 0.2713 | 1.657 |
| n 8, k 5 | no refit | | | | | | | | |
| n 8, k 7 | no refit | | | | | | | | |

**The gate buys the sourced rate and loses 2 Hz.** At 0.5 Hz it cuts the ratio from 0.298 to
0.014, 22 times, and to 0.006 at `n` 12, 49 times. At 2 Hz it changes nothing, 1.194 against 1.207,
and at 5 Hz it is worse, 2.579 against 1.982. Step 5's sweep found the gate removing the write
below about 2 Hz, but it read the gate at one scalar solved on acquisition alone. A refit that
must also hold Handler's backward pin raises `eta_e` 2.7 times, and that is enough to give the
2 Hz cell back everything the gate took. Testing the gate as a rule form rather than as an arm
is what shows this.

Candidate b's own three misses are Hige forward 35.1% against 60%, the one-pulse CS- 4.7% against
7%, and S4 at 40 min 0.647 against 0.5: step 9's induction gap, not this step's. Every gate that
refits gains the one-pulse CS- row, 7.2% at `n` 8 `k` 3, and loses the read at rest. `n` 8 `k` 2
also loses Hige's CS-, and `n` 8 `k` 4 loses the -6 s tail as well.

## Why a high half-point refuses both pins

Handler's backward pin fires the DAN burst 1.2 s before the cue, so the cued cell's calcium trace
is exactly zero when the dopamine arrives and rises only with the cue's own spikes. A 500 ms,
20 Hz Handler cue delivers ten of them, so the trace reaches about 10. A gate with its half-point
at 7 closes the potentiation arm for the first seven of those ten spikes, and by the time it
opens the IP3 the burst built has decayed through `tau_i` 500 ms plus the 1.2 s lead. The
potentiation left saturates against `w_max` 8 before the pin's ratio of 2.35 from a start of 1 is
reached, so no gain pair solves the two pins together. At `gate_k` 7 the solver's best leaves the
forward pin at 0.603 against 0.356 and the backward pin at 1.947 against 2.350, with `eta_e`
already at 25.4.

This is the roadmap's own premise turned around. The gate was proposed because the potentiation
arm reads IP3 on any spike with no activity requirement. Handler's backward pin is the one
measurement that pins that arm, and it is measured in exactly the condition a trace gate
suppresses: dopamine first, activity after.

## Why every admissible form loses the read at rest

**The gate removes the tonic write, and the tonic write is what builds the resting point.** A
spontaneous KC spike at 0.1 Hz leaves a trace of exactly 1.0, where a full gate at `gate_k` 3 and
`gate_n` 8 reads 1.5e-4. Tonic potentiation therefore stops, and the resting strength falls from
3.086 to 1.005, the anatomical start. At that rest the strength sits far below the write's own
attractor, so a cue-only read, whose spikes do open the gate, moves it 0.065 rather than 0.0033.

The two quantities are coupled through one gain. Holding Handler's backward pin under a gate
forces `eta_e` from 0.0381 to 0.1016, and the read at rest is that same gain acting on tonic IP3
during a cue that has opened the gate. No choice of the gate's three constants separates them:
across the forms that refit, the read at rest tracks `eta_e` at about 0.63 per unit, against
0.087 without the gate.

**Hypothesis, untested here.** Gating the potentiation arm alone would not help. The depression
arm's drive is already the product of the trace and the dopamine, so its gate only sharpens a
dependence it has, and removing it leaves `eta_e` at the value the backward pin demands. The
read at rest is potentiation-dominated, so it would move at least as far.

**The form that could separate them is a nonlinearity on dopamine, not on activity.** The read at
rest is potentiation from the tonic dopamine level; the backward pin is potentiation from a
sixteen-spike burst. Step 4's candidate c already carries that form, the cooperative read
`n_hill` and `k_hill`. Tested on this instrument beside the gate it makes every row worse, so it
is a direction and not an answer:

| Form | eta_e | rows held | rest | read at rest | S4 at 40 min | ratio 0.5 Hz | ratio 2 Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| gate n 8 k 3 alone | 0.1016 | 14 of 17 | 1.005 | 0.0652 | 0.947 | 0.014 | 1.194 |
| gate plus read n 2 K 0.5 | 2.4833 | 9 | 1.003 | 0.0477 | 2.013 | 0.470 | 7.652 |
| gate plus read n 2 K 1 | 2.3830 | 10 | 1.001 | 0.0115 | 1.598 | 0.976 | 22.821 |
| gate plus read n 3 K 1.5 | 1.4827 | 11 | 1.000 | 0.0000 | 0.951 | 0.063 | 3.084 |
| read n 2 K 1, no gate | 0.2153 | 14 | 1.159 | 0.0009 | 0.547 | 0.532 | 1.635 |

Beside the gate the cooperative read drives `eta_e` past 1 and the 2 Hz ratio to between 3 and
23. **Aside, off this step's target.** Candidate c alone, the last row, keeps candidate b's
exact miss set, holds the read at rest at 0.0009 against 0.0033, and brings S4 at 40 min from
0.647 to 0.547 against a bound of 0.5. It does not help the off-target write, 0.532 against
0.298. Step 9 owns that comparison.

## The voltage form

Model result, `python -m learn2fly.learning.interference --voltage`, `data/probe-gate-voltage.log` at the network
-60 mV and a rerun at the Kenyon cells' -78.4 mV family row, the same spikes and the same zero.
Forty KCs of the frozen circuit probed over 1,400 ms at `p.dt`, the commanded cue on twenty of
them and weak Poisson on the other twenty:

| Group | Spikes | `max(v - v_rest)` | Mean at -60 | Mean at -78.4 | Steps above rest |
|---|---:|---:|---:|---:|---:|
| cued, 20 KCs | 394 | +0.000000 mV | -8.67 mV | -21.97 mV | 0 of 280,000 |
| weak, 20 KCs | 16 | +0.000000 mV | -10.02 mV | -25.38 mV | 0 of 280,000 |

**A rectified `v - v_rest` reads zero on every probed KC at every step, so the voltage form is
inert by construction on the instrument that decides the verdict.** `conditioning.commanded`
forces the cue's spikes on KC terminals, which delivers no synaptic drive; `v_reset` equals
`v_rest`, so a forced spike returns the cell to rest and nothing pushes it above; APL holds every
cell below rest. A voltage gate on that argument returns `1 - gate_a` at every read, which is
step 5's constant arm, and a scalar on both gains absorbs a constant gate exactly.

The same failure as the PN-to-KC shuffle control: a commanded KC cue replaces the circuit's own
drive, so the voltage form was not implemented. Its discriminating test is an odour-driven cue
through `interference.train`, where a KC's depolarization is the circuit's own. On this
instrument any voltage read of a KC is a function of its own spike train, which the calcium
trace already reads at a declared and much longer time constant.

## The network rows

Both runs use `plasticity.RULE` unchanged, `dfacca024c1686ca`, since no form entered it.

| Run | Wall | Verdict | Log |
|---|---:|---|---|
| `python -m learn2fly.learning.interference`, six seeds, `WEAK_HZ` 0.5 | 300 s | exit 0, 69 of 69 declared bounds hold | `data/interference-step7-gate.log` |
| `python -m learn2fly.learning.learning`, six seeds | 451 s | exit 1, 98 of 104, the same six declared misses | `data/learning-step7-gate.log` |
| `python -m learn2fly.learning.learning --blocks handler,arms --seeds 1` | 69 s | exit 0, 28 of 28 | `data/learning-step7-gate-cheap.log` |
| `python -m pytest tests` | 517 s | 229 passed, five of them gated | `data/tests-step7-gate.log` |

Every one of `learning.py`'s 104 bound outcomes is identical to `data/learning-m8.log`, line for
line, which is what the gated read log in `Rule.reads` had to cost: nothing when no gate is on.

**At the sourced rate the network's off-target write is 12.6 to 1.** Model results, overlap 1/3
after A's pairing, the untouched group's mean change times its 13,805 gamma-4 synapses over the
cued groups' change times their 747:

| Weak rate | A's cued change | Untouched change | Unintended over intended |
|---:|---:|---:|---:|
| 0.5 Hz, sourced | -0.421 and -0.432 | +0.291 | 12.6 |
| 2 Hz, step 5's rate | -0.433 and -0.430 | +1.074 | 46.0 |
| 5 Hz | -0.436 and -0.455 | +2.235 | 93.2 |

Sourcing the rate cuts the off-target write 3.7 times and does not remove it. The instrument's
0.298 at 0.5 Hz is the same quantity per cell: the network's 12.6 is that 0.298 times the
42-fold excess of untouched synapses over cued ones.

**Step 5's gate arms at the sourced rate**, the same six-seed block at 0.5 Hz rather than 2 Hz,
`data/interference-step7-gate.log`. These are arms at `gate_a` 0.9 matched by one scalar, not
rule forms:

| Arm | Scale | A's cells | Untouched | Unintended over intended |
|---|---:|---:|---:|---:|
| absent | 1.000000000 | -0.421, -0.432 | +0.291 | 12.6 |
| constant, matched | 10.000000000 | -0.421, -0.432 | +0.291 | 12.6 |
| voltage, native | 1.000000000 | -0.210, -0.220 | +0.046 | 3.8 |
| voltage, matched | 2.170123701 | -0.420, -0.435 | +0.098 | 4.3 |

The matched constant arm reproduces the absent arm to 2.0e-15, the matching instrument's own
test, as at 2 Hz. The voltage arm is more protective at the sourced rate than at 2 Hz, cutting
the ratio 2.97 times against 1.76, and its native and matched ratios still agree. **It still
leaves the unintended write outweighing the intended one 4.3 to 1.** That arm is not a rule
form: at `gate_a` 1.0 and its own half-point of 7 the rule does not refit at all.

## Limits and open experiments

- The gate's three constants remain assumptions on a two-point EC50 measurement
  ([interference](interference.md#the-machr-b-comparison)); Handler's backward pin bounds
  `gate_k` above at about 4.5 trace units, a bound no biology chose.
- The weak rate is sourced but the population is not: every unintended cell fires at the weak
  responder's rate, where about 11% of KCs respond weakly to a given odour. Drawing the weak set
  at Honegger's fraction would cut the network's 12.6 by roughly nine, the next cheap row. The
  0.5 Hz is a conversion, not a measured rate, and one mean spread over more cells and a longer
  interval can change a write's sign in a recurrent circuit, so every row from step 9 on states
  the fraction, reliability, timing and spike-count distribution it drew ([roadmap](../../to-do.md)).
- The voltage form is untested, not refuted. It needs an odour-driven cue and the receptor's own
  argument in its smallest faithful form, a driven axonal voltage or a compartment-local
  presynaptic calcium as Cohn 2015 measured it, coupled to the transduction branch the receptor
  acts on. A Hill function of the spike-count trace on both gains is not Manoim Wolkovitz's claim.
- The resting point at 1.005 under a gate is not by itself a failure: it is the rest when nothing
  writes tonically and may be the better operating point, where the read-at-rest bound was
  declared against a rest tonic writing maintains ([tonic writing](tonic-writing.md)). Step 9 owns it.

## Sources

Turner GC, Bazhenov M, Laurent G 2008, J Neurophysiol 99(2):734-746, doi
10.1152/jn.01283.2007, local full text and figures in `data/papers/turner-2008/`. Honegger KS,
Campbell RAA, Turner GC 2011, J Neurosci 31(33):11772-11785,
[PMC3180869](https://pmc.ncbi.nlm.nih.gov/articles/PMC3180869/). Manoim 2022 and Manoim
Wolkovitz 2026 are in [interference](interference.md#the-machr-b-comparison).
