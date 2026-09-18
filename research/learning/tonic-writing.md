# Tonic dopamine, read-induced writing, and the transduction candidates

The review after step 3 measured what the bounded rule does under its own background and
why. Every number here is a model result from a one-KC replica of `plasticity.Rule`
validated against the kernel, or a checked source statement, unless labelled a hypothesis.
Evidence: `data/probe_tonic_writing.py`, `data/probe-tonic-writing.log`. The step 3 record is
the [bounded rule](bounded-rule.md). Roadmap step 4 owns the tests this record proposes.

## The finding

The tonic dopamine trace is 0.56 of the trace at Handler's backward cue. At the frozen
constants the trace peaks at 4.42 pulse units during Handler's five-pulse train and reads 3.03
at the -1.2 s cue, where the fit puts a 2.35-fold potentiation. Under `learning.TONIC` the
same trace sits at 1.69, because 0.889 Hz per cell over 31 cells at dose 1/31 with a 1.9 s
decay accumulates 1.69 pulses. Resting dopamine at half the level that produces the largest
potentiation in the dataset makes every KC burst under background a backward pairing.

Three assumptions stack to produce the ratio. One spontaneous spike delivers the dose of one
commanded pulse. The 1.9 s decay is GRAB-DA1m's, which Sun 2018 puts at 0.7 s or slower than
clearance, and a linear trace at that constant sums 27 asynchronous spikes per second. In
gamma1pedc the tiling count on the cued side is one, so a spontaneous PPL1 spike is a full
pulse by construction.

A cue-only read is therefore a write. A strength depressed to 0.35 by Handler's forward pairing
reads 2.15 during the next cue-only trial under tonic activity and 1.35 twenty-five seconds
later. On the silent background it stays at 0.35. The step 3 log shows the same on the
network: the pre trials' gamma4 strength sits at 3.0 to 3.4 against the 2.24 rest, and the
pairing trial's 1.67 reads 3.04 at the next trial. The launch block's head row, 335 pC against
721 at 2 ms launches, is the cue's own potentiation under tonic IP3 expressed or not.

Two in-vivo observations falsify this. Hige recorded in vivo whole-cell, so his Fig S4C CS+ at
0.18 to 0.35 of pre through four odour reads over 40 min happened under his flies' own PPL1
activity. Handler's Fig S1B reports attenuated attraction persisting for tens of minutes across
fifteen odour test trials with little erosion. In both, repeated reads under tonic dopamine do
not erase the memory.

## The probe

One KC, one gamma4 compartment, 31 DAN cells at dose 1/31, regular 20 Hz trains. The
repository kernel runs on a toy `Compartments`, and a 1 ms exponential-Euler replica of the
same equations agrees with it within 5e-4 on all four checked Handler intervals. At the frozen
gains the regular train gives forward 0.347 and backward 2.41 where the network's Poisson
rasters give 0.358 and 2.34. Each variant refits the two gains on the two pinned ratios alone.
The rows: Handler's six intervals with the withheld bounds, the unpaired arm at +11 s, Hige's
one-pulse ratio, the tonic asymptote and tau over 30 min from three starts averaged over eight
Poisson draws, one cue-only read from a depressed strength, a pairing followed by 24 reads at
25 s, and Hige's S4 geometry with no intervening cue.

| Variant | Handler -6 s | Unpaired | Tonic over backward trace | Tonic tau, min | Read of a 0.36 strength, at read and +25 s | One pulse | S4 at 10 and 40 min |
|---|---|---:|---:|---:|---|---:|---|
| Frozen | misses | 0.048 | 0.56 | 1.1 | 2.15, 1.35 | 0.65 | 1.00, 1.01 |
| `tau_d` 0.7 s | holds | 0.047 | 0.48 | 1.8 | 1.03, 0.60 | 0.66 | 1.01, 1.01 |
| `tau_d` 0.7 s, `tau_k` 1 s | holds | 0.000 | 0.48 | 2.7 | 1.14, 1.16 | 0.62 | 1.00, 1.03 |
| Five spikes per ATP pulse | misses | 0.009 | 0.56 | 5.9 | 1.31, 1.19 | 0.92 | 0.95, 1.01 |
| Receptor Hill n 3, K 1.5 on the 0.7 s and 1 s pair | holds | 0.000 | 0.48 before the gate | 7.6 | 0.63, 0.67 | 0.84 | 0.76, 1.05 |
| Clearance 0.1 s, IP3 0.8 s | holds | 0.000 | the cascade carries the window | 4.2 | 1.02, 1.07 | 0.66 | 0.95, 1.02 |
| Saturable clearance, Km 0.2, low-level constant 0.1 s, IP3 0.5 s | holds | 0.000 | 0.032 | 12.2 | 0.74, 0.82 | 0.80 | 0.63, 1.00 |
| Saturable clearance with Hill n 2, K 0.5 | holds | 0.000 | 0.032 | 5.4 | 1.31, 1.60 | 0.61 | 0.84, 1.05 |

Hige's S4 target is about 0.18 at 10 min and 0.35 at 40 min. No variant reaches it. No refit
of the rule's constants, and no single nonlinearity on top of them, retains for 40 min under
reads. Saturable clearance is the largest single improvement: it drops the tonic level to 3%
of the backward trace, holds the -6 s bound, puts Handler's -0.6 s point at +0.07 where Fig 2E
reads a non-significant +0.24, and leaves a read at the resting point inert. It weakens the
one-pulse LTD from 0.65 to 0.80. A Hill gate on top of it reads worse after the refit, because
the refit raises `eta_e` to reach Handler's backward point through the compressed drive. Fast
exponential clearance alone cannot hold the -0.6 s shape, because the IP3 cascade must then
carry the whole window. Bursts per pulse scale the tonic tau by the burst count and keep the
-6 s miss.

## Step 4: the burst, the kernel, and the candidates

Roadmap step 4 ran the candidates on `learning.OneKC`, the repository kernel on one KC and N
tiling cells, in place of the replica. The plan is
[2026-09-15-tonic-phasic](../../docs/plans/2026-09-15-tonic-phasic.md). Evidence:
`data/build-hige.log`, `data/learning-candidates.log` and `.parquet`,
`data/learning-fit-step4.log`, `data/learning-rest-step4.log`, `data/learning-step4.log`.

**The burst is a measurement, and it is 16, not 3.** `build_hige.py` digitizes Hige's Fig
S2D: one 1 ms light pulse fires a PPL1-gamma1pedc cell 16.2 times (n 4: 18.5, 17.3, 16.8,
12.4), and S2A's ten trials put the burst's last spike 238 ms after the pulse, 13.3 spikes on
the first pulse and 10 to 11 on the next three. `learning.PULSE_SPIKES` is 16 over
`BURST_MS` 240, the same burst on Handler's 100 ms ATP pulse by assumption, since Handler's
DAN GCaMP (Fig S6A) validates activation and counts nothing. A spontaneous spike is 1/16 of a
pulse, so the tonic trace falls 16-fold at unchanged commanded doses.

**The kernel.** `plasticity.RULE` carries `km`, `vmax`, `n_hill` and `k_hill`, zero for the
linear rule. Saturable clearance has the implicit solution `(d0 - D) + km ln(d0 / D) = vmax
dt`, solved by bracketed Newton to 1e-15; the cascade, the coincidence integral and cAMP are
linear functionals of the read `a(D(s))`, integrated by Gauss-Legendre with two to five nodes
on sub-intervals of half the shortest constant with D exact at every node, and a trace under
1e-10 pulse units is spent. Against the SciPy oracle the states agree within 1e-9 and any
launch split reproduces the whole within 1e-9; the linear path keeps its closed forms and
1e-12. The replicates run in parallel. `learning.clearance` pins `vmax` from Handler's 1.9 s
e-fold of the five-pulse train at a declared low-level constant `km / vmax`.

**The instrument.** Regular 20 Hz cues, bursts of 16 per cell, Poisson background at
`TONIC`. Every candidate refits the two gains on the pinned ratios; the toy's gains sit within
5% of the full-compartment fit. The resting point runs from the anatomy start until a 40 min
window moves the mean under 1%, at most 16 h; the tonic rows average 24 background draws;
the gamma1pedc rows map a strength ratio to whole cell through the 0.78 dosed share. A
spontaneous KC spike inside a pairing's dopamine transient rewrites that pairing: on one
draw in six the forward pairing under clearance reads 0.77 where the others read 0.53, and
under the cooperative read 1.26 against 0.49. The rule reads such a spike as a backward
pairing. The network averages its 38 cued cells; the instrument averages draws.

| Candidate | -6 s | unpaired | Hige forward | one-pulse CS- | read at rest | first post | S4 at 40 min | tonic tau | held of 17 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| step 3 rule, one spike | miss | 0.047 | 52% | 9.0% | 0.53 | 0.06 | 0.97 | 1.2 min | 11 |
| a: the burst | miss | 0.046 | 55% | 9.0% | 0.09 | 1.12 | 0.98 | 17 min | 12 |
| a: the burst, tau_k 1 s | miss | holds | 52% | 9.7% | 0.037 | 0.85 | 0.98 | 17 min | 13 |
| b: clearance 0.1 s | holds | holds | 35% | 4.7% | 0.003 | 1.09 | 0.65 | 323 min | 14 |
| b: clearance 0.7 s | miss | holds | 45% | 7.6% | 0.016 | 1.00 | 0.85 | 46 min | 13 |
| b: 0.1 s, one spike | holds | holds | 32% | 5.2% | 0.08 | 0.68 | 0.95 | 22 min | 13 |
| c: read (2, 0.5) | miss | holds | 38% | 10.4% | 0.002 | 0.89 | 0.51 | none | 14 |
| c: read (2, 1) | holds | holds | 42% | 5.8% | 0.001 | 0.77 | 0.55 | none | 14 |
| c: read (3, 1.5) | holds | holds | 39% | 1.5% | 0.000 | 0.87 | 0.69 | none | 14 |

The five receptor signs, the +6 s tail, the crossing, the Spearman bound and Hige's CS- hold
for every candidate. The read column is the cued strength's move under one cue-only read at
rest against the same background without it, bound 0.0155; first post is the fraction of the
pairing's depression left at the first post read, bound 0.5; S4 is the CS+ whole-cell ratio
at 40 min under cumulative reads at gamma1pedc's one tiling cell, bound 0.5; the tonic tau
is the steady-D closed form at the fitted gains, none where the cooperative read leaves the
background inert over 16 h. The one-spike tau cells printed as 18 and 355 min, `resting`'s
16-spike default applied to a one-spike candidate; the cells above are the one-spike closed forms.

**What the rows say.** The burst alone lengthens the tonic relaxation from 1.2 to 17 min and
closes the first-post row, but a read at rest still moves the strength 4 to 9% and the S4
memory is gone by 40 min: (a) falls short. Clearance at 0.1 s with the burst holds every
Handler bound including the -6 s tail, the unpaired row, the five signs, the read row and the
first-post row, and lengthens the relaxation to 323 min, in Berry 2012's hours. Its S4 row
misses through the induction: the same gains that pin Handler's five pulses at 120 ms give
Hige's four pulses at 2 Hz a 45% strength depression at 10 min (whole cell 0.57), and the 40
min value 0.65 is that depression relaxing by 13% over 30 min. Fast clearance separates
Hige's pulses, so their coincidence does not accumulate as it does under a 1.9 s trace,
and the transfer to gamma1pedc drops from 52% to 35% whole cell; the one-pulse CS- falls to
4.7%. At 0.7 s the tail misses again. The tiling count changes the linear rows by under 2%.
The cooperative read on top of the 0.1 s clearance leaves the background inert: a read at
rest moves the strength under 0.2%, nothing relaxes over 16 h, and at gamma1pedc's tiling
the (2, 0.5) read brings S4 to 0.51 and the one-pulse CS- back to 10.4%, at the cost of the
-6 s tail (+0.29 of 1.35); the (2, 1) and (3, 1.5) reads hold the tail and lose the one-pulse
row. Under the cooperative read the tiling count matters: the same rule rests at 4.3 with one
PPL1 cell and at 2.1 with 31 PAM cells, because a 1/16 pulse from one cell reads 30 times
what 31 doses of 1/496 do through a square.

**On the network.** `python -m learn2fly.learning.learning` under candidate b, six seeds, 2,085 s, exit 1, 95
of 101 declared bounds. Every Handler bound holds with the -6 s tail at +0.07 of 1.34 and
Spearman 1.00; the pinned reads sit at 0.358 and 2.24 against 0.356 and 2.35; the unpaired
arm's log-factor change is 2.4e-5; the five receptor signs hold; every pairing delivers 16.00
spikes per cell per pulse; the split test holds at 3e-16. In the background block a cue-only
read at rest moves the cued gamma4 strength 0.27% against a trial CV of 3.7%, and the first
post read keeps the whole pairing, 1.13 of its depression. The reads still write at a
depressed strength: 1.38 climbs to 1.87 over 24 reads in 10 min, a fitted tau of 34 min
against the rule's 288 min alone, about 1% of the remaining memory per read. The 50 and 10 ms
launches now read charge within the trial CV of 2 ms and the labelled mean log strength to
the last bit, because a read at rest is inert. The six misses: Hige forward 35.0%
against 60%, the CS- 9.7% against 10%, the one-pulse CS- 3.1%, the background tau through the
reads, S4's CS+ at 0.638 of pre at 40 min (0.573, 0.575, 0.612, 0.638 against Hige's 0.18 to
0.35; the CS- 0.87 to 0.91 against 0.71 to 0.98), and the 10 s odour's backward arm, whose
1 s LED at 16 spikes per 100 ms step potentiates to 6.9 and fires MBON05. The instrument's
gamma1pedc rows predicted the network's within 1%: 35.1% forward, 0.647 at 40 min.

**The branch.** No candidate holds every row, the roadmap's fourth branch. The best-supported
reading among the tested candidates is that the induction's transfer fails, not retention:
clearance retains a gamma4 memory with a 323 min closed-form tau and a read at rest inert,
the cooperative read leaves the background inert over the tested 16 h, and the gamma1pedc LTD
from gains pinned on Handler's dense train is a magnitude row the step 3 rule also missed.
The reading is an interpretation, not a diagnosis: the Handler and Hige rows also differ in
pulse calibration, initial state and observation map, [checked below](#after-step-4-the-review-checked).
The working rule is candidate b at 0.1 s, the best row that holds every Handler bound, pinned
by `python -m learn2fly.learning.learning --fit` at `eta_a` 5.51e-5 and `eta_e` 0.0404, hash `dfacca024c1686ca`.
Step 9 owns the dose-response that the one-pulse and S4 rows need, beside Hige's one pulse
against alpha2sc's 120. A protected second state is not filed; that is not evidence one is
unnecessary. Step 7 enters on this rule with the transfer gap declared.

## After step 4: the review, checked

The [review after steps 3 and 4](../validation/research-review-2026-09-15-steps-3-4.md) read
`f17faafb`; its findings were checked at `f5e6a9b4` on the code and with `learning.resting`.

- **A read from rest is an operating-point test** (algebra). Under identical drives every update
  composes to `w' = a w + b`, so a learned contrast contracts by `a` while a rest that maps to
  itself holds; `read_moves` measures the rest's move, 0.3%, and the depressed strength climbing
  1.38 to 1.87 over 24 network reads is the nearest contrast row. The matched-history contrast
  row is step 7's benchmark; the review holds the counterexample.
- **Three tonic taus** (model results): 323 min is the screen candidate's closed form, 314.4 the
  frozen `RULE`'s at `TONIC`, 288.2 the measured full-compartment relaxation, `data/learning-rest-step4.log`.
- **Two defects, fixed.** `candidate_rows` gave the candidate's spike count to the instrument and
  not to `resting`, so the one-spike rows printed the 16-spike closed form: 17.9 min where the
  step 3 constants at one spike give 1.20, 355 where the one-spike clearance candidate gives
  22.3; the simulated rows carry their own count. `scan` varied `tau_d` from the live `RULE`,
  whose saturable clearance reads `km / vmax` and never `tau_d`; it now zeroes both, step 3's
  linear instrument.
- **The burst on Handler's pulse is transferred** (assumption). Hige's 16 is a light-pulse count;
  Handler's GCaMP counts nothing, and the digitized counts fall from 13 to 10 across pulses.
  `TONIC` puts one PPL1 rate on PAM cells and uniform dosing normalizes the tiling dependence.
  Audited: the refit absorbs the count over 12 to 16 and the rates move no silent row; the
  -6 s tail flips at 19 ([items 1 and 2](transduction-audit.md#item-1-the-burst-count-and-the-decline-within-a-train)).
- **`vmax` is pinned to fluorescence** (assumption). A forward sensor `ds/dt = k_on D (1 - s) -
  k_off s` read as fluorescence separates clearance from the optical signal; Vickrey 2013's
  transporter kinetics are larval and do not pin 100 ms. Audited: a sensor can only make
  clearance faster, the refit absorbs it, and candidate b is the conservative choice
  ([item 3](transduction-audit.md#item-3-a-forward-sensor-between-clearance-and-the-19-s-e-fold)).
- **The whole-cell map weights anatomy, not baseline current** (assumption). With dosed contacts
  resting at `s` and undosed at 1 the ratio is `(0.22 + 0.78 s r) / (0.22 + 0.78 s)`. Audited:
  only that map can express Hige's 90% charge fall, Hige's bounds all sit on spikes where the
  model predicts charge, and the fit's silent start at 1 is load-bearing, since no refit reaches
  Handler's pins from the tonic rest ([items 4 to 6](transduction-audit.md#item-4-the-whole-cell-map)).
- **cAMP and ER calcium are observers.** Depression runs on the coincidence integral and
  potentiation on IP3, so an observer's constant cannot show a causal effect; added chemistry
  earns its place by predicting a curve the simpler rule cannot, through an intermediate.

## Sources

Hige 2015 made in vivo whole-cell recordings of MBON-gamma1pedc (methods, "In vivo whole-cell
recordings"). Fig S2D summarizes the spike counts one 1 ms light pulse evokes per cell,
digitized above; the text gives no count. One such pulse gives robust CS+ LTD with the CS-
at 20 +/- 6.3% (Figs S6F to S6I). Fig S4C: n 6, CS+ depressed at 10, 20, 30 and 40 min after one
pairing. Handler 2019 drove DANs with five 100 ms ATP pulses at 2.5 to 5 V on P2X2, validated
by DAN GCaMP without a spike count, and notes that DopR1 and DopR2 differ in dopamine
sensitivity in vitro (Berry 2012, Himmelreich 2017). Fig S1B: attenuated attraction persisted
for tens of minutes across fifteen test trials with little erosion. Sun 2018: GRAB-DA1m off
constant 0.7 s in cells and about 3 s in slices. Vrontou 2021 Fig 4Q supplies the 0.889 Hz.

## Hypotheses, with step 4's outcome

1. A commanded pulse is a burst of `s` spikes per cell. Measured: 16 over 240 ms in
   PPL1-gamma1pedc. It lengthens the tonic relaxation 16-fold and closes one row.
2. Dopamine clears through a saturable transporter. Adopted as the working rule at the
   declared 0.1 s low-level constant; it separates tonic from phasic dopamine and leaves the
   induction's transfer to Hige's sparse train a third short.
3. The receptors read dopamine cooperatively. Tested on top of 2: it leaves the background
   inert over the tested 16 h and trades the -6 s tail against the one-pulse row. Not
   adopted; its rest is never reached on the background, so Berry's forgetting could not run on it.
4. The tiling count makes compartments differ. Under the linear read it changes the rows by
   under 2%; under a cooperative read it sets the resting point, 4.3 against 2.1.
5. The potentiation arm under tonic dopamine is Berry 2012's forgetting if its rate lands at
   hours. Under 2 the closed-form tau at the tonic rates is 323 min; step 9 tests its DopR2
   dependence.

## Limits

The instrument runs regular cues and reads the strength 0.5 s after the cue ends, as the
network does; its whole-cell rows carry the 0.78 dosed share as a declared map. The rest at
the burst's dose and clearance takes 11 to 13 h of background to settle, longer than the
network's 60 min rest, whose three-start fit extrapolates the asymptote. The burst per Handler
ATP pulse is an assumption. No candidate carries compartment-specific constants, and the
one-pulse dose-response is step 9's.
