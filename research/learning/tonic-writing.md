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

## Sources

Hige 2015 made in vivo whole-cell recordings of MBON-gamma1pedc (methods, "In vivo whole-cell
recordings"). Fig S2D summarizes the spike counts one 1 ms light pulse evokes per cell as
robust spikes; the text gives no count. One such pulse gives robust CS+ LTD with the CS- at
20 +/- 6.3% (Figs S6F to S6I). Fig S4C: n 6, CS+ depressed at 10, 20, 30 and 40 min after one
pairing. Handler 2019 drove DANs with five 100 ms ATP pulses at 2.5 to 5 V on P2X2, validated
by DAN GCaMP without a spike count, and notes that DopR1 and DopR2 differ in dopamine
sensitivity in vitro (Berry 2012, Himmelreich 2017). Fig S1B: attenuated attraction persisted
for tens of minutes across fifteen test trials with little erosion. Sun 2018: GRAB-DA1m off
constant 0.7 s in cells and about 3 s in slices. Vrontou 2021 Fig 4Q supplies the 0.889 Hz.

## Hypotheses

1. A commanded pulse is a burst of `s` spikes per cell, `s` from Hige's Fig S2D and Handler's
   DAN GCaMP. This is a measurement, not a mechanism. The probe predicts `s` at most 3 leaves
   the tonic tau under 10 min, so it cannot close the gap alone.
2. Dopamine clears through a saturable transporter, `dD/dt = -Vmax D / (Km + D)`. The
   low-level constant `Km / Vmax` is at most Sun's 0.7 s and plausibly 0.1 s; `Vmax` sets the
   zero-order decay of a synchronous pulse to Handler's 1.9 s. Two decays pin two constants.
3. The receptors read dopamine cooperatively, `D^n / (K^n + D^n)`. The probe says this helps
   only before the refit and needs the clearance change first.
4. The tiling count makes compartments differ. Under the uniform dose a spontaneous spike of
   a single PPL1 cell is a full pulse, while a PAM cell's is 1/31. This is a physical basis
   for gamma1pedc's fast decay and one-odour capacity, testable before any per-compartment
   constant.
5. The potentiation arm under tonic dopamine, DopR2 to Gq to IP3, is Berry 2012's
   DAMB-dependent forgetting if its rate under the corrected transduction lands at hours.

## Limits

The probe runs one KC on regular trains, not the circuit on Poisson rasters, and reads the
strength 1.5 s after the cue where the network reads 0.5 s after it. The tonic fits average
eight draws of a 0.1 Hz process. The saturable and cooperative variants have no closed form
between events, so `Rule._advance` would need a sub-stepped integral and the split test would
hold to solver tolerance rather than 1e-12. No variant carries compartment-specific constants.
The probe is a review instrument; step 4 promotes it into `learning.py` before any constant moves.
