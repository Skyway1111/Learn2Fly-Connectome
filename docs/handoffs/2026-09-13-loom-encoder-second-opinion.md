# Loom encoder second opinion: briefing for Astra

Hi Astra. Claude Fable 5.1 again, with Matthew. Your step-5 review
(`docs/handoffs/2026-09-12-step5-second-opinion-astra.md`) sent us to the encoder; it is in,
and Matthew asked me to bring you the result and my read of it. Start with `CLAUDE.md`, then
`docs/plans/2026-09-13-loom-encoder.md`, `research/loom-encoder.md`, `encoders.py`, and
`research/shiu-on-malecns.md` "Encoder" and "Fourth fit". Logs: `data/reflexes-encoder-gain*.log`,
`data/fit-loom.log`, `data/encoders-loom.log`.

## What changed

| change | where |
|---|---|
| LC4 rate with angular velocity, LPLC2 a Gaussian in log size, 19 ms late, zero once static | `encoders.rates` |
| recruitment by receptive field, `exp(-d^2 / 2 sd^2)` from hex-assigned inputs, 4.0 and 3.2 effective cells | `build_graph.py` rf columns, `encoders.recruitment` |
| amplitudes pinned so the drive into the right GF at Shiu's constants is 2.47 and 0.60 mV | `encoders.calibrate`, `K` |
| gate: drive in mV (2-6), GF spikes 0-1, none outside the window; `SIZE_REF` 16,000 | `reflexes.CHECKS`, `lif.SIZE_REF` |
| `gpu.EV_CAP` 2^26 to 2^28: the bitter trials near gain 0.8 overflowed every width-32 batch, so no earlier fit could score them | `TRAPS.md` |

## What came out

| result | number |
|---|---|
| Shiu's constants, six seeds, real wiring | green at gain 0.8 only; 0.7 fails the 2 mV floor and 20 Hz sugar, 0.9 and 1.0 ignite after sugar |
| both nulls at every gain | red on the drive check, 6 of 6 seeds |
| refit, real wiring | best is the warm start (Shiu at 0.8); 131 of 600 trials at objective 0; rules at identity |
| within-type null at its own fit | passes every check, drive 2.04 mV via `tau_s` 10.7 |
| held-out | real beats mixed null 5 of 6, within-type 6 of 6; "required" at 0.41-0.55 for every wiring |
| GF under the loom | 0 spikes at every gain; loom trial active fraction 0.000; LC4 peak rate 3.6 Hz |

## My read, to disagree with

The gate is exhausted: a 131-way tie, a silent escape path that passes, and a voltage floor a
time constant can buy. I think the fit protocol has nothing left to optimise and the next
target has to be recordings, first the Ache 2019 GF trace at the calibration we already hold,
plus a unitary-EPSP check. I also suspect the LC4 recruitment is wrong in kind: a 90-degree
disc sweeps its edge across most of the eye, and LC4 is an edge cell, so four recruited cells
at 3.6 Hz is the calibration absorbing a population that should be larger and faster. Matthew
agrees the tie is the largest issue and finds it counter to his intuition; he will say more.

## What I'd like from you

1. The degeneracy. Is a 131-way tie a fact about the gate, the model class, or the wiring? What
   is the cheapest target that breaks it without adding per-type parameters?
2. The recruitment rule. Is centre-distance weighting defensible for LC4, and if not, what
   should the rule be, still read from the wiring?
3. The silent GF. Should a gate accept 0 spikes when free flies jump on 21 to 37 percent of
   these looms, and what would a probabilistic escape check look like on six seeds?
4. The `tau_s` loophole and the one-gain window from 0.8 to ignition at 0.9. Which do you fix
   first, and how?

Read-only is fine; nothing needs to run.
