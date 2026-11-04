# The network stabilizer

What ends the scoped baseline's persistent state, after [the scoped baseline](feeding-scoped.md).
Logs are in `data/solver/`; every seed here is a development seed. The model is `feeding-scoped`,
seeds 87 to 104. The scope is the 668 effective excitatory spiking members of the latch component
(`stabilizer-scope.json`), frozen before the test.

**The declared test** (`stabilizer-test.log`; Astra's design). Every arm is present from the start,
settling included.
- **Adaptation:** a spike-triggered slow-K+ autapse on the scope, `matched.adapted`'s form on the
  slow route with its existing kinetics, at strengths 0.003, 0.01 and 0.03.
- **Internal-edge depression:** the scope's internal excitatory edges on `x2` (u 0.3875, τ 345 ms),
  edges onto MN9 excepted, every other edge undepressed.
- **Static control:** the same edges at the depression arm's mean resource at spikes, 0.198.

MN9 spikes; the first sugar presentation is at 200 to 700 ms and the second at 3000 to 3500;
"late" is 1500 to 3000 ms.

| Arm | MN9 1st / 2nd | Late scope, Hz over blank | Late MN10 / MN11D | MN9 at 50 / 100 Hz | B/S (violations) | Silenced ratio: Roundup, Clavicle, G2N-1, FMIn, DNge080 |
|---|---|---:|---|---|---|---|
| baseline | 125 / 126 | 12.3, 66 cells > 50 Hz | 564 / 562 | 75.5 / 156 | 0.51 (10) | 0.36, 0.25, 0.47, 0.67, 0.64 |
| adaptation 0.003 | 114 / 115 | 1.45, decaying | 14 / 14 | 63 / 138 | 0.42 (0) | 0.37, 0.26, 0.50, 0.72, 0.60 |
| adaptation 0.01 | 79 / 79 | 0 | 0 / 0 | 37 / 90 | 0.33 (0) | 0.33, 0.26, 0.49, 0.63, 0.64 |
| adaptation 0.03 | 28 / 29 | 0 | 0 / 0 | 12 / 31 | 0.36 (0) | 0.43, 0.41, 0.54, 0.70, 0.76 |
| internal-edge depression | 26 / 26 | 0 | 0 / 0 | 9 / 32 | 0.17 (0) | 0.50, 0.10, 0.15, 0.88, 0.65 |
| static control | 27 / 27 | 0 | 0 / 0 | 5 / 33 | 0.06 (0) | 1.00, 0.00, 0.00, 0.19, 0.25 |

- **No arm fired in the blank.** Weak sugar (20 Hz) gives MN9 0 in every arm.
- **Adaptation at 0.01** ends every persistent state, including the proboscis motor neurons MN10
  and MN11D, which latch in the baseline. A second presentation answers as the first, bitter's
  violations fall to none, and the graded dependence on Clavicle, G2N-1 and FMIn survives.
- At 0.003 it leaves a decaying tail and MN9's two-seed latch. At 0.03 it compresses the response.
- **It maintains, not only prevents** (the acute arm). Switched on at 1500 ms in a fork, it ends the
  established state on every seed: 94 to 137 nominated cells above 50 Hz per seed in the uncut fork,
  none with adaptation.
- **Internal-edge depression** ends persistence only by collapsing recruitment, and makes Clavicle
  and G2N-1 near-total bottlenecks. The static control is worse, so depression's dynamics help a
  little.
- **Reading:** spike-triggered adaptation on the recurrent cholinergic population stabilizes it while
  feedforward transmission stays usable. Synaptic depression on the same recurrence does not. The
  strength is a fitted bracket, and its kinetics are the slow route's; no measurement of SEZ
  adaptation is cited.
- **Still open:** weak sugar recruits nothing, DNge080 stays individually necessary (0.64), and
  Roundup stays required (0.33), leaving more than Clavicle on 14 of 18 seeds.

**The next development baseline** (frozen 2026-11-04). It is `feeding-scoped` at its x, on the arm
with `@adaptscope=0.010980572910890735`: the autapse on the 668 scope cells
(`learn2fly/validation/stabilizer_scope.json`, fixed anatomically after nomination around the
persistent state; not a physiological cell class).
- The arm strength is 0.01 × 10^0.040625. At the identity's inhibition knob (−0.040625 log10) it
  delivers the tested 0.01.
- The committed arm reproduces the test's graph with identical edges, slow weights and rule table,
  and it is spike-identical on sugar over all 18 seeds.
- **Status:** no persistent state detected under the tested protocols and seeds. Weak sugar is silent,
  Roundup stays required and DNge080 is a bottleneck.
- The scope, strength and kinetics stay fixed through the next experiment (Astra).

**The preparation-state capability test** (`state-capability.log`; Astra's design; the frozen
baseline, adaptation fixed; seeds 87 to 104).
- **Arms:** S multiplies the commanded sugar-receptor rates (a boundary hypothesis); C adds tonic
  drive to G2N-1 and Clavicle (a central excitability hypothesis); SC combines them.
- **Lights:** conductance on MN9, or on G2N-1 with Clavicle, the network free. Each is the smallest
  of 0.5 to 8 nS giving MN9 20 or more spikes in the neutral arm: 0.5 and 1 nS, then fixed.

MN9 spikes over 250 to 800 ms; panel calls are seeds of 18 at 50 Hz commanded sugar.

| Arm | MN9 at 20 / 35 / 50 / 100 Hz | Late MN-type spikes | Cells > 50 Hz outside the scope | Bitter violations | Calls: Clavicle, FMIn, G2N-1, Roundup, DNge080 | G2N-1 + Clavicle light |
|---|---|---:|---:|---:|---|---:|
| neutral | 0 / 8.7 / 37 / 90 | 0 | 0 | 0 | 18, 14, 17, 18, 16 | 62.7 |
| S ×1.5 | 3.8 / 39 / 70 / 121 | 685 | 0 | 14 | 18, 2, 15, 18, 17 | 62.7 |
| S ×2 | 17.6 / 65 / 90 / 151 | 2,822 | 33 | 16 | 17, 5, 8, 18, 18 | 62.7 |
| C +2 mV | 0.3 / 11 / 40 / 91 | 0 | 0 | 0 | 18, 13, 17, 18, 15 | 62.4 |
| C +4 mV | 0.2 / 13 / 40 / 90 | 0 | 0 | 0 | 18, 12, 18, 18, 16 | 63.1 |
| SC ×1.5, +2 | 4.4 / 46 / 72 / 120 | 22 | 0 | 15 | 18, 6, 9, 18, 18 | 62.4 |
| SC ×2, +4 | 20 / 68 / 90 / 154 | 801 | 15 | 16 | 17, 5, 7, 18, 18 | 63.1 |

- No blank fired in any arm. The MN9 light gives 126.1 in every arm.
- **Sensory gain recruits weak input and fails the rest.** Persistence escapes the stabilizer's
  scope, in motor neurons and in up to 33 cells outside it. Bitter selectivity collapses, and the
  graded dependence on FMIn and G2N-1 dilutes. Roundup and DNge080 stay necessary.
- **Central excitability at G2N-1 and Clavicle is inert.** Recruitment barely moves, and their own
  light response does not change. The paper's localization, hunger amplifying their activation, is
  not reproduced by a tonic drive there.
- **The neutral baseline at 50 Hz** calls Clavicle, FMIn and G2N-1 required, three of the fly's
  six, and Bract and Phantom not. Rattle, Usnea and Zorro are missed, and Roundup is falsely
  called.
- **The weak-input deficit's footing:** the neutral threshold lies between 20 and 35 Hz commanded.
  `gate.weak_mn9` puts the bound at 20 Hz as a dose bound with no source, and the mapping from
  receptor rate to sucrose concentration is unsourced, so the deficit is not yet established.
