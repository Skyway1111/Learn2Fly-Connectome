# The scoped baseline

The redundancy branch's development baseline, after [the fly's redundancy against the model's](feeding-redundancy.md).
It is not a more faithful model: its interventions and their consequences are localized, and its
offsets remain fitted choices. The comparator stays `feeding-pair` and its failed confirmation
([contract](contract.md#verdicts)). Logs are in `data/solver/`; every seed here is a development
seed.

**The identity** (`solver.feeding_scoped`, frozen 2026-11-04). The arm is the frozen `feeding-pair`'s;
x is the frozen identity's with these changes:

| Knob | feeding-pair | feeding-scoped | Why |
|---|---:|---:|---|
| MN9 excitatory premotor drive | +8.4375 | 0 | removed: the compensation factorial |
| MN9 excitatory premotor threshold | −4.0 | 0 | removed |
| SEZ cholinergic depression | 0.3875 | 0 | removed |
| MN9 descending premotor threshold (5 cells: DNge062 ×2, DNge080 ×2, DNge059) | none | −5.11 mV | the descending threshold is +11.11 elsewhere and 6 on these: the scope factorial |

The five cells are declared anatomically: descending superclass, 20 or more net synapses onto MN9.

```sh
python -m learn2fly.validation.solver --model feeding-scoped \
  --base 'ref@excite=GNG642+GNG643@damp=.*\d+m:0.5@relay=40@scalei=GNG592|GNG147>.*:2@scale=AN08B113>AN08B113:0.75' \
  --x 11.11328125,5.15625,-0.040625,0,10.5,1.640625,17.25,0,345.3125,0,0.46875,-1.5,1.0,0.125,-5.11328125
```

**Its baseline results** (seeds 87 to 104; [redundancy](feeding-redundancy.md), the projecting-only
arm): control MN9 75.5 at 50 Hz commanded sugar; Roundup's ratio 0.36, leaving more than Clavicle
on 16 of 18 seeds and less than G2N-1 and FMIn; DNge080 individually necessary (0.64); weak sugar
0; bitter violations 10; MN9 9.4 spikes at 2 to 3 s.

**The late activity, classified** (`scoped-late.log`, `prw-latch-frozen.log`; Astra's diagnosis; 6 s
trials on matched backgrounds, seeds 87 to 104). The committed model reproduces the projecting-only
arm: control MN9 75.5 at 50 Hz.
- **The blank** is silent: no MN9 spike on any seed in 6 s.
- **After sugar (200 to 700 ms)** MN9 latches on 2 of 18 seeds at a constant 4.6 spikes per 250 ms,
  through 6 s; the 9.4 mean was those two seeds. The GNG117 pair carries it, at 27 spikes each over
  2 to 3 s against none in the blank.
- **Unchanged with every gustatory receptor forced silent after 700 ms:** a recurrent state that
  sugar sets up, not sustained by sensory background.
- **A second latch:** PRW006, PRW039 and DH44, silent in the blank, fire near 200 Hz after sugar
  for the rest of the trial. In the frozen `feeding-pair` they stay silent late (0 spikes at 2 to
  3 s on every seed). Removing the compensations unleashes them, and no aggregate row sees 12 cells
  at 200 Hz.
- **Reading:** the blanket stabilizers were holding at least three specific recurrent circuits: the
  GNG117 pair and the PRW/DH44 circuit (SEZ depression), and a VNC population (the descending
  threshold). They also suppressed feedforward transmission.

**The latch's anatomy** (`latch-anatomy.log`, `latch-anatomy-T5.json`; Astra's procedure). Wording,
per Astra: the state is independent of ongoing gustatory input, and removing the compensations
permits it; neither shows an autonomous local loop.
- **Nomination from activity, outcome-informed:** 237 cells are silent in a 3 s blank and above
  50 Hz at 2 to 3 s after sugar on some seed. They include DH44 and IPC neuroendocrine cells,
  CAPA, SMP545, the PRW002/005/006/031 types, GNG001, GNG099, DNge types and the proboscis motor
  neurons MN11D and MN10. Many latch on 15 to 18 of 18 seeds; MN9 latches on 1 or 2.
- **Strongly connected excitatory components** among nominated and neighbourhood cells (resolved
  signs, edges of at least T synapses, the neighbourhood by bidirectional contact):

  | T | Neighbourhood | Component holding nominated cells |
  |---:|---:|---|
  | 3 | 1,809 | one, 1,095 cells |
  | 5 (declared) | 1,263 | one, 679 cells, MN9 among them |
  | 10 | 702 | 383 cells, and a 4-cell PRW006 loop |

- **Reading:** the persistent state is maintained by a distributed recurrent network, not a local
  loop. The SEZ feeding network forms one large excitatory cycle structure that includes MN9 through
  its central outputs, so a recurrent/feedforward split by anatomy alone does not separate it. The
  blanket SEZ depression stabilized that whole structure.
- **A contract blind spot:** with the descending threshold unchanged, `gate.quiet_return_hz` read
  +0.096 Hz over rest, inside its ±0.5 bound, while hundreds of cells, motor neurons among them,
  fired persistently. The row averages over 165,000 neurons.

**Maintenance, tested** (`latch-maintenance.log`; state established by sugar at 1500 ms; forks on one
background continued to 3000 ms with a block cut, beside the cut from the start). Nominated cells
above 50 Hz at 2 to 3 s:

| Cut | After 1500 ms | From the start |
|---|---|---|
| none | 115, mean 57.9 Hz | 132, 67.0 Hz; MN9 9.4 spikes |
| the 4-cell PRW006 loop | 106, 54.6 Hz | 111, 56.2 Hz |
| the GNG117 pair | 115, 57.9 Hz | 127, 64.7 Hz; MN9 0 |
| both | 106, 54.6 Hz | 108, 55.1 Hz |

- The distributed state survives both local cuts: the wider network maintains it. MN9's own late
  firing needs the GNG117 pair.
- The forks draw a fresh background, shared across arms but not the continuous run's, which likely
  ends MN9's two-seed latch in every fork.
- **Not an assumed-sign artifact:** of the 679 cells, 614 carry consensus MaleCNS calls, 58
  FlyWire's and 7 the default; 97% of the component's excitatory synapses come from
  consensus-called senders. DH44 and CAPA resolve to octopamine, with no fast output: followers.
- **Reading:** a large, well-supported recurrent cholinergic SEZ network sustains activity after
  sugar unless something acting network-wide stabilizes it. The fitted model's stabilizer was the
  blanket SEZ depression, at the cost of feedforward transmission.

**The stabilizer test's scope** (`stabilizer-scope.json`; Astra's route audit).
- Rebuilt from effective routes (routed fast weights, modulatory senders zeroed), the component is
  the same 679 cells. It holds no modulatory or graded cell and 11 forced terminals.
- **The frozen scope:** its 668 effective excitatory spiking members. Only 98 of the 237 nominated
  latching cells are among them; the rest, GABAergic, glutamatergic and modulatory, persist outside
  the excitatory component.
- **The adaptation autapse's audit:** every scoped cell has `release2` 0, `presyn` 0 and `x20` 1, so
  the self-event is neither depleted nor presynaptic.
- **Declared before reading:** adaptation strengths 0.003, 0.01 and 0.03, under earlier broad tests'
  0.01 to 0.3, since the scope fires at sustained high rates. The internal-edge depression uses the
  fitted u 0.3875 and τ 345 ms. Edges onto MN9 are excepted from it deliberately, to protect the
  measured output.
