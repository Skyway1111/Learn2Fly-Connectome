# The Kenyon cells' inhibitory reversal

Step 6's carried item, one of step 7's two prerequisites for its odour-driven rows. It turns the
reversal Fig 5D pins into a declared model value and retests the rows that read the old one.
Entry, and the -60 mV refutation it follows from:
[odour representation](odour-representation.md), "What Fig 5D pins". Plan:
[2026-09-16-kc-reversal](../../docs/plans/2026-09-16-kc-reversal.md). Instrument: `lif.E_I_FAMILY`,
`kenyon.preparation`, `representation.py`, `data/record_step7_ei.py`. Logs:
`data/kenyon-step7-ei-*.log`.

## The declared value

Assumption. `lif.E_I_FAMILY[("class", "Kenyon_Cell")] = -78.4` mV uncorrected, -91.4 corrected.
It is one equation in two unknowns, Inada's Fig 5D saturation of -10 mV, solved at the model's
APL conductance, where the saturation is linear in the reversal at 0.42 mV per mV of driving
force. It is a preparation value, not a measurement of a Kenyon cell's chloride.

Declared arm, not adopted. The pipette's -109.3 mV, Nernst at 25 C for 1 mM KCl against 117 mM,
`kenyon.INADA_E_I_MV`. It reaches Fig 5D's -10 mV only with the APL-to-Kenyon-cell conductance
3.6 times weaker. `kenyon.py --held --e-i -109.3` runs it.

Refuted, retained. `lif.E_I` -60 for a Kenyon cell at Inada's hold: the hold sits at the
reversal, so no conductance produces a 10 mV dip.

## Scope

The value is a class row, so it covers all 4,064 Kenyon cells of the graph, 3 more than the
4,061 the hold reaches: three cells carry no Kenyon-cell type label and so take no `FAMILIES`
operating point. No other family has a row, so every other neuron keeps the network `E_I` -60
and its solved leak is unchanged. `IN_VIVO` is ALPN, ALLN and EPG, none of them Kenyon cells,
so the whole-brain gate cannot see the change. `tests/test_kenyon.py` pins this exactly, where
step 6's arm moved 13 cells by up to 0.049 mV because it patched the network constant.

## The seam

`lif.rules` gains an `"e_i"` column, so the reversal is per-neuron table field 17 that the CPU
step, the CUDA kernel and the Brian2 oracle all read from the neuron's own row. `Consts::e_i`
is deleted rather than shadowed. `clamp_current` takes the probed cell's reversal and
`depolarisation` reads the per-neuron array. `reference_leak`'s cache key carries `E_I_FAMILY`.
Field order and the hand-packed struct are in
[state and integration](../../docs/simulation/state-and-integration.md) and
[GPU findings](../../docs/simulation/gpu-findings.md).

Model identity. `model_identity`'s `rules=` digest hashes every uppercase `lif` name, so the
value is in every report's identity line. At `reflexes.PARAMS` on the full graph the digest
moves from `24e4731c7d3c314e` to `c2885fefe5649580`.
