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

## The Inada rows at the hold

Model result, `python kenyon.py --held --circuit`, seed 0, the bounded circuit at the 120 MOhm
reference APL. Logs: `data/kenyon-step7-ei-inada.log` at the declared value,
`data/kenyon-step7-ei-60.log` and `data/kenyon-step7-ei-109.log` at the two arms.

| Row | Recorded | KC -60 | KC -78.4 | KC -109.3 | Step 6, network -109.3 |
|---|---:|---:|---:|---:|---:|
| Fig S1G peak, max over 220 probes, mV | 0 to 15 | 30.66 | 26.26 | 19.05 | 21.12 |
| Fig S1G, max of 9 drawn KCs at 150 Hz | 15 | 24.6 +- 2.9 | 17.9 +- 3.7 | 7.2 +- 5.0 | 9.7 +- 4.9 |
| Fig 1G summation slope, all KCs | 0.85 | 0.677 | 0.654 | 0.607 | 0.612 |
| Fig 5D saturation, mV | -10 | -2.484 | -9.755 | -21.967 | -23.32 |
| Fig 5C PTX share | 0.61 +- 0.05 | 1.310 | 1.319 | 1.321 | 1.266 |
| Fig 5C PTX plus CGP share | 0.26 +- 0.05 | 0.042 | 0.011 | 0.005 | 0.004 |
| Fig 3D, 3E unconnected KCs inhibited | 0.5 | 0.000 | 0.983 | 1.000 | 1.000 |

Fig 3, the Mz19 PNs at 200 Hz, mean over probed KCs, mV. Fig 3B records a connected KC settling
to about -5 mV under the strongest light; Fig 3D and 3E record about half of 19 unconnected KCs
between -1 and -9 mV at 500 ms after light off, the rest near 0.

| Cells and window | Recorded | KC -60 | KC -78.4 | KC -109.3 |
|---|---:|---:|---:|---:|
| Connected, during, a'/b', a/b, g | about -5 (Fig 3B) | 7.81, 10.14, 8.31 | -6.31, -1.65, -5.58 | -30.02, -21.46, -28.92 |
| Unconnected, 500 ms offset | -1 to -9 in half (Fig 3D, 3E) | 1.97, 3.26, 2.47 | -9.31, -4.83, -8.58 | -28.25, -18.42, -27.12 |

Model result, the reversal's own rows. The two amplitude rows land at the declared value and
fail at both arms. Connected KCs read -1.65 to -6.31 mV against Inada's about -5, where -60 mV
gives 7.81 to 10.14 mV of excitation with no inhibition at all and -109.3 gives -21 to -30. The
unconnected KCs' 500 ms offset reads -4.83 to -9.31 mV inside Inada's -1 to -9 band, where -60
gives a positive offset and -109.3 reads -18 to -28.

Model result, the rows the reversal does not fix. The inhibited fraction is bracketed and
reaches neither end, 0.000 at -60 and 0.983 at -78.4 against 0.5: the model inhibits every
unconnected cell or none, where Inada's k-means splits them in half. The PTX share is flat in
the reversal, 1.310 to 1.321 against 0.61, and the PTX-plus-CGP share stays near zero against
0.26, confirming step 6's reading that these are receptor-selectivity failures, not
driving-force ones.

Model result, a bounded failure. The Fig 1G summation slope moves away from Inada's 0.85, from
0.677 at -60 to 0.654 at -78.4. Step 6's passive algebra makes the slope a falling function of
the single-input peak, so a smaller peak should raise it; it falls instead. Inhibition with
driving force is recruited by the summed drive, so the summation becomes more sublinear as the
reversal drops. Fig 1D and Fig 1G stay one constraint on the drive amplitude, and the reversal
does not reach it.

Assumption, the realized deviation. Fig 5D reads -9.755 mV at -78.4, not -10. The saturation is
linear in the reversal on this instrument too, 0.395 mV per mV of driving force against the
network-wide scan's 0.42, so the value that solves Fig 5D exactly here is -79.0 mV. The declared
-78.4 is carried unchanged with its 2.5% shortfall recorded, because it is pinned by one figure
and refitting it to itself on a changed instrument buys 0.6 mV.

Model result, the scope matters. A KC-family -109.3 is not step 6's network-wide -109.3: the
same nominal value reads 19.05 against 21.12 mV of peak and -21.97 against -23.32 mV of
saturation. Under the network arm the APL was itself inhibited harder and suppressed the Kenyon
cells less. Step 6's scan rows stay as run, and the per-family column is the instrument from here.
