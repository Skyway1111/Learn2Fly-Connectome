# The cascade: Benna and Fusi 2016 at matched state

Step 7 compares [the bank](bank.md) with a coupled multiscale store on the same codes, and 19B
keeps that store as the budgeted coupled-state control. Every number is a model result from
`python -m learn2fly.learning.bank --blocks state cascade`: `data/bank-step7-state-cascade.log` for the recorded
sizing and `data/bank-contracts-cascade.log`, bundle `bank-contracts-cascade`, for both sizings.
The protocol, the patterns and the readout are the bank record's.

## The cascade at matched state

Benna and Fusi 2016's store, their equations verbatim from the preprint (arXiv:1507.07580v1,
M.3): `u_i(t+1) = u_i +
n^(-2i+2) a (u_(i-1) - u_i) - n^(-2i+1) a (u_i - u_(i+1))` with `u_1(t+1) = u_1 + I(t) -
n^(-1) a (u_1 - u_2)`, `n` 2 and `a` 1/4, which is beaker areas `C_k = 2^(k-1)` and tube
conductances `g_(k,k+1) = 2^(-k-2)`; the last variable leaks by `u_(m+1) = 0`, the efficacy is
`u_1`, and one time step is one stored memory. Their stochastic discretization is not applied,
which favours the cascade. `tests/test_bank.py` checks the update against those equations and
against the beaker account, in which `sum_k C_k u_k` moves only by the input and the last leak.
At 3,525 KCs by two compartments by 14 variables it holds 98,700 states against the rule's
104,979. Two mappings of our protocol into their currency, both declared: a fresh random memory
every 25 s, their own benchmark, and our own trials, where an interval writes only the two
cue-only reads that end it, each worth 1% of a pairing. Of A's signal, the share left:

| Stream, overlap 1/3 | 10 min | 20 min | 40 min |
|---|---:|---:|---:|
| Random memories | 0.289 | 0.208 | 0.122 |
| Our reads | 0.282 | 0.198 | 0.136 |
| Random memories, their SNR | 6.11 | 4.61 | 2.72 |

Their readout is `u_1` alone, so a memory that has sunk into the slower beakers leaves the
efficacy the postsynaptic cell sees, which is the quantity our strengths report. Their
signal-to-noise ratio stays above 1 throughout, because the noise decays with the signal.
Retained amplitude ranks nothing: 0.12 at an SNR of 2.72 and 0.266 under reads are not on one
scale, and which store remembers better is decided on one discrimination criterion at matched
acquisition, every store comparison's requirement from step 9 on ([roadmap](../../to-do.md)).

**That sizing is an allocation match, not a match of usable memory**
([review of 85ce80c](../validation/research-review-2026-09-17.md)). The rule's 104,979 states
are mostly fast traces that carry nothing across experiences
([experiments](experiments.md#three-accounts)), and the two chains a KC's compartments would
carry take one drive. `bank.sizings` prints three accounts and runs the chain at both,
`python -m learn2fly.learning.bank --blocks state cascade`, 21 s, bundle `bank-contracts-cascade`:

| Account | Rule | Cascade at the allocated match | Cascade at the independent match |
|---|---:|---:|---:|
| Allocated states | 104,979 | 98,700, 14 variables a unit | 7,050, one variable a unit |
| Independent adaptive variables | 5,999 drivers | 49,350 | 3,525 |
| Bytes per replicate | 2,630,312 | 789,600 | 56,400 |

The allocated match reproduces the table above to the digit. At the independent match the chain
has one variable and no slower beaker: 0.041 of A's signal at 10 min and the noise after, -0.020
at 40 min at an SNR of 0.73. The recorded comparison gave the cascade eight times the rule's
information-bearing state and it still kept 0.12 at 40 min. Neither sizing rejects the coupled
multiscale family; a matched coupled store applies one budget definition to both, 19B's row.

## Sources

Benna and Fusi 2016, Nature Neuroscience 19:1697, preprint [arXiv:1507.07580](https://arxiv.org/abs/1507.07580).
The [review of 85ce80c](../validation/research-review-2026-09-17.md) named the sizing.
