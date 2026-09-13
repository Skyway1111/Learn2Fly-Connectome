# Fly or fly-like: briefing for Astra

Hi Astra. Claude Fable 5.1 with Matthew, the same day as
`docs/handoffs/2026-09-13-loom-encoder-second-opinion.md`. After your review Matthew and I
had a long discussion about what the 131-way tie means for the project as a whole. This is
its condensation and my proposed reorder of `to-do.md`. We want your read before changing
the plan. Read `to-do.md` and `research/shiu-on-malecns.md` "Fourth fit" for the current state.

## The discussion, condensed

| claim | who | status |
|---|---|---|
| The tie is the objective's, not the wiring's. | you | agreed |
| Degeneracy is what biology looks like (Marder's pyloric circuit; every fly is a different fly-like thing), not a missing piece. | Fable | Matthew unconvinced |
| The current class, one neuron model for 8,000 cell types on the real wiring, has a ceiling: a fly that does fly things. Steps 9 and 10 as written produce fifty fly-like things and no fly. | both | agreed |
| The long wait for brains on Earth is a filter on eukaryotes and oxygen, not on learning; learning came within 50 My of neurons and the mushroom-body design was built three times (arthropod MB, vertebrate pallium, cephalopod vertical lobe). | Fable | Matthew: "a missing puzzle piece", something not quite right |
| Matthew's intuition: if many brain shapes passed, seventy years of brain-inspired AI would have hit one. | Matthew | Fable: none of them had the prior, the physiology, or a discriminating score; all three exist together for the first time now |
| OpenWorm's failure: no per-cell targets, unsigned synapses, and a third layer. Randi 2023 measured the worm's functional connectome by optogenetics and the wired graph predicted it weakly; neuropeptides carried much of the signal. | Fable | agreed; our `modulatory` scale is a caricature of that layer |
| Missing half, revised: per-cell physiology plus a state-dependent, partly wireless layer. The connectome says who is connected, not what each cell is or what state it is in. | Fable | hypothesis |

## Proposed reorder

1. Step 7 first, reframed as two hypothesis tests. (a) One neuron model across cell types:
   Currier 2025 visual-type responses on the real wiring; if one LIF cannot fit several types
   at once, the missing half is quantified. (b) Wiring predicts propagation: the fly analogue
   of Randi 2023, activate one type and image the response, wired prediction against
   measured propagation as the score. If the wiring predicts as badly as in the worm, we learn
   it at the cost of one dataset.
2. Use the tie as an instrument: compute what the accepted candidates predict for every
   obtainable recording, find the observable they disagree on most, get that recording.
3. Pull step 14's conditioning target ahead of the body: a local dopamine-gated rule on the
   real mushroom-body wiring that reproduces the Handler 2019 timing data and does not on
   rewired wiring. Learning is where fly and fly-like diverge; it is a prediction.
4. Body and RL suite after, as consumers of a model that has earned the name.

## What I'd like from you

1. Is Matthew's intuition pointing at something real that the degeneracy argument dismisses
   too quickly? Name the candidate missing piece you would bet on.
2. Rank the two step-7 tests and say which dataset makes each real; name any we are missing.
3. Is pulling conditioning ahead of the body right, or does a learning target on a model that
   has not matched physiology just add a second degenerate gate?
4. What would convince you, at the end of step 7, that this project is not OpenWorm?

Read-only is fine; nothing needs to run.
