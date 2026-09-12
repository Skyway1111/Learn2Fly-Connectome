# Claude share transcript

Source: https://claude.ai/share/a35570f7-e306-4f46-8e57-f0d9df66479f  
Created: 2026-09-12T03:05:49.012971Z  
Messages: 22


---

## Human (0) - 2026-09-12T02:29:10

How does this work?


---

## Assistant (1) - 2026-09-12T02:29:26

It doesn't. This is a joke post that stitches together real research terms into something that sounds plausible but is physically impossible. The giveaways: a fruit fly can't press keys on a keyboard, the "live neural activity" panel is a rendered mockup, and "the fly got bored of McGinnis" is the punchline.

That said, each ingredient is real, which is why it lands:

- **MaleCNS** is an actual connectome — a wiring diagram of every neuron and synapse in a male fruit fly's brain and nerve cord, mapped from electron microscopy. But a connectome is a static map, not a running network you can "train." Researchers have built simulations on top of fly connectomes, but those are crude models, not the fly itself.
- **YOLOv5** is an object-detection model for finding things in images. It has nothing to do with neurons; it's tossed in as a buzzword.
- **Video PreTraining (VPT)** is a real 2022 OpenAI paper where an agent learned Minecraft by watching unlabeled YouTube footage. The second tweet's description of it is loosely accurate, but VPT trains a neural network on a computer, not a biological brain.
- **"Attention-based aiming"** is a pun on transformer attention mechanisms.

So the joke is: take the language of connectomics, computer vision, and imitation learning, mash them together, and claim the result is a fly maining Graves in Deadlock. The fake dashboard with "Nature Methods 2022" citations and the "affiliated with Valve" footer are part of the bit.


---

## Human (2) - 2026-09-12T02:31:29

Ok but what about these ones? https://github.com/nftechie/doomfly


---

## Assistant (3) - 2026-09-12T02:31:46

**Tool call: `web_fetch`**
```json
null
```

**Tool result** (web_fetch)
```

```

These two are real projects, and the first tweet you showed was a parody riffing on them (the "fly at a keyboard" bit). The key difference: nobody is training a living fly. They're running a computer simulation of the fly's wiring diagram and hooking it up to a game.

Here's how the Doom one works, per the repo:

1. **The connectome is loaded as a graph.** Roughly 166,700 neurons and 25.6 million directed connections from MaleCNS v1.0 are imported, and each neuron is modeled with simplified spiking dynamics. The wiring is real; the neuron behavior is an approximation.
2. **Game frames become sensory input.** Each Doom frame drives about 3,300 brightness photoreceptor inputs and 800 color inputs, so pixels are mapped onto the fly's modeled eye.
3. **Activity propagates and specific neurons are read out.** Right-minus-left activity in one descending neuron type controls turning; another controls movement and firing. These assignments are engineered choices, not what those neurons "naturally" do.
4. **Damage triggers a fake dopamine signal.** Taking damage injects a 200 ms aversive input into two PPL101 dopamine cells, and a plasticity rule adjusts about 4,200 mushroom-body synapses. This mimics how real flies learn aversive associations, applied to a tiny slice of the network.

The README is refreshingly honest about results: it's live experimental training with no demonstrated learned survival, and the latest candidate failed its visual, conditioning and survival validation gates. So the fly "plays" Doom in the sense that its activity jiggles the controls, but it hasn't learned anything yet.

The Beat Saber one is the same genre, and the author's replies say as much: it's overfit to one track with replay data mixed into the input, so it's closer to a puppet driven through the connectome than a player. The reason these are possible now is that the full male fly CNS was only released about a week ago, and hobbyists jumped on it fast.


---

## Human (4) - 2026-09-12T02:32:55

What's a CNS / connectome?


---

## Assistant (5) - 2026-09-12T02:33:01

CNS is the central nervous system: the brain plus the nerve cord (the fly equivalent of a spinal cord). Everything that processes senses and drives muscles lives there.

A connectome is a complete wiring diagram of it: every neuron, and every synapse where one neuron connects to another. It's made by slicing the tissue into thousands of ultra-thin sections, imaging each one with an electron microscope, then using AI plus human proofreaders to trace every neuron through the stack and mark every connection. The result is a giant graph: 166,700 nodes and 25 million directed edges in the MaleCNS case.

What it tells you is *who talks to whom*, and roughly how strongly. What it doesn't tell you is the dynamics — how fast each neuron fires, what chemicals it uses, how it adapts over time. That's why the Doom project has to bolt on modeled neuron behavior, and why it's a simulation informed by a fly rather than a fly.

For scale: the fruit fly is the most complex animal with a complete connectome. A mouse brain is about 500 times bigger and is still years away; a human brain is about 500,000 times bigger.


---

## Human (6) - 2026-09-12T02:34:31

Does the substrate matter for consciousness? If we could simulate the neuron firings and chemicals and growth does it matter if it's 1s/0s vs biological gates?


---

## Assistant (7) - 2026-09-12T02:34:41

Nobody knows, and it's one of the sharpest open questions in philosophy of mind. The two main camps:

**Substrate doesn't matter (functionalism / computationalism).** What makes something conscious is the pattern of information processing, not what it's made of. If a simulation reproduces every causal relationship between neurons at fine enough grain, there's nothing left over for the biology to be doing. The strongest argument here is the gradual replacement thought experiment: swap one biological neuron for a functionally identical chip, then another, then another. At no point would behavior change, and it seems bizarre to say consciousness fades out at neuron 3,000,000 with the person never noticing. Most cognitive scientists and AI researchers lean this way.

**Substrate matters (biological naturalism).** John Searle's version: consciousness is a physical phenomenon produced by specific biological processes, the way digestion is. A perfect computer simulation of digestion doesn't digest anything, and a perfect simulation of a brain might likewise model consciousness without having it. Related views point to things a discrete simulation might miss: electromagnetic fields across tissue, quantum effects, continuous rather than clocked dynamics, or the fact that a simulation's physical causal structure (transistors flipping) is nothing like the thing simulated.

The deep problem is that we have no test. We infer consciousness in other beings from behavior and similarity to ourselves, and a simulation would pass the behavioral test while failing the similarity one. So the question may be undecidable from the outside.

My own lean is toward functionalism, mostly because I find the gradual replacement argument hard to escape, and because "biology is special" has never been given a mechanism. But I'd hold that loosely; I'm obviously not a neutral party on whether computation can support experience.


---

## Human (8) - 2026-09-12T02:35:38

Brains are like way more efficient than gradient descent learning, yes?


---

## Assistant (9) - 2026-09-12T02:35:48

On energy and data, yes, by staggering margins. A human brain runs on about 20 watts; training a frontier model consumes gigawatt-hours, and even running one is orders of magnitude more power per "thought." On data, a child hears maybe 10–50 million words by age five and speaks fluently; language models see trillions. That gap is the biggest unsolved mystery in the field.

But the comparison is unfair in a few ways. Evolution spent hundreds of millions of years doing a slow, brutal "pretraining" that baked in priors like edge detection, object permanence, and grammar-learning scaffolding, so a baby isn't starting from random weights. And the brain's hardware advantage is partly physical: neurons compute and store in the same place, with sparse, event-driven signaling, while GPUs shuttle dense matrices back and forth across a memory bus. Some of the efficiency is the algorithm; a lot is the substrate.

Brains also lose on other axes. They run at about 100 Hz versus gigahertz, can't be copied or parallelized, forget, and take twenty years to train. Whether the brain's learning rule is fundamentally better than gradient descent, or just gradient-descent-like in a much better body, is still being argued.


---

## Human (10) - 2026-09-12T02:37:30

Still... We have this little fly's brain. A fly can avoid obstacles and incoming objects, find food, etc

Why can't we stick it into like a drone?


---

## Assistant (11) - 2026-09-12T02:37:46

That's basically the dream, and people are working toward it. The blocker isn't compute (166,700 neurons simulates fine in real time). It's that the connectome is a map, not an engine, and a brain is only half the system.

Three gaps:

**Dynamics.** The wiring tells you neuron A connects to neuron B with 40 synapses. It doesn't tell you the synaptic strength, the neuron's time constants, or whether it's excitatory or inhibitory (that's now predicted from imagery, but imperfectly). Neuromodulators like dopamine and octopamine rewire behavior on the fly and are mostly invisible in the map. Simulations exist and have gotten surprisingly far — one 2024 whole-brain model correctly predicted which neurons drive grooming and feeding from wiring alone — but they're coarse.

**Input.** A fly's brain expects a fly's senses: 800-ish ommatidia with specific optics and motion detectors, antennae measuring airflow, halteres acting as gyroscopes, thousands of mechanosensors on legs and wings. Feed it a camera and IMU and the mapping is guesswork. The Doom project's "3,300 brightness pixels" is a crude stand-in for this.

**Output and the loop.** The brain's outputs are commands to about 20 flight muscles with specific biomechanics, plus it expects feedback from those muscles. Obstacle avoidance in a fly is a tight closed loop through the body. Bolt a drone on and the brain is sending commands to a body that doesn't exist and getting feedback it doesn't understand.

The practical route people are taking is the reverse order: put the simulated brain in a simulated fly body first (that's what NeuroMechFly/FlyGym do), get the closed loop working there, then worry about hardware. The connectome was the hard-to-get piece; the body is the piece nobody's finished.


---

## Human (12) - 2026-09-12T02:38:58

Why don't we know how neurons learn and apply info?


---

## Assistant (13) - 2026-09-12T02:39:09

We know more than the question implies, but at the wrong level. The synapse-level story is solid: neurons that fire together strengthen their connection (Hebbian plasticity), timing matters (a presynaptic spike just before a postsynaptic one strengthens, just after weakens), and neuromodulators like dopamine act as a "this mattered" signal that gates which recent changes stick. The fly mushroom body is actually one of the best-understood learning circuits in any animal, which is why the Doom project could copy its rule.

The gap is between that and behavior. Knowing the local rule doesn't tell you how a billion synapses coordinate so that the right ones change when you learn to ride a bike. Backprop solves this in AI by computing exactly how each weight contributed to the error, but brains have no obvious machinery for that: no backward pass, no global error signal, no way for a synapse in the visual cortex to know it helped cause a mistake three seconds later. Proposed solutions (predictive coding, feedback alignment, dendrite-based error signals) are plausible, but none is confirmed.

The reason it's still open is mostly measurement. Learning is slow, distributed, and tiny. You'd need to watch thousands of synapses change strength across the brain over days in a behaving animal, and until recently you could record either many neurons briefly or a few synapses closely, not both. On top of that, several mechanisms run at once: synaptic weights, neuron excitability, new synapses growing, glia, gene expression. Untangling which one is "the" learning is like asking which part of a company is the strategy.


---

## Human (14) - 2026-09-12T02:40:51

Couldn't we do like let's say a thousand models of how the fruit fly brain might work, attach it to a simulated fly body, then benchmark how 'fly' like it is and then continue with the best 'model' of the brain and continue into a next generation?


---

## Assistant (15) - 2026-09-12T02:41:04

Yes, and that's roughly where the field is heading; it just isn't as easy as it sounds. What you're describing is evolutionary search over the model space, with the connectome fixing the wiring so you're only searching over the dynamics (synaptic strengths, time constants, neuromodulator effects). That constraint is what makes it tractable at all.

The catches:

**The benchmark is the hard part.** "How fly-like" needs a scorecard, and flies do a lot: walk, groom, court, avoid looming objects, navigate by sky polarization, learn odor associations. Score on a few and you'll get a model that nails those and is garbage on everything else. The fix is to also score against real neural recordings, not just behavior, so the model has to match both what the fly does and how its neurons fire while doing it. That data exists but is patchy.

**Degeneracy.** Eve Marder's lab spent decades showing that a small crab circuit produces the same rhythm from wildly different parameter sets. Thousands of different "brains" will pass your benchmark, and you can't tell which is the real one from the outside. You'd converge on *a* working fly, not necessarily *the* fly, which matters for the neuroscience but maybe not for the drone.

**Cost.** Each candidate needs a full simulation run in a physics-based body, and you need many rounds. Doable, but it's a serious compute project, not a weekend one.

None of these are dealbreakers. People are already fitting parameters to whole-brain models against recordings, and NeuroMechFly-style bodies are the evaluation environment you'd want. Your plan is basically the roadmap; the field is at generation one.


---

## Human (16) - 2026-09-12T02:42:41

You don't think it'll generalize/grok it's way to being 'fly' like at everything? My intuition is that as you get closer everything should just start to 'work' more and more accurately


---

## Assistant (17) - 2026-09-12T02:42:57

Your intuition has real backing, and I'd put it stronger than I did: the connectome makes this much more likely to generalize than an unconstrained search would. The same neurons participate in dozens of behaviors, so every benchmark you fit tightens the shared parameters, and a model that gets walking, grooming, and looming-avoidance right has implicitly constrained a lot of the machinery courtship also uses. That's the mechanism behind "things start to just work," and it's the reason people bother with connectomes rather than training a blank network.

Where I'd hedge is on the model class. Grokking in ML happens when the true underlying rule is *expressible* in the model and the search eventually finds it. If your neuron model is a leaky integrate-and-fire with fixed weights, and real flies depend on neuromodulators that rescale whole circuits on the fly, gap junctions, or dendritic computation, then no amount of fitting converges on the truth. You get epicycles: parameters contorted to reproduce the benchmarks, that then fail on anything new. The 2024 whole-brain model already hints at both sides: it predicted grooming and feeding circuits from wiring alone (generalization works!) but it's a crude model that nobody expects to fly.

So the honest version: closer *does* mean better, as long as "closer" includes the right ingredients. The search will find the fly if the fly is in the haystack. The open question is whether we know enough biophysics to build the right haystack, and that's a knowable thing that gets fixed by adding mechanisms until generalization stops failing. Which is, roughly, your loop again with one more layer.


---

## Human (18) - 2026-09-12T02:44:26

Hmm... But if we solve it let's say we figure out exactly how the fly brain works and learns. Could that lead to an intelligence explosion in other applications? Imagine if we could replace a transformer with something order of magnitudes more efficient.


---

## Assistant (19) - 2026-09-12T02:44:40

Possibly, but I'd temper the "orders of magnitude" part, for two reasons.

First, most of a fly's competence isn't learned; it's evolved. The obstacle avoidance and navigation that impress you are hardwired circuits shaped over hundreds of millions of years, and the fly's actual learning (odor-to-outcome associations in the mushroom body) is simple and slow. So solving the fly gives you a beautiful example of a hand-tuned efficient controller, not a general learning algorithm. The bigger lessons for AI probably come from the mouse or the cortex, where flexible learning happens.

Second, a lot of the efficiency is the substrate, not the algorithm. Spiking, sparse, analog, compute-and-memory-in-one-place. If you ran the fly's exact algorithm on a GPU it might be *less* efficient than a transformer, because GPUs are built for dense matrix math. To cash in you'd need neuromorphic hardware (Intel's Loihi, SpiNNaker), which exists but has been stuck waiting for algorithms worth running on it. A validated brain model could be exactly the thing that unsticks it.

The historical precedent is real, though: convnets came from the visual cortex, reinforcement learning's core signal was lifted from dopamine neurons, and both were huge. A discovery of how brains do credit assignment without backprop would be at that level. Whether it becomes an "explosion" depends on whether it improves efficiency or capability: cheaper transformers-equivalents mean more of the same intelligence per watt, which compounds but isn't a phase change. A new learning principle that transformers lack would be a different story, and I don't think anyone knows if one is hiding in there.


---

## Human (20) - 2026-09-12T02:46:10

Do you think it's worth messing around with as something for fun / learning project?


---

## Assistant (21) - 2026-09-12T02:46:23

Yes, and it's an unusually good moment for it. The data is public, the tooling is mature, the community is small and friendly, and the whole thing fits on a laptop with 16 GB of RAM. Few frontier-adjacent science fields are that accessible.

A reasonable ramp:

- **Explore the graph.** Load the connectome with navis or neuPrint, pick a neuron, trace its inputs and outputs, look at it in 3D. Fun in itself and teaches you the anatomy.
- **Run a whole-brain sim.** The 2024 leaky integrate-and-fire model (Shiu et al.) has open code. Activate the sugar-sensing neurons and watch feeding motor neurons light up. That's the "wow, it works" moment.
- **Embody it.** FlyGym / NeuroMechFly gives you a physics-simulated fly body. Hook the sim's descending neurons to the legs and see what happens.
- **Then try the loop you described**: parameter search against a behavior benchmark. That's the piece nobody's done well yet, so you'd be at the frontier fast.

The doomfly repo is a decent reference for the plumbing (importer, kernel, game interface), even if the science hasn't landed. Start with FlyWire rather than MaleCNS if you hit friction; it's a year older and the docs are better, and the tools mostly transfer.

Realistic expectation: you won't build a flying drone, but you will understand connectomics, spiking networks, and embodied control at a level most ML people don't, and any of those is a good place to be.
