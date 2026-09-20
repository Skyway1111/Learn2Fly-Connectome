"""Same-state appetitive reward versus zero light, with the original stream timing."""
import time

import numpy as np
import pandas as pd

from learn2fly.core import connectome, model_identity
from learn2fly.learning import baseline, benchmark, learning, loop, plasticity
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating

if __name__ == "__main__":
    started, frames, responses, dans, writes = time.perf_counter(), [], [], [], []
    readout = benchmark.calibrate(benchmark.responses(pd.read_parquet("data/baseline-20-naive-memory.parquet")))
    c = connectome.load()
    with baseline.stage(c, "result", "offset-class") as (full, sub, p):
        circ = baseline.circuit(full, sub)
        code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT), p)
        ns = baseline.load_light(baseline.DIRECTORY / "20-ns.json", baseline.load_level()["level"])["ns"]["inhibitory"]
        arm = benchmark.Arm("same-state acquisition", baseline.load_level()["level"],
                            plasticity.RULE, benchmark.BOTH, teacher=ns)
        table, circ = benchmark.configured(circ, arm)
        comp = learning.comps(full, circ)
        targets = {name: circ.sub.select(list(types)) for name, types in benchmark.OUTCOMES.items()}
        load, novel, _ = benchmark.draw()
        steps = benchmark.schedule(load, novel)
        assert [s.label for s in steps[:6]] == ["A naive", "lure naive", "B naive", "A reward", "lure after A", "A acquired"]
        with operating.routes(table):
            model_identity.print_identity(circ.sub, p, settings={"instrument": arm.name, "ns": ns})
            runner = benchmark.individuals(circ, p, benchmark.rule_at(comp, 12, plasticity.RULE),
                benchmark.cues(circ, kenyon.glomeruli(full), code), 12, 0, arm.name, teacher=ns)
            pre = benchmark.run(runner, steps[:3], code, targets, None)
            pre.to_parquet("data/baseline-20-acquisition-pre.parquet", index=False)
            runner.mark()
            start_w = runner.brain.rule.w.copy()
            np.save("data/baseline-20-acquisition-start-w.npy", start_w)
            for branch, light in (("reward", ns), ("zero light", dict.fromkeys(ns, 0.))):
                runner.brain.restore(runner.snapshot)
                runner.trials, runner.rows, runner.dan_rows = runner.pre_trials, [], []
                runner.teacher = light
                benchmark.run(runner, steps[3:4], code, targets, None)
                np.save(f"data/baseline-20-acquisition-{branch.replace(' ', '-')}-post-reward-w.npy", runner.brain.rule.w)
                change = np.log(runner.brain.rule.w / start_w)
                for output in benchmark.READOUT:
                    values = benchmark.written(circ, change, code.cells[benchmark.A], output)
                    writes.extend({"branch": branch, "seed": seed, "observable": f"A-cued logw {output}",
                                   "value": float(value)} for seed, value in enumerate(values))
                raw = benchmark.run(runner, steps[4:6], code, targets, None)
                assert not raw.censored.any()
                got = benchmark.responses(raw)
                got["d"] = readout.d(got)
                responses.append(got.assign(branch=branch))
                frames.append(raw.assign(branch=branch))
                dans.append(runner.dan_frame().assign(branch=branch))
                np.save(f"data/baseline-20-acquisition-{branch.replace(' ', '-')}-w.npy", runner.brain.rule.w)
                print(f"{branch}: original three post-snapshot trials complete", flush=True)
    raw, response = pd.concat(frames, ignore_index=True), pd.concat(responses, ignore_index=True)
    raw.to_parquet("data/baseline-20-acquisition-frame.parquet", index=False)
    response.to_parquet("data/baseline-20-acquisition-responses.parquet", index=False)
    pd.concat(dans, ignore_index=True).to_parquet("data/baseline-20-acquisition-dans.parquet", index=False)
    pd.DataFrame(writes).to_parquet("data/baseline-20-acquisition-writes.parquet", index=False)
    contrasts = pd.concat([pd.DataFrame(writes), response[response.phase == "test"].assign(
        observable=lambda x: "d " + x.label, value=lambda x: x.d)[["branch", "seed", "observable", "value"]]])
    effects, rng = [], np.random.default_rng(7)
    for observable, values in contrasts.groupby("observable"):
        wide = values.pivot(index="seed", columns="branch", values="value")
        paired = (wide.reward-wide["zero light"]).to_numpy()
        lo, hi = np.quantile(rng.choice(paired, (10000, len(paired))).mean(axis=1), [.025, .975])
        effects.append({"observable": observable, "reward_minus_zero": paired.mean(), "lo": lo,
                        "hi": hi, "n": len(paired)})
    effects = pd.DataFrame(effects)
    effects.to_parquet("data/baseline-20-acquisition-effects.parquet", index=False)
    print(effects.to_string(index=False))
    print(response.groupby(["branch", "label"]).mean(numeric_only=True).to_string())
    primary = raw[(raw.output == "MBON05") & (raw.role == "output")].copy()
    primary["log_write"] = np.log(primary.roi / primary.roi_before)
    print(primary.groupby(["branch", "label"])[["roi_before", "roi", "log_write", "factor"]].mean().to_string())
    keys, columns = ["seed", "label", "cue"], ["pc MBON05", "pc MBON11", "y MBON05", "y MBON11", "d"]
    actual = response[response.branch == "reward"].set_index(keys)[columns].sort_index()
    reference = pd.read_parquet("data/baseline-20-result-light-reads.parquet").set_index(keys).loc[actual.index, columns]
    gap = float(np.abs(actual.to_numpy()-reference.to_numpy()).max())
    print(f"Reward fork versus original stream prefix, largest absolute read gap {gap:.12g}")
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-9)
    print(f"Unfitted same-state control, no punishment, wall {time.perf_counter()-started:.3f}s")
