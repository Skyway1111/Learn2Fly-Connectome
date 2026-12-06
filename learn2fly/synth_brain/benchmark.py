"""Head-to-head benchmark suite: 10x Fly-Blueprint Synthetic Brain (`FlyBrainLM`) vs `NanoGPT`.

Evaluates five rigorous experiments on identical corpora, tokenizers, and RTX 5080 hardware:
  1. `efficiency` : Data & active-FLOP efficiency curve on TinyShakespeare (50k -> 3M tokens)
                    plus multi-epoch NanoGPT ceiling and side-by-side text samples.
  2. `continual`  : Domain A (Shakespeare) -> Domain B (Python code) -> re-test Domain A
                    measuring catastrophic forgetting (Delta BPC) and Domain B acquisition.
  3. `oneshot`    : 40 unseen 1-shot facts separated by an 800-char distractor (exceeding
                    NanoGPT's finite context window) testing O(1) fast-gamma episodic memory.
  4. `gcl`        : Generative Curriculum Learning (Jha et al., arXiv:2612.04319):
                    Stage 1->2->3->4 progressive order vs exact-same-data uniform shuffled order.
  5. `ablation`   : Scaling (1x -> 3x -> 10x MaleCNS) & biological mechanism ablations.

CLI:
    python -m learn2fly.synth_brain.benchmark [--exp all|efficiency|continual|oneshot|gcl|ablation]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from learn2fly.synth_brain.brain import BrainConfig, FlyBrainLM
from learn2fly.synth_brain.data import (
    ByteTokenizer,
    load_python_corpus,
    load_tinyshakespeare,
    make_generative_curriculum,
    make_oneshot_fact_suite,
)
from learn2fly.synth_brain.gpt_baseline import GPTConfig, NanoGPT

EXPERIMENTS = ("efficiency", "continual", "oneshot", "gcl", "ablation")


def _bpc(nll_nats: float) -> float:
    return float(nll_nats / math.log(2.0))


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_efficiency(seed: int = 42) -> dict[str, object]:
    """Exp 1: TinyShakespeare BPC vs tokens seen, active FLOPs, and wall-clock time."""
    print("\n=== [1. Data & Compute Efficiency: TinyShakespeare (V=256 bytes)] ===", flush=True)
    tok = ByteTokenizer()
    ids = tok.encode(load_tinyshakespeare())
    split = int(0.9 * len(ids))
    train_ids, val_ids = ids[:split], ids[split:]
    n_tr = len(train_ids)

    # Checkpoints in cumulative tokens seen
    checkpoints = [50_000, 150_000, 400_000, n_tr, 2 * n_tr, 3 * n_tr]

    # --- A. 10x FlyBrainLM (ZERO backprop, ZERO Transformer) ---
    b_cfg = BrainConfig(vocab_size=256, scale=10.0, seed=seed)
    brain = FlyBrainLM(b_cfg)
    # Warmup Triton JIT outside timed loop
    brain.process_tokens(train_ids[:2048], learn=False)
    brain.reset_stream_state(clear_fast_gamma=True)
    torch.cuda.synchronize()

    brain_curve: list[dict[str, float]] = []
    t_brain_train = 0.0
    pos = 0
    for target_tok in checkpoints:
        need = target_tok - brain.tokens_seen
        t0 = time.perf_counter()
        while need > 0:
            take = min(need, n_tr - 1 - pos)
            if take <= 0:
                pos = 0
                brain.reset_stream_state(clear_fast_gamma=True)
                continue
            brain.process_tokens(train_ids[pos : pos + take + 1], learn=True)
            pos += take
            if pos >= n_tr - 1:
                pos = 0
                brain.reset_stream_state(clear_fast_gamma=True)
            need = target_tok - brain.tokens_seen
        torch.cuda.synchronize()
        t_brain_train += time.perf_counter() - t0

        # Evaluate frozen alpha/beta AND live alpha/beta + gamma on held-out val split
        brain.reset_stream_state(clear_fast_gamma=True)
        nll_frozen, _, _ = brain.process_tokens(val_ids, learn=False)
        brain.reset_stream_state(clear_fast_gamma=True)
        nll_live, _, _ = brain.process_tokens(val_ids, learn=True, fast_only=True)
        brain.reset_stream_state(clear_fast_gamma=True)

        row = {
            "tokens": float(brain.tokens_seen),
            "time_s": float(t_brain_train),
            "flops_g": float(brain.active_flops_total / 1e9),
            "val_bpc_frozen": _bpc(nll_frozen),
            "val_bpc_live": _bpc(nll_live),
        }
        brain_curve.append(row)
        print(
            f"  [FlyBrainLM 10x] tok={int(row['tokens']):>9,d} | t={row['time_s']:5.1f}s | "
            f"active={row['flops_g']:7.2f} GFLOPs | val_bpc frozen={row['val_bpc_frozen']:.3f}, "
            f"live(+gamma)={row['val_bpc_live']:.3f}",
            flush=True,
        )

    prompt = tok.encode("ROMEO:\nO, she doth teach the torches to burn bright!\n")
    brain.reset_stream_state(clear_fast_gamma=True)
    brain_sample = tok.decode(brain.generate(prompt, max_new_tokens=220, temperature=0.72, seed=1))
    brain_stats = {
        "neurons": brain.total_neurons,
        "synapses": brain.total_synapses,
        "active_flops_per_tok": brain.active_flops_per_token,
    }
    del brain
    _free_gpu()

    # --- B. Authentic NanoGPT Transformer Baseline (4L-256d, ~3.2M dense params, AdamW + backprop) ---
    g_cfg = GPTConfig(vocab_size=256, block_size=256, n_layer=4, n_head=4, n_embd=256, seed=seed)
    gpt = NanoGPT(g_cfg)
    # Warmup CUDA kernels
    gpt.eval_nll(val_ids[:4096])
    torch.cuda.synchronize()

    gpt_curve: list[dict[str, float]] = []
    t_gpt_train = 0.0
    # Match exact token checkpoints + extra 10-pass ceiling so we see where dense backprop overtakes
    gpt_checkpoints = [*checkpoints, 10 * n_tr]
    pos = 0
    ep_seed = seed
    for target_tok in gpt_checkpoints:
        need = target_tok - gpt.tokens_seen
        t0 = time.perf_counter()
        while need >= g_cfg.block_size:
            take = min(need + 1, n_tr - pos)
            if take < g_cfg.block_size + 1:
                pos = 0
                ep_seed += 1
                continue
            before_tok = gpt.tokens_seen
            gpt.train_stream_pass(
                train_ids[pos : pos + take],
                epochs=1,
                shuffle=(target_tok > n_tr),
                seed=ep_seed,
            )
            stepped = gpt.tokens_seen - before_tok
            pos += stepped
            if pos >= n_tr - g_cfg.block_size - 1 or stepped == 0:
                pos = 0
                ep_seed += 1
            need = target_tok - gpt.tokens_seen
        torch.cuda.synchronize()
        t_gpt_train += time.perf_counter() - t0

        val_nll = gpt.eval_nll(val_ids)
        row = {
            "tokens": float(gpt.tokens_seen),
            "time_s": float(t_gpt_train),
            "flops_g": float(gpt.flops_total / 1e9),
            "val_bpc": _bpc(val_nll),
        }
        gpt_curve.append(row)
        print(
            f"  [NanoGPT  3.2M ] tok={int(row['tokens']):>9,d} | t={row['time_s']:5.1f}s | "
            f"dense ={row['flops_g']:7.1f} GFLOPs | val_bpc={row['val_bpc']:.3f}",
            flush=True,
        )

    gpt_sample = tok.decode(gpt.generate(prompt, max_new_tokens=220, temperature=0.72, seed=1))
    gpt_stats = {
        "params": gpt.n_params,
        "flops_per_tok": gpt._train_flops_per_tok,
    }
    del gpt
    _free_gpu()

    print("\n  --- FlyBrainLM 10x sample (3 passes, ZERO backprop) ---")
    print("  " + brain_sample.replace("\n", "\n  "))
    print("\n  --- NanoGPT 3.2M sample (10 passes, backprop) ---")
    print("  " + gpt_sample.replace("\n", "\n  "))

    return {
        "brain_stats": brain_stats,
        "gpt_stats": gpt_stats,
        "brain_curve": brain_curve,
        "gpt_curve": gpt_curve,
        "brain_sample": brain_sample,
        "gpt_sample": gpt_sample,
    }


def run_continual(seed: int = 42) -> dict[str, object]:
    """Exp 2: Continual learning & catastrophic forgetting (Shakespeare -> Python -> Shakespeare)."""
    print("\n=== [2. Continual Learning: Domain A (Shakespeare) -> Domain B (Python Code)] ===", flush=True)
    tok = ByteTokenizer()
    sh_ids = tok.encode(load_tinyshakespeare())
    py_ids = tok.encode(load_python_corpus(max_chars=900_000))

    sh_tr, sh_va = sh_ids[: int(0.9 * len(sh_ids))], sh_ids[int(0.9 * len(sh_ids)) :]
    py_tr, py_va = py_ids[: int(0.88 * len(py_ids))], py_ids[int(0.88 * len(py_ids)) :]

    # --- A. 10x FlyBrainLM ---
    brain = FlyBrainLM(BrainConfig(vocab_size=256, scale=10.0, seed=seed))
    brain.process_tokens(sh_tr, learn=True)
    brain.reset_stream_state(clear_fast_gamma=True)
    b_a_before = _bpc(brain.process_tokens(sh_va, learn=False)[0])
    brain.reset_stream_state(clear_fast_gamma=True)
    b_b_before = _bpc(brain.process_tokens(py_va, learn=False)[0])

    # Stream Domain B (Python code) with ZERO replay of Shakespeare
    brain.reset_stream_state(clear_fast_gamma=True)
    brain.process_tokens(py_tr, learn=True)
    brain.reset_stream_state(clear_fast_gamma=True)
    b_a_after_frozen = _bpc(brain.process_tokens(sh_va, learn=False)[0])
    brain.reset_stream_state(clear_fast_gamma=True)
    b_a_after_live = _bpc(brain.process_tokens(sh_va, learn=True, fast_only=True)[0])
    brain.reset_stream_state(clear_fast_gamma=True)
    b_b_after_frozen = _bpc(brain.process_tokens(py_va, learn=False)[0])
    brain.reset_stream_state(clear_fast_gamma=True)
    b_b_after_live = _bpc(brain.process_tokens(py_va, learn=True, fast_only=True)[0])
    del brain
    _free_gpu()

    # --- B. NanoGPT (trained 4 passes on Domain A, then 4 passes on Domain B with zero replay) ---
    gpt = NanoGPT(GPTConfig(vocab_size=256, block_size=256, n_layer=4, n_head=4, n_embd=256, seed=seed))
    gpt.train_stream_pass(sh_tr, epochs=4, shuffle=True, seed=seed)
    g_a_before = _bpc(gpt.eval_nll(sh_va))
    g_b_before = _bpc(gpt.eval_nll(py_va))

    gpt.train_stream_pass(py_tr, epochs=4, shuffle=True, seed=seed + 10)
    g_a_after = _bpc(gpt.eval_nll(sh_va))
    g_b_after = _bpc(gpt.eval_nll(py_va))
    del gpt
    _free_gpu()

    b_forget = b_a_after_frozen - b_a_before
    g_forget = g_a_after - g_a_before
    print(
        f"  [FlyBrainLM 10x] Domain A (Shakes): {b_a_before:.3f} -> {b_a_after_frozen:.3f} frozen "
        f"(Forgetting={b_forget:+.3f} BPC; live+gamma={b_a_after_live:.3f}) | "
        f"Domain B (Python): {b_b_before:.3f} -> {b_b_after_frozen:.3f} (live={b_b_after_live:.3f})"
    )
    print(
        f"  [NanoGPT  3.2M ] Domain A (Shakes): {g_a_before:.3f} -> {g_a_after:.3f} "
        f"(Forgetting={g_forget:+.3f} BPC!) | "
        f"Domain B (Python): {g_b_before:.3f} -> {g_b_after:.3f}"
    )
    return {
        "brain": {
            "a_before": b_a_before,
            "a_after_frozen": b_a_after_frozen,
            "a_after_live": b_a_after_live,
            "forgetting_bpc": b_forget,
            "b_before": b_b_before,
            "b_after_frozen": b_b_after_frozen,
            "b_after_live": b_b_after_live,
        },
        "gpt": {
            "a_before": g_a_before,
            "a_after": g_a_after,
            "forgetting_bpc": g_forget,
            "b_before": g_b_before,
            "b_after": g_b_after,
        },
    }


def run_oneshot(seed: int = 42) -> dict[str, object]:
    """Exp 3: True 1-shot episodic recall past an 800-char distractor (ZERO KV cache!)."""
    print("\n=== [3. True 1-Shot Episodic Fact Recall (40 unseen facts, 800-char distractor)] ===", flush=True)
    tok = ByteTokenizer()
    suite = make_oneshot_fact_suite(n_facts=40, distractor_chars=800, seed=seed)

    # Pre-expose both models briefly to Shakespeare so both know English bytes
    sh_tr = tok.encode(load_tinyshakespeare())[:300_000]

    # --- A. FlyBrainLM (1-shot fast gamma episodic memory, O(1) state, ZERO KV cache) ---
    brain = FlyBrainLM(
        BrainConfig(
            vocab_size=256,
            scale=10.0,
            lr_fast=6.0,
            gamma_fast=0.9996,
            seed=seed,
        )
    )
    brain.process_tokens(sh_tr, learn=True)
    brain.reset_stream_state(clear_fast_gamma=True)

    b_exact = 0
    b_char_ok = 0
    b_char_tot = 0
    b_nll_sum = 0.0
    for study, query, target in suite:
        brain.reset_stream_state(clear_fast_gamma=True)
        # Single exposure to the unseen fact + 800-char distractor (fast gamma only!)
        brain.process_tokens(tok.encode(study), learn=True, fast_only=True)
        # Evaluate target-token NLL and greedy generation on query
        q_ids = tok.encode(query)
        t_ids = tok.encode(target)
        full_q = np.concatenate([q_ids, t_ids])
        # Prime query without touching weights, measure NLL strictly on target bytes
        _, per_tok, _ = brain.process_tokens(full_q, learn=False)
        tgt_nll = per_tok[len(q_ids) - 1 :]
        b_nll_sum += float(tgt_nll.sum())

        # Greedy decode from query (re-read study? No — gamma is STILL intact in memory!)
        brain.reset_stream_state(clear_fast_gamma=False)
        gen = brain.generate(q_ids, max_new_tokens=len(t_ids), temperature=0.0, online_gamma=False)
        pred = tok.decode(gen[len(q_ids) :])
        if pred == target:
            b_exact += 1
        b_char_ok += sum(a == b for a, b in zip(pred, target, strict=False))
        b_char_tot += len(target)
    b_acc = b_exact / len(suite)
    b_cacc = b_char_ok / max(b_char_tot, 1)
    b_bpc = _bpc(b_nll_sum / max(b_char_tot, 1))
    del brain
    _free_gpu()

    # --- B. NanoGPT (block_size=256 context window; 800-char distractor scrolls fact out!) ---
    gpt = NanoGPT(GPTConfig(vocab_size=256, block_size=256, n_layer=4, n_head=4, n_embd=256, seed=seed))
    gpt.train_stream_pass(sh_tr, epochs=4, shuffle=True, seed=seed)

    g_exact = 0
    g_char_ok = 0
    g_char_tot = 0
    g_nll_sum = 0.0
    for study, query, target in suite:
        prompt_ids = tok.encode(study + query)
        t_ids = tok.encode(target)
        # Measure exact NLL on target bytes conditioned on prompt (truncated to block_size=256)
        ctx = np.concatenate([prompt_ids, t_ids])
        ctx_t = torch.as_tensor(ctx[-(gpt.cfg.block_size + 1) :], dtype=torch.long, device=gpt.device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = gpt(ctx_t[:-1].unsqueeze(0))
        tgt_logits = logits[0, -len(t_ids) :].float()
        tgt_y = ctx_t[-len(t_ids) :]
        g_nll_sum += float(torch.nn.functional.cross_entropy(tgt_logits, tgt_y, reduction="sum").item())

        gen = gpt.generate(prompt_ids, max_new_tokens=len(t_ids), temperature=0.0)
        pred = tok.decode(gen[len(prompt_ids) :])
        if pred == target:
            g_exact += 1
        g_char_ok += sum(a == b for a, b in zip(pred, target, strict=False))
        g_char_tot += len(target)
    g_acc = g_exact / len(suite)
    g_cacc = g_char_ok / max(g_char_tot, 1)
    g_bpc = _bpc(g_nll_sum / max(g_char_tot, 1))
    del gpt
    _free_gpu()

    print(
        f"  [FlyBrainLM 10x] exact_match={100 * b_acc:5.1f}% ({b_exact}/{len(suite)}) | "
        f"char_acc={100 * b_cacc:5.1f}% | target_bpc={b_bpc:.3f} (O(1) gamma memory, ZERO KV cache)"
    )
    print(
        f"  [NanoGPT  3.2M ] exact_match={100 * g_acc:5.1f}% ({g_exact}/{len(suite)}) | "
        f"char_acc={100 * g_cacc:5.1f}% | target_bpc={g_bpc:.3f} (block_size=256 scrolled out)"
    )
    return {
        "brain": {"exact_acc": b_acc, "char_acc": b_cacc, "target_bpc": b_bpc},
        "gpt": {"exact_acc": g_acc, "char_acc": g_cacc, "target_bpc": g_bpc},
    }


def run_gcl(seed: int = 42) -> dict[str, object]:
    """Exp 4: Generative Curriculum Learning (arXiv:2612.04319) Ordered vs Uniform Shuffled."""
    print("\n=== [4. Generative Curriculum Learning (arXiv:2612.04319): Stage 1->4 vs Uniform] ===", flush=True)
    tok = ByteTokenizer()
    ordered_txt, uniform_txt, s1_eval_txt, s4_eval_txt = make_generative_curriculum(
        n_per_stage=1200, seed=seed
    )
    ordered = [tok.encode(s) for s in ordered_txt]
    uniform = [tok.encode(s) for s in uniform_txt]
    s1_ev = tok.encode(s1_eval_txt)
    s4_ev = tok.encode(s4_eval_txt)

    res: dict[str, dict[str, float]] = {}

    for mode, chunks in (("curriculum", ordered), ("uniform", uniform)):
        # FlyBrainLM (1 single progressive pass!)
        brain = FlyBrainLM(BrainConfig(vocab_size=256, scale=10.0, seed=seed))
        for ch in chunks:
            brain.reset_stream_state(clear_fast_gamma=True)
            brain.process_tokens(ch, learn=True)
        brain.reset_stream_state(clear_fast_gamma=True)
        b_s1 = _bpc(brain.process_tokens(s1_ev, learn=False)[0])
        brain.reset_stream_state(clear_fast_gamma=True)
        b_s4 = _bpc(brain.process_tokens(s4_ev, learn=False)[0])
        del brain
        _free_gpu()

        # NanoGPT (2 passes per stage chunk -> exact same total tokens in both modes!)
        gpt = NanoGPT(GPTConfig(vocab_size=256, block_size=256, n_layer=4, n_head=4, n_embd=256, seed=seed))
        for idx_c, ch in enumerate(chunks):
            gpt.train_stream_pass(ch, epochs=2, shuffle=True, seed=seed + idx_c)
        g_s1 = _bpc(gpt.eval_nll(s1_ev))
        g_s4 = _bpc(gpt.eval_nll(s4_ev))
        del gpt
        _free_gpu()

        res[f"brain_{mode}"] = {"stage1_bpc": b_s1, "stage4_bpc": b_s4}
        res[f"gpt_{mode}"] = {"stage1_bpc": g_s1, "stage4_bpc": g_s4}
        print(
            f"  [{mode:10s}] FlyBrainLM: S1={b_s1:.3f}, S4={b_s4:.3f} BPC | "
            f"NanoGPT: S1={g_s1:.3f}, S4={g_s4:.3f} BPC",
            flush=True,
        )

    return res


def run_ablation(seed: int = 42) -> dict[str, object]:
    """Exp 5: Scaling (1x -> 3x -> 10x MaleCNS) and biological mechanism ablations."""
    print("\n=== [5. Biological Scaling (1x -> 10x) & Mechanism Ablations (TinyShakespeare 1-pass)] ===", flush=True)
    tok = ByteTokenizer()
    ids = tok.encode(load_tinyshakespeare())
    split = int(0.9 * len(ids))
    train_ids, val_ids = ids[:split], ids[split:]

    configs: list[tuple[str, BrainConfig]] = [
        ("1x_fly_scale", BrainConfig(vocab_size=256, scale=1.0, seed=seed)),
        ("3x_fly_scale", BrainConfig(vocab_size=256, scale=3.0, seed=seed)),
        ("10x_full_brain", BrainConfig(vocab_size=256, scale=10.0, seed=seed)),
        ("10x_no_gamma", BrainConfig(vocab_size=256, scale=10.0, use_fast_gamma=False, seed=seed)),
        ("10x_no_consol", BrainConfig(vocab_size=256, scale=10.0, use_consolidation=False, seed=seed)),
        ("10x_no_reservoir", BrainConfig(vocab_size=256, scale=10.0, use_reservoir=False, seed=seed)),
        ("10x_no_cont_kc", BrainConfig(vocab_size=256, scale=10.0, use_continuous_kc=False, seed=seed)),
    ]

    rows: list[dict[str, object]] = []
    for name, cfg in configs:
        brain = FlyBrainLM(cfg)
        t0 = time.perf_counter()
        brain.process_tokens(train_ids, learn=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        brain.reset_stream_state(clear_fast_gamma=True)
        vf = _bpc(brain.process_tokens(val_ids, learn=False)[0])
        brain.reset_stream_state(clear_fast_gamma=True)
        vl = (
            _bpc(brain.process_tokens(val_ids, learn=True, fast_only=True)[0])
            if cfg.use_fast_gamma
            else vf
        )
        row = {
            "name": name,
            "neurons": brain.total_neurons,
            "synapses": brain.total_synapses,
            "time_s": dt,
            "val_bpc_frozen": vf,
            "val_bpc_live": vl,
        }
        rows.append(row)
        print(
            f"  {name:18s} | N={brain.total_neurons:>9,d} | syn={brain.total_synapses/1e6:6.1f}M | "
            f"t={dt:5.1f}s | frozen={vf:.3f} | live={vl:.3f} BPC",
            flush=True,
        )
        del brain
        _free_gpu()
    return {"rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=("all", *EXPERIMENTS), default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=str, default="/tmp/synth_brain_results.json")
    args = ap.parse_args()

    out: dict[str, object] = {}
    t0 = time.perf_counter()
    if args.exp in ("all", "efficiency"):
        out["efficiency"] = run_efficiency(seed=args.seed)
    if args.exp in ("all", "continual"):
        out["continual"] = run_continual(seed=args.seed)
    if args.exp in ("all", "oneshot"):
        out["oneshot"] = run_oneshot(seed=args.seed)
    if args.exp in ("all", "gcl"):
        out["gcl"] = run_gcl(seed=args.seed)
    if args.exp in ("all", "ablation"):
        out["ablation"] = run_ablation(seed=args.seed)

    out["total_elapsed_s"] = time.perf_counter() - t0
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved full benchmark report to {p} ({out['total_elapsed_s']:.1f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
