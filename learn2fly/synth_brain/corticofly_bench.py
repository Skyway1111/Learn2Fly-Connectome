"""CorticoFly Head-to-Head Benchmark Suite (Complementary Learning Systems 2.0).

Tests four ambitious hypotheses on live RTX 5080 silicon:
  1. `efficiency` : 3.3M CorticoFly (4L-256d, block=128 + 1.2B sparse int16 Product-FlyHash MB)
                    vs 3.3M Cortex-only vs 8x-larger 25.8M dense NanoGPT (8L-512d) on TinyStories.
  2. `continual`  : 3-domain continual life (TinyStories -> Shakespeare -> Python, ZERO replay):
                    CorticoFly (frozen awake Neocortex + plastic MB) vs 25.8M NanoGPT.
  3. `reason`     : Multi-entity paraphrased 1-shot recall + end-to-end 2-entity 1-shot retrieval
                    composed with Neocortical arithmetic past a 900-char distractor (ZERO KV cache).
  4. `transplant` : Plato's Key cross-brain memory transplantation (Hazy Research 2026): mount
                    Brain A's pure-semantic Product-FlyHash Mushroom Body onto independently
                    trained Brain B via closed-form orthogonal Procrustes rotation R (zero training!).

CLI:
    python -m learn2fly.synth_brain.corticofly_bench [--exp all|efficiency|continual|reason|transplant]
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

from learn2fly.synth_brain.corticofly import CorticoFly, CorticoFlyConfig
from learn2fly.synth_brain.data import (
    ByteTokenizer,
    load_python_corpus,
    load_tinyshakespeare,
    load_tinystories,
    make_multifact_oneshot_suite,
)
from learn2fly.synth_brain.gpt_baseline import GPTConfig, NanoGPT

EXPERIMENTS = ("efficiency", "continual", "reason", "transplant")


def _bpc(nll_nats: float) -> float:
    return float(nll_nats / math.log(2.0))


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_efficiency_and_continual(
    max_chars: int = 10_500_000, seed: int = 42
) -> dict[str, object]:
    """Exps 1 & 2: 3.3M CorticoFly vs 25.8M NanoGPT on TinyStories + 3-domain continual life."""
    print(
        f"\n=== [1. Efficiency: 3.3M CorticoFly vs 25.8M NanoGPT on TinyStories ({max_chars / 1e6:.1f} MB)] ===",
        flush=True,
    )
    tok = ByteTokenizer()
    ts_ids = tok.encode(load_tinystories(max_chars=max_chars))
    sh_ids = tok.encode(load_tinyshakespeare())
    py_ids = tok.encode(load_python_corpus(max_chars=900_000))

    ts_tr, ts_va = ts_ids[:-250_000], ts_ids[-250_000:]
    sh_tr, sh_va = sh_ids[: int(0.9 * len(sh_ids))], sh_ids[int(0.9 * len(sh_ids)) :]
    py_tr, py_va = py_ids[: int(0.88 * len(py_ids))], py_ids[int(0.88 * len(py_ids)) :]
    prompt = tok.encode("Once upon a time, there was a little girl named Lily. She loved to ")

    # --- A. CorticoFly (3.3M Neocortex + 1.19B int16 Product-FlyHash & Claw Mushroom Body) ---
    cf_cfg = CorticoFlyConfig(vocab_size=256, block_size=128, claw_scale=10.0, seed=seed)
    cf = CorticoFly(cf_cfg)
    vram_cf = torch.cuda.memory_allocated() / 1e9
    print(
        f"  CorticoFly: cortex={cf.cortex_params / 1e6:.2f}M dense | MB={cf.n_kc:,} KCs "
        f"({cf.mb_synapses / 1e9:.2f}B int16 syn) | VRAM={vram_cf:.2f} GB",
        flush=True,
    )

    # Phase 1: Fast compact Neocortex pretraining (2 epochs on TinyStories)
    t0 = time.perf_counter()
    cf.train_cortex(ts_tr, epochs=2, shuffle=True, seed=seed)
    torch.cuda.synchronize()
    t_ctx = time.perf_counter() - t0
    bpc_ctx_only = _bpc(cf.eval_or_adapt(ts_va, cortex_only=True))
    flops_ctx_g = cf.flops_total / 1e9
    print(
        f"  [CorticoFly Cortex-only 3.3M] t={t_ctx:5.1f}s | GFLOPs={flops_ctx_g:8.1f} | "
        f"TinyStories val_bpc={bpc_ctx_only:.3f}",
        flush=True,
    )

    # Phase 2: Awake 1-pass sparse Mushroom Body learning (Neocortex frozen!)
    t1 = time.perf_counter()
    cf.awake_stream_parallel(ts_tr, n_streams=32, chunk_per_stream=512, learn=True)
    torch.cuda.synchronize()
    t_mb = time.perf_counter() - t1
    cf.reset_stream_state(clear_fast_gamma=True)
    bpc_cf_froz = _bpc(cf.eval_or_adapt(ts_va, learn=False))
    cf.reset_stream_state(clear_fast_gamma=True)
    bpc_cf_live = _bpc(cf.eval_or_adapt(ts_va, learn=True, fast_only=True))
    flops_cf_g = cf.flops_total / 1e9
    print(
        f"  [CorticoFly +2.4B MB  (1p) ] t={t_ctx + t_mb:5.1f}s (MB {t_mb:.1f}s) | "
        f"GFLOPs={flops_cf_g:8.1f} | frozen={bpc_cf_froz:.3f}, live(+gamma)={bpc_cf_live:.3f} BPC",
        flush=True,
    )
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_sample = tok.decode(cf.generate(prompt, max_new_tokens=280, temperature=0.68, top_k=20, seed=1))

    # --- Exp 2A: CorticoFly 3-Domain Continual Life (TinyStories -> Shakespeare -> Python) ---
    print("\n=== [2. 3-Domain Continual Life: TinyStories -> Shakespeare -> Python (ZERO Replay)] ===", flush=True)
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_sh_before = _bpc(cf.eval_or_adapt(sh_va, learn=False))
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_py_before = _bpc(cf.eval_or_adapt(py_va, learn=False))

    # Awake online learning on Shakespeare (Domain B) then Python (Domain C) — Neocortex stays 100% FROZEN!
    cf.awake_stream_parallel(sh_tr, n_streams=16, chunk_per_stream=512, learn=True)
    cf.awake_stream_parallel(py_tr, n_streams=16, chunk_per_stream=512, learn=True)

    cf.reset_stream_state(clear_fast_gamma=True)
    cf_ts_after_f = _bpc(cf.eval_or_adapt(ts_va, learn=False))
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_ts_after_l = _bpc(cf.eval_or_adapt(ts_va, learn=True, fast_only=True))
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_sh_after_f = _bpc(cf.eval_or_adapt(sh_va, learn=False))
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_sh_after_l = _bpc(cf.eval_or_adapt(sh_va, learn=True, fast_only=True))
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_py_after_f = _bpc(cf.eval_or_adapt(py_va, learn=False))
    cf.reset_stream_state(clear_fast_gamma=True)
    cf_py_after_l = _bpc(cf.eval_or_adapt(py_va, learn=True, fast_only=True))
    print(
        f"  [CorticoFly 3.3M+MB] TinyStories: {bpc_cf_froz:.3f} -> {cf_ts_after_f:.3f} "
        f"(Forgetting={cf_ts_after_f - bpc_cf_froz:+.3f}, live={cf_ts_after_l:.3f}) | "
        f"Shakes: {cf_sh_before:.3f} -> {cf_sh_after_f:.3f} (live={cf_sh_after_l:.3f}) | "
        f"Python: {cf_py_before:.3f} -> {cf_py_after_f:.3f} (live={cf_py_after_l:.3f})",
        flush=True,
    )
    cf_params = cf.cortex_params
    cf_syn = cf.mb_synapses
    del cf
    _free_gpu()

    # --- B. 8x-Larger 25.8M Dense NanoGPT Baseline (8L-512d, block_size=256) ---
    g_cfg = GPTConfig(
        vocab_size=256,
        block_size=256,
        n_layer=8,
        n_head=8,
        n_embd=512,
        batch_size=32,
        lr=8.0e-4,
        seed=seed,
    )
    gpt = NanoGPT(g_cfg)
    gpt.eval_nll(ts_va[:4096])
    torch.cuda.synchronize()
    gpt_rows: list[dict[str, float]] = []
    t_gpt = 0.0
    for ep in (1, 2):
        t0 = time.perf_counter()
        gpt.train_stream_pass(ts_tr, epochs=1, shuffle=(ep > 1), seed=seed + ep)
        torch.cuda.synchronize()
        t_gpt += time.perf_counter() - t0
        vb = _bpc(gpt.eval_nll(ts_va))
        gpt_rows.append(
            {
                "epoch": float(ep),
                "time_s": t_gpt,
                "flops_g": gpt.flops_total / 1e9,
                "val_bpc": vb,
            }
        )
        print(
            f"  [NanoGPT {gpt.n_params / 1e6:4.1f}M ep {ep}] t={t_gpt:5.1f}s | "
            f"dense={gpt.flops_total / 1e9:9.1f} GFLOPs | TinyStories val_bpc={vb:.3f}",
            flush=True,
        )
    gpt_sample = tok.decode(gpt.generate(prompt, max_new_tokens=280, temperature=0.68, top_k=20, seed=1))

    # --- Exp 2B: NanoGPT 25.8M 3-Domain Continual Life (zero replay) ---
    g_ts_before = gpt_rows[-1]["val_bpc"]
    g_sh_before = _bpc(gpt.eval_nll(sh_va))
    g_py_before = _bpc(gpt.eval_nll(py_va))
    gpt.train_stream_pass(sh_tr, epochs=2, shuffle=True, seed=seed + 10)
    gpt.train_stream_pass(py_tr, epochs=2, shuffle=True, seed=seed + 20)
    g_ts_after = _bpc(gpt.eval_nll(ts_va))
    g_sh_after = _bpc(gpt.eval_nll(sh_va))
    g_py_after = _bpc(gpt.eval_nll(py_va))
    print(
        f"  [NanoGPT  {gpt.n_params / 1e6:4.1f}M   ] TinyStories: {g_ts_before:.3f} -> {g_ts_after:.3f} "
        f"(Forgetting={g_ts_after - g_ts_before:+.3f}!) | "
        f"Shakes: {g_sh_before:.3f} -> {g_sh_after:.3f} | "
        f"Python: {g_py_before:.3f} -> {g_py_after:.3f}",
        flush=True,
    )
    gpt_params = gpt.n_params
    del gpt
    _free_gpu()

    print("\n  --- CorticoFly (3.3M Neocortex + 1.2B Sparse MB) TinyStories sample ---")
    print("  " + cf_sample.replace("\n", "\n  "))
    print(f"\n  --- NanoGPT {gpt_params / 1e6:.1f}M (8x larger dense, 2 passes) TinyStories sample ---")
    print("  " + gpt_sample.replace("\n", "\n  "))

    return {
        "efficiency": {
            "cf_cortex_params": cf_params,
            "cf_mb_synapses": cf_syn,
            "cf_cortex_only_bpc": bpc_ctx_only,
            "cf_cortex_time_s": t_ctx,
            "cf_cortex_flops_g": flops_ctx_g,
            "cf_full_frozen_bpc": bpc_cf_froz,
            "cf_full_live_bpc": bpc_cf_live,
            "cf_total_time_s": t_ctx + t_mb,
            "cf_total_flops_g": flops_cf_g,
            "gpt_params": gpt_params,
            "gpt_rows": gpt_rows,
            "cf_sample": cf_sample,
            "gpt_sample": gpt_sample,
        },
        "continual": {
            "cf": {
                "ts_before": bpc_cf_froz,
                "ts_after_frozen": cf_ts_after_f,
                "ts_after_live": cf_ts_after_l,
                "ts_forgetting": cf_ts_after_f - bpc_cf_froz,
                "sh_before": cf_sh_before,
                "sh_after_frozen": cf_sh_after_f,
                "sh_after_live": cf_sh_after_l,
                "py_before": cf_py_before,
                "py_after_frozen": cf_py_after_f,
                "py_after_live": cf_py_after_l,
            },
            "gpt": {
                "ts_before": g_ts_before,
                "ts_after": g_ts_after,
                "ts_forgetting": g_ts_after - g_ts_before,
                "sh_before": g_sh_before,
                "sh_after": g_sh_after,
                "py_before": g_py_before,
                "py_after": g_py_after,
            },
        },
    }


def run_reasoning_oneshot(seed: int = 99) -> dict[str, object]:
    """Exp 3: Multi-entity 1-shot + compositional 2-entity arithmetic past 900-char distractor."""
    print(
        "\n=== [3. 1-Shot Retrieval + Compositional Reasoning Past 900-Char Distractor (ZERO KV Cache)] ===",
        flush=True,
    )
    tok = ByteTokenizer()
    rng = np.random.default_rng(seed)

    # Generate small arithmetic + report-format curriculum for BOTH Neocortex and NanoGPT
    train_lines: list[str] = []
    for _ in range(3000):
        a = int(rng.integers(1, 10))
        b = int(rng.integers(1, 10))
        train_lines.append(f"Report: first={a}, second={b}, sum {a} + {b} = {a + b}.\n")
    arith_ids = tok.encode("".join(train_lines))

    # Build 30 unseen 2-entity 1-shot + arithmetic reasoning episodes
    names = [
        "Zorath", "Kaelen", "Vexira", "Mordai", "Lyrion", "Telsin", "Qorvax", "Syrith",
        "Braxon", "Nymira", "Drelik", "Faelor", "Calyx", "Orrin", "Prynn", "Vaelis",
        "Xylar", "Ysora", "Haldor", "Jevik", "Kovra", "Lumen", "Myrra", "Noxis",
        "Orvex", "Pylar", "Quell", "Riven", "Solen", "Tavor", "Ulric", "Vesper",
    ]
    filler = (
        "The wind crossed the stone courtyard while lamps flickered along the quiet road. "
        "Travelers traded news of harvest wagons, copper lanterns, and ships at anchor. "
    )
    pad = (filler * 8)[:900]
    episodes: list[tuple[str, str, str, int, int]] = []
    for i in range(30):
        n1 = names[(2 * i) % len(names)]
        n2 = names[(2 * i + 1) % len(names)]
        a = int(rng.integers(1, 10))
        b = int(rng.integers(1, 10))
        study = (
            f"Inventory: agent {n1} carries {a} gems.\n"
            f"Inventory: agent {n2} carries {b} gems.\n"
            f"{pad}\n"
        )
        episodes.append((study, n1, n2, a, b))

    # --- A. CorticoFly (Neocortex learns arithmetic; Mushroom Body holds 1-shot gems across 900 chars!) ---
    cf = CorticoFly(
        CorticoFlyConfig(
            vocab_size=256,
            block_size=128,
            claw_scale=10.0,
            lr_fast=14.0,
            gamma_fast=0.9997,
            seed=seed,
        )
    )
    cf.train_cortex(arith_ids, epochs=25, shuffle=True, seed=seed)

    # 3A: 5-agent multi-entity 1-shot suite
    ms_eps = make_multifact_oneshot_suite(n_episodes=8, facts_per_episode=5, distractor_chars=800, seed=seed)
    cf_v = cf_p = ms_tot = 0
    for study, queries in ms_eps:
        cf.reset_stream_state(clear_fast_gamma=True)
        cf.eval_or_adapt(tok.encode(study), learn=True, fast_only=True)
        for qv, qp, tgt in queries:
            for is_p, q in ((0, qv), (1, qp)):
                cf.reset_stream_state(clear_fast_gamma=False)
                q_ids = tok.encode(q)
                gen = cf.generate(q_ids, max_new_tokens=len(tgt), temperature=0.0, online_gamma=False)
                pred = tok.decode(gen[len(q_ids) :])
                if is_p == 0:
                    cf_v += int(pred == tgt)
                else:
                    cf_p += int(pred == tgt)
            ms_tot += 1

    # 3B: Compositional retrieval (gamma) -> Neocortical arithmetic (a + b = c)!
    cf_ret_ok = 0
    cf_sum_ok = 0
    for study, n1, n2, a, b in episodes:
        cf.reset_stream_state(clear_fast_gamma=True)
        cf.eval_or_adapt(tok.encode(study), learn=True, fast_only=True)
        # Retrieve a for n1, retrieve b for n2 from O(1) gamma memory
        cf.reset_stream_state(clear_fast_gamma=False)
        q1 = tok.encode(f"Inventory: agent {n1} carries ")
        p_a = tok.decode(cf.generate(q1, max_new_tokens=1, temperature=0.0, online_gamma=False)[len(q1) :])
        cf.reset_stream_state(clear_fast_gamma=False)
        q2 = tok.encode(f"Inventory: agent {n2} carries ")
        p_b = tok.decode(cf.generate(q2, max_new_tokens=1, temperature=0.0, online_gamma=False)[len(q2) :])
        if p_a == str(a) and p_b == str(b):
            cf_ret_ok += 1
        # Feed retrieved values into Neocortex to compute exact sum (gamma cleared so pure Neocortical reasoning!)
        cf.reset_stream_state(clear_fast_gamma=True)
        q_sum = tok.encode(f"Report: first={p_a}, second={p_b}, sum {p_a} + {p_b} = ")
        tgt_s = str(a + b)
        p_sum = tok.decode(
            cf.generate(q_sum, max_new_tokens=len(tgt_s), temperature=0.0, online_gamma=False)[len(q_sum) :]
        )
        if p_sum == tgt_s:
            cf_sum_ok += 1
    del cf
    _free_gpu()

    # --- B. NanoGPT baseline (block_size=256, trained identically on arithmetic) ---
    gpt = NanoGPT(GPTConfig(vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, seed=seed))
    gpt.train_stream_pass(arith_ids, epochs=25, shuffle=True, seed=seed)
    g_ret_ok = 0
    g_sum_ok = 0
    for study, n1, n2, a, b in episodes:
        q1 = tok.encode(study + f"Inventory: agent {n1} carries ")
        p_a = tok.decode(gpt.generate(q1, max_new_tokens=1, temperature=0.0)[len(q1) :])
        q2 = tok.encode(study + f"Inventory: agent {n2} carries ")
        p_b = tok.decode(gpt.generate(q2, max_new_tokens=1, temperature=0.0)[len(q2) :])
        if p_a == str(a) and p_b == str(b):
            g_ret_ok += 1
        q_sum = tok.encode(f"Report: first={p_a}, second={p_b}, sum {p_a} + {p_b} = ")
        tgt_s = str(a + b)
        p_sum = tok.decode(gpt.generate(q_sum, max_new_tokens=len(tgt_s), temperature=0.0)[len(q_sum) :])
        if p_sum == tgt_s:
            g_sum_ok += 1
    del gpt
    _free_gpu()

    print(
        f"  [3A. Multi-Entity 5-Agent] CorticoFly: verbatim={cf_v}/{ms_tot} ({100 * cf_v / ms_tot:.1f}%), "
        f"paraphrased={cf_p}/{ms_tot} ({100 * cf_p / ms_tot:.1f}%)",
        flush=True,
    )
    print(
        f"  [3B. 1-Shot + Arithmetic ] CorticoFly: retrieve_both={cf_ret_ok}/30 ({100 * cf_ret_ok / 30:.1f}%), "
        f"exact_sum={cf_sum_ok}/30 ({100 * cf_sum_ok / 30:.1f}%)",
        flush=True,
    )
    print(
        f"  [3B. 1-Shot + Arithmetic ] NanoGPT   : retrieve_both={g_ret_ok}/30 ({100 * g_ret_ok / 30:.1f}%), "
        f"exact_sum={g_sum_ok}/30 ({100 * g_sum_ok / 30:.1f}%)",
        flush=True,
    )
    return {
        "multientity_verbatim_acc": cf_v / ms_tot,
        "multientity_paraphrased_acc": cf_p / ms_tot,
        "cf_retrieve_acc": cf_ret_ok / 30.0,
        "cf_end_to_end_sum_acc": cf_sum_ok / 30.0,
        "gpt_retrieve_acc": g_ret_ok / 30.0,
        "gpt_end_to_end_sum_acc": g_sum_ok / 30.0,
    }


def run_platos_key_transplant(seed: int = 42) -> dict[str, object]:
    """Exp 4: Plato's Key cross-brain semantic Mushroom Body transplant via Procrustes rotation R!"""
    print(
        "\n=== [4. Plato's Key Cross-Brain Memory Transplant (Pure Semantic Product-FlyHash, ZERO Training!)] ===",
        flush=True,
    )
    tok = ByteTokenizer()
    ts_ids = tok.encode(load_tinystories(max_chars=4_000_000))
    sh_ids = tok.encode(load_tinyshakespeare())
    sh_tr, sh_va = sh_ids[: int(0.9 * len(sh_ids))], sh_ids[int(0.9 * len(sh_ids)) :]
    align_ids = ts_ids[-24_576:]  # shared TinyStories alignment tokens (never includes Shakespeare!)

    # Pure semantic Product-FlyHash MB ONLY (`use_claw_banks=False` -> 100% driven by `h_mid`!)
    cfg_a = CorticoFlyConfig(
        vocab_size=256,
        block_size=128,
        n_fly_coarse=16,
        n_fly_med=16,
        n_fly_sharp=16,
        lr_slow=1.8,
        seed=seed,
    )
    cfg_b = CorticoFlyConfig(
        vocab_size=256,
        block_size=128,
        n_fly_coarse=16,
        n_fly_med=16,
        n_fly_sharp=16,
        lr_slow=1.8,
        seed=seed + 999,
    )
    brain_a = CorticoFly(cfg_a, use_claw_banks=False)
    brain_b = CorticoFly(cfg_b, use_claw_banks=False)

    # Train two completely independent Neocortices (different random seeds & data shuffles) on TinyStories
    brain_a.train_cortex(ts_ids[:-24_576], epochs=2, shuffle=True, seed=seed)
    brain_b.train_cortex(ts_ids[:-24_576], epochs=2, shuffle=True, seed=seed + 999)

    b_alone_sh = _bpc(brain_b.eval_or_adapt(sh_va, cortex_only=True))
    a_alone_sh = _bpc(brain_a.eval_or_adapt(sh_va, cortex_only=True))

    # Only Brain A reads Shakespeare into its pure-semantic Product-FlyHash Mushroom Body!
    brain_a.awake_stream_parallel(sh_tr, n_streams=16, chunk_per_stream=512, learn=True)
    brain_a.reset_stream_state(clear_fast_gamma=True)
    a_with_mb_sh = _bpc(brain_a.eval_or_adapt(sh_va, learn=False))

    # Control: transplant Brain A's MB onto Brain B WITHOUT Procrustes rotation
    CorticoFly.transplant_mushroom_body(brain_a, brain_b, align_ids, use_rotation=False)
    brain_b.reset_stream_state(clear_fast_gamma=True)
    b_unrot_sh = _bpc(brain_b.eval_or_adapt(sh_va, learn=False))

    # Plato's Key: transplant Brain A's MB onto Brain B WITH closed-form Procrustes rotation R!
    align_stats = CorticoFly.transplant_mushroom_body(brain_a, brain_b, align_ids, use_rotation=True)
    brain_b.reset_stream_state(clear_fast_gamma=True)
    b_rot_sh = _bpc(brain_b.eval_or_adapt(sh_va, learn=False))

    donor_gain = a_alone_sh - a_with_mb_sh
    transfer_gain = b_alone_sh - b_rot_sh
    retention_pct = 100.0 * transfer_gain / max(donor_gain, 1e-6)
    print(
        f"  Procrustes h_mid alignment: cos_before={align_stats['cos_before']:+.3f} -> "
        f"cos_after={align_stats['cos_after']:+.3f}",
        flush=True,
    )
    print(
        f"  Brain A (donor)     Shakespeare BPC: cortex_only={a_alone_sh:.3f} -> +own_MB={a_with_mb_sh:.3f} "
        f"(gain={donor_gain:+.3f} BPC)",
        flush=True,
    )
    print(
        f"  Brain B (recipient) Shakespeare BPC: cortex_only={b_alone_sh:.3f} | "
        f"+unrotated_MB={b_unrot_sh:.3f} | +Procrustes_MB={b_rot_sh:.3f} "
        f"(transfer={transfer_gain:+.3f} BPC, {retention_pct:.1f}% of donor gain!)",
        flush=True,
    )
    del brain_a, brain_b
    _free_gpu()
    return {
        **align_stats,
        "a_alone_bpc": a_alone_sh,
        "a_with_mb_bpc": a_with_mb_sh,
        "b_alone_bpc": b_alone_sh,
        "b_unrotated_mb_bpc": b_unrot_sh,
        "b_procrustes_mb_bpc": b_rot_sh,
        "donor_gain_bpc": donor_gain,
        "transfer_gain_bpc": transfer_gain,
        "retention_pct": retention_pct,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=("all", *EXPERIMENTS), default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=str, default="/tmp/corticofly_results.json")
    args = ap.parse_args()

    out: dict[str, object] = {}
    t0 = time.perf_counter()
    if args.exp in ("all", "efficiency", "continual"):
        ec = run_efficiency_and_continual(seed=args.seed)
        out.update(ec)
    if args.exp in ("all", "reason"):
        out["reason"] = run_reasoning_oneshot(seed=args.seed + 57)
    if args.exp in ("all", "transplant"):
        out["transplant"] = run_platos_key_transplant(seed=args.seed)

    out["total_elapsed_s"] = time.perf_counter() - t0
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved CorticoFly benchmark report to {p} ({out['total_elapsed_s']:.1f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
