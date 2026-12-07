"""FlyBrainLM v3.5 Benchmark Suite: 40M Scaling + Compositional Arithmetic + All-Axes.

Evaluates 100% Zero-Backprop, Zero-KV-Cache, O(1)-Memory `FlyBrainLM v3.5` (Pre-LN 6L-768d
Selective-Write Multi-Tau e-prop + Conv4 + Dual Word-Boundary DeltaNet CA3 + Quantal int16 MB)
against saved `NanoGPT 26.0M`, `CorticoFly v2`, `FlyBrainLM v2`, and `FlyBrainLM v3`.

CLI:
    .venv/bin/python -m learn2fly.synth_brain.brain_v3_bench [--only-v35]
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
from learn2fly.synth_brain.brain_v3 import BrainV3Config, FlyBrainLMv3
from learn2fly.synth_brain.data import (
    ByteTokenizer,
    load_python_corpus,
    load_tinyshakespeare,
    load_tinystories,
    load_tinystories_fresh,
    make_multifact_oneshot_suite,
)

LAB_DIR = Path(__file__).resolve().parents[2] / "research"
BASELINES_PATH = LAB_DIR / "corticofly_baselines.json"
OUT_PATH = LAB_DIR / "flybrain_v3_results.json"


def _bpc(nll_nats: float) -> float:
    return float(nll_nats / math.log(2.0))


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_scaling_40m(seed: int = 42, *, only_v35: bool = False) -> dict[str, object]:
    """True 1-epoch 40M fresh-token scaling curve (2M -> 5M -> 10M -> 20M -> 40M)."""
    print("\n=== [1. True 1-Epoch 40M Fresh-Token Scaling Law (ZERO Backprop, ZERO KV Cache)] ===", flush=True)
    tok = ByteTokenizer()
    tr_txt, va_txt = load_tinystories_fresh(train_chars=40_050_000, val_chars=500_000)
    tr_ids = tok.encode(tr_txt)[:40_001_536]
    va_ids = tok.encode(va_txt)
    prompt = tok.encode("Once upon a time, there was a little girl named Lily. She loved to ")

    checkpoints = [2_007_040, 5_005_312, 10_002_432, 20_004_864, 40_001_536]
    ref = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))

    existing_models: dict[str, object] = {}
    if only_v35 and OUT_PATH.exists():
        existing_models = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("scaling_40m", {}).get("models", {})

    if only_v35:
        models_spec = [
            ("FlyBrainLM_v35_Full_25x", "v3", BrainV3Config(vocab_size=256, scale=25.0, use_int16=True, use_eprop_cortex=True, use_pk_semantic=True, use_deltanet_ca3=True, seed=seed)),
        ]
    else:
        models_spec = [
            ("FlyBrainLM_v2_25x", "v2", BrainConfig(vocab_size=256, scale=25.0, use_int16=True, use_dfa_cortex=False, seed=seed)),
            ("FlyBrainLM_v3_Fast_25x", "v3", BrainV3Config(vocab_size=256, scale=25.0, use_int16=True, use_eprop_cortex=False, use_pk_semantic=False, use_deltanet_ca3=False, seed=seed)),
            ("FlyBrainLM_v35_Full_25x", "v3", BrainV3Config(vocab_size=256, scale=25.0, use_int16=True, use_eprop_cortex=True, use_pk_semantic=True, use_deltanet_ca3=True, seed=seed)),
        ]

    results: dict[str, object] = {"checkpoints": checkpoints, "nanogpt_ref": ref["rows"], "models": dict(existing_models)}

    for label, kind, cfg in models_spec:
        print(f"\n  --- {label} ---", flush=True)
        model = FlyBrainLM(cfg) if kind == "v2" else FlyBrainLMv3(cfg)
        model.train_parallel_streams(tr_ids[:32 * 256], n_streams=32, chunk_per_stream=128)
        del model
        _free_gpu()

        model = FlyBrainLM(cfg) if kind == "v2" else FlyBrainLMv3(cfg)
        vram_gb = torch.cuda.memory_allocated() / 1e9
        rows: list[dict[str, float]] = []
        cum_time = 0.0
        prev_pos = 0

        for cp in checkpoints:
            seg = tr_ids[prev_pos:cp]
            prev_pos = cp
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.train_parallel_streams(seg, n_streams=32, chunk_per_stream=512 if kind == "v2" else 128)
            torch.cuda.synchronize()
            cum_time += time.perf_counter() - t0

            model.reset_stream_state(clear_fast_gamma=True)
            vf = _bpc(model.process_tokens(va_ids, learn=False)[0])
            model.reset_stream_state(clear_fast_gamma=True)
            vl = _bpc(model.process_tokens(va_ids, learn=True, fast_only=True)[0])

            row = {
                "tokens": float(cp),
                "time_s": float(cum_time),
                "tok_per_s": float(cp / max(cum_time, 1e-6)),
                "flops_g": float(model.active_flops_total / 1e9),
                "val_bpc_frozen": vf,
                "val_bpc_live": vl,
            }
            rows.append(row)
            print(
                f"    @{cp/1e6:5.2f}M | t={cum_time:5.1f}s ({row['tok_per_s']/1e3:5.0f}k tok/s) | "
                f"GF={row['flops_g']:9,.1f} | frozen={vf:.4f} | live={vl:.4f}",
                flush=True,
            )

        kp_cos = None
        if kind == "v3" and cfg.use_eprop_cortex:
            kp_cos = {
                "Bout": round(float(torch.nn.functional.cosine_similarity(model.kp_Bout.flatten(), model.kp_wout.T.flatten(), dim=0)), 4),
                "Bg_top": round(float(torch.nn.functional.cosine_similarity(model.kp_Bg[-1].flatten(), model.kp_wg[-1].T.flatten(), dim=0)), 4),
                "Bg0": round(float(torch.nn.functional.cosine_similarity(model.kp_Bg[0].flatten(), model.kp_wg[0].T.flatten(), dim=0)), 4),
            }
            print(f"    Kolen-Pollack reciprocal alignment (zero weight transport): {kp_cos}", flush=True)

        model.reset_stream_state(clear_fast_gamma=True)
        sample = tok.decode(model.generate(prompt, max_new_tokens=280, temperature=0.68, top_k=20, seed=1))
        print(f"    Sample: {sample.replace(chr(10), ' ')}", flush=True)

        results["models"][label] = {
            "neurons": model.total_neurons,
            "synapses": model.total_synapses,
            "vram_gb": round(vram_gb, 2),
            "kp_cos": kp_cos,
            "rows": rows,
            "sample": sample,
        }
        del model
        _free_gpu()

    return results


def run_multishot_v3(seed: int = 99) -> dict[str, object]:
    """Exp 2: 5 simultaneous unseen agents + 800-char distractor (verbatim & paraphrased, ZERO KV cache)."""
    print("\n=== [2. Multi-Entity & Paraphrased 1-Shot Recall (5 agents, 800-char gap, ZERO KV cache)] ===", flush=True)
    tok = ByteTokenizer()
    eps = make_multifact_oneshot_suite(n_episodes=8, facts_per_episode=5, distractor_chars=800, seed=seed)
    prior_ids = tok.encode(load_tinystories(max_chars=500_000))

    out: dict[str, dict[str, float]] = {}
    configs = [
        ("v3_Fast_CA3", BrainV3Config(scale=10.0, use_eprop_cortex=False, use_pk_semantic=False, use_deltanet_ca3=False, use_ca3_entity=True, lr_fast=8.5, gamma_fast=0.9997, gam_eval_gain=1.05, seed=seed)),
        ("v35_Full_CA3", BrainV3Config(scale=10.0, use_eprop_cortex=True, use_pk_semantic=True, use_deltanet_ca3=True, use_ca3_entity=True, lr_fast=8.5, gamma_fast=0.9997, gam_eval_gain=1.35, seed=seed)),
        ("v35_Full_noCA3", BrainV3Config(scale=10.0, use_eprop_cortex=True, use_pk_semantic=True, use_deltanet_ca3=True, use_ca3_entity=False, lr_fast=8.5, gamma_fast=0.9997, gam_eval_gain=1.35, seed=seed)),
    ]
    for label, cfg in configs:
        b = FlyBrainLMv3(cfg)
        b.train_parallel_streams(prior_ids, n_streams=16, chunk_per_stream=128)
        v_ok = p_ok = tot = 0
        for study, queries in eps:
            b.reset_stream_state(clear_fast_gamma=True)
            b.process_tokens(tok.encode(study), learn=True, fast_only=True)
            for qv, qp, tgt in queries:
                for is_p, q in ((0, qv), (1, qp)):
                    b.reset_stream_state(clear_fast_gamma=False)
                    q_ids = tok.encode(q); t_ids = tok.encode(tgt)
                    gen = b.generate(q_ids, max_new_tokens=len(t_ids), temperature=0.0, online_gamma=False)
                    pred = tok.decode(gen[len(q_ids):])
                    if is_p == 0:
                        v_ok += int(pred == tgt)
                    else:
                        p_ok += int(pred == tgt)
                tot += 1
        out[label] = {"verbatim_acc": v_ok / tot, "paraphrased_acc": p_ok / tot}
        print(f"  [{label:15s}] verbatim={v_ok:2d}/{tot} ({100*v_ok/tot:5.1f}%) | paraphrased={p_ok:2d}/{tot} ({100*p_ok/tot:5.1f}%)", flush=True)
        del b
        _free_gpu()
    return out


def run_arithmetic_oneshot_v35(seed: int = 99) -> dict[str, object]:
    """Exp 3: 1-Shot 2-Entity Retrieval + Compositional Arithmetic (a + b = c) past 900-char distractor (ZERO Backprop, ZERO KV!)."""
    print("\n=== [3. 1-Shot Retrieval + Compositional Arithmetic Past 900-Char Distractor (ZERO Backprop, ZERO KV)] ===", flush=True)
    tok = ByteTokenizer()
    rng = np.random.default_rng(seed)

    train_lines = []
    for _ in range(3000):
        a = int(rng.integers(1, 10)); b = int(rng.integers(1, 10))
        train_lines.append(f"Report: first={a}, second={b}, sum {a} + {b} = {a + b}.\n")
    arith_ids = tok.encode("".join(train_lines))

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
    episodes = []
    for i in range(30):
        n1 = names[(2 * i) % len(names)]; n2 = names[(2 * i + 1) % len(names)]
        a = int(rng.integers(1, 10)); b = int(rng.integers(1, 10))
        study = f"Inventory: agent {n1} carries {a} gems.\nInventory: agent {n2} carries {b} gems.\n{pad}\n"
        episodes.append((study, n1, n2, a, b))

    cfg = BrainV3Config(
        scale=10.0, use_eprop_cortex=True, use_pk_semantic=True, use_deltanet_ca3=True,
        use_ca3_entity=True, lr_fast=12.0, gamma_fast=0.9997, gam_eval_gain=1.35,
        kp_lr=2.5e-3, kp_dual_w=0.5, seed=seed,
    )
    brain = FlyBrainLMv3(cfg)
    t0 = time.perf_counter()
    # Train purely via ZERO-BACKPROP local Kolen-Pollack + MB (12 passes over 114k bytes ~ 1.37M tokens = ~4s!)
    for _ in range(12):
        brain.train_parallel_streams(arith_ids, n_streams=16, chunk_per_stream=128)
    torch.cuda.synchronize()
    dt_tr = time.perf_counter() - t0

    ret_ok = sum_ok = 0
    for study, n1, n2, a, b in episodes:
        brain.reset_stream_state(clear_fast_gamma=True)
        brain.process_tokens(tok.encode(study), learn=True, fast_only=True)
        brain.reset_stream_state(clear_fast_gamma=False)
        q1 = tok.encode(f"Inventory: agent {n1} carries ")
        p_a = tok.decode(brain.generate(q1, max_new_tokens=1, temperature=0.0, online_gamma=False)[len(q1):])
        brain.reset_stream_state(clear_fast_gamma=False)
        q2 = tok.encode(f"Inventory: agent {n2} carries ")
        p_b = tok.decode(brain.generate(q2, max_new_tokens=1, temperature=0.0, online_gamma=False)[len(q2):])
        if p_a == str(a) and p_b == str(b):
            ret_ok += 1
        brain.reset_stream_state(clear_fast_gamma=True)
        q_sum = tok.encode(f"Report: first={p_a}, second={p_b}, sum {p_a} + {p_b} = ")
        tgt_s = str(a + b)
        p_sum = tok.decode(brain.generate(q_sum, max_new_tokens=len(tgt_s), temperature=0.0, online_gamma=False)[len(q_sum):])
        if p_sum == tgt_s:
            sum_ok += 1

    print(
        f"  [FlyBrainLM v3.5 (ZERO BP)] train={dt_tr:.1f}s | both_entities={ret_ok}/30 ({100*ret_ok/30:.1f}%) | "
        f"end_to_end_sum={sum_ok}/30 ({100*sum_ok/30:.1f}%)  [Ref: CorticoFly v2=83.3%, NanoGPT=0.0%]",
        flush=True,
    )
    del brain
    _free_gpu()
    return {"train_s": round(dt_tr, 2), "retrieval_acc": ret_ok / 30.0, "compositional_sum_acc": sum_ok / 30.0, "ret_ok": ret_ok, "sum_ok": sum_ok, "total": 30}


def run_continual_v3(seed: int = 42) -> dict[str, object]:
    """Exp 4: 3-Domain Continual Life (TinyStories -> Shakespeare -> Python, ZERO replay, ZERO backprop)."""
    print("\n=== [4. 3-Domain Continual Life: TinyStories -> Shakespeare -> Python (ZERO Replay, ZERO Backprop)] ===", flush=True)
    tok = ByteTokenizer()
    ts_tr, ts_va = load_tinystories_fresh(train_chars=10_500_000, val_chars=250_000)
    ts_tr_ids, ts_va_ids = tok.encode(ts_tr)[:10_002_432], tok.encode(ts_va)
    sh_ids = tok.encode(load_tinyshakespeare())
    py_ids = tok.encode(load_python_corpus(max_chars=900_000))
    sh_tr, sh_va = sh_ids[:int(0.9 * len(sh_ids))], sh_ids[int(0.9 * len(sh_ids)):]
    py_tr, py_va = py_ids[:int(0.88 * len(py_ids))], py_ids[int(0.88 * len(py_ids)):]

    cfg = BrainV3Config(scale=25.0, use_eprop_cortex=True, use_pk_semantic=True, use_deltanet_ca3=True, seed=seed)
    b = FlyBrainLMv3(cfg)
    b.train_parallel_streams(ts_tr_ids, n_streams=32, chunk_per_stream=128)

    b.reset_stream_state(clear_fast_gamma=True); ts_b_f = _bpc(b.process_tokens(ts_va_ids, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True); ts_b_l = _bpc(b.process_tokens(ts_va_ids, learn=True, fast_only=True)[0])
    b.reset_stream_state(clear_fast_gamma=True); sh_b = _bpc(b.process_tokens(sh_va, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True); py_b = _bpc(b.process_tokens(py_va, learn=False)[0])

    b.cfg = BrainV3Config(**{**cfg.__dict__, "kp_lr": 0.0, "kp_emb_lr": 0.0, "gate_lr": 0.0})
    b.train_parallel_streams(sh_tr, n_streams=16, chunk_per_stream=128)
    b.train_parallel_streams(py_tr, n_streams=16, chunk_per_stream=128)

    b.reset_stream_state(clear_fast_gamma=True); ts_a_f = _bpc(b.process_tokens(ts_va_ids, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True); ts_a_l = _bpc(b.process_tokens(ts_va_ids, learn=True, fast_only=True)[0])
    b.reset_stream_state(clear_fast_gamma=True); sh_a_f = _bpc(b.process_tokens(sh_va, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True); sh_a_l = _bpc(b.process_tokens(sh_va, learn=True, fast_only=True)[0])
    b.reset_stream_state(clear_fast_gamma=True); py_a_f = _bpc(b.process_tokens(py_va, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True); py_a_l = _bpc(b.process_tokens(py_va, learn=True, fast_only=True)[0])

    res = {
        "ts_before_frozen": ts_b_f, "ts_before_live": ts_b_l,
        "ts_after_frozen": ts_a_f, "ts_after_live": ts_a_l,
        "ts_forgetting_frozen": ts_a_f - ts_b_f, "ts_forgetting_live": ts_a_l - ts_b_l,
        "sh_before": sh_b, "sh_after_frozen": sh_a_f, "sh_after_live": sh_a_l,
        "py_before": py_b, "py_after_frozen": py_a_f, "py_after_live": py_a_l,
    }
    print(
        f"  TinyStories: {ts_b_f:.3f}->{ts_a_f:.3f} (Forgetting={ts_a_f - ts_b_f:+.3f} froz, {ts_a_l - ts_b_l:+.3f} live) | "
        f"Shakes: {sh_b:.3f}->{sh_a_f:.3f} (live={sh_a_l:.3f}) | "
        f"Python: {py_b:.3f}->{py_a_f:.3f} (live={py_a_l:.3f})",
        flush=True,
    )
    del b
    _free_gpu()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-v35", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = {
        "scaling_40m": run_scaling_40m(seed=42, only_v35=args.only_v35),
        "multishot": run_multishot_v3(seed=99),
        "arithmetic_oneshot": run_arithmetic_oneshot_v35(seed=99),
        "continual": run_continual_v3(seed=42),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved FlyBrainLM v3.5 benchmark results to {OUT_PATH} ({out['elapsed_s']}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
