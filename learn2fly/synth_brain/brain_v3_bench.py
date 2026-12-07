"""FlyBrainLM v3 Benchmark Suite: 40M Fresh-Token Scaling Law + All-Axes Verification.

Evaluates 100% Zero-Backprop, Zero-KV-Cache, O(1)-Memory `FlyBrainLM v3` against:
  - `FlyBrainLM v2` (previous pure brain)
  - Saved permanent `NanoGPT 26.0M` cosine baseline (`research/corticofly_baselines.json`)
  - Saved `CorticoFly v2` backprop Transformer hybrid (`research/corticofly_scaling_40m.json`)

CLI:
    .venv/bin/python -m learn2fly.synth_brain.brain_v3_bench
"""

from __future__ import annotations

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


def run_scaling_40m(seed: int = 42) -> dict[str, object]:
    """True 1-epoch 40M fresh-token scaling curve (2M -> 5M -> 10M -> 20M -> 40M)."""
    print("\n=== [1. True 1-Epoch 40M Fresh-Token Scaling Law (ZERO Backprop, ZERO KV Cache)] ===", flush=True)
    tok = ByteTokenizer()
    tr_txt, va_txt = load_tinystories_fresh(train_chars=40_050_000, val_chars=500_000)
    tr_ids = tok.encode(tr_txt)[:40_001_536]
    va_ids = tok.encode(va_txt)
    prompt = tok.encode("Once upon a time, there was a little girl named Lily. She loved to ")

    checkpoints = [2_007_040, 5_005_312, 10_002_432, 20_004_864, 40_001_536]

    ref = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    print("  Saved Permanent NanoGPT 26.0M Cosine Reference (Backprop + Flash Attention + KV):")
    for r in ref["rows"]:
        print(f"    @{r['tokens']/1e6:5.2f}M | t={r['time_s']:5.1f}s | GF={r['flops_g']:9,.0f} | val_bpc={r['val_bpc']:.4f}", flush=True)

    models_spec = [
        ("FlyBrainLM_v2_25x", "v2", BrainConfig(vocab_size=256, scale=25.0, use_int16=True, use_dfa_cortex=False, seed=seed)),
        ("FlyBrainLM_v3_Fast_25x", "v3", BrainV3Config(vocab_size=256, scale=25.0, use_int16=True, use_eprop_cortex=False, use_pk_semantic=False, seed=seed)),
        ("FlyBrainLM_v3_Full_25x", "v3", BrainV3Config(vocab_size=256, scale=25.0, use_int16=True, use_eprop_cortex=True, use_pk_semantic=True, use_mb_to_cortex=False, seed=seed)),
    ]

    results: dict[str, object] = {"checkpoints": checkpoints, "nanogpt_ref": ref["rows"], "models": {}}

    for label, kind, cfg in models_spec:
        print(f"\n  --- {label} ---", flush=True)
        model = FlyBrainLM(cfg) if kind == "v2" else FlyBrainLMv3(cfg)
        # Clean JIT warmup
        if kind == "v2":
            model.train_parallel_streams(tr_ids[:32 * 256], n_streams=32, chunk_per_stream=128)
        else:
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
            if kind == "v2":
                model.train_parallel_streams(seg, n_streams=32, chunk_per_stream=512)
            else:
                model.train_parallel_streams(seg, n_streams=32, chunk_per_stream=128)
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
                "Bg3": round(float(torch.nn.functional.cosine_similarity(model.kp_Bg[3].flatten(), model.kp_wg[3].T.flatten(), dim=0)), 4),
                "Bg0": round(float(torch.nn.functional.cosine_similarity(model.kp_Bg[0].flatten(), model.kp_wg[0].T.flatten(), dim=0)), 4),
            }
            print(f"    Kolen-Pollack reciprocal alignment (zero weight transport): {kp_cos}", flush=True)

        model.reset_stream_state(clear_fast_gamma=True)
        sample = tok.decode(model.generate(prompt, max_new_tokens=260, temperature=0.68, top_k=20, seed=1))
        print(f"    Sample: {sample[:220].replace(chr(10), ' ')}...", flush=True)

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
        ("v3_Fast_CA3", BrainV3Config(scale=10.0, use_eprop_cortex=False, use_pk_semantic=False, use_ca3_entity=True, lr_fast=8.5, gamma_fast=0.9997, gam_eval_gain=1.05, seed=seed)),
        ("v3_Full_CA3", BrainV3Config(scale=10.0, use_eprop_cortex=True, use_pk_semantic=True, use_ca3_entity=True, lr_fast=8.5, gamma_fast=0.9997, gam_eval_gain=1.35, seed=seed)),
        ("v3_Full_noCA3", BrainV3Config(scale=10.0, use_eprop_cortex=True, use_pk_semantic=True, use_ca3_entity=False, lr_fast=8.5, gamma_fast=0.9997, gam_eval_gain=1.35, seed=seed)),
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
                    q_ids = tok.encode(q)
                    t_ids = tok.encode(tgt)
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


def run_continual_v3(seed: int = 42) -> dict[str, object]:
    """Exp 3: 3-Domain Continual Life (TinyStories -> Shakespeare -> Python, ZERO replay, ZERO backprop)."""
    print("\n=== [3. 3-Domain Continual Life: TinyStories -> Shakespeare -> Python (ZERO Replay, ZERO Backprop)] ===", flush=True)
    tok = ByteTokenizer()
    ts_tr, ts_va = load_tinystories_fresh(train_chars=10_500_000, val_chars=250_000)
    ts_tr_ids, ts_va_ids = tok.encode(ts_tr)[:10_002_432], tok.encode(ts_va)
    sh_ids = tok.encode(load_tinyshakespeare())
    py_ids = tok.encode(load_python_corpus(max_chars=900_000))
    sh_tr, sh_va = sh_ids[:int(0.9 * len(sh_ids))], sh_ids[int(0.9 * len(sh_ids)):]
    py_tr, py_va = py_ids[:int(0.88 * len(py_ids))], py_ids[int(0.88 * len(py_ids)):]

    cfg = BrainV3Config(scale=25.0, use_eprop_cortex=True, use_pk_semantic=True, use_mb_to_cortex=False, seed=seed)
    b = FlyBrainLMv3(cfg)
    b.train_parallel_streams(ts_tr_ids, n_streams=32, chunk_per_stream=128)

    b.reset_stream_state(clear_fast_gamma=True)
    ts_b_f = _bpc(b.process_tokens(ts_va_ids, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    ts_b_l = _bpc(b.process_tokens(ts_va_ids, learn=True, fast_only=True)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    sh_b = _bpc(b.process_tokens(sh_va, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    py_b = _bpc(b.process_tokens(py_va, learn=False)[0])

    # Continual online adaptation to Shakespeare & Python (ZERO replay, ZERO backprop!)
    # Biological consolidation: freeze e-prop cortical weights during awake domain shifts so MB carries new domains cleanly!
    b.cfg = BrainV3Config(**{**cfg.__dict__, "kp_lr": 0.0, "kp_emb_lr": 0.0, "gate_lr": 0.0})
    b.train_parallel_streams(sh_tr, n_streams=16, chunk_per_stream=128)
    b.train_parallel_streams(py_tr, n_streams=16, chunk_per_stream=128)

    b.reset_stream_state(clear_fast_gamma=True)
    ts_a_f = _bpc(b.process_tokens(ts_va_ids, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    ts_a_l = _bpc(b.process_tokens(ts_va_ids, learn=True, fast_only=True)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    sh_a_f = _bpc(b.process_tokens(sh_va, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    sh_a_l = _bpc(b.process_tokens(sh_va, learn=True, fast_only=True)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    py_a_f = _bpc(b.process_tokens(py_va, learn=False)[0])
    b.reset_stream_state(clear_fast_gamma=True)
    py_a_l = _bpc(b.process_tokens(py_va, learn=True, fast_only=True)[0])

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
    t0 = time.perf_counter()
    out = {
        "scaling_40m": run_scaling_40m(seed=42),
        "multishot": run_multishot_v3(seed=99),
        "continual": run_continual_v3(seed=42),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full FlyBrainLM v3 benchmark results to {OUT_PATH} ({out['elapsed_s']}s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
