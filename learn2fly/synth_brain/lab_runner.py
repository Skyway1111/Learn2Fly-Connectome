"""CorticoFly v2 Research Lab Runner: systematic ablations & 40M fresh-token scaling slopes.

Compares CorticoFly v2 architectural variants directly against the saved permanent 40M
fresh-token NanoGPT 26.0M cosine-schedule baseline (`research/corticofly_baselines.json`)
without re-running GPT each time.

CLI:
    python -m learn2fly.synth_brain.lab_runner --stage ablations
    python -m learn2fly.synth_brain.lab_runner --stage scaling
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
from learn2fly.synth_brain.data import ByteTokenizer, load_tinystories_fresh

LAB_DIR = Path(__file__).resolve().parents[2] / "research"
BASELINES_PATH = LAB_DIR / "corticofly_baselines.json"


def _bpc(nll_nats: float) -> float:
    return float(nll_nats / math.log(2.0))


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fit_slope(xs: list[float], ys: list[float]) -> float:
    """Power-law slope `-d(log BPC) / d(log X)` (higher = steeper BPC decrease!)."""
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    return float(-np.polyfit(lx, ly, 1)[0])


def run_ablations(seed: int = 42) -> dict[str, object]:
    """Stage A: 5-arm controlled ablation at 10M fresh TinyStories tokens (zero repetition)."""
    print("\n=== [LAB STAGE A: Controlled Architecture Ablations (10M Fresh Tokens)] ===", flush=True)
    tok = ByteTokenizer()
    tr_txt, va_txt = load_tinystories_fresh(train_chars=10_500_000, val_chars=500_000)
    tr_ids = tok.encode(tr_txt)[:10_002_432]
    va_ids = tok.encode(va_txt)

    # Load saved NanoGPT 26M 10M-token reference for instant comparison
    ref = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    ref_10m = next(r for r in ref["rows"] if r["tokens"] >= 10_000_000)
    print(
        f"  [Saved Ref NanoGPT 26.0M @ 10M] t={ref_10m['time_s']:.1f}s | "
        f"GF={ref_10m['flops_g']:,.0f} | val_bpc={ref_10m['val_bpc']:.4f}",
        flush=True,
    )

    arms: list[tuple[str, bool, CorticoFlyConfig]] = [
        (
            "A1_decoupled_v1_rope",
            False,
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, split_layer=3,
                cortex_lr=1.2e-3, use_rope=True, use_qk_norm=True,
                use_topdown_injection=False, use_confidence_gate=False,
                claw_scale=10.0, seed=seed,
            ),
        ),
        (
            "A2_joint_residual",
            True,
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, split_layer=3,
                cortex_lr=1.2e-3, use_rope=True, use_qk_norm=True,
                use_topdown_injection=False, use_confidence_gate=False,
                claw_scale=10.0, seed=seed,
            ),
        ),
        (
            "A3_joint_topdown",
            True,
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, split_layer=3,
                cortex_lr=1.2e-3, use_rope=True, use_qk_norm=True,
                use_topdown_injection=True, use_confidence_gate=False,
                claw_scale=10.0, seed=seed,
            ),
        ),
        (
            "A4_joint_topdown_gate",
            True,
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, split_layer=3,
                cortex_lr=1.2e-3, use_rope=True, use_qk_norm=True,
                use_topdown_injection=True, use_confidence_gate=True,
                claw_scale=10.0, seed=seed,
            ),
        ),
        (
            "A5_joint_25x_2.5B_mb",
            True,
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, split_layer=3,
                cortex_lr=1.2e-3, use_rope=True, use_qk_norm=True,
                use_topdown_injection=True, use_confidence_gate=True,
                claw_scale=25.0, seed=seed,
            ),
        ),
    ]

    rows: list[dict[str, object]] = []
    for name, is_joint, cfg in arms:
        cf = CorticoFly(cfg)
        vram = torch.cuda.memory_allocated() / 1e9
        # Warmup Triton JIT cleanly on first arm
        if name == arms[0][0]:
            cf.train_joint_stream(tr_ids[: 32 * 512], total_schedule_tokens=10_000_000)
            del cf
            _free_gpu()
            cf = CorticoFly(cfg)
            vram = torch.cuda.memory_allocated() / 1e9

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if is_joint:
            # Evaluate mid-point (5M) AND end (10M) to see early slope too!
            s_box = [0]
            cf.train_joint_stream(
                tr_ids[:5_005_312],
                total_schedule_tokens=len(tr_ids),
                step_counter=s_box,
            )
            torch.cuda.synchronize()
            t_5m = time.perf_counter() - t0
            cf.reset_stream_state(clear_fast_gamma=True)
            b5_l = _bpc(cf.eval_or_adapt(va_ids, learn=True, fast_only=True))

            t1 = time.perf_counter()
            cf.reset_stream_state(clear_fast_gamma=False, n_streams=cfg.cortex_batch_size)
            cf.train_joint_stream(
                tr_ids[5_005_312:],
                total_schedule_tokens=len(tr_ids),
                step_counter=s_box,
            )
            torch.cuda.synchronize()
            dt = t_5m + (time.perf_counter() - t1)
        else:
            # Decoupled v1: cosine-like 1-pass cortex + 1-pass awake MB
            cf.train_cortex(tr_ids, epochs=1, shuffle=False, seed=seed)
            cf.awake_stream_parallel(tr_ids, n_streams=32, chunk_per_stream=512, learn=True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            b5_l = float("nan")

        cf.reset_stream_state(clear_fast_gamma=True)
        b10_c = _bpc(cf.eval_or_adapt(va_ids, cortex_only=True))
        cf.reset_stream_state(clear_fast_gamma=True)
        b10_f = _bpc(cf.eval_or_adapt(va_ids, learn=False))
        cf.reset_stream_state(clear_fast_gamma=True)
        b10_l = _bpc(cf.eval_or_adapt(va_ids, learn=True, fast_only=True))

        row = {
            "name": name,
            "cortex_params": cf.cortex_params,
            "mb_synapses": cf.mb_synapses,
            "vram_gb": vram,
            "time_s": dt,
            "flops_g": cf.flops_total / 1e9,
            "bpc_5m_live": b5_l,
            "bpc_10m_cortex_only": b10_c,
            "bpc_10m_frozen": b10_f,
            "bpc_10m_live": b10_l,
        }
        rows.append(row)
        print(
            f"  [{name:22s}] VRAM={vram:4.2f}G | t={dt:5.1f}s | GF={row['flops_g']:8.0f} | "
            f"5M_live={b5_l:.4f} -> 10M: ctx={b10_c:.4f}, froz={b10_f:.4f}, live={b10_l:.4f} BPC",
            flush=True,
        )
        del cf
        _free_gpu()

    out = {"ref_nanogpt_10m": ref_10m, "arms": rows}
    (LAB_DIR / "corticofly_ablations.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_scaling_40m(
    *,
    use_topdown: bool = True,
    use_gate: bool = False,
    aux_ctx_loss_weight: float = 0.25,
    cortex_lr_10m: float = 1.8e-3,
    cortex_lr_26m: float = 1.2e-3,
    claw_scale: float = 40.0,
    n_fly_sharp: int = 16,
    seed: int = 42,
) -> dict[str, object]:
    """Stage B: True 1-epoch 40M fresh-token scaling slope (`2M->5M->10M->20M->40M`) vs NanoGPT 26M."""
    print(
        "\n=== [LAB STAGE B: True 1-Epoch 40M Fresh-Token Scaling Law & Slope Comparison] ===",
        flush=True,
    )
    tok = ByteTokenizer()
    tr_txt, va_txt = load_tinystories_fresh(train_chars=42_000_000, val_chars=500_000)
    tr_ids = tok.encode(tr_txt)
    va_ids = tok.encode(va_txt)
    ref = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    print(
        f"  [Saved Ref NanoGPT 26.0M] 40M val_bpc={ref['rows'][-1]['val_bpc']:.4f} | "
        f"t={ref['rows'][-1]['time_s']:.1f}s | GF={ref['rows'][-1]['flops_g']:,.0f} | "
        f"slope_flops={ref['slope_flops']:.4f}, slope_time={ref['slope_time']:.4f}",
        flush=True,
    )

    checkpoints = [2_000_000, 5_000_000, 10_000_000, 20_000_000, 40_000_000]
    prompt = tok.encode("Once upon a time, there was a little girl named Lily. She loved to ")

    models: list[tuple[str, CorticoFlyConfig]] = [
        (
            "CorticoFly_v2_10.8M",
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=6, n_head=6, n_embd=384, split_layer=3,
                cortex_lr=cortex_lr_10m, use_rope=True, use_qk_norm=True,
                use_topdown_injection=use_topdown, use_confidence_gate=use_gate,
                aux_ctx_loss_weight=aux_ctx_loss_weight,
                claw_scale=claw_scale, n_fly_sharp=n_fly_sharp, seed=seed,
            ),
        ),
        (
            "CorticoFly_v2_26.0M_iso",
            CorticoFlyConfig(
                vocab_size=256, block_size=256, n_layer=8, n_head=8, n_embd=512, split_layer=4,
                cortex_lr=cortex_lr_26m, use_rope=True, use_qk_norm=True,
                use_topdown_injection=use_topdown, use_confidence_gate=use_gate,
                aux_ctx_loss_weight=aux_ctx_loss_weight,
                claw_scale=claw_scale, n_fly_sharp=n_fly_sharp, seed=seed,
            ),
        ),
    ]

    all_curves: dict[str, object] = {"ref_nanogpt_26m": ref, "models": {}}
    for mname, cfg in models:
        cf = CorticoFly(cfg)
        vram = torch.cuda.memory_allocated() / 1e9
        print(
            f"\n  --- {mname}: cortex={cf.cortex_params / 1e6:.2f}M, "
            f"MB={cf.n_kc:,} KCs ({cf.mb_synapses / 1e9:.2f}B int16 syn), VRAM={vram:.2f} GB ---",
            flush=True,
        )
        # Warmup Triton JIT
        cf.train_joint_stream(tr_ids[: 32 * 512], total_schedule_tokens=checkpoints[-1])
        del cf
        _free_gpu()
        cf = CorticoFly(cfg)

        s_box = [0]
        pos = 0
        t_cum = 0.0
        rows: list[dict[str, float]] = []
        B = cfg.cortex_batch_size
        bs = cfg.block_size
        tok_per_step = B * bs
        for tgt_tok in checkpoints:
            need = max(0, tgt_tok - cf.cortex_tokens_seen)
            n_steps = max(1, math.ceil(need / tok_per_step))
            # Exact token count needed so `train_joint_stream` runs `n_steps` with zero overlap/skip:
            seg_need = B * (n_steps * bs + 1)
            seg = tr_ids[pos : pos + seg_need]
            pos += seg_need
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cf.reset_stream_state(clear_fast_gamma=False, n_streams=B)
            cf.train_joint_stream(
                seg,
                total_schedule_tokens=checkpoints[-1],
                step_counter=s_box,
            )
            torch.cuda.synchronize()
            t_cum += time.perf_counter() - t0

            cf.reset_stream_state(clear_fast_gamma=True)
            bc = _bpc(cf.eval_or_adapt(va_ids, cortex_only=True))
            cf.reset_stream_state(clear_fast_gamma=True)
            bf = _bpc(cf.eval_or_adapt(va_ids, learn=False))
            cf.reset_stream_state(clear_fast_gamma=True)
            bl = _bpc(cf.eval_or_adapt(va_ids, learn=True, fast_only=True))
            r = {
                "tokens": float(cf.cortex_tokens_seen),
                "time_s": t_cum,
                "flops_g": cf.flops_total / 1e9,
                "val_bpc_cortex_only": bc,
                "val_bpc_frozen": bf,
                "val_bpc_live": bl,
            }
            rows.append(r)
            print(
                f"  [{mname}] tok={int(r['tokens']):>10,d} | t={t_cum:5.1f}s | "
                f"GF={r['flops_g']:9.1f} | ctx={bc:.4f}, frozen={bf:.4f}, live(+gamma)={bl:.4f} BPC",
                flush=True,
            )

        slope_f_live = _fit_slope([r["flops_g"] for r in rows[1:]], [r["val_bpc_live"] for r in rows[1:]])
        slope_t_live = _fit_slope([r["time_s"] for r in rows[1:]], [r["val_bpc_live"] for r in rows[1:]])
        slope_f_froz = _fit_slope([r["flops_g"] for r in rows[1:]], [r["val_bpc_frozen"] for r in rows[1:]])
        print(
            f"  ==> {mname} 5M->40M slopes: live_FLOP={slope_f_live:.4f} (froz={slope_f_froz:.4f}), "
            f"live_time={slope_t_live:.4f}  [vs Ref NanoGPT 26M: FLOP={ref['slope_flops']:.4f}, "
            f"time={ref['slope_time']:.4f}]",
            flush=True,
        )
        cf.reset_stream_state(clear_fast_gamma=True)
        sample = tok.decode(cf.generate(prompt, max_new_tokens=280, temperature=0.68, top_k=20, seed=1))
        print(f"\n  --- {mname} (40M fresh tokens) sample ---\n  " + sample.replace("\n", "\n  "))

        all_curves["models"][mname] = {
            "cortex_params": cf.cortex_params,
            "mb_synapses": cf.mb_synapses,
            "vram_gb": vram,
            "rows": rows,
            "slope_flops_live": slope_f_live,
            "slope_flops_frozen": slope_f_froz,
            "slope_time_live": slope_t_live,
            "sample": sample,
        }
        del cf
        _free_gpu()

    (LAB_DIR / "corticofly_scaling_40m.json").write_text(json.dumps(all_curves, indent=2), encoding="utf-8")
    return all_curves


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("ablations", "scaling", "all"), default="ablations")
    ap.add_argument("--no-topdown", action="store_true")
    ap.add_argument("--use-gate", action="store_true")
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--lr-10m", type=float, default=1.8e-3)
    ap.add_argument("--lr-26m", type=float, default=1.2e-3)
    ap.add_argument("--claw-scale", type=float, default=40.0)
    ap.add_argument("--n-fly-sharp", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage in ("ablations", "all"):
        run_ablations(seed=args.seed)
    if args.stage in ("scaling", "all"):
        run_scaling_40m(
            use_topdown=not args.no_topdown,
            use_gate=args.use_gate,
            aux_ctx_loss_weight=args.aux_weight,
            cortex_lr_10m=args.lr_10m,
            cortex_lr_26m=args.lr_26m,
            claw_scale=args.claw_scale,
            n_fly_sharp=args.n_fly_sharp,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
