"""Breakthrough C: Per-Task Leave-One-Out Test-Time Training (TTT) for ARC-AGI.

100% Rule-5 compliant:
- Uses ONLY the task's own training demonstrations (NEVER touches withheld test outputs).
- Resets weights cleanly to the base checkpoint before every single task (zero leakage across tasks).
- Trains on leave-one-out demo contexts (demos_{-i}, x_i -> y_i) under whole-task D4 + color permutations.
- Decodes the withheld test input across V augmented views, aggregates via AAIVR + forward rescoring,
  and optionally applies Bidirectional Cyclic Demo-Consistency Re-Ranking.
"""
import argparse
import copy
import gzip
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Dict, List, Tuple

import torch

MDLARC_SRC = Path(__file__).resolve().parents[2] / "data/arc/mdlARC/src"
sys.path.insert(0, str(MDLARC_SRC))

from build import build_model_and_data, load_checkpoint  # noqa: E402
from common import (  # noqa: E402
    VOCAB_SIZE,
    compute_positions_3d,
    encode_context,
)
from evaluate import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    rescore_selections,
    run_aaivr_on_results,
    run_split_inference,
)
from cyclic_rescore import _build_eval_cfg, evaluate_ranking, score_cyclic_candidates  # noqa: E402


def _make_color_perm(rng: torch.Generator) -> torch.Tensor:
    mapping = torch.arange(VOCAB_SIZE, dtype=torch.long)
    mapping[:10] = torch.randperm(10, generator=rng)
    return mapping


def _sample_ttt_batch(
    demos: List[dict],
    batch_size: int,
    max_seq_len: int,
    rng: torch.Generator,
    device: torch.device,
):
    m = len(demos)
    seqs, seps, poss, dihs = [], [], [], []
    for _ in range(batch_size):
        target_i = int(torch.randint(0, m, (1,), generator=rng).item())
        other = [demos[j] for j in range(m) if j != target_i]
        # Random demo order
        order = torch.randperm(len(other), generator=rng).tolist()
        ctx_demos = [other[j] for j in order]
        dih = int(torch.randint(0, 8, (1,), generator=rng).item())
        perm = _make_color_perm(rng)
        tokens, sep_idx = encode_context(ctx_demos, demos[target_i], transform_index=dih, mapping=perm)
        while len(ctx_demos) > 1 and tokens.numel() > max_seq_len:
            ctx_demos.pop()
            tokens, sep_idx = encode_context(ctx_demos, demos[target_i], transform_index=dih, mapping=perm)
        if tokens.numel() > max_seq_len:
            continue
        seqs.append(tokens)
        seps.append(sep_idx)
        poss.append(compute_positions_3d(tokens.unsqueeze(0)).squeeze(0))
        dihs.append(dih)

    lengths = torch.tensor([s.numel() for s in seqs], dtype=torch.int32)
    cu_seqlens = torch.zeros(len(seqs) + 1, dtype=torch.int32)
    cu_seqlens[1:] = lengths.cumsum(0)
    return dict(
        input_ids=torch.cat(seqs).to(device),
        example_ids=torch.zeros(len(seqs), dtype=torch.int32, device=device),
        sep_indices=torch.tensor(seps, dtype=torch.int32, device=device),
        dihedral_ids=torch.tensor(dihs, dtype=torch.int32, device=device),
        positions_3d=torch.cat(poss).to(device),
        cu_seqlens=cu_seqlens.to(device),
        max_seqlen=int(lengths.max().item()),
    )


def _select_ttt_params(model, scope: str):
    if scope == "all":
        return [p for p in model.parameters() if p.requires_grad]
    if scope == "looped":
        s, e = model.config.loop_start_layer, model.config.loop_end_layer
        params = []
        for idx in range(s, e):
            params.extend(p for p in model.blocks[idx].parameters() if p.requires_grad)
        for name, p in model.named_parameters():
            if "loop_" in name and p.requires_grad:
                params.append(p)
        return params
    raise ValueError(f"Unknown ttt scope: {scope}")


def run_per_task_ttt(
    checkpoint_path: Path,
    challenges_path: Path,
    solutions_path: Path,
    out_dir: Path,
    *,
    ttt_steps: int = 48,
    ttt_batch_size: int = 8,
    ttt_lr: float = 5e-4,
    ttt_weight_decay: float = 0.01,
    ttt_anchor_beta: float = 0.05,
    ttt_scope: str = "all",
    max_augments: int = 16,
    decode_batch_size: int = 32,
    rescore_top_k: int = 10,
    cyclic_views: int = 8,
    seed: int = 42,
    device_str: str = "cuda",
):
    t_total = perf_counter()
    challenges = json.load(open(challenges_path))
    solutions = json.load(open(solutions_path))
    task_ids = sorted(solutions.keys())

    ckpt = load_checkpoint(checkpoint_path)
    cfg = _build_eval_cfg(ckpt, challenges_path, device_str, max_augments=max_augments)
    cfg.checkpoint_path = checkpoint_path

    model, dataset, _, device, _ = build_model_and_data(
        cfg, checkpoint=ckpt, is_eval=True, eval_splits=("test",), build_dataloader=False, eval_task_ids=task_ids
    )
    # Keep a dedicated eval_model so inference_mode / compiled decode never taints train_model tensors
    eval_model = copy.deepcopy(model).to(device).eval()
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    all_candidates_by_pair: Dict[Tuple[str, int], List[dict]] = {}
    all_cyclic_scores: Dict[Tuple[str, int], List[float]] = {}
    candidate_records = []

    for idx, tid in enumerate(task_ids):
        t0 = perf_counter()
        # 1. Clean reset to base weights
        model.load_state_dict(base_state, strict=True)
        demos = challenges[tid]["train"]

        # 2. Per-task leave-one-out TTT on demos ONLY (with optional L2 anchor to base weights!)
        if ttt_steps > 0 and len(demos) >= 2:
            model.train()
            params = _select_ttt_params(model, ttt_scope)
            anchor_params = [p.detach().clone() for p in params] if ttt_anchor_beta > 0 else None
            opt = torch.optim.AdamW(params, lr=ttt_lr, weight_decay=ttt_weight_decay, betas=(0.9, 0.95))
            rng = torch.Generator()
            rng.manual_seed(seed + idx * 1009)
            first_loss, last_loss = None, None
            for step in range(ttt_steps):
                # Linear warmup 15% + cosine decay
                frac = (step + 1) / max(1, ttt_steps)
                lr_mult = min(1.0, (step + 1) / max(1, int(0.15 * ttt_steps)))
                if frac > 0.15:
                    import math
                    lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.15) / 0.85))
                for pg in opt.param_groups:
                    pg["lr"] = ttt_lr * lr_mult

                batch = _sample_ttt_batch(demos, ttt_batch_size, int(model.config.max_seq_len), rng, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        **batch,
                        compute_training_metrics=False,
                        compute_mtp_loss=True,
                        compute_next_latent_loss=False,
                    )
                    loss = out["loss"]
                    if anchor_params is not None:
                        reg = sum((p - p0).float().pow(2).sum() for p, p0 in zip(params, anchor_params))
                        loss = loss + 0.5 * ttt_anchor_beta * reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                lv = float(out["loss"].item())
                if first_loss is None:
                    first_loss = lv
                last_loss = lv
        else:
            first_loss, last_loss = 0.0, 0.0

        # 3. Copy adapted weights into eval_model and decode withheld test pair(s)
        eval_model.load_state_dict(model.state_dict(), strict=True)
        eval_model.eval()
        split_results = run_split_inference(
            model=eval_model,
            dataset=dataset,
            split="test",
            device=device,
            augmentation_attempts=max_augments,
            batch_size=decode_batch_size,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            task_ids=[tid],
            temperature=None,
            top_k=None,
            speculative=False,
        )
        selections = run_aaivr_on_results(split_results)
        selections = rescore_selections(
            eval_model,
            dataset,
            selections,
            device,
            batch_size=decode_batch_size,
            augmentation_attempts=max_augments,
            top_k=rescore_top_k,
            task_ids=[tid],
            split="test",
        )

        task_cands: Dict[Tuple[str, int], List[dict]] = {}
        for sel in selections:
            key = (str(sel.task_id), int(sel.original_pair_index))
            cands = []
            for j, c in enumerate(sel.ranked_candidates):
                ll = sel.log_likelihoods[j] if (sel.log_likelihoods and j < len(sel.log_likelihoods)) else None
                cands.append({"grid": c["grid"], "count": int(c["count"]), "log_likelihood": ll})
            task_cands[key] = cands
            all_candidates_by_pair[key] = cands
            candidate_records.append({
                "task_id": key[0],
                "pair_index": key[1],
                "num_generated": sel.num_generated,
                "num_valid": sel.num_valid,
                "candidates": cands,
            })

        # 4. Cyclic demo-consistency scoring with the SAME adapted eval_model
        if cyclic_views > 0:
            cyc = score_cyclic_candidates(
                eval_model,
                challenges,
                task_cands,
                device,
                num_views=cyclic_views,
                batch_size=decode_batch_size,
                top_k=rescore_top_k,
                seed=seed,
            )
            all_cyclic_scores.update(cyc)

        # Quick live task hit check
        truth = solutions[tid][0]
        top2_fwd = [c["grid"] for c in task_cands[(tid, 0)][:2]]
        hit_fwd = truth in top2_fwd
        oracle_hit = any(c["grid"] == truth for c in task_cands[(tid, 0)])
        dt = perf_counter() - t0
        print(
            f"[{idx+1:2d}/{len(task_ids)}] {tid} | TTT loss {first_loss:.3f}->{last_loss:.3f} | "
            f"fwd_top2={'HIT' if hit_fwd else 'miss'} oracle={'HIT' if oracle_hit else 'miss'} ({dt:.1f}s)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "candidates.json.gz", "wt") as f:
        json.dump({"format": 1, "pairs": candidate_records}, f)

    print(f"\n=== Per-Task TTT Summary ({perf_counter() - t_total:.1f}s total) ===")
    oracle_n = sum(
        1
        for tid, tlist in solutions.items()
        for pidx, truth in enumerate(tlist)
        if any(c["grid"] == truth for c in all_candidates_by_pair.get((tid, pidx), []))
    )
    print(f"  Oracle@{max_augments}: {oracle_n}/{len(solutions)} ({100*oracle_n/len(solutions):.1f}%)")
    for mode, lam in [("votes", 0.0), ("fwd", 0.0), ("cyclic", 1.0), ("bidir", 8.0), ("bidir", 16.0)]:
        sc, pct, sub = evaluate_ranking(all_candidates_by_pair, all_cyclic_scores, solutions, lam, mode=mode)
        tag = f"{mode}(λ={lam:g})" if mode == "bidir" else mode
        print(f"  {tag:16s}: {sc:5.2f}/{len(solutions)} ({pct:6.2f}%)")
        if mode == "fwd":
            json.dump(sub, open(out_dir / "submission_fwd.json", "w"))
        if mode == "bidir" and lam == 8.0:
            json.dump(sub, open(out_dir / "submission_bidir.json", "w"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--challenges", required=True, type=Path)
    p.add_argument("--solutions", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--ttt-steps", type=int, default=32)
    p.add_argument("--ttt-batch-size", type=int, default=8)
    p.add_argument("--ttt-lr", type=float, default=5e-4)
    p.add_argument("--ttt-anchor-beta", type=float, default=0.05)
    p.add_argument("--ttt-scope", choices=["all", "looped"], default="all")
    p.add_argument("--max-augments", type=int, default=16)
    p.add_argument("--decode-batch-size", type=int, default=32)
    p.add_argument("--rescore-top-k", type=int, default=10)
    p.add_argument("--cyclic-views", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    run_per_task_ttt(
        args.checkpoint,
        args.challenges,
        args.solutions,
        args.out_dir,
        ttt_steps=args.ttt_steps,
        ttt_batch_size=args.ttt_batch_size,
        ttt_lr=args.ttt_lr,
        ttt_anchor_beta=args.ttt_anchor_beta,
        ttt_scope=args.ttt_scope,
        max_augments=args.max_augments,
        decode_batch_size=args.decode_batch_size,
        rescore_top_k=args.rescore_top_k,
        cyclic_views=args.cyclic_views,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
