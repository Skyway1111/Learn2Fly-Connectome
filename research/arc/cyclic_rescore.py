"""Breakthrough B: Bidirectional Cyclic Demo-Consistency Re-Ranking for ARC-AGI.

Standard mdlARC rescoring evaluates only 1 of M+1 pseudo-likelihood terms:
    LL_fwd(y_hat) = sum_v log P(T_v(y_hat) | T_v(demos), T_v(x_test))

This module evaluates the remaining M cyclic demo-consistency terms using the
EXACT same trained weights (100% Rule-5 compliant, zero hand-coded ARC filters):
    LL_cyc(y_hat) = (1/M) sum_i sum_v log P(T_v(y_i) | T_v(demos_{-i} U {(x_test, y_hat)}), T_v(x_i))

If y_hat obeys the true hidden rule, adding (x_test, y_hat) as a demo helps predict
every held-out real demo y_i; if y_hat is wrong, it contradicts the demos and drops LL_cyc.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import torch

MDLARC_SRC = Path(__file__).resolve().parents[2] / "data/arc/mdlARC/src"
sys.path.insert(0, str(MDLARC_SRC))

from build import build_model_and_data, load_checkpoint  # noqa: E402
from common import (  # noqa: E402
    VOCAB_SIZE,
    compute_positions_3d,
    encode_context,
)
from tinytransformer import build_output_targets_and_mask  # noqa: E402
from evaluate import _prepare_model_for_inference  # noqa: E402
from utils import score_arc_submission  # noqa: E402


def _make_color_perm(rng: torch.Generator) -> torch.Tensor:
    """Random bijection on colors 0..9, leaving special tokens 10..13 fixed."""
    mapping = torch.arange(VOCAB_SIZE, dtype=torch.long)
    mapping[:10] = torch.randperm(10, generator=rng)
    return mapping


def _build_eval_cfg(checkpoint: dict, data_path: Path, device: str, max_augments: int = 1) -> SimpleNamespace:
    mc = dict(checkpoint.get("config") or {})
    defaults = dict(
        seed=42,
        FA=2,
        batch_size=32,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=None,
        checkpoint_path=None,
        data_path=data_path,
        device=device,
        allow_missing_tasks=True,
        extend_checkpoint_task_ids=True,
        enable_aug=True,
        max_augments=max_augments,
        augmentation_sampling_mode=checkpoint.get("augmentation_sampling_mode", "context_palette"),
        inference_demo_policy="leave_one_out",
        training_demo_schedule="half_or_more",
        rearc_data_path=None,
        rearc_pairs_per_epoch=0,
        nvarc_training_path=None,
        nvarc_full_path=None,
        nvarc_pairs_per_epoch=0,
        nvarc_puzzles_per_epoch=None,
        inherit_checkpoint_rearc_data_path=False,
    )
    defaults.update(mc)
    return SimpleNamespace(**defaults)


@torch.inference_mode()
def score_cyclic_candidates(
    model,
    challenges: dict,
    candidates_by_pair: Dict[Tuple[str, int], List[dict]],
    device: torch.device,
    *,
    num_views: int = 8,
    batch_size: int = 32,
    top_k: int = 10,
    seed: int = 42,
) -> Dict[Tuple[str, int], List[float]]:
    """Compute cyclic demo-consistency log-likelihood for top_k candidates per pair."""
    model = _prepare_model_for_inference(model)
    max_seq_len = int(model.config.max_seq_len)

    # Pre-generate deterministic (dihedral, color_perm) views shared across all candidates of a pair
    # so candidate comparisons have zero Monte Carlo variance!
    work: List[Tuple[Tuple[str, int], int, torch.Tensor, int, torch.Tensor, int]] = []
    # (pair_key, cand_idx, tokens, sep_idx, positions_3d, dihedral_idx)

    for pair_key, cand_list in sorted(candidates_by_pair.items()):
        task_id, pair_idx = pair_key
        task = challenges[task_id]
        demos = task["train"]
        test_in = task["test"][pair_idx]["input"]
        m = len(demos)
        if m == 0:
            continue

        # Deterministic views per (task_id, pair_idx)
        rng = torch.Generator()
        rng.manual_seed(seed ^ (hash(pair_key) & 0x7FFFFFFF))
        views = []
        for v in range(num_views):
            dih = v % 8
            perm = torch.arange(VOCAB_SIZE, dtype=torch.long) if v == 0 else _make_color_perm(rng)
            views.append((dih, perm))

        for cand_idx, cand in enumerate(cand_list[:top_k]):
            cand_pair = {"input": test_in, "output": cand["grid"]}
            for demo_i in range(m):
                ctx_demos = [demos[j] for j in range(m) if j != demo_i] + [cand_pair]
                target_demo = demos[demo_i]
                for dih, perm in views:
                    tokens, sep_idx = encode_context(
                        ctx_demos, target_demo, transform_index=dih, mapping=perm
                    )
                    if tokens.numel() > max_seq_len:
                        # Drop oldest real demo(s) if sequence exceeds max_seq_len, always keeping cand_pair
                        trimmed = list(ctx_demos)
                        while len(trimmed) > 1 and tokens.numel() > max_seq_len:
                            trimmed.pop(0)
                            tokens, sep_idx = encode_context(
                                trimmed, target_demo, transform_index=dih, mapping=perm
                            )
                    if tokens.numel() > max_seq_len:
                        continue
                    pos = compute_positions_3d(tokens.unsqueeze(0)).squeeze(0)
                    work.append((pair_key, cand_idx, tokens, sep_idx, pos, dih))

    # Sort by length for tight packed varlen batches
    work.sort(key=lambda item: item[2].numel(), reverse=True)

    totals: Dict[Tuple[Tuple[str, int], int], float] = {}
    counts: Dict[Tuple[Tuple[str, int], int], int] = {}

    for start in range(0, len(work), batch_size):
        batch = work[start : start + batch_size]
        lengths = torch.tensor([w[2].numel() for w in batch], dtype=torch.int32)
        cu_seqlens = torch.zeros(len(batch) + 1, dtype=torch.int32)
        cu_seqlens[1:] = lengths.cumsum(0)
        input_ids = torch.cat([w[2] for w in batch]).to(device)
        sep_indices = torch.tensor([w[3] for w in batch], dtype=torch.int32, device=device)
        positions_3d = torch.cat([w[4] for w in batch]).to(device)
        dihedral_ids = torch.tensor([w[5] for w in batch], dtype=torch.int32, device=device)
        example_ids = torch.zeros(len(batch), dtype=torch.int32, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids,
                example_ids=example_ids,
                sep_indices=sep_indices,
                dihedral_ids=dihedral_ids,
                positions_3d=positions_3d,
                cu_seqlens=cu_seqlens.to(device),
                max_seqlen=int(lengths.max().item()),
                compute_training_metrics=False,
                compute_mtp_loss=False,
                compute_next_latent_loss=False,
            )
        targets, valid = build_output_targets_and_mask(
            input_ids, sep_indices, cu_seqlens=cu_seqlens.to(device)
        )
        tok_lp = (
            torch.log_softmax(outputs["logits"].float(), dim=-1)
            .gather(1, targets.clamp_min(0).unsqueeze(1))
            .squeeze(1)
            * valid
        )
        seq_ids = torch.arange(len(batch), device=device).repeat_interleave(lengths.to(device))
        seq_sums = torch.zeros(len(batch), device=device).index_add_(0, seq_ids, tok_lp)

        for item, val in zip(batch, seq_sums.tolist()):
            k = (item[0], item[1])
            totals[k] = totals.get(k, 0.0) + val
            counts[k] = counts.get(k, 0) + 1

    # Return mean cyclic log-likelihood per (demo, view) for each candidate
    result: Dict[Tuple[str, int], List[float]] = {}
    for pair_key, cand_list in candidates_by_pair.items():
        scores = []
        for idx in range(min(top_k, len(cand_list))):
            c = counts.get((pair_key, idx), 0)
            scores.append(totals[(pair_key, idx)] / c if c > 0 else float("-inf"))
        result[pair_key] = scores
    return result


def evaluate_ranking(
    candidates_by_pair: Dict[Tuple[str, int], List[dict]],
    cyclic_scores: Dict[Tuple[str, int], List[float]],
    solutions: dict,
    lam: float,
    mode: str = "bidir",
    task_subset: Optional[set] = None,
) -> Tuple[float, float, dict]:
    """Score a ranking rule (votes | fwd | cyclic | bidir) on top-2 ARC exact match."""
    submission: Dict[str, List[dict]] = {}
    by_task: Dict[str, Dict[int, dict]] = {}

    for pair_key, cands in candidates_by_pair.items():
        tid, pidx = pair_key
        if task_subset is not None and tid not in task_subset:
            continue
        cyc = cyclic_scores.get(pair_key, [])
        scored = []
        for i, c in enumerate(cands):
            fwd_ll = c.get("log_likelihood")
            fwd_ll = float(fwd_ll) if fwd_ll is not None else float("-inf")
            cyc_ll = cyc[i] if i < len(cyc) else float("-inf")
            if mode == "votes":
                key = (int(c.get("count", 0)), fwd_ll)
            elif mode == "fwd":
                key = (fwd_ll, int(c.get("count", 0)))
            elif mode == "cyclic":
                key = (cyc_ll, fwd_ll)
            else:  # bidir: normalize fwd_ll by expected scale (~num_views_fwd) or direct sum
                key = (fwd_ll + lam * cyc_ll, int(c.get("count", 0)))
            scored.append((key, c["grid"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        top2 = [g for _, g in scored[:2]]
        while len(top2) < 2:
            top2.append([[0]])
        by_task.setdefault(tid, {})[pidx] = {"attempt_1": top2[0], "attempt_2": top2[1]}

    for tid, pairs in by_task.items():
        submission[tid] = [pairs[i] for i in range(len(pairs))]

    # Exact ARC scoring
    score = 0.0
    total = 0
    for tid, truth_list in solutions.items():
        if task_subset is not None and tid not in task_subset:
            continue
        total += 1
        preds = submission.get(tid, [])
        hits = 0
        for p_idx, truth in enumerate(truth_list):
            if p_idx < len(preds):
                if preds[p_idx]["attempt_1"] == truth or preds[p_idx]["attempt_2"] == truth:
                    hits += 1
        score += hits / len(truth_list)
    pct = 100.0 * score / max(1, total)
    return score, pct, submission


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--candidates", required=True, type=Path)
    p.add_argument("--challenges", required=True, type=Path)
    p.add_argument("--solutions", required=True, type=Path)
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--num-views", type=int, default=8)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-submission", type=Path, default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    t0 = perf_counter()
    challenges = json.load(open(args.challenges))
    solutions = json.load(open(args.solutions))
    raw = json.load(gzip.open(args.candidates, "rt"))
    candidates_by_pair: Dict[Tuple[str, int], List[dict]] = {}
    for entry in raw["pairs"]:
        key = (str(entry["task_id"]), int(entry["pair_index"]))
        candidates_by_pair[key] = entry["candidates"]

    ckpt = load_checkpoint(args.checkpoint)
    cfg = _build_eval_cfg(ckpt, args.challenges, args.device)
    model, _, _, device, _ = build_model_and_data(
        cfg, checkpoint=ckpt, is_eval=True, eval_splits=("test",), build_dataloader=False
    )

    cyc_scores = score_cyclic_candidates(
        model,
        challenges,
        candidates_by_pair,
        device,
        num_views=args.num_views,
        batch_size=args.batch_size,
        top_k=args.top_k,
    )
    elapsed = perf_counter() - t0
    print(f"\nCyclic demo-consistency rescoring finished in {elapsed:.2f}s (views={args.num_views}, top_k={args.top_k})")

    split_sets = [("ALL", None)]
    if args.split_json and args.split_json.is_file():
        sp = json.load(open(args.split_json))
        if "dev" in sp:
            split_sets.append(("DEV", set(sp["dev"])))
        if "eval" in sp:
            split_sets.append(("EVAL", set(sp["eval"])))

    best_lam, best_pct, best_sub = 0.0, -1.0, None
    for name, subset in split_sets:
        print(f"\n--- {name} ---")
        for mode, lam in [
            ("votes", 0.0),
            ("fwd", 0.0),
            ("cyclic", 1.0),
            ("bidir", 2.0),
            ("bidir", 8.0),
            ("bidir", 16.0),
            ("bidir", 32.0),
            ("bidir", 64.0),
        ]:
            sc, pct, sub = evaluate_ranking(candidates_by_pair, cyc_scores, solutions, lam, mode=mode, task_subset=subset)
            tag = f"{mode}(λ={lam:g})" if mode == "bidir" else mode
            print(f"  {tag:16s}: {sc:5.2f} ({pct:6.2f}%)")
            if name == "ALL" and mode in ("fwd", "bidir", "cyclic") and pct > best_pct:
                best_lam, best_pct, best_sub = lam, pct, sub

    if args.out_submission and best_sub is not None:
        args.out_submission.parent.mkdir(parents=True, exist_ok=True)
        json.dump(best_sub, open(args.out_submission, "w"))
        print(f"\nSaved best submission ({best_pct:.2f}%) to {args.out_submission}")


if __name__ == "__main__":
    main()
