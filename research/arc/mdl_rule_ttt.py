"""Variational MDL Compressed-Rule Test-Time Training & Compression-Based Candidate Ranking.

Implements the "Compression = Intelligence" (Minimum Description Length) objective on ARC-AGI:
  1. Freeze all base model weights (zero forgetting of pretrained visual reasoning circuits!).
  2. Learn ONLY a tiny variational latent rule program `z_rule` inside the looped blocks:
     - `film`: per-block (scale, shift) rule vector (~1K floats total!)
     - `lora`: variational rank-r LoRA on looped-block projections (~16K-32K floats)
     minimizing exact Variational MDL:
         L_MDL = Demo_NLL(theta_base + z_rule) + beta * KL(q(z_rule) || N(0, sigma_0^2 I))
  3. Optional MDL Candidate Ranking (Solomonoff Induction):
     For each top candidate y_hat, fit a compressed variational rule jointly to
     `demos U {(x_test, y_hat)}` and score by total description length in bits:
         MDL_bits(y_hat) = Joint_NLL_bits(demos U {y_hat} | z_rule) + KL_bits(z_rule).
     True answers share the demos' short rule -> lowest MDL bit-cost!

100% Rule-5 compliant: zero hand-coded ARC operators, zero access to withheld test outputs.
"""
import argparse
import copy
import gzip
import json
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MDLARC_SRC = Path(__file__).resolve().parents[2] / "data/arc/mdlARC/src"
sys.path.insert(0, str(MDLARC_SRC))

from build import build_model_and_data, load_checkpoint  # noqa: E402
from common import VOCAB_SIZE, compute_positions_3d, encode_context  # noqa: E402
from evaluate import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    rescore_selections,
    run_aaivr_on_results,
    run_split_inference,
)
from cyclic_rescore import _build_eval_cfg, evaluate_ranking  # noqa: E402
from per_task_ttt import _make_color_perm, _sample_ttt_batch  # noqa: E402


class VariationalLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a tiny variational rank-r LoRA rule adapter."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, prior_std: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.rank = rank
        self.prior_std = float(prior_std)
        self.scale = 1.0 / math.sqrt(rank)

        # Initialize posterior at the exact prior (mu=0, std=prior_std) -> 0.00 bits KL at step 0!
        # Use small deterministic init on a_mu (or zero b_mu) so initial delta is ~0 and KL starts ~0 bits.
        self.a_mu = nn.Parameter(torch.randn(rank, in_f) * (prior_std * 0.1))
        self.a_logstd = nn.Parameter(torch.full((rank, in_f), math.log(prior_std)))
        self.b_mu = nn.Parameter(torch.zeros(out_f, rank))
        self.b_logstd = nn.Parameter(torch.full((out_f, rank), math.log(prior_std)))
        self.sample_noise = True

    def reset_rule(self):
        with torch.no_grad():
            nn.init.normal_(self.a_mu, std=self.prior_std * 0.1)
            self.a_logstd.fill_(math.log(self.prior_std))
            self.b_mu.zero_()
            self.b_logstd.fill_(math.log(self.prior_std))

    def kl_nats(self) -> torch.Tensor:
        s0_sq = self.prior_std ** 2
        log_s0 = math.log(self.prior_std)
        kl = 0.0
        for mu, logstd in ((self.a_mu, self.a_logstd), (self.b_mu, self.b_logstd)):
            ls = logstd.clamp(-8.0, 1.0)
            var = torch.exp(2.0 * ls)
            kl = kl + 0.5 * ((var + mu.pow(2)) / s0_sq - 1.0 + 2.0 * (log_s0 - ls)).sum()
        return kl

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.training and self.sample_noise:
            a = self.a_mu + torch.exp(self.a_logstd.clamp(-8.0, 1.0)) * torch.randn_like(self.a_mu)
            b = self.b_mu + torch.exp(self.b_logstd.clamp(-8.0, 1.0)) * torch.randn_like(self.b_mu)
        else:
            a, b = self.a_mu, self.b_mu
        delta = F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * self.scale
        return y + delta


def attach_variational_rule_adapters(
    model: nn.Module,
    *,
    rank: int = 4,
    prior_std: float = 0.05,
    scope: str = "looped",
) -> List[VariationalLoRALinear]:
    """Freeze all base weights and attach variational rank-r LoRA rule adapters."""
    for p in model.parameters():
        p.requires_grad_(False)

    adapters: List[VariationalLoRALinear] = []
    if scope == "looped" and model.config.loop_iterations > 1:
        block_indices = list(range(model.config.loop_start_layer, model.config.loop_end_layer))
    else:
        block_indices = list(range(len(model.blocks)))

    for idx in block_indices:
        blk = model.blocks[idx]
        # Wrap attention qkv_proj, out_proj, and FFN projections inside each reasoning block
        for parent, attr in [
            (blk.attention, "qkv_proj"),
            (blk.attention, "out_proj"),
            (blk.ff, "fc_in"),
            (blk.ff, "fc_out"),
        ]:
            orig = getattr(parent, attr, None)
            if isinstance(orig, nn.Linear):
                wrapped = VariationalLoRALinear(orig, rank=rank, prior_std=prior_std).to(orig.weight.device)
                setattr(parent, attr, wrapped)
                adapters.append(wrapped)
    return adapters


def merge_adapters_into_eval_model(
    train_model: nn.Module,
    eval_model: nn.Module,
    base_state: Dict[str, torch.Tensor],
    adapters: List[VariationalLoRALinear],
    scope: str = "looped",
):
    """Materialize W_eff = W_base + scale * (B_mu @ A_mu) directly into eval_model (zero decode overhead!)."""
    eval_model.load_state_dict(base_state, strict=True)
    if scope == "looped" and train_model.config.loop_iterations > 1:
        block_indices = list(range(train_model.config.loop_start_layer, train_model.config.loop_end_layer))
    else:
        block_indices = list(range(len(train_model.blocks)))

    with torch.no_grad():
        for idx in block_indices:
            t_blk = train_model.blocks[idx]
            e_blk = eval_model.blocks[idx]
            for (t_parent, e_parent, attr) in [
                (t_blk.attention, e_blk.attention, "qkv_proj"),
                (t_blk.attention, e_blk.attention, "out_proj"),
                (t_blk.ff, e_blk.ff, "fc_in"),
                (t_blk.ff, e_blk.ff, "fc_out"),
            ]:
                mod = getattr(t_parent, attr, None)
                if isinstance(mod, VariationalLoRALinear):
                    e_lin = getattr(e_parent, attr)
                    dw = (mod.b_mu @ mod.a_mu) * mod.scale
                    e_lin.weight.add_(dw.to(e_lin.weight.dtype))


def _sample_joint_batch(
    pairs: List[dict],
    batch_size: int,
    max_seq_len: int,
    rng: torch.Generator,
    device: torch.device,
):
    """Same leave-one-out sampler, used over demos U {(x_test, y_hat)} for MDL candidate ranking."""
    return _sample_ttt_batch(pairs, batch_size, max_seq_len, rng, device)


def fit_variational_mdl_rule(
    model: nn.Module,
    adapters: List[VariationalLoRALinear],
    pairs: List[dict],
    device: torch.device,
    *,
    steps: int = 64,
    batch_size: int = 8,
    lr: float = 3e-3,
    kl_beta: float = 1e-4,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Fit compressed variational rule to `pairs` and return (first_nll, last_nll, kl_bits)."""
    for ad in adapters:
        ad.reset_rule()
        ad.sample_noise = True

    params = [p for ad in adapters for p in ad.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = torch.Generator()
    rng.manual_seed(seed)

    model.train()
    first_nll, last_nll = None, None
    for step in range(steps):
        frac = (step + 1) / max(1, steps)
        lr_mult = min(1.0, (step + 1) / max(1, int(0.15 * steps)))
        if frac > 0.15:
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.15) / 0.85))
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_mult

        batch = _sample_joint_batch(pairs, batch_size, int(model.config.max_seq_len), rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                **batch,
                compute_training_metrics=False,
                compute_mtp_loss=True,
                compute_next_latent_loss=False,
            )
            nll = out["loss"]
        kl = sum(ad.kl_nats() for ad in adapters)
        loss = nll + kl_beta * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        nv = float(out["output_loss"].item()) if out.get("output_loss") is not None else float(nll.item())
        if first_nll is None:
            first_nll = nv
        last_nll = nv

    with torch.no_grad():
        kl_bits = float(sum(ad.kl_nats() for ad in adapters).item()) / math.log(2.0)
    return first_nll or 0.0, last_nll or 0.0, kl_bits


@torch.no_grad()
def eval_joint_nll_bits(
    model: nn.Module,
    adapters: List[VariationalLoRALinear],
    pairs: List[dict],
    device: torch.device,
    *,
    num_views: int = 4,
    seed: int = 42,
) -> float:
    """Deterministic posterior-mean NLL (in total bits) across all leave-one-out pairs."""
    for ad in adapters:
        ad.sample_noise = False
    model.eval()
    max_seq_len = int(model.config.max_seq_len)
    rng = torch.Generator()
    rng.manual_seed(seed)
    views = [(v % 8, torch.arange(VOCAB_SIZE, dtype=torch.long) if v == 0 else _make_color_perm(rng)) for v in range(num_views)]

    seqs, seps, poss, dihs = [], [], [], []
    m = len(pairs)
    for i in range(m):
        ctx = [pairs[j] for j in range(m) if j != i]
        for dih, perm in views:
            toks, sep = encode_context(ctx, pairs[i], transform_index=dih, mapping=perm)
            trimmed = list(ctx)
            while len(trimmed) > 1 and toks.numel() > max_seq_len:
                trimmed.pop(0)
                toks, sep = encode_context(trimmed, pairs[i], transform_index=dih, mapping=perm)
            if toks.numel() > max_seq_len:
                continue
            seqs.append(toks)
            seps.append(sep)
            poss.append(compute_positions_3d(toks.unsqueeze(0)).squeeze(0))
            dihs.append(dih)

    total_nats = 0.0
    bs = 32
    for start in range(0, len(seqs), bs):
        sub_s = seqs[start : start + bs]
        lengths = torch.tensor([s.numel() for s in sub_s], dtype=torch.int32)
        cu = torch.zeros(len(sub_s) + 1, dtype=torch.int32)
        cu[1:] = lengths.cumsum(0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                input_ids=torch.cat(sub_s).to(device),
                example_ids=torch.zeros(len(sub_s), dtype=torch.int32, device=device),
                sep_indices=torch.tensor(seps[start : start + bs], dtype=torch.int32, device=device),
                dihedral_ids=torch.tensor(dihs[start : start + bs], dtype=torch.int32, device=device),
                positions_3d=torch.cat(poss[start : start + bs]).to(device),
                cu_seqlens=cu.to(device),
                max_seqlen=int(lengths.max().item()),
                compute_training_metrics=False,
                compute_mtp_loss=False,
                compute_next_latent_loss=False,
            )
        # output_loss is mean nats/token * num_output_tokens = total nats
        total_nats += float(out["output_loss"].item()) * float(out["num_output_tokens"].item())
    # Average across views -> total bits for one view of all pairs
    return (total_nats / max(1, num_views)) / math.log(2.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--challenges", required=True, type=Path)
    p.add_argument("--solutions", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--prior-std", type=float, default=0.05)
    p.add_argument("--kl-beta", type=float, default=1e-4)
    p.add_argument("--ttt-steps", type=int, default=64)
    p.add_argument("--ttt-batch-size", type=int, default=8)
    p.add_argument("--ttt-lr", type=float, default=3e-3)
    p.add_argument("--scope", choices=["looped", "all"], default="looped")
    p.add_argument("--max-augments", type=int, default=32)
    p.add_argument("--decode-batch-size", type=int, default=32)
    p.add_argument("--rescore-top-k", type=int, default=15)
    p.add_argument("--mdl-rank-top-k", type=int, default=5, help="Candidates per task to re-rank by Joint MDL compression (0=skip)")
    p.add_argument("--mdl-rank-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t_all = perf_counter()
    challenges = json.load(open(args.challenges))
    solutions = json.load(open(args.solutions))
    task_ids = sorted(solutions.keys())

    ckpt = load_checkpoint(args.checkpoint)
    cfg = _build_eval_cfg(ckpt, args.challenges, "cuda", max_augments=args.max_augments)
    cfg.checkpoint_path = args.checkpoint
    model, dataset, _, device, _ = build_model_and_data(
        cfg, checkpoint=ckpt, is_eval=True, eval_splits=("test",), build_dataloader=False, eval_task_ids=task_ids
    )
    eval_model = copy.deepcopy(model).to(device).eval()
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    adapters = attach_variational_rule_adapters(model, rank=args.rank, prior_std=args.prior_std, scope=args.scope)
    n_rule_params = sum(p.numel() for ad in adapters for p in ad.parameters() if p.requires_grad)
    n_base_params = sum(v.numel() for v in base_state.values())
    print(
        f"Variational MDL-Rule TTT: frozen base={n_base_params/1e6:.2f}M, "
        f"rule adapter={n_rule_params:,} floats ({100*n_rule_params/n_base_params:.2f}%), "
        f"rank={args.rank}, kl_beta={args.kl_beta}, steps={args.ttt_steps}",
        flush=True,
    )

    all_cands: Dict[Tuple[str, int], List[dict]] = {}
    mdl_scores: Dict[Tuple[str, int], List[float]] = {}
    records = []

    for idx, tid in enumerate(task_ids):
        t0 = perf_counter()
        demos = challenges[tid]["train"]
        # 1. Fit compressed variational rule on demos ONLY
        f_nll, l_nll, kl_bits = fit_variational_mdl_rule(
            model, adapters, demos, device,
            steps=args.ttt_steps, batch_size=args.ttt_batch_size,
            lr=args.ttt_lr, kl_beta=args.kl_beta, seed=args.seed + idx * 1009,
        )
        # 2. Merge posterior mean into eval_model and decode + forward rescore
        merge_adapters_into_eval_model(model, eval_model, base_state, adapters, scope=args.scope)
        eval_model.eval()
        split_results = run_split_inference(
            model=eval_model, dataset=dataset, split="test", device=device,
            augmentation_attempts=args.max_augments, batch_size=args.decode_batch_size,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS, task_ids=[tid],
            temperature=None, top_k=None, speculative=False,
        )
        selections = run_aaivr_on_results(split_results)
        selections = rescore_selections(
            eval_model, dataset, selections, device,
            batch_size=args.decode_batch_size, augmentation_attempts=args.max_augments,
            top_k=args.rescore_top_k, task_ids=[tid], split="test",
        )

        for sel in selections:
            key = (str(sel.task_id), int(sel.original_pair_index))
            cands = [
                {
                    "grid": c["grid"],
                    "count": int(c["count"]),
                    "log_likelihood": sel.log_likelihoods[j] if (sel.log_likelihoods and j < len(sel.log_likelihoods)) else None,
                }
                for j, c in enumerate(sel.ranked_candidates)
            ]
            all_cands[key] = cands

            # 3. Optional Solomonoff / Joint MDL Compression Ranking on top-K candidates
            if args.mdl_rank_top_k > 0:
                test_in = challenges[tid]["test"][key[1]]["input"]
                neg_mdl_list = []
                for cj, c in enumerate(cands[: args.mdl_rank_top_k]):
                    joint_pairs = demos + [{"input": test_in, "output": c["grid"]}]
                    _, _, c_kl_bits = fit_variational_mdl_rule(
                        model, adapters, joint_pairs, device,
                        steps=args.mdl_rank_steps, batch_size=args.ttt_batch_size,
                        lr=args.ttt_lr, kl_beta=args.kl_beta, seed=args.seed + 7777 + idx * 97,
                    )
                    nll_bits = eval_joint_nll_bits(model, adapters, joint_pairs, device, num_views=4, seed=args.seed + idx)
                    total_mdl_bits = nll_bits + c_kl_bits
                    neg_mdl_list.append(-total_mdl_bits)
                mdl_scores[key] = neg_mdl_list

            records.append({"task_id": key[0], "pair_index": key[1], "candidates": cands})

        truth = solutions[tid][0]
        c0 = all_cands[(tid, 0)]
        hit_fwd = truth in [x["grid"] for x in c0[:2]]
        oracle = any(x["grid"] == truth for x in c0)
        mdl_hit = False
        if (tid, 0) in mdl_scores:
            order = sorted(range(len(mdl_scores[(tid, 0)])), key=lambda j: -mdl_scores[(tid, 0)][j])
            mdl_hit = truth in [c0[j]["grid"] for j in order[:2]]
        print(
            f"[{idx+1:2d}/{len(task_ids)}] {tid} | NLL {f_nll:.3f}->{l_nll:.3f} KL={kl_bits:6.1f}b | "
            f"fwd={'HIT' if hit_fwd else 'miss'} mdl={'HIT' if mdl_hit else 'miss'} oracle={'HIT' if oracle else 'miss'} "
            f"({perf_counter() - t0:.1f}s)",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out_dir / "candidates.json.gz", "wt") as f:
        json.dump({"format": 1, "pairs": records}, f)

    print(f"\n=== Variational MDL-Rule TTT Summary ({perf_counter() - t_all:.1f}s total) ===")
    oracle_n = sum(
        1 for tid, tl in solutions.items() for pidx, tr in enumerate(tl)
        if any(c["grid"] == tr for c in all_cands.get((tid, pidx), []))
    )
    print(f"  Oracle@{args.max_augments}: {oracle_n}/{len(solutions)} ({100*oracle_n/len(solutions):.1f}%)")
    for mode, lam in [("votes", 0.0), ("fwd", 0.0), ("cyclic", 1.0), ("bidir", 0.5), ("bidir", 1.0), ("bidir", 2.0)]:
        sc, pct, sub = evaluate_ranking(all_cands, mdl_scores, solutions, lam, mode=mode)
        label = {"cyclic": "mdl_bits_only", "bidir": f"fwd+mdl(λ={lam:g})"}.get(mode, mode)
        print(f"  {label:18s}: {sc:5.2f}/{len(solutions)} ({pct:6.2f}%)")
        if mode == "fwd":
            json.dump(sub, open(args.out_dir / "submission_fwd.json", "w"))
        if mode == "cyclic":
            json.dump(sub, open(args.out_dir / "submission_mdl.json", "w"))


if __name__ == "__main__":
    main()
