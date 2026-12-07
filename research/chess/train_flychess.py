"""Train FlyChess (100% Zero-Backprop Searchless Chess Brain) on Lichess Stockfish evals.

Evaluates on DeepMind's official 10,000-puzzle benchmark (zero leakage) and Stockfish 19.
"""

import argparse
import json
import math
import os
import sys
import time

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import PAD_IDX, POS_DTYPE
from eval_chess import FlyChessEngine, play_stockfish_match, puzzle_accuracy
from flychess_model import FlyChessBrain


def open_memmap(path: str):
    n = os.path.getsize(path) // POS_DTYPE.itemsize
    return np.memmap(path, dtype=POS_DTYPE, mode="r", shape=(n,))


def extract_batch_np(mm, idx: np.ndarray):
    sl = mm[idx]
    boards = np.array(sl["boards"], dtype=np.int64, copy=True)
    aux = np.array(sl["aux"], dtype=np.int64, copy=True)
    pol_idx = np.array(sl["pol_idx"], dtype=np.int64, copy=True)
    pol_idx[pol_idx == PAD_IDX] = 0
    pol_p = np.array(sl["pol_p"], dtype=np.float32, copy=True)
    value = np.array(sl["value"], dtype=np.float32, copy=True)
    return boards, aux, pol_idx, pol_p, value


@torch.no_grad()
def evaluate_split(model: FlyChessBrain, val_mm, device: torch.device, batch_size: int = 2048):
    n = len(val_mm)
    tot_pl = tot_vl = tot_acc = 0.0
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        b_np, a_np, pi_np, pp_np, v_np = extract_batch_np(val_mm, np.arange(i, j))
        b_t = torch.from_numpy(b_np).to(device, non_blocking=True)
        a_t = torch.from_numpy(a_np).to(device, non_blocking=True)
        pi_t = torch.from_numpy(pi_np).to(device, non_blocking=True)
        pp_t = torch.from_numpy(pp_np).to(device, non_blocking=True)
        v_t = torch.from_numpy(v_np).to(device, non_blocking=True)
        pol, vl_logit = model.forward(b_t, a_t)
        log_p = F.log_softmax(pol.float(), dim=-1)
        pl = -(log_p.gather(1, pi_t) * pp_t).sum(dim=-1).sum().item()
        vl = F.binary_cross_entropy_with_logits(vl_logit.float(), v_t, reduction="sum").item()
        acc = (pol.argmax(dim=-1) == pi_t[:, 0]).float().sum().item()
        tot_pl += pl
        tot_vl += vl
        tot_acc += acc
    return tot_pl / n, tot_vl / n, tot_acc / n


def save_checkpoint(model: FlyChessBrain, path: str, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "kp_params": {k: v.detach().cpu() for k, v in model.kp_params.items()},
        "meta": meta,
        "cfg": dict(
            dim=model.D, layers=model.L, heads=model.H, mlp_mult=model.mlp_dim // model.D,
            policy_dim=model.policy_dim, value_dim=model.value_dim,
            use_mb=model.use_mb, learn_mode=model.learn_mode,
            local_stride=model.local_stride, shared_head=model.shared_head,
            aux_head_w=model.aux_head_w, temp_start=model.temp_start, no_mirror=model.no_mirror,
        ),
    }
    if model.use_mb:
        state["mb_table"] = model.mb.table.detach().cpu().half()
        state["mb_counts"] = model.mb.counts.detach().cpu()
    torch.save(state, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="flychess_v1")
    ap.add_argument("--data", default="data/chess/evals")
    ap.add_argument("--puzzles", default="data/chess/puzzles.csv")
    ap.add_argument("--stockfish", default="data/chess/stockfish/stockfish-linux-x86-64-universal")
    ap.add_argument("--positions", type=int, default=60_000_000)
    ap.add_argument("--budget-sec", type=float, default=0.0, help="If >0, stop when training time reaches this")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--microbatch", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--mlp-mult", type=int, default=4)
    ap.add_argument("--policy-dim", type=int, default=64)
    ap.add_argument("--mb-scale", type=int, default=2)
    ap.add_argument("--no-mb", action="store_true")
    ap.add_argument("--mode", choices=["kp", "local"], default="kp")
    ap.add_argument("--local-stride", type=int, default=1)
    ap.add_argument("--separate-heads", action="store_true", help="Use separate per-layer local heads instead of Shared-Head Residual Boosting")
    ap.add_argument("--aux-head-w", type=float, default=0.0, help="Shared-head gradient weight from intermediate layers")
    ap.add_argument("--temp-start", type=float, default=1.0, help="Depth-scheduled softmax temperature at layer 0 (anneals to 1.0 at top)")
    ap.add_argument("--no-mirror", action="store_true", help="Pure random B init (cos~0.0), zero pre-training weight mirroring")
    ap.add_argument("--nonlinear-local-head", action="store_true", help="Add 1-layer residual MLP projector before each separate local head")
    ap.add_argument("--muon-lr", type=float, default=0.025)
    ap.add_argument("--adam-lr", type=float, default=3.5e-3)
    ap.add_argument("--mb-lr", type=float, default=0.15)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--decay-frac", type=float, default=0.35)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--stockfish-games", type=int, default=0)
    ap.add_argument("--stockfish-elo", type=int, default=2200)
    ap.add_argument("--resume", default="", help="Path to checkpoint .pt to resume weights + ChessMB from")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    model = FlyChessBrain(
        device,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        mlp_mult=args.mlp_mult,
        policy_dim=args.policy_dim,
        mb_scale=args.mb_scale,
        use_mb=not args.no_mb,
        learn_mode=args.mode,
        local_stride=args.local_stride,
        shared_head=not args.separate_heads,
        aux_head_w=args.aux_head_w,
        temp_start=args.temp_start,
        no_mirror=args.no_mirror,
        nonlinear_local_head=args.nonlinear_local_head,
        seed=args.seed,
    )
    fwd_p, mb_syn = model.param_summary()
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for k, v in ck["kp_params"].items():
                if k in model.kp_params:
                    model.kp_params[k].copy_(v.to(device))
            if model.use_mb and "mb_table" in ck:
                model.mb.table.copy_(ck["mb_table"].float().to(device))
            if model.use_mb and "mb_counts" in ck:
                model.mb.counts.copy_(ck["mb_counts"].to(device))
            model.refresh_bf16_cache()
        print(f"Resumed weights + ChessMB from {args.resume} (prev meta: {ck.get('meta', {})})", flush=True)
    print(
        f"FlyChess [{args.name}] | mode={args.mode} stride={args.local_stride} "
        f"shared_head={not args.separate_heads} aux_hw={args.aux_head_w} temp0={args.temp_start} no_mirror={args.no_mirror} | "
        f"Cortical: {fwd_p/1e6:.2f}M | ChessMB: {mb_syn/1e6:.1f}M | "
        f"D={args.dim} L={args.layers} H={args.heads} MLP={args.dim*args.mlp_mult} B={args.batch}",
        flush=True,
    )
    print(f"Step 0 init alignment: {json.dumps(model.alignment_metrics())}", flush=True)

    train_mm = open_memmap(os.path.join(args.data, "train.bin"))
    val_mm = open_memmap(os.path.join(args.data, "val.bin"))
    n_train = len(train_mm)
    print(f"Loaded memmap: train={n_train:,} positions, val={len(val_mm):,} positions", flush=True)

    # Chunk-shuffled index generator: fast sequential page-cache reads with global shuffling!
    block_sz = 16384
    n_blocks = n_train // block_sz
    rng = np.random.default_rng(args.seed)

    def make_block_order():
        return rng.permutation(n_blocks)

    block_order = make_block_order()
    b_ptr = 0
    buf_arr = None
    buf_pos = 0

    def next_batch_np(bs: int):
        nonlocal block_order, b_ptr, buf_arr, buf_pos
        if buf_arr is None or buf_pos + bs > len(buf_arr):
            if b_ptr + 4 > n_blocks:
                block_order = make_block_order()
                b_ptr = 0
            parts = []
            for k in range(4):
                bi = int(block_order[b_ptr + k])
                parts.append(np.array(train_mm[bi * block_sz : (bi + 1) * block_sz], copy=True))
            b_ptr += 4
            buf_arr = np.concatenate(parts)
            rng.shuffle(buf_arr)
            buf_pos = 0
        sl = buf_arr[buf_pos : buf_pos + bs]
        buf_pos += bs
        boards = sl["boards"].astype(np.int64, copy=False)
        aux = sl["aux"].astype(np.int64, copy=False)
        pol_idx = sl["pol_idx"].astype(np.int64, copy=True)
        pol_idx[pol_idx == PAD_IDX] = 0
        pol_p = sl["pol_p"].astype(np.float32, copy=False)
        value = sl["value"].astype(np.float32, copy=False)
        return boards, aux, pol_idx, pol_p, value

    accum_steps = args.batch // args.microbatch
    assert accum_steps >= 1
    total_steps = args.positions // args.batch
    decay_start = int(total_steps * (1.0 - args.decay_frac))

    def get_lrm(step: int, elapsed: float) -> float:
        if args.budget_sec > 0:
            prog = min(elapsed / args.budget_sec, 1.0)
            if step < args.warmup:
                return (step + 1) / float(args.warmup)
            if prog < 1.0 - args.decay_frac:
                return 1.0
            return max((1.0 - prog) / args.decay_frac, 0.01)
        if step < args.warmup:
            return (step + 1) / float(args.warmup)
        if step < decay_start:
            return 1.0
        return max((total_steps - step) / float(max(total_steps - decay_start, 1)), 0.01)

    os.makedirs("data/chess/checkpoints", exist_ok=True)
    log_path = f"data/chess/checkpoints/{args.name}.jsonl"
    log_f = open(log_path, "w")

    run_pl = run_vl = run_acc = 0.0
    run_n = 0
    best_val_pl = float("inf")
    t_train = 0.0
    t_wall = time.time()
    step = 0

    while True:
        step += 1
        torch.cuda.synchronize()
        ts0 = time.time()
        lrm = get_lrm(step, t_train)

        step_pl = step_vl = step_acc = 0.0
        for _ in range(accum_steps):
            b_np, a_np, pi_np, pp_np, v_np = next_batch_np(args.microbatch)
            b_t = torch.from_numpy(b_np).to(device, non_blocking=True)
            a_t = torch.from_numpy(a_np).to(device, non_blocking=True)
            pi_t = torch.from_numpy(pi_np).to(device, non_blocking=True)
            pp_t = torch.from_numpy(pp_np).to(device, non_blocking=True)
            v_t = torch.from_numpy(v_np).to(device, non_blocking=True)
            pl, vl, acc = model.forward_and_learn(
                b_t, a_t, pi_t, pp_t, v_t,
                value_weight=args.value_weight,
                mb_lr=args.mb_lr * lrm,
                accum_div=float(accum_steps),
            )
            step_pl += float(pl.item()) / accum_steps
            step_vl += float(vl.item()) / accum_steps
            step_acc += float(acc.item()) / accum_steps

        model.step_local_optimizer(
            lr=args.adam_lr * lrm,
            muon_lr=args.muon_lr * lrm,
            wd=args.wd * lrm,
        )
        torch.cuda.synchronize()
        dt = time.time() - ts0
        if step > 3:
            t_train += dt

        run_pl += step_pl; run_vl += step_vl; run_acc += step_acc; run_n += 1

        if step in (10, 25, 50, 100, 250, 500, 1000, 2000) or step % 4000 == 0:
            am = model.alignment_metrics()
            print(f"ALIGN step={step} {json.dumps(am)}", flush=True)
            log_f.write(json.dumps({"align_step": step, **am}) + "\n")
            log_f.flush()

        if step % 200 == 0 or step == 5:
            pos_s = (step * args.batch) / max(time.time() - t_wall, 1e-6)
            print(
                f"step {step:06d} ({step*args.batch/1e6:5.2f}M pos) | "
                f"pol {run_pl/run_n:.4f} val {run_vl/run_n:.4f} acc {100*run_acc/run_n:.2f}% | "
                f"lrm {lrm:.2f} | {dt*1000:.1f}ms | {pos_s:,.0f} pos/s | {t_train:.0f}s",
                flush=True,
            )
            run_pl = run_vl = run_acc = 0.0; run_n = 0

        done = (args.budget_sec > 0 and t_train >= args.budget_sec) or (args.budget_sec == 0 and step >= total_steps)
        if step % args.eval_every == 0 or done:
            v_pl, v_vl, v_acc = evaluate_split(model, val_mm, device)
            rec = {
                "step": step,
                "seen": step * args.batch,
                "train_sec": round(t_train, 1),
                "val_pol": round(v_pl, 5),
                "val_val": round(v_vl, 5),
                "val_acc": round(v_acc, 5),
                "vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
            }
            if v_pl < best_val_pl:
                best_val_pl = v_pl
                save_checkpoint(model, f"data/chess/checkpoints/{args.name}_best.pt", rec)
            if step % args.puzzles_every == 0 or done:
                lim = None if done else 1000
                p_acc, p_bands = puzzle_accuracy(FlyChessEngine(model, device), path=args.puzzles, limit=lim)
                rec["puzzles_n"] = 10000 if lim is None else lim
                rec["puzzles_acc"] = round(p_acc, 5)
                rec["puzzle_bands"] = {k: [round(v[0], 4), v[1]] for k, v in p_bands.items()}
            print("EVAL", json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
        if done:
            break

    # Final KP alignment report
    c_pq = float(F.cosine_similarity(model.B_pq.flatten(), model.W_pq.T.flatten(), dim=0))
    c_l0 = float(F.cosine_similarity(model.blocks[0]["Bqkv"].flatten(), model.blocks[0]["Wqkv"].T.flatten(), dim=0))
    c_top = float(F.cosine_similarity(model.blocks[-1]["Bu"].flatten(), model.blocks[-1]["Wu"].T.flatten(), dim=0))
    print(f"KP-NorMuon alignment (ZERO weight transport): B_pq={c_pq:.4f}, B_qkv0={c_l0:.4f}, B_u_top={c_top:.4f}", flush=True)
    print(f"peak_vram_mb: {torch.cuda.max_memory_allocated()/1048576.0:.1f}", flush=True)

    if args.stockfish_games > 0 and os.path.exists(args.stockfish):
        res = play_stockfish_match(
            FlyChessEngine(model, device), args.stockfish,
            elo=args.stockfish_elo, games=args.stockfish_games,
        )
        print("STOCKFISH_MATCH", json.dumps(res), flush=True)
        log_f.write(json.dumps({"stockfish": res}) + "\n")
        log_f.flush()
    log_f.close()


if __name__ == "__main__":
    main()
