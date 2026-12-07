"""Stream Lichess Stockfish evals into zero-copy memmap `.bin` shards (strictly excluding DeepMind puzzles).

Usage:
    curl -sSL https://database.lichess.org/lichess_db_eval.jsonl.zst \
      | zstd -dc | python research/chess/prep.py --out data/chess/evals --max 60000000
"""

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import PAD_IDX, POS_DTYPE, TOP_K, encode_fen, fen_key, pv_wp_white, uci_to_idx

CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
POLICY_TAU = 0.02
EXCLUDE: set = set()


def puzzle_keys(path: str) -> set:
    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return keys


def init_worker(keys):
    global EXCLUDE
    EXCLUDE = keys


def parse_chunk(lines):
    n = len(lines)
    arr = np.empty(n, dtype=POS_DTYPE)
    arr["pol_idx"].fill(PAD_IDX)
    arr["pol_p"].fill(0.0)
    j = 0
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = d.get("fen")
        evals = d.get("evals")
        if not fen or not evals or fen_key(fen) in EXCLUDE:
            continue
        ev = max(evals, key=lambda e: (e["depth"], len(e["pvs"])))
        b, c, e, flip = encode_fen(fen)
        wps, moves = [], []
        for pv in ev["pvs"][:TOP_K]:
            ln = pv.get("line")
            if not ln:
                continue
            wp = pv_wp_white(pv)
            mv = ln.split()[0]
            if mv in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(mv, flip) // 64] == 6:
                mv = CASTLE_KING_TAKES_ROOK[mv]
            wps.append(1.0 - wp if flip else wp)
            moves.append(uci_to_idx(mv, flip))
        if not moves:
            continue
        best = max(wps)
        w = [math.exp((x - best) / POLICY_TAU) for x in wps]
        s = sum(w)
        arr["boards"][j] = b
        arr["aux"][j, 0] = c
        arr["aux"][j, 1] = e
        for k, (m, x) in enumerate(zip(moves, w)):
            arr["pol_idx"][j, k] = m
            arr["pol_p"][j, k] = x / s
        arr["value"][j] = wps[0]
        j += 1
    return arr[:j]


def chunks(stream, size):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/chess/evals")
    ap.add_argument("--max", type=int, default=60_000_000)
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--puzzles", default="data/chess/puzzles.csv")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 8) - 2))
    ap.add_argument("--skip-lines", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    keys = puzzle_keys(args.puzzles)
    print(f"Excluding {len(keys):,} DeepMind puzzle FEN positions (zero leakage)", flush=True)

    val_path = os.path.join(args.out, "val.bin")
    train_path = os.path.join(args.out, "train.bin")
    f_val = open(val_path, "wb")
    f_train = open(train_path, "wb")

    val_n = 0
    train_n = 0
    t0 = time.time()
    last_log = t0
    stream = itertools.islice(sys.stdin, args.skip_lines, None)

    with Pool(args.workers, initializer=init_worker, initargs=(keys,)) as pool:
        for res in pool.imap(parse_chunk, chunks(stream, 20_000)):
            if len(res) == 0:
                continue
            if val_n < args.val:
                need = args.val - val_n
                if len(res) <= need:
                    f_val.write(res.tobytes())
                    val_n += len(res)
                    continue
                else:
                    f_val.write(res[:need].tobytes())
                    val_n += need
                    res = res[need:]
                    f_val.flush()
                    print(f"Wrote val.bin ({val_n:,} positions)", flush=True)
            rem = args.max - train_n
            if len(res) > rem:
                res = res[:rem]
            f_train.write(res.tobytes())
            train_n += len(res)
            now = time.time()
            if now - last_log >= 5.0 or train_n >= args.max:
                rate = train_n / max(now - t0, 1e-6)
                print(f"train.bin: {train_n:,} / {args.max:,} ({100*train_n/args.max:.1f}%) | {rate:,.0f} pos/s | {now-t0:.0f}s", flush=True)
                last_log = now
            if train_n >= args.max:
                break

    f_val.close()
    f_train.close()
    meta = {"val_n": val_n, "train_n": train_n, "itemsize": int(POS_DTYPE.itemsize)}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done: val={val_n:,}, train={train_n:,} ({train_n * POS_DTYPE.itemsize / 1e9:.2f} GB)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
