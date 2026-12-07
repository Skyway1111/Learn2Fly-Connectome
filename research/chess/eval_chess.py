"""Exact DeepMind 10,000-puzzle evaluator and Stockfish Elo match suite for FlyChess."""

import csv
import math
import os
import sys
import time

import chess
import chess.engine
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import encode_fen, uci_to_idx


def encode_boards(boards: list[chess.Board]):
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int64)
    aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int64)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool):
    """(idx, move) pairs; under-promotions share queen slot and are omitted (same as DeepMind/Pawn)."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


class FlyChessEngine:
    def __init__(self, model, device: torch.device, batch: int = 1024):
        self.model = model
        self.device = device
        self.batch = batch

    @torch.no_grad()
    def logits(self, boards: list[chess.Board]):
        pieces, aux, flips = encode_boards(boards)
        pol_list, val_list = [], []
        for i in range(0, len(boards), self.batch):
            b_t = torch.from_numpy(pieces[i : i + self.batch]).to(self.device, non_blocking=True)
            a_t = torch.from_numpy(aux[i : i + self.batch]).to(self.device, non_blocking=True)
            p, v = self.model.forward(b_t, a_t)
            pol_list.append(p.float().cpu().numpy())
            val_list.append(torch.sigmoid(v.float()).cpu().numpy())
        return np.concatenate(pol_list, axis=0), np.concatenate(val_list, axis=0), flips

    @torch.no_grad()
    def best_moves(self, boards: list[chess.Board], temperature: float = 0.0, rng=None, avoid_repetition: bool = False):
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        out = []
        for b, logits, v, flip in zip(boards, pol, val, flips):
            legal = legal_moves(b, flip)
            if avoid_repetition and v > 0.6:
                fresh = []
                for idx, mv in legal:
                    b.push(mv)
                    if not b.is_repetition(2):
                        fresh.append((idx, mv))
                    b.pop()
                legal = fresh or legal
            scores = logits[[idx for idx, _ in legal]]
            if temperature > 0.0:
                probs = np.exp((scores - scores.max()) / temperature)
                k = (rng or np.random).choice(len(legal), p=probs / probs.sum())
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return out


@torch.no_grad()
def puzzle_accuracy(engine: FlyChessEngine, path: str = "data/chess/puzzles.csv", limit: int | None = None):
    """Exact DeepMind protocol: Moves[0] is opponent's setup move; engine plays every odd ply
    and must match the exact solution UCI (or deliver any legal checkmate)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        if need:
            preds = engine.best_moves([boards[i] for i in need])
            for i, mv in zip(need, preds):
                if mv.uci() != moves[i][ply]:
                    boards[i].push(mv)
                    solved[i] = boards[i].is_checkmate()
                else:
                    boards[i].push(mv)
        ply += 1
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved_arr = np.array(solved, dtype=bool)
    bands = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved_arr[m].mean()), int(m.sum()))
    return float(solved_arr.mean()), bands


def play_stockfish_match(
    engine: FlyChessEngine,
    stockfish_path: str,
    elo: int = 2000,
    games: int = 40,
    time_limit: float = 0.05,
    seed: int = 42,
):
    """Play `games` alternating-color games against UCI_LimitStrength Stockfish at `elo`."""
    rng = np.random.default_rng(seed)
    sf = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    sf.configure({"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 2, "Hash": 64})
    w = d = l = 0
    try:
        for gi in range(games):
            b = chess.Board()
            # 2 random legal half-moves opening diversity (same spirit as standard engine gauntlets)
            for _ in range(2):
                leg = list(b.legal_moves)
                b.push(leg[int(rng.integers(len(leg)))])
            us_white = (gi % 2 == 0)
            while not b.is_game_over(claim_draw=True) and b.fullmove_number <= 150:
                if b.turn == (chess.WHITE if us_white else chess.BLACK):
                    mv = engine.best_moves([b], avoid_repetition=True)[0]
                else:
                    mv = sf.play(b, chess.engine.Limit(time=time_limit)).move
                b.push(mv)
            res = b.result(claim_draw=True)
            if (res == "1-0" and us_white) or (res == "0-1" and not us_white):
                w += 1
            elif res == "1/2-1/2" or res == "*":
                d += 1
            else:
                l += 1
    finally:
        sf.quit()
    score = (w + 0.5 * d) / max(games, 1)
    elo_diff = 400.0 * math.log10(min(max(score, 0.01), 0.99) / (1.0 - min(max(score, 0.01), 0.99)))
    return {"elo": elo, "W": w, "D": d, "L": l, "score": score, "est_elo": elo + elo_diff}
