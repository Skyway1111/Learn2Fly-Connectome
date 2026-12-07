"""Play against FlyChess (100% Zero-Backprop Searchless Chess Engine) via UCI or CLI."""

import argparse
import os
import sys

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_online_and_elo import load_flychess
from eval_chess import FlyChessEngine


def run_uci(engine: FlyChessEngine):
    board = chess.Board()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "uci":
            print("id name FlyChess-ZeroBP")
            print("id author Learn2Fly-Connectome")
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            if parts[1] == "startpos":
                board = chess.Board()
                idx = 2
            elif parts[1] == "fen":
                fen = " ".join(parts[2:8])
                board = chess.Board(fen)
                idx = 8
            else:
                idx = len(parts)
            if idx < len(parts) and parts[idx] == "moves":
                for mv in parts[idx + 1 :]:
                    board.push_uci(mv)
        elif cmd == "go":
            mv = engine.best_moves([board], avoid_repetition=True)[0]
            print(f"bestmove {mv.uci()}", flush=True)
        elif cmd == "quit":
            break


def run_cli(engine: FlyChessEngine, play_white: bool):
    board = chess.Board()
    while not board.is_game_over(claim_draw=True):
        print(board)
        print()
        if board.turn == (chess.WHITE if play_white else chess.BLACK):
            while True:
                s = input("Your move (UCI e.g. e2e4, or 'quit'): ").strip()
                if s == "quit":
                    return
                try:
                    mv = chess.Move.from_uci(s)
                    if mv in board.legal_moves:
                        board.push(mv)
                        break
                except ValueError:
                    pass
                print("Illegal move, try again.")
        else:
            mv = engine.best_moves([board], avoid_repetition=True)[0]
            print(f"FlyChess plays: {mv.uci()}")
            board.push(mv)
    print(board)
    print("Result:", board.result(claim_draw=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/chess/checkpoints/flychess_11m_sota_best.pt")
    ap.add_argument("--uci", action="store_true", help="Run as a standard UCI chess engine")
    ap.add_argument("--black", action="store_true", help="Play as Black in CLI mode")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_flychess(args.ckpt, device)
    engine = FlyChessEngine(model, device, batch=64)
    if args.uci:
        run_uci(engine)
    else:
        run_cli(engine, play_white=not args.black)


if __name__ == "__main__":
    main()
