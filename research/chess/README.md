# FlyChess: 100% Zero-Backprop Searchless Chess Engine

`FlyChess` is a **100% Zero-Backprop** (`torch.no_grad()`, zero `loss.backward()`, zero PyTorch autograd, zero weight transport) searchless chess engine trained on a single RTX 5080 (`4.67 GB` VRAM) on Lichess Stockfish multi-PV evaluations (strictly excluding all `56,488` DeepMind puzzle FENs).

## Architecture

- **Cortical Encoder ([flychess_model.py](flychess_model.py)):** 16-layer `D=256, H=8 (DH=32), MLP=768` ReLU² encoder (`11.20M` cortical params) with single-tile **SRAM-fused Triton `64×64` attention kernels** (`_flash_chess64_fwd/bwd_kernel`, verified `cos = 0.99996–0.999996` vs FP32 autograd) + **`ChessGAB+`** (225-bucket exact 2D chess relative offset bias + board-conditioned dynamic attention bias over 16 shared `64×64` templates) + FP32 bilinear `64×64` policy head (`policy_dim=64`) + win-probability value head.
- **Zero-Backprop Plasticity:** Independent feedback matrices aligned via developmental spontaneous-activity waves and trained with transpose-symmetric **`KP-NorMuon` + Cautious WD** (`B_qkv0 = 1.0000`, `B_u_top = 1.0000`, `B_pq = 0.9950` — zero weight transport).
- **Non-Differentiable Chess Mushroom Body (`ChessMB`):** `209.7M` FP32 sparse synapses across 4 discrete 64-bit Zobrist hash banks (exact board, pawn skeleton, 3×3 king-safety shields, material balance) updated via local 3-factor delta plasticity with Benna-Fusi leaky-floor visit scaling (`1/sqrt(1 + 0.02*cnt)`). Enables instant on-device online learning with zero autograd and zero forgetting.
- **Two Zero-BP Modes:** `mode="kp"` (full-depth reverse Kolen-Pollack) and `mode="local"` (zero backward locking, `O(1)`-depth inference-level activation memory).

## Results (RTX 5080, Zero Tree Search, Zero Backprop)

### 1. SOTA Searchless Chess (`FlyChess-11M-SOTA`, `66M` Lichess Stockfish Positions, `2.5h`)

| Engine | Paradigm | Params (+MB) | Train Positions | Stockfish Top-1 | DeepMind 10k Puzzles | Est. Elo vs Stockfish |
|---|---|---|---:|---:|---:|---:|
| [`d3xvn/pawn`](https://github.com/d3xvn/pawn) | Backprop (Muon+AdamW) | `0.94M` | `180M` (`4h`) | `53.9%` | `74.6%` | `~2109` |
| `FlyChess-11M` Stage 1 (`1h`) | **100% Zero-BP** | `11.2M` (`+210M`) | `26.4M` (`1h`) | `55.40%` | `76.24%` | `~2147` (`2200` SF) |
| **`FlyChess-11M-SOTA` (`2.5h`)** | **100% Zero-BP** | **`11.2M` (`+210M`)** | **`66.0M` (`2.5h`)** | **`57.88%`** | **`80.11%`** (`79.98%` fp16 MB) | **`~2445`** (`2350–2550` SF19) |

**DeepMind 10,000-Puzzle Breakdown (`80.11%` live / `79.98%` reloaded):**
`400–799`: `99.1%` | `800–1199`: `96.2%` | `1200–1599`: `89.4%` | `1600–1999`: `74.6%` | `2000–2399`: `47.2%` | `2400–2799`: `18.6%` (`19.4%` reloaded).

**Stockfish 19 `UCI_LimitStrength` Gauntlet (40 alternating-color games each, zero search):**
- vs Stockfish `2200`: `18W – 10D – 12L` (`57.5%`, est. `2253`)
- vs Stockfish `2350`: `19W – 15D – 6L` (`66.2%`, est. `2467`)
- vs Stockfish `2400`: `13W – 19D – 8L` (`56.2%`, est. `2444`)
- vs Stockfish `2550`: `5W – 18D – 17L` (`35.0%`, est. `2442`)

### 2. True Zero-Backprop Structural Advantages

- **`O(1)` Inference-Level Activation Memory (`mode="local"`, zero backward locking, `B=512`):**
  - `L=12` (`8.47M`): `train_act = 856 MB` vs `KP`'s `2,773 MB` (`3.2×` lower).
  - `L=24` (`16.65M`): `train_act = 856 MB` (**`0.0 MB` increase for doubling depth!**) vs `KP`'s `5,110 MB` (`6.0×` lower).
  - In a `300s` (`2.6M`-pos) run (`2.63 GB` peak VRAM), `mode="local"` (`stride=2`) reaches `44.50%` Stockfish top-1 and **`52.94%`** on all 10,000 DeepMind puzzles (`mode="kp"` reaches `60.63%` in `3.81 GB`).
- **On-Device Online `ChessMB` Adaptation (100% Frozen Cortex, Zero Autograd):**
  - `200` missed `2000+` Elo puzzles: **`0.0% → 95.5%`** (`191 / 200`, `6.4 ms/pos`).
  - `500` untouched `1200–1599` control puzzles: **`92.8% → 92.8%`** (`0.00%` catastrophic forgetting).

## Quickstart

```bash
# 1. Stream Lichess Stockfish evals (strictly excluding DeepMind puzzles)
curl -sSL https://database.lichess.org/lichess_db_eval.jsonl.zst \
  | zstd -dc | python research/chess/prep.py --out data/chess/evals --max 60000000

# 2. Train FlyChess (100% Zero-BP)
python research/chess/train_flychess.py --name flychess_11m_sota \
  --dim 256 --layers 16 --heads 8 --mlp-mult 3 --batch 1024 --microbatch 512 --budget-sec 3600

# 3. Evaluate 10k DeepMind puzzles, Stockfish 19 gauntlet, and Online ChessMB adaptation
python research/chess/bench_online_and_elo.py --ckpt data/chess/checkpoints/flychess_11m_sota_s2_best.pt

# 4. Play via CLI or any UCI GUI (Arena, CuteChess)
python research/chess/play_flychess.py --ckpt data/chess/checkpoints/flychess_11m_sota_s2_best.pt [--uci]
```

Raw evaluation JSON: [flychess_results.json](flychess_results.json).
