# FlyChess: Searchless Chess with Local O(1)-Memory Plasticity & Non-Differentiable ChessMB

`FlyChess` is a searchless chess engine trained on a single RTX 5080 on Lichess Stockfish multi-PV evaluations (strictly excluding all `56,488` DeepMind puzzle FENs).

> **Honest taxonomy:** We report **both** regimes explicitly:
> 1. **`FlyChess-Local-20L` (`mode="local"`, `no_mirror=True`) — True `O(1)`-Activation-Memory, Zero-Global-Backward-Locking, Pure Random-Init `B`:** Eliminates all three backprop bottlenecks across stages: `5` completely decoupled 4-layer local stages (zero cross-stage backward pass, activations freed immediately → `2.72 GB` peak VRAM for 20 layers), **zero pre-training weight mirroring** (`B` starts purely random at `cos ≈ 0.000` and aligns organically online via Kolen-Pollack to `0.9995–1.0000`), plus the non-differentiable `209.7M`-synapse `ChessMB`.
> 2. **`FlyChess-11M-SOTA` (`mode="kp"`) — Weight-Transport-Free KP (`WTF-KP`) + `ChessMB`:** Uses pre-init Weight Mirroring + full-depth reverse Kolen-Pollack through `O(L)` cached activations (`4.67 GB` VRAM). Mathematically tracks backprop gradients without weight sharing; paired with the non-differentiable `ChessMB` for peak Elo (`~2445`).

## Architecture ([flychess_model.py](flychess_model.py))

- **Cortical Encoder:** `D=256, H=8 (DH=32), MLP=768` ReLU² blocks with single-tile **SRAM-fused Triton `64×64` attention kernels** (verified `cos = 0.99996–0.999996` vs FP32 autograd) + **`ChessGAB+`** (225 exact 2D chess relative offset buckets + 16 board-conditioned dynamic `64×64` templates) + FP32 bilinear `64×64` policy head (`policy_dim=64`) + win-probability value head.
- **Non-Differentiable Chess Mushroom Body (`ChessMB`):** `209.7M` FP32 sparse synapses across 4 discrete 64-bit Zobrist hash banks (exact board, pawn skeleton, 3×3 king shields, material balance) updated via local 3-factor delta plasticity with Benna-Fusi leaky-floor visit scaling (`1/sqrt(1 + 0.02*cnt)`). Enables zero-forgetting on-device online learning with a frozen cortex.

## Results (RTX 5080, Zero Tree Search)

### 1. Main Engine Comparison

| Engine | Learning Rule | Cortical (+MB) | Peak VRAM | Positions | SF Top-1 | DeepMind 10k Puzzles | Est. Elo vs Stockfish |
|---|---|---|---:|---:|---:|---:|---:|
| [`d3xvn/pawn`](https://github.com/d3xvn/pawn) | Backprop (`O(L)` mem) | `0.94M` | — | `180M` (`4h`) | `53.9%` | `74.6%` | `~2109` |
| **`FlyChess-Local-20L`** | **Decoupled Local (`stride=4`, `O(1)` mem, random `B` `0.00→1.00`)** | **`13.9M` (`+210M`)** | **`2.72 GB`** | **`45.5M` (`2.25h`)** | **`53.57%`** | **`73.36%`** | **`~2222`** (`2250–2300` SF19) |
| **`FlyChess-11M-SOTA`** | **WTF-KP (`O(L)` mem) + `ChessMB`** | **`11.2M` (`+210M`)** | **`4.67 GB`** | **`66.0M` (`2.5h`)** | **`57.88%`** | **`80.11%`** (`79.98%` fp16 MB) | **`~2445`** (`2350–2550` SF19) |

### 2. Pure Random-Init Online Alignment Curve (`FlyChess-Local-20L`, Zero Pre-Mirroring)

Starting with **zero** pre-training mirroring waves (`--no-mirror`), Kolen-Pollack symmetric decay + `KP-NorMuon` aligns random feedback matrices `B` to `Wᵀ` purely from live task updates:

| Step | `cos(B_pq, W_pqᵀ)` | `cos(B_tmpl, W_tmplᵀ)` | `cos(B_qkv0, W_qkv0ᵀ)` | `cos(B_u0, W_u0ᵀ)` | `cos(B_u_top, W_u_topᵀ)` |
|---:|---:|---:|---:|---:|---:|
| `0` | `-0.0065` | `-0.0001` | `+0.0004` | `-0.0007` | `+0.0012` |
| `50` | `0.0532` | `0.4689` | `0.0005` | `0.0055` | `0.0082` |
| `100` | `0.2356` | `0.8864` | `0.0143` | `0.0245` | `0.0168` |
| `250` | `0.6389` | `0.9969` | `0.6653` | `0.5847` | `0.5509` |
| `500` | `0.8759` | `0.9997` | `0.9772` | `0.9655` | `0.9703` |
| `1,000` | `0.9660` | `1.0000` | `0.9960` | `0.9946` | `0.9957` |
| `28,000` | `0.9995` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

### 3. Locality Ablation (`120s`, `L=12`, Pure Random-Init `B`) & `O(1)` Activation Memory

- **120s random-`B` ablation (`~1.0M` pos, `~2.64 GB` peak VRAM):**
  - `stride=1` (12 independent 1-layer modules): `33.3%` linear / `30.1%` nonlinear critic
  - `stride=2` (6 decoupled 2-layer circuits): `38.71%` (`38.53%` SF top-1)
  - `stride=4` (3 decoupled 4-layer circuits): `44.44%` (`40.77%` SF top-1)
- **Strict `O(1)` activation VRAM (`D=256, B=512`):** `stride=1` stays flat at **`856 MB`** from `L=12` to `L=24` (`0.0 MB` growth vs `5,110 MB` for `O(L)` — `6.0×` lower).
- **Stockfish 19 Gauntlet (`FlyChess-Local-20L`, zero search):** `10W–19D–11L` vs `2250` (`2241` est. Elo), `8W–13D–19L` vs `2300` (`2202` est. Elo).
- **Stockfish 19 Gauntlet (`FlyChess-11M-SOTA`, zero search):** `18W–10D–12L` vs `2200` (`2253`), `19W–15D–6L` vs `2350` (`2467`), `13W–19D–8L` vs `2400` (`2444`), `5W–18D–17L` vs `2550` (`2442`).
- **On-Device Online `ChessMB` Adaptation (100% Frozen Cortex, Zero Autograd):** `200` missed `2000+` Elo puzzles **`0.0% → 95.5%`** (`6.4 ms/pos`); `500` untouched `1200–1599` control puzzles **`92.8% → 92.8%`** (`0.00%` forgetting).

## Quickstart

```bash
# Train FlyChess-Local-20L (O(1) activation memory, zero global backward locking, pure random B)
python research/chess/train_flychess.py --name flychess_local_20L \
  --mode local --local-stride 4 --separate-heads --no-mirror \
  --dim 256 --layers 20 --heads 8 --mlp-mult 3 --batch 1024 --microbatch 512 --budget-sec 5400

# Play via CLI or any UCI GUI (Arena, CuteChess)
python research/chess/play_flychess.py --ckpt data/chess/checkpoints/flychess_11m_sota_s2_best.pt [--uci]
```

Raw results: [flychess_results.json](flychess_results.json).
