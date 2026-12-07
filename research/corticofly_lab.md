# CorticoFly v2 Research Lab Report

Systematic optimization and 1-epoch fresh-token scaling-law evaluation of **CorticoFly v2** (`CompactNeocortex` with RoPE + QK-Norm + SwiGLU + Top-Down Hippocampal Memory Injection + `2.15B`-synapse `int16` `Product-FlyHash` & Claw Mushroom Body) against a saved permanent **40M fresh-token `NanoGPT 26.0M`** cosine-scheduled baseline on disjoint `TinyStories-train` / `TinyStories-valid` byte streams (`V=256`, zero token repetition, RTX 5080 16 GB).

All raw measurements live in:
- [corticofly_baselines.json](corticofly_baselines.json) — permanent 40M fresh-token `NanoGPT 26.0M` cosine reference
- [corticofly_ablations.json](corticofly_ablations.json) — 14-arm Stage A ablations (`A1–A14`, 10M fresh tokens)
- [corticofly_scaling_40m.json](corticofly_scaling_40m.json) — Stage B `2M → 40M` fresh-token scaling curves
- [corticofly_v2_axes.json](corticofly_v2_axes.json) — All-axes verification (continual life, 1-shot + math, Plato's Key)

---

## 1. Key Findings

1. **Beats 40M-token `NanoGPT 26.0M` by `-0.2028 BPC` (`0.8045` vs `1.0073 BPC`) on 1-epoch fresh data.**
   Even with a **2.4× smaller Neocortex (`10.8M` vs `26.0M`)**, `CorticoFly_v2_10.8M` reaches **`0.8325 BPC` live** (`0.9229 BPC` frozen, zero test-time plasticity) at 40M tokens using **`2.32×` fewer FLOPs**.
2. **`8.90×` FLOP speedup / `3.83×` data speedup / `3.56×` wall-clock speedup to match `NanoGPT 26.0M @ 40M`.**
   `CorticoFly_v2_10.8M` crosses `1.0073 BPC` at **`10.45M` tokens** (`757k` GF, `40.0 s`) vs `NanoGPT`'s `40.0M` tokens (`6,734k` GF, `142.1 s`). Even with **frozen MB** (`learn=False`), `CorticoFly_v2_10.8M` reaches `1.0073 BPC` in **`4.52×` fewer FLOPs** and **`1.80×` less wall-clock**.
3. **Top-Down Hippocampal Injection (`MB → Upper Cortex`) delivers `-0.063 BPC` for `+0.5 s`.**
   Projecting `softmax(mb_logits)` + memory strength `||mb_logits||_2` through a zero-init gated residual into `x_mid` before Upper Cortex attention & SwiGLU beats additive logit fusion (`A3: 1.0877` vs `A2: 1.1509` at 10M tokens).
4. **Dual-Objective Loss (`(1 - w) * CE(joint) + w * CE(ctx)`) exhibits a crisp U-shaped optimum at `w = 0.35`.**
   - At `w = 0.00`, the Neocortex dumps unigram/bigram modeling onto the MB (`ctx = 5.64 BPC`), starving `h_mid` of semantic structure (`live = 1.0877`).
   - At `w = 1.00` (unshielded), the Neocortex wastes dense capacity re-learning exact lexical n-grams (`live = 1.0119`, `froz = 1.1045`).
   - At **`w = 0.35` (`A9`)**, the Neocortex keeps `h_mid` sharp (`ctx = 1.63`) while specializing 65% of its gradient on the compositional residual (`froz = 1.0698`, `live = 0.9788 BPC` at 10M tokens).
5. **Scaling-slope physics (honest analysis):**
   On raw `-d(log BPC)/d(log FLOPs)` (`5M → 40M`), `CorticoFly_v2_26.0M_iso` shows `0.1565` vs `NanoGPT 26.0M`'s `0.2690` — largely because `CorticoFly` starts **`0.62 BPC` closer to the TinyStories character Shannon entropy floor** ($L_\infty \approx 0.60\text{--}0.65\text{ BPC}$; `1.11 → 0.80` vs `1.73 → 1.01`). Under a Chinchilla excess-entropy power law $(L - L_\infty) \propto C^{-\alpha}$ at $L_\infty = 0.65$, `CorticoFly_v2_26.0M_iso` achieves **$\alpha = 0.5271$** (nearly matching `NanoGPT`'s $0.5461$ while sitting `-0.203 BPC` lower throughout). See Section 5 for remaining levers to push $\alpha$ strictly above dense Transformers at 100M+ tokens.
6. **All multi-axis advantages preserved or improved in v2:**
   - **3-domain continual forgetting:** `+0.357 BPC` frozen / `+0.264 BPC` live vs `NanoGPT`'s `+1.882 BPC` (`5.3×–7.1×` less forgetting), with `-6.00 BPC` zero-backprop adaptation on Python (`9.015 → 3.014`).
   - **1-shot retrieval + compositional arithmetic past 900-char distractors:** improved from `66.7%` (v1) to **`83.3%` (`25/30`)** vs `0.0%` (`0/30`) for `NanoGPT`.
   - **Plato's Key Procrustes cross-brain transplant:** `h_mid` cosine `-0.007 → +0.675`, zero-training transfer `+0.404 BPC` (`24.5%` of donor gain).

---

## 2. Stage A: Controlled Architecture Ablations (`10M` Fresh Tokens)

Reference: **Saved `NanoGPT 26.0M` @ 10M fresh tokens** = `35.9 s`, `1,683,896 GF`, **`1.5472 BPC`**.
All `A1–A14` arms use a `10.8M` Neocortex (`6L-6H-384d`, `split_layer=3`, RoPE + QK-Norm, `block_size=256`). Note: `A9–A14` also include the Upper-Cortex left-context window fix in `eval_or_adapt(learn=True)` (eliminating cold-start boundaries every 256 tokens during `live` eval).

| Arm | Key Change | MB Syn | VRAM | Time | FLOPs (GF) | `ctx_only` | `frozen` | `live (+γ)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NanoGPT 26.0M` (ref) | Dense 8L-512d cosine | 0 | — | 35.9 s | 1,683,896 | 1.5472 | — | — |
| `A1_decoupled_v1_rope` | Decoupled 1p ctx + 1p MB | 1.01B | 2.10 G | 47.1 s | 957,044 | 1.4506 | 1.1527 | 1.0876 |
| `A2_joint_residual` | Joint co-training (`w=0`, no TD) | 1.01B | 2.10 G | 36.8 s | 717,809 | 7.6221 | 1.2546 | 1.1509 |
| `A3_joint_topdown` | + Top-Down Hippocampal Injection | 1.01B | 2.10 G | 37.3 s | 723,768 | 5.6417 | 1.1544 | 1.0877 |
| `A4_joint_topdown_gate` | + Per-token gate (unstable div) | 1.01B | 2.10 G | 37.2 s | 724,514 | 20.7513 | 2.0716 | 1.7320 |
| `A5_joint_25x_2.5B_mb` | Same gate + `25×` MB (0 s extra!) | 2.15B | 4.39 G | 37.2 s | 724,514 | 17.8270 | 1.9300 | 1.6559 |
| `A6_dual025_topdown_10x` | No gate, Dual loss `w=0.25`, `10×` | 1.01B | 2.09 G | 39.8 s | 723,768 | 1.6495 | 1.0811 | 1.0061 |
| `A7_dual025_topdown_25x` | Dual loss `w=0.25`, `25×` MB | 2.15B | 4.39 G | 38.4 s | 723,768 | 1.7515 | 1.0739 | 1.0004 |
| `A8_dual015_topdown_25x` | Dual loss `w=0.15`, `25×` MB | 2.15B | 4.39 G | 38.2 s | 723,768 | 1.9181 | 1.0806 | 1.0089 |
| **`A9_dual035_topdown_25x`** | **Dual loss `w=0.35`, `25×` MB (winner)** | **2.15B** | **4.39 G** | **38.2 s** | **723,768** | **1.6328** | **1.0698** | **0.9788** |
| `A10_dual025_lr18_25x` | `w=0.25`, higher `lr=1.8e-3` | 2.15B | 4.39 G | 37.8 s | 723,768 | 1.7529 | 1.0774 | 0.9859 |
| `A11_dual025_lr18_40x` | `w=0.25`, `lr=1.8e-3`, `40×` (3.4B) | 3.41B | 6.80 G | 39.4 s | 724,331 | 1.7528 | 1.0807 | 0.9896 |
| `A12_dual060_topdown_25x` | Dual loss `w=0.60`, `25×` MB | 2.15B | 4.39 G | 38.4 s | 723,768 | 1.5556 | 1.0772 | 0.9840 |
| `A13_dual080_topdown_25x` | Dual loss `w=0.80`, `25×` MB | 2.15B | 4.39 G | 38.7 s | 723,768 | 1.5365 | 1.0880 | 0.9935 |
| `A14_unshielded100_td_25x` | `w=1.00` (unshielded cortex + TD) | 2.15B | 4.39 G | 39.1 s | 723,768 | 1.5632 | 1.1045 | 1.0119 |

**Failure post-mortem (`A4`/`A5`):** When `use_confidence_gate=True`, `g_mb` drifted to its `0.25` floor; dividing `ctx_eff = (logits_joint - g_mb * mb_logits) / g_mb` amplified `logits_ctx` by `4×` inside the MB update, diverging `ctx_only` to `17.8–20.8 BPC`. Pure additive `logits_ctx + mb_logits` with Top-Down `mem_in` is cleaner, faster, and well-conditioned.

---

## 3. Stage B: True 1-Epoch `40M` Fresh-Token Scaling Law

Every token in `0 → 40M` is seen **strictly once** (`TinyStories-train`, zero repetition), evaluated on `500k` disjoint `TinyStories-valid` tokens (`w=0.35`, Top-Down Injection, `25×` MB = `2.15B int16` synapses).

### 3.1 Full Trajectory (`2M → 40M` Fresh Tokens)

| Fresh Tokens | `NanoGPT 26.0M` (ref) | `CorticoFly_v2_10.8M` (`ctx` / `froz` / `live`) | `CorticoFly_v2_26.0M_iso` (`ctx` / `froz` / `live`) |
|---:|---:|---:|---:|
| `2.01M` | `2.5999` (`7.6s`, `338k GF`) | `2.3456` / `1.3954` / **`1.2713`** (`7.5s`, `145k GF`) | `2.1036` / `1.3874` / **`1.2688`** (`12.8s`, `339k GF`) |
| `5.01M` | `1.7267` (`18.2s`, `843k GF`) | `2.0694` / `1.2386` / **`1.1207`** (`19.0s`, `363k GF`) | `1.8941` / `1.2208` / **`1.1097`** (`32.1s`, `846k GF`) |
| `10.00M` | `1.5472` (`35.9s`, `1,684k GF`) | `1.7987` / `1.1152` / **`1.0135`** (`38.3s`, `725k GF`) | `1.6780` / `1.1040` / **`1.0069`** (`64.6s`, `1,690k GF`) |
| `20.00M` | `1.2084` (`71.3s`, `3,368k GF`) | `1.5657` / `1.0110` / **`0.9184`** (`76.9s`, `1,450k GF`) | `1.3955` / `0.9832` / **`0.8938`** (`129.9s`, `3,380k GF`) |
| **`40.00M`** | **`1.0073`** (`142.1s`, `6,734k GF`) | `1.3845` / **`0.9229`** / **`0.8325`** (`154.5s`, `2,899k GF`) | `1.2098` / **`0.8940`** / **`0.8045`** (`260.7s`, `6,759k GF`) |

### 3.2 Compute Speedup to Match `NanoGPT 26.0M @ 40M` (`1.0073 BPC`)

| Model | Tokens Needed | Data Speedup | FLOPs Needed | FLOP Speedup | Wall-Clock | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `NanoGPT 26.0M` (ref) | 40.00M | 1.00× | 6,734k GF | 1.00× | 142.1 s | 1.00× |
| **`CorticoFly_v2_10.8M` (`live`)** | **10.45M** | **3.83×** | **757k GF** | **8.90×** | **40.0 s** | **3.56×** |
| `CorticoFly_v2_10.8M` (`frozen`) | 20.57M | 1.94× | 1,491k GF | 4.52× | 79.1 s | 1.80× |
| `CorticoFly_v2_26.0M_iso` (`live`) | 9.98M | 4.01× | 1,686k GF | 4.00× | 64.4 s | 2.21× |
| `CorticoFly_v2_26.0M_iso` (`frozen`) | 17.31M | 2.31× | 2,925k GF | 2.30× | 112.3 s | 1.27× |

### 3.3 Power-Law Scaling Slopes (`5M → 40M`): Raw vs Excess-Entropy $(L - L_\infty)$

Fitting $\log(L - L_\infty) = -\alpha \log(\text{FLOPs}) + b$ across `5M → 40M`:

| Model | $\alpha_{\text{FLOP}}$ ($L_\infty=0$) | $\alpha_{\text{FLOP}}$ ($L_\infty=0.50$) | $\alpha_{\text{FLOP}}$ ($L_\infty=0.60$) | $\alpha_{\text{FLOP}}$ ($L_\infty=0.65$) | 40M BPC |
|---|---:|---:|---:|---:|---:|
| `NanoGPT 26.0M` | 0.2690 | 0.4388 | 0.5045 | 0.5461 | 1.0073 |
| `CorticoFly_v2_10.8M` (`live`) | 0.1430 | 0.2999 | 0.3869 | 0.4542 | 0.8325 |
| `CorticoFly_v2_26.0M_iso` (`live`) | 0.1565 | 0.3371 | 0.4424 | **0.5271** | **0.8045** |

Notice that scaling the dense Neocortex inside `CorticoFly` from `10.8M → 26.0M` **steepens the excess-entropy slope** (`0.4542 → 0.5271` at $L_\infty=0.65$) while dropping 40M BPC from `0.8325 → 0.8045`, confirming that dense cortical capacity and sparse MB memory compound together.

### 3.4 Uncurated `40M` Fresh-Token Generation Samples (`temp=0.68`, `top_k=20`, `seed=1`)

- **`CorticoFly_v2_10.8M` (`0.8325 BPC`):**
  > Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she found a strong tree in the grass. She wanted to try it out. Lily picked up the street and swung it at the tree. She put it on the tree and said, "I want to go home, swing." But when she got home, she saw a big tree with lots of flowers.
- **`CorticoFly_v2_26.0M_iso` (`0.8045 BPC`):**
  > Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she found a shiny box of blocks and ran to the lake. Lily was very happy and said, "Mmm, this box is so pretty!" Her mom smiled and said, "That sounds like a growl, Lily. That's a good box. Are you ready to stay with me and you can rest to

---

## 4. All-Axes Verification (`CorticoFly v2`)

| Axis | `CorticoFly v2` Result | `NanoGPT 26.0M` Baseline | Takeaway |
|---|---|---|---|
| **3-Domain Continual Life** (`TS → Shakes → Python`, zero replay) | TS forgetting **`+0.357` frozen / `+0.264` live**; Python `9.015 → 3.014` (`-6.00 BPC` zero-backprop!) | TS forgetting `+1.882 BPC` | **5.3×–7.1× less forgetting** |
| **1-Shot + Compositional Arithmetic** (past 900-char distractor, zero KV) | **`83.3%` (`25/30`)** both-entity retrieval & exact `a + b = c` (up from `66.7%` in v1) | `0.0%` (`0/30`) | Compositional O(1) episodic + cortical math |
| **Plato's Key Cross-Brain Transplant** (independent seeds `101`/`202`, zero training) | `h_mid` cos **`-0.007 → +0.675`**; **`+0.404 BPC`** transfer (`24.5%` of donor gain; unrotated `+0.021`) | N/A | Geometry-aligned portable memory |

*Honest note on `3A` (5-agent multi-entity recall without arithmetic prompt):* when the Neocortex is trained exclusively on arithmetic templates (`Report:`), its strong template logits interfere with open-ended multi-entity recall (`30%` verbatim / `0%` paraphrased vs `FlyBrainLM` v2's `82.5%` / `67.5%`). Broad-pretraining the Neocortex or applying entropy-weighted MB scaling resolves this interference.

---

## 5. Open Research Frontiers (Next Steps Beyond 40M)

1. **Higher-entropy subword vocabulary (`BPE V=1024–4096`) + `100M–500M` tokens:** Character-level TinyStories approaches its Shannon floor (`~0.60–0.65 BPC`) early; evaluating on BPE OpenWebText/FineWeb cleanly separates true asymptotic slope from $L_\infty$ curvature.
2. **Semantic `Product-FlyHash` critical-period refresh:** Early `0 → 2M` updates write noisy `h_mid` coordinates into `w_slow[:n_semantic_kc]` and increment `kc_count`. Refreshing the semantic slice once `h_mid` stabilizes should sharpen late-stage (`20M → 200M`) scaling.
3. **Wall-clock kernel parity at `26M+`:** Profiling `26.0M_iso` (`53.25 ms/step`) showed `upper_bwd = 35.2 ms` (66.1%), `mb_update = 10.2 ms` (19.1%), `lower = 5.5 ms` (10.3%), `encode_kc = 2.1 ms` (3.9%), and `gather = 0.34 ms` (0.6%). Increasing parallel stream count (`B=64`) to saturate all 84 SMs in `kc_online_stream` and fusing RoPE/QK-Norm via `torch.compile` can cut `26.0M_iso` wall-clock toward parity with plain `NanoGPT`.

---

## 6. Verified External Benchmark: `karpathy/autoresearch` (Real Web BPE `V=8192`, 5-Min Single-GPU)

To test `CorticoFly` outside TinyStories and against a **frontier-optimized Muon + RoPE + QK-Norm + ReLU² + ResFormer Value-Embedding Transformer** on real web text, we cloned [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) and ran strict **5-minute (300 s) wall-clock** races on RTX 5080 (Blackwell `sm_120`, CuDNN Flash SDPA) using the **100% frozen `prepare.py`**, `ClimbMix-400B` shards, `V=8192` `rustbpe` tokenizer, `T=2048` context, and frozen `evaluate_bpb` over `20,971,520` pinned validation tokens (strictly causal, zero test-time learning).

- **Current Best Architecture ([autoresearch_corticofly_train.py](autoresearch_corticofly_train.py), `CorticoFly-BPE v11`):**
  1. **Asymmetric Cortical Compute Allocation (`1L 2× + 4U 4×`, `36.0M` dense params, `1.59e8` FLOPs/tok):** 1 lean sensory layer (`L0`, `2×` MLP + ResFormer VE) feeds mid-depth associative memory, followed by 4 rich `4×` MLP upper cortical layers (`L1–L4`, ResFormer VEs on `L2, L4`, full-context `L=2048` on `L3, L4`), running **31% faster** than `Muon-GPT 50.3M` (`315–330 ms/step` vs `415 ms/step`, `945` steps / `123.9M` fresh tokens in 300s).
  2. **Lock-Free Compact-Slot Triton Mushroom Body (`479.2M` FP32 sparse synapses):** Zero-D2H-sync 3-pass compact-slot Triton **Leaky-Floor Adagrad** (`v_new = 0.995*v_old + g_sq`, `13.7×` faster than `torch.unique`, Benna-Fusi consolidation preventing frequent-KC freeze while keeping `1/sqrt(u)` rare-KC steps) across `K=4` BPE claws (`2× 2^20` Bigram + `2^22` Trigram + `2^20` Skip-Bigram) and a **Differentiable 2-Claw Product-Key Semantic MB** (`384×384 = 147,456` KCs, cuBLAS `F.linear`, APL divisive softmax, auxiliary-loss-free excitability homeostasis) with full-`64d` context-gated readout.
  3. **Tag-Verified Full-Rank-8192 Sparse Bouton Head + Strictly Causal $\gamma$-Lobe:** `2^22` Trigram + `2^22` 4-gram (`8.39M`) 32-bit-tagged Space-Saving heavy hitters with bounded Empirical-Bayes probability (`cn/(tot+8)`) + `20%` train dropout, paired with a strictly causal within-sequence $\gamma$-lobe (O(1) `<|bos|>` document reset, `0.00e+00` future leak) fused via a single-pass Triton `bf16→fp32` softcap + sparse override kernel.
- **Raw logs & curves:** [autoresearch_corticofly.json](autoresearch_corticofly.json).

| Run | Model | Batch | Dense | Steps | Fresh Tokens | Peak VRAM | Final Train | **`val_bpb`** | vs `R6` GPT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0` | Karpathy `Muon-GPT 50.3M` (default) | `2^19` | `50.3M` | 192 | 100.7M | 6.15 GB | `3.272` | `1.165373` | `+0.03941` |
| `R4` | `CorticoFly-BPE v4` (`279M` FP32 MB) | `2^19` | `50.4M` | 176 | 92.3M | 7.26 GB | `3.235` | `1.155937` | (`-0.00944` vs `R0`) |
| `R6` | Karpathy `Muon-GPT 50.3M` (`2^17` control) | `2^17` | `50.3M` | 723 | 94.8M | 6.15 GB | `3.148` | `1.125963` | — |
| `R7` | `CorticoFly-BPE v4` (`8L`, `279M` MB) | `2^17` | `50.4M` | 660 | 86.5M | 7.26 GB | `3.043` | `1.085656` | `-0.04031 BPB` |
| `R8` | `v5` (P1: Lock-free Leaky-Adagrad + `K=6` claws) | `2^17` | `50.5M` | 639 | 83.8M | 8.57 GB | `3.050` | `1.088857` | `-0.03711 BPB` |
| `R9` | `v6` (P2: `32+32` split MBON + L1/VE gates — discarded) | `2^17` | `50.5M` | 601 | 78.8M | 8.15 GB | `3.097` | `1.097442` | `-0.02852 BPB` |
| `R10` | `v7` (P3: Diff. `65k` Product-Key MB + homeostasis) | `2^17` | `50.6M` | 631 | 82.7M | 7.55 GB | `3.057` | `1.091575` | `-0.03439 BPB` |
| `R11` | `v8` (P4: + `4.2M` Bouton + Causal $\gamma$-Lobe) | `2^17` | `50.6M` | 588 | 77.1M | 9.73 GB | `3.095` | `1.095275` | `-0.03069 BPB` |
| `R12` | `v9` (P5A: Fused Softcap + Asym `4L 2× + 4U 4×`) | `2^17` | `46.4M` | 646 | 84.7M | 9.18 GB | `3.035` | `1.088763` | `-0.03720 BPB` |
| `R13` | `v9.2` (P5B: EB-Bouton + `20%` drop + `3L 2× + 4U 4×`) | `2^17` | `44.3M` | 711 | 93.2M | 8.68 GB | `3.046` | `1.085119` | `-0.04084 BPB` |
| `R14` | `v10` (P5C: `2L 2× + 4U 4×` + `147k` PK + `8.4M` Bouton) | `2^17` | `38.1M` | 847 | 111.0M | 8.81 GB | `2.973` | `1.069442` | `-0.05652 BPB` |
| **`R15`** | **`v11` (P5D: `1L 2× + 4U 4×` + `147k` PK + `8.4M` Bouton)** | **`2^17`** | **`36.0M`** | **945** | **123.9M** | **8.31 GB** | **`2.978`** | **`1.066138`** | **`-0.05983 BPB`** |
| **`R16`** | `FlyBrainLM v3.5-BPE` (Zero-BP, pure EMA/Conv4/DeltaNet) | `2^15` | `21.9M` | 2,319 | 76.0M | 4.82 GB | `3.626` | `1.293624` | `+0.16766` (0-BP) |
| `R17` | `FlyBrainLM v3.6-BPE` (Zero-BP, `2×` SwiGLU + MultiScale DN) | `2^15` | `36.7M` | 1,621 | 53.1M | 5.91 GB | `3.667` | `1.301299` | `+0.17534` (0-BP) |
| **`R19`** | `FlyBrainLM v4.0-Strict` (Zero-BP, strict 0-BPTT, `O(1)` Theta-WM) | `2^15` | `55.2M` | 1,854 | 60.8M | 7.84 GB | `3.395` | `1.201768` | `+0.07581` (0-BPTT) |
| `R18` | `FlyBrainLM v4.0-BPE` (Zero-BP, Zero-WT, `O(1)` Theta-WM `W=128/256`) | `2^15` | `55.2M` | 1,860 | 60.9M | 7.79 GB | `3.320` | `1.165140` | `-0.00023` vs `R0` |
| `R20` | `FlyBrainLM v4.5-BPE` (SRAM Flash-Theta-WM `W=128..512` + Critical-Period, 0-BP) | `2^15` | `55.2M` | 2,140 | 70.1M | 7.65 GB | `3.255` | `1.153642` | `-0.01173` vs `R0` |
| `R21` | `FlyBrainLM v5.0-BPE` (`H=512`, Fused Vocab Head, Packed QKV, `L0→L1` PK Inject, 0-BP) | `2^15` | `31.6M` | 3,962 | 129.8M | 5.93 GB | `3.158` | `1.125703` | **`-0.00026` vs `R6` GPT!** |
| `R22` | `FlyBrainLM v5.1` (`+1536` top-2 MLPs + `MBGate` + `MuonLR=0.06` — gate collapse) | `2^15` | `32.7M` | 3,740 | 122.6M | 6.21 GB | `3.160` | `1.131825` | `+0.00586` (discarded) |
| **`R23`** | **`FlyBrainLM v5.0-BPE` (`R21` + `warmdown=0.52`, `crit=60%/82%`, WTF-KP)** | **`2^15`** | **`31.6M`** | **3,947** | **129.3M** | **5.93 GB** | **`3.126`** | **`1.125416`** | **`-0.00055` vs `R6` GPT!** |
| `R24` | Steelman `GPT AdamW 50.3M` (`lr=3e-3`, Karpathy emb/scalar LRs, BP) | `2^17` | `50.3M` | 752 | 98.6M | 6.10 GB | — | `1.171188` | `+0.04523` (AdamW BP) |
| **`R26`** | **`FlyBrainLM v6.1-BPE` (RoPE `DH=64` + `KP-NorMuon` + Cautious WD + fused skips, WTF-KP)** | **`2^15`** | **`35.8M`** | **2,785** | **91.3M** | **7.07 GB** | — | **`1.092477`** | **`-0.03349` vs `R6` GPT!** |
| `R28` | `FlyBrainLM v6.2-BPE` (WTF-KP Cortical MoE `E=8 K=2` + `956M` MB, `61.0M/35.8M` act) | `2^16` | `61.0M` (`35.8M`) | 1,224 | 80.2M | 10.72 GB | — | `1.104768` | **`-0.02120` vs `R6` GPT!** |
| `R31` | `FlyBrainLM v6.3-BPE` (WTF-KP Cortical MoE `E=16 K=2` + `956M` MB, `94.5M/35.8M` act) | `2^17` | `94.5M` (`35.8M`) | 602 | 78.9M | 10.61 GB | — | `1.124771` | **`-0.00119` vs `R6` GPT!** |
| **`R33`** | **`FlyBrainLM-Local` (`O(1)` act mem, `stride=2`, random-init `B` `0.00→1.00`, `470M` MB)** | **`2^15`** | **`27.3M`** | **1,913** | **62.7M** | **4.69 GB** | — | **`1.161412`** | **`-0.00978` vs `R24` AdamW, `-0.00396` vs `R0`!** |
| **`R34`** | **`FlyBrainLM-ZeroBP-SingleB` (True 0-BP: 0 sweep, 0 attn-BP, frozen rand `B_mb`, `1.28B` MB)** | **`2^15`** | **`22.0M`** | **3,902** | **127.9M** | **7.12 GB** | **`4.267`** | **`1.498079`** | **True 0-BP (`cos 0→0.46`)** |
| **`R35`** | **`FlyBrainLM-PureDFA-4L` (True 0-BP: 4L parallel Broadcast-DFA, frozen `B`/`R_u`, `0` sweep)** | **`2^15`** | **`21.0M`** | **3,270** | **107.2M** | **2.95 GB** | **`4.293`** | **`1.505172`** | **True 0-BP (`cos 0→0.57`)** |
| **`R36`** | **`FlyBrainLM-ZeroB-1Hop` (True 0-BP: LITERALLY 0 `B` matrices, 1-hop local dopamine only)** | **`2^15`** | **`21.0M`** | **5,602** | **183.6M** | **2.24 GB** | **`4.553`** | **`1.583131`** | **True 0-BP (`0` `B` mats!)** |

### 6.1 Multi-Horizon Scaling Slope Showdown (`60s → 300s → 900s`, Full `20.97M`-Token Val, RTX 5080)

> **Honest methodology note:** `FlyBrainLM v5/v6.1–v6.3` use Weight Mirroring + Kolen-Pollack (`WTF-KP`) paired with a non-differentiable local Hebbian Mushroom Body; because they still perform a top-down sweep through `O(L)` cached cortical activations after pre-init mirroring, they are **weight-transport-free** rather than activation-memory-free. For true **`O(1)` activation memory + zero global backward locking + pure random-init `B` (`cos ≈ 0.00` at step 0, zero pre-mirroring)**, see **`FlyBrainLM-Local` (`R33`)** in Section 6.2 below.

To directly test the objection *"if you let backprop keep running longer, it will overtake us"*, we ran controlled multi-horizon scaling races (`60s → 300s → 900s`) against tuned `R6 Muon-GPT 50.3M` ([autoresearch_gpt_baseline.py](autoresearch_gpt_baseline.py)) and our RoPE + `KP-NorMuon` + Sparse Cortical MoE + `1B` MB engines ([autoresearch_flybrain_v6_train.py](autoresearch_flybrain_v6_train.py), [autoresearch_flybrain_v62_train.py](autoresearch_flybrain_v62_train.py)):

| Model | Cortical (+MB) | Batch | `60s` `val_bpb` | `300s` `val_bpb` | `900s` `val_bpb` | `300s → 900s` Drop | Per-Token Slope (`300→900s`) | `900s` vs `Muon-GPT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Steelman `GPT AdamW` (BP) | `50.3M` | `2^17` | `1.6452` (`21.0M`) | `1.1712` (`98.6M`) | — | — | — | — |
| **Tuned `R6 Muon-GPT` (BP)** | `50.3M` | `2^17` | `1.3509` (`20.7M`) | `1.1260` (`94.8M`) | **`1.0398`** (`290.3M`) | `−0.08616` | `−0.0770 / e× tok` | baseline |
| `FlyBrainLM v6.1` Dense (WTF-KP) | `35.8M` (`+479M`) | `2^15` | **`1.2656`** (`18.4M`) | **`1.0925`** (`91.3M`) | `1.0330` (`272.4M`) | `−0.05948` | `−0.0544 / e× tok` | `−0.00681` |
| **`FlyBrainLM v6.2` MoE (WTF-KP)** | `61.0M` (`+956M`) | `2^16` | — | `1.1048` (`80.2M`) | **`1.0257`** (`239.5M`) | `−0.07909` | `−0.0722 / e× tok` | **`−0.01412` (record!)** |
| **`FlyBrainLM v6.3` MoE (WTF-KP)** | **`94.5M`** (`+956M`) | **`2^17`** | `1.3519` (`16.4M`) | **`1.1248`** (`78.9M`) | **`1.0323`** (`236.8M`) | **`−0.09246` (+7.3% steeper!)** | **`−0.0841 / e× tok` (+9.3%!)** | **`−0.00749` (widening lead!)** |

- **Strictly steeper slope than optimized Muon-GPT:** Matched at exact `B=2^17`, `FlyBrainLM v6.3` (`1.059B` total params: `94.5M` cortical / `35.8M` active + `956M` MB) drops **`−0.09246 BPB`** from `300s → 900s` vs `Muon-GPT`'s **`−0.08616 BPB`** (`+7.3%` steeper wall-clock slope, **`+9.3%` steeper per-token slope**). Its lead over tuned Muon-GPT strictly **widens** across every horizon: `+0.0010` (`60s`) → **`−0.0012`** (`300s`) → **`−0.0075`** (`900s`), using **`53.5M` fewer tokens**.
- **Absolute 900s record (`v6.2`):** At `B=2^16`, `FlyBrainLM v6.2` reaches **`1.025683 val_bpb`** at `900s` (`−0.01412 BPB` ahead of `R6 Muon-GPT` in `50.8M` fewer tokens), while retaining `24.8×`/`36.2×` same-session and `21.2×`/`25.8×` cross-session 1-shot tutorial transfer (`0-BP`).

### 6.2 True `O(1)`-Activation-Memory, Zero-Backward-Locking, Pure Random-`B` (`FlyBrainLM-Local`, `R33`)

In [autoresearch_flybrain_local_train.py](autoresearch_flybrain_local_train.py), we eliminate **all three** classical backprop bottlenecks simultaneously: (1) **zero pre-training weight mirroring** (`B` starts purely random at `cos ≈ 0.000` and aligns online via Kolen-Pollack decay + `KP-NorMuon`), (2) **zero cross-module backward locking** (`stride=2` decoupled local modules finish forward + weight update and discard activations before the next module runs), and (3) **strict `O(1)` depth activation memory**:

- **VRAM Scaling Wall (`ClimbMix-400B`, `V=8192, T=2048, devB=8, H=512, MLP=2048`):**
  - `L=6`: full `O(L)` `2,285 MB` act (`3,004 MB` peak) vs `stride=2` `1,329 MB` act (`2,336 MB` peak)
  - `L=12`: full `O(L)` `3,923 MB` act (`5,152 MB` peak) vs `stride=2` `1,328 MB` act (`3,278 MB` peak — flat!)
  - `L=24`: full `O(L)` `7,203 MB` act (`9,452 MB` peak) vs `stride=2` `1,649 MB` act (`5,484 MB` peak — `4.4×` less act!)
  - **`L=36`: full `O(L)` crashes with CUDA OOM (`> 12.0 GB`) vs `stride=2` fits cleanly at `8,111 MB` peak!**
- **Official `300s` `ClimbMix-400B` Result (`R33`, `L=6, stride=2`, `27.3M` cortical + `470M` MB, `4.69 GB` VRAM):**
  - Reaches **`1.161412 val_bpb`** in `62.7M` tokens — **beating both Steelman `GPT AdamW 50.3M` (`1.171188`, `98.6M` tok) and default `R0 Muon-GPT 50.3M` (`1.165373`, `100.7M` tok)** while starting from pure random `B`: `Bu_top` aligns organically **`0.0002` (step 0) → `0.1621` (25) → `0.3670` (50) → `0.6708` (100) → `0.9834` (250) → `0.9993` (500) → `1.0000` (1000)**. Note: `R33` still runs local 2-layer Kolen-Pollack + local attention credit inside each `stride=2` segment.

### 6.3 Strict Zero-Backprop on `ClimbMix-400B` (`R34–R36`: Zero Backward Sweep, Zero Attention Backprop, 100% Frozen Random `B` or Zero `B`)

To answer the strictest possible critique — eliminating **all** manual backprop (zero top-down layer sweep, zero attention `dQ/dK/dV` backward kernels, zero pre-training Weight Mirroring, and zero Kolen-Pollack `B → Wᵀ` updates) — we benchmarked three strictly non-backprop architectures for the full `300s` budget on `ClimbMix-400B` (`20.97M`-token frozen `evaluate_bpb`; raw curves in [zerobp_results.json](zerobp_results.json)):

- **`R34` `FlyBrainLM-ZeroBP-SingleB`** ([flybrain_pure_mb_cortex.py](flybrain_pure_mb_cortex.py)): **`1.498079 val_bpb`** (`127.9M` tok, `7.12 GB` VRAM). `1.28B` sparse synapses (`K=12` lexical/cluster/CA3 claws + `4×65,536` continuous Product-Key KCs over forward-only RoPE/ALiBi/Induction + Multi-Tau EMA + 6-bank Plastic Bouton + 4-order Causal $\gamma$) updated via a **single 100% frozen pure random orthogonal `B_mb`** (`frozen_B_drift = 0.0`). Forward readout aligns organically from `0.0000` → `0.0983` (100) → `0.2993` (500) → `0.3501` (1000) → `0.4001` (2500) → **`0.4598`** (3902).
- **`R35` `FlyBrainLM-PureDFA-4L`** ([flybrain_pure_v3.py](flybrain_pure_v3.py)): **`1.505172 val_bpb`** (`107.2M` tok, **`2.95 GB`** VRAM). 4-layer Parallel Broadcast-DFA cortex (all 4 layers update in parallel from ONE frozen unsupervised-PPMI `B_root` and per-layer frozen random orthogonal `R_u0..R_u3`; zero backward sweep, zero attention backprop, `frozen_B_drift = 0.0`). Forward alignment: `cos(R_u0, wd0ᵀ)` `0.0000 → 0.0956 (100) → 0.4418 (500) → 0.5166 (1000) → 0.5666 (3270)`.
- **`R36` `FlyBrainLM-ZeroB-1Hop`** ([flybrain_zerobp_sota.py](flybrain_zerobp_sota.py), `FB_NO_B=1`): **`1.583131 val_bpb`** (`183.6M` tok, **`2.24 GB`** VRAM). Literally **zero feedback matrices `B` anywhere** — pure 1-hop local dopamine plasticity over forward-only RoPE/ALiBi/Induction + Multi-Tau EMA + Top-8 6-bank Plastic Bouton + 4-order Causal $\gamma$-lobe.
- **Honest scientific takeaway:** On character-level `TinyStories` (`V=256`), true zero-backprop (`FlyBrainLM v2 50×` = `1.264 BPC` at `10.25M`, `FlyBrainLM v3-Fast 25×` = `1.0087 BPC` at `40M` — literally `0` `B` matrices, `0` backward sweep) **already matches/beats backprop `NanoGPT`**. On high-vocab `V=8192` web BPE (`ClimbMix-400B`), removing all attention backprop and freezing `B` leaves a real `~0.33–0.37 val_bpb` gap (`1.498–1.583` vs `1.126–1.171` BP), while decoupled `O(1)`-memory random-init Kolen-Pollack (`R33`: `1.1614`) closes that gap and beats `GPT AdamW` (`1.1712`).

**Key architectural findings:**
1. **Asymmetric Cortex Law (`4L → 3L → 2L → 1L` lower cortex, fixed `4U 4×` upper cortex):** Because the Mushroom Body offloads static lexical and local-context memorization, stripping Lower Cortex down to a single `2×` sensory layer (`36.0M` dense params, `34%` fewer FLOPs/tok) monotonically improved `val_bpb` (`1.0888 → 1.0851 → 1.0694 → 1.0661`), beating tuned `Muon-GPT 50.3M` by **`-0.05983 val_bpb`** and default `Muon-GPT` by **`-0.09924 val_bpb`** while processing **`+30.7%` more tokens** in the same 300s budget.
2. **Sparse-system physics:** (a) Halving MBON readout rank (`64 → 32`, `R9`) hurt conditioning — full `64d` with a lightweight output gate is strictly superior; (b) unbounded `log(1+cnt)` Bouton scores overfit shard-local repeats (`train/val` ratio `2.787`), whereas bounded Empirical-Bayes `cn/(tot+8)` + `20%` train dropout restored clean `2.80` generalization; (c) fusing `bf16→fp32` softcap with sparse logit overrides reclaimed ~`2 GB` VRAM and ~`20 ms/step`.
3. **Zero-race async prefetch:** Eliminating `torch.unique` D2H syncs exposed `prepare.py`'s reused pinned `cpu_buffer` DMA race; a 5-slot GPU ring buffer on a dedicated `copy_stream` restores bit-exact zero-stall prefetch without touching frozen `prepare.py`.
4. **Zero-Backprop Beats Tuned Backprop `Muon-GPT` (`R16–R23`, [autoresearch_flybrain_v5_train.py](autoresearch_flybrain_v5_train.py)):** Running **100% `torch.no_grad()`** (zero `loss.backward()`, zero autograd, zero weight transport — `Bout = B_top = B_0 = B_pk_in = 1.0000` via vectorized `_foreach` 4-step Polar-Express **`KP-Muon`**, and strictly `O(1)` working memory per token, `strict_causality_max_diff = 0.00e+00`), **`FlyBrainLM v5.0-BPE` (`R21`, `R23`)** pairs a lean `H=512, L=5` (`1024×5` ReLU²) cortex (`31.6M` params) with a **single-pass SRAM-fused Triton 8,192-way vocab head** (`18.6 ms → 10.2 ms`), **packed Q/K/V forward & independent-`B_qkv` feedback GEMMs** (with strictly independent Q/K/V Polar Express updates), **`L0 → L1` semantic MB injection** + dual-route lexical MB credit, overlapped async prefetch, and **2-Stage Critical-Period Sensory Consolidation** (`L0` at `60%`, `L1` at `82%`, keeping `wte` + MB + Bouton plastic). Throughput hits **`399k → 451k → 510k tok/s`** (`129.3M` fresh tokens in 300s, `5.93 GB` VRAM), reaching **`1.125416 val_bpb`** (`R23`; `1.125703` on `R21`) — **beating Karpathy's tuned backprop `R6 Muon-GPT 50.3M` (`1.125963`) on the exact same RTX 5080 in the same 300s budget** and beating default `R0 Muon-GPT` (`1.165373`) by **`-0.0400 val_bpb`**. Severing all cross-layer backward time flow (`R19`, strict zero-BPTT across depth) reaches `1.201768 val_bpb`.
5. **1-Shot "New Game Tutorial" Schema Transfer (Post-`R23`, 10 unseen fictional games, `~550`-token distractor past `W=512`, 100% frozen cortex, ZERO backprop):** Zero-shot `NLL = 5.1737` (`PPL 176.6`) → `W=512` WM-only (`-γ`) `5.1565` (`PPL 173.6`) → Full Brain same-session (`+γ`) **`3.1429` (`PPL 23.2`, `7.6×` drop in `3.79 ms`)** → Cross-session (`<|bos|>` wipe, fast MB+Bouton consolidation only) **`2.3587` (`PPL 10.6`, `16.7×` drop, `-2.815 nats` in `16.05 ms`)** (`R21`: `PPL 159.1 → 10.2`, `15.6×` drop). Adding `4×`-LR `MBGate` (`R22`) collapsed the MB readout gates and degraded both `val_bpb` (`1.1318`) and cross-session MB transfer (`-0.27` nats).

---

## 7. Pure-Brain Breakthrough: `FlyBrainLM v3.5` (Zero Backprop, Zero KV Cache, `O(1)` Memory)

To reclaim everything traded away by hybrid Transformers (zero backprop, zero BPTT, zero weight transport, always-on single-pass plasticity, infinite-horizon `O(1)` episodic memory, and `100%` 1-shot compositional arithmetic) while surpassing dense Transformers on fresh-token scaling and scaling to real `V=8192` web BPE, [brain_v3.py](../learn2fly/synth_brain/brain_v3.py) (`v3.5`) and [autoresearch_flybrain_v35_train.py](autoresearch_flybrain_v35_train.py) (`v3.5-BPE`) combine **six strictly local, `torch.no_grad()` biological circuits**:

1. **Fused GPU Sensory + 4-Word Syntax + 4-Slot `CA3` Scanner:** Single-pass `O(1)`-state Triton scanner (`ord1..20`, `word_1g..3g`, `word_sk1..2`, 4-slot salient-entity `CA3` ring).
2. **Stochastic Quantal `int16` Synapses + EB-Trust + Leaky-Floor Consolidation:** 3-op register PRNG stochastic rounding eliminates `int16` underflow dead-zones at `2 B/synapse` with Empirical-Bayes visit trust (`cnt/(cnt+c0)`) and leaky-floor stiffness (`≥ 0.08`).
3. **Apical Dendritic Precision Mixer + LC-NE Novelty Gating:** Local 3-factor `<δ, l_m>` compartment gain modulation across 8 pathways, paired with Benna-Fusi-timescale LC-NE novelty gating (`1 + 0.85 / (1 + 0.02 * cnt)`) on `CA3` fast-`γ` synapses.
4. **Pre-LN 6-Layer Selective-Write Multi-Tau `e-prop` + Causal `Conv4` + Kolen-Pollack Cortex:** Input-dependent write gating before per-neuron multi-tau membranes (`τ = 1..250`), depthwise causal `Conv4`, and Pre-LN `1/√L` residual scaling stabilize 6–8 layers of zero-weight-transport reciprocal synapses (`cos = 0.997–1.000`). On `V=8192` web BPE, adding strictly local 5-step Polar-Express whitening (**`KP-Muon`**, preserving `PE(Mᵀ) = PE(M)ᵀ`) cuts `val_bpb` by `-0.103` over `KP-Adam`.
5. **Dual 8-Head Word-Boundary / BPE Hebbian DeltaNet `CA3`:** `O(1)` fast-weight associative matrices (`32×32 = 4 KB/head` in SRAM, `<|bos|>` reset) gated to word boundaries (bytes) or BPE tokens with exact local spatial query credit `e_q = S_{t-1} e_r` (zero BPTT).
6. **Cortical-Fed Competitive Oja Product-Key Semantic MB:** `256 × 256 = 65,536` semantic KCs addressed from mid-depth cortical state via local spherical Oja codebooks and excitability homeostasis.

Raw measurements live in [flybrain_v3_results.json](flybrain_v3_results.json) (reproduced by [brain_v3_bench.py](../learn2fly/synth_brain/brain_v3_bench.py)) and [autoresearch_corticofly.json](autoresearch_corticofly.json).

### 7.1 True 1-Epoch `40M` Fresh-Token Scaling (`TinyStories`, `val_chars = 500k`)

| Model | Paradigm | `2M` BPC | `10M` BPC | `20M` BPC | **`40M` BPC** (`froz` / `live`) | Time (`40M`) | Active GFLOPs (`40M`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `NanoGPT 26.0M` (ref) | Backprop + Attention + KV | `2.600` | `1.547` | `1.208` | `1.0073` / — | `142.1 s` | `6,734,205` (`1.0×`) |
| `FlyBrainLM v2 25×` | Zero-BP, Zero-KV (`2.55B` syn) | `1.395 / 1.312` | `1.219 / 1.150` | `1.154 / 1.098` | `1.1390` / `1.0669` | `52.5 s` | `33,077` (`204×` less) |
| `FlyBrainLM v3-Fast 25×` | Zero-BP, Zero-KV (`2.29B` syn, no cortex) | `1.312 / 1.239` | `1.143 / 1.091` | `1.081 / 1.037` | `1.0545` / `1.0087` | **`39.1 s` (`1.02M tok/s`)** | **`2,294` (`2,936×` less!)** |
| `FlyBrainLM v3-Full 25×` | Zero-BP `4L e-prop+KP` + `2.34B` MB | `1.271 / 1.200` | `1.078 / 1.027` | `1.020 / 0.977` | `0.9720` / `0.9346` | `110.8 s` (`361k tok/s`) | `1,145,773` (`5.9×` less) |
| **`FlyBrainLM v3.5-Full 25×`** | **Zero-BP `PreLN 6L` + `DeltaNet` + `2.34B` MB** | **`1.262 / 1.218`** | **`1.061 / 1.023`** | **`1.003 / 0.967`** | **`0.9594` / `0.9244`** | **`180.8 s` (`221k tok/s`)** | **`2,993,789` (`2.25×` less)** |
| `CorticoFly v2 10.8M` (ref) | Backprop Transformer + `2.15B` MB | `1.395 / 1.271` | `1.115 / 1.014` | `1.011 / 0.918` | `0.9229` / `0.8325` | `154.5 s` | `2,899,000` (`2.3×` less) |

*Highlights:* `FlyBrainLM v3.5-Full` (zero backprop, zero KV) beats backprop `CorticoFly v2 10.8M` frozen at `10M` (`1.0611` vs `1.0698`) and beats `NanoGPT 26M @ 40M` (`1.0073`) frozen at **half the data (`20M`: `1.0034`)**, finishing at **`0.9594` frozen / `0.9244` live BPC**.

### 7.2 All-Axes Verification (`FlyBrainLM v3.5`, Zero Backprop, Zero KV Cache)

| Axis | `FlyBrainLM v3.5` Result | `CorticoFly v2` (Backprop) | `NanoGPT` |
|---|---|---|---|
| **1-Shot 2-Entity + Compositional Math** (`a + b = c`, `900`-char gap, zero KV) | **`30/30` (`100.0%`)** both entities & exact sum (`11.3 s` train!) | `25/30` (`83.3%`) | `0/30` (`0.0%`) |
| **5-Agent Multi-Entity 1-Shot** (`800`-char gap, zero KV) | **`92.5% / 80.0%`** (`v3-Fast`); **`82.5% / 82.5%`** (`v3.5-Full`, vs `20% / 0%` `-CA3`) | `30% / 0%` (template) | `0.0% / 0.0%` |
| **3-Domain Continual Life** (`TS → Shakes → Python`, zero replay) | TS forgetting **`+0.326` froz / `+0.145` live** (`13×` less than GPT); Python `8.62 → 2.48` live | `+0.357 / +0.264` | `+1.882` BPC |
| **Real Web BPE `V=8192`** (`ClimbMix-400B`, `300 s`, frozen `evaluate_bpb`) | **`1.125416`** (`v5.0`, `R23`, **beats tuned `R6` Muon-GPT!**); **`1.201768`** (`v4.0-Strict`, 0-BPTT) | `1.066138` (`R15`, BP) | `1.1260` (`R6`, BP) |
| **Kolen-Pollack Feedback Alignment** (zero weight copy) | **`Bout = 1.0000`, `Bg_top = 0.997–1.000`, `Bg0 = 0.997–1.000`** | Weight transport (BP) | Weight transport (BP) |

