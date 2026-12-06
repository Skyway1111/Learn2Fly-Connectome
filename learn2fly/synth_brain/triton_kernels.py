"""Fused Triton GPU kernels for the 10x fly-blueprint sparse online text brain.

Implements exact token-by-token causal online inference & three-factor dopamine plasticity
(`PAM`/`PPL1` prediction error) over >1.6M Kenyon cells and >250M multi-compartment synapses
(`alpha/beta` Benna-Fusi consolidated slow weights + `gamma` lazy-decayed episodic fast weights)
with ZERO backpropagation and ZERO Python per-token overhead.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _kc_online_stream_kernel(
    kc_idx_ptr,       # [T, K] int32: active Kenyon cell IDs per token
    kc_val_ptr,       # [T, K] fp32: active KC firing amplitudes (post-APL k-WTA)
    targets_ptr,      # [T] int32: ground-truth next token (or -1 to skip learn)
    w_slow_ptr,       # [N_KC, V] fp16 or fp32: alpha/beta consolidated synapses
    w_fast_ptr,       # [N_KC, V] fp16 or fp32: gamma episodic fast synapses
    kc_count_ptr,     # [N_KC] fp32: Benna-Fusi consolidation visit counter
    kc_last_ptr,      # [N_KC] int32: last step timestamp for exact O(1) lazy gamma decay
    bias_ptr,         # [V] fp32: tonic MBON baseline excitability
    losses_ptr,       # [T] fp32: output per-token NLL (nats)
    logits_out_ptr,   # [V] fp32: optional final-step logits (used when WRITE_LAST_LOGITS)
    T,
    step_offset,
    V: tl.constexpr,
    K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    LR_SLOW: tl.constexpr,
    LR_FAST: tl.constexpr,
    LR_BIAS: tl.constexpr,
    GAMMA_FAST: tl.constexpr,
    LOG_GAMMA: tl.constexpr,
    CONSOL_ALPHA: tl.constexpr,
    CONSOL_POWER: tl.constexpr,
    SURPRISE_GAIN: tl.constexpr,
    W_DECAY: tl.constexpr,
    W_CLIP: tl.constexpr,
    DO_LEARN: tl.constexpr,
    USE_FAST: tl.constexpr,
    UPDATE_FAST_ONLY: tl.constexpr,
    WRITE_LAST_LOGITS: tl.constexpr,
):
    """Exact sequential causal online stream inside one GPU SM (SRAM-resident logits/softmax)."""
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V

    bias = tl.load(bias_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)

    for t in range(T):
        cur_step = step_offset + t
        # 1. Gather sparse active KC -> MBON readout across slow (alpha/beta) + fast (gamma)
        logits = bias
        base_k = t * K
        for k in range(K):
            cid = tl.load(kc_idx_ptr + base_k + k)
            aval = tl.load(kc_val_ptr + base_k + k)
            if cid >= 0 and aval != 0.0:
                row_off = cid.to(tl.int64) * V + offs_v
                ws = tl.load(w_slow_ptr + row_off, mask=mask_v, other=0.0).to(tl.float32)
                if USE_FAST:
                    wf = tl.load(w_fast_ptr + row_off, mask=mask_v, other=0.0).to(tl.float32)
                    last_t = tl.load(kc_last_ptr + cid)
                    dt = tl.maximum(cur_step - last_t, 0).to(tl.float32)
                    decay = tl.exp(LOG_GAMMA * dt)
                    logits += aval * (ws + decay * wf)
                else:
                    logits += aval * ws

        # 2. Exact softmax + cross-entropy surprise (PAM/PPL1 dopamine prediction error)
        logits_masked = tl.where(mask_v, logits, -1e9)
        m_val = tl.max(logits_masked, axis=0)
        exps = tl.where(mask_v, tl.exp(logits_masked - m_val), 0.0)
        sum_exp = tl.sum(exps, axis=0)
        probs = exps / sum_exp

        tgt = tl.load(targets_ptr + t)
        if tgt >= 0:
            is_tgt = (offs_v == tgt) & mask_v
            p_tgt = tl.sum(tl.where(is_tgt, probs, 0.0), axis=0)
            nll = -tl.log(tl.maximum(p_tgt, 1e-9))
            tl.store(losses_ptr + t, nll)

            if DO_LEARN:
                # Dopamine prediction error delta_j = 1[j == tgt] - p_j (+PAM on true, -PPL1 on errors)
                one_hot = tl.where(is_tgt, 1.0, 0.0)
                delta = one_hot - probs
                # Surprise neuromodulation (norepinephrine/dopamine burst scales write strength)
                surp_mod = 1.0 + SURPRISE_GAIN * tl.minimum(nll, 8.0) / 8.0

                if not UPDATE_FAST_ONLY:
                    bias = bias + LR_BIAS * delta

                for k in range(K):
                    cid = tl.load(kc_idx_ptr + base_k + k)
                    aval = tl.load(kc_val_ptr + base_k + k)
                    if cid >= 0 and aval != 0.0:
                        row_off = cid.to(tl.int64) * V + offs_v
                        if not UPDATE_FAST_ONLY:
                            # Alpha/Beta slow consolidated compartment (Benna-Fusi count stiffness)
                            cnt = tl.load(kc_count_ptr + cid)
                            stiff = 1.0 / tl.exp(
                                CONSOL_POWER * tl.log(1.0 + CONSOL_ALPHA * cnt)
                            )
                            ws_old = tl.load(w_slow_ptr + row_off, mask=mask_v, other=0.0).to(
                                tl.float32
                            )
                            ws_new = ws_old * (1.0 - W_DECAY) + (
                                LR_SLOW * stiff * surp_mod * aval
                            ) * delta
                            ws_new = tl.maximum(tl.minimum(ws_new, W_CLIP), -W_CLIP)
                            tl.store(w_slow_ptr + row_off, ws_new, mask=mask_v)
                            tl.store(kc_count_ptr + cid, cnt + 1.0)

                        if USE_FAST:
                            # Gamma fast episodic compartment with exact lazy exponential decay
                            wf_old = tl.load(w_fast_ptr + row_off, mask=mask_v, other=0.0).to(
                                tl.float32
                            )
                            last_t = tl.load(kc_last_ptr + cid)
                            dt = tl.maximum(cur_step - last_t, 0).to(tl.float32)
                            decay = tl.exp(LOG_GAMMA * dt)
                            wf_new = decay * wf_old + (LR_FAST * surp_mod * aval) * delta
                            wf_new = tl.maximum(tl.minimum(wf_new, W_CLIP), -W_CLIP)
                            tl.store(w_fast_ptr + row_off, wf_new, mask=mask_v)
                            tl.store(kc_last_ptr + cid, cur_step)

        if WRITE_LAST_LOGITS and t == T - 1:
            tl.store(logits_out_ptr + offs_v, logits, mask=mask_v)

    if DO_LEARN and (not UPDATE_FAST_ONLY):
        tl.store(bias_ptr + offs_v, bias, mask=mask_v)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return max(p, 16)


def kc_online_stream(
    kc_idx: torch.Tensor,
    kc_val: torch.Tensor,
    targets: torch.Tensor,
    w_slow: torch.Tensor,
    w_fast: torch.Tensor,
    kc_count: torch.Tensor,
    kc_last: torch.Tensor,
    bias: torch.Tensor,
    *,
    step_offset: int,
    lr_slow: float,
    lr_fast: float,
    lr_bias: float,
    gamma_fast: float,
    consol_alpha: float = 0.08,
    consol_power: float = 0.5,
    surprise_gain: float = 0.35,
    w_decay: float = 0.003,
    w_clip: float = 12.0,
    do_learn: bool = True,
    use_fast: bool = True,
    update_fast_only: bool = False,
    return_last_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run exact causal token-by-token KC->MBON inference & three-factor plasticity on GPU.

    Parameters
    ----------
    kc_idx : int32 `[T, K]`
        Active Kenyon cell IDs per token (`-1` marks inactive slots).
    kc_val : float32 `[T, K]`
        Active KC firing amplitudes per token.
    targets : int32 `[T]`
        Next-token targets (`-1` skips loss/update on that token).
    w_slow, w_fast : float16/float32 `[N_KC, V]`
        Consolidated `alpha/beta` and episodic `gamma` plastic synapses (modified in-place).
    kc_count : float32 `[N_KC]`
        Per-KC Benna-Fusi consolidation counter (modified in-place).
    kc_last : int32 `[N_KC]`
        Per-KC last-active step for exact `O(1)` lazy exponential decay (modified in-place).
    bias : float32 `[V]`
        Tonic MBON excitability bias (modified in-place).
    """
    assert kc_idx.is_cuda and kc_val.is_cuda and targets.is_cuda
    T, K = kc_idx.shape
    V = w_slow.shape[1]
    block_v = _next_pow2(V)
    if block_v > 4096:
        msg = f"vocab size {V} exceeds single-block SRAM limit 4096"
        raise ValueError(msg)

    losses = torch.zeros(T, dtype=torch.float32, device=kc_idx.device)
    last_logits = (
        torch.empty(V, dtype=torch.float32, device=kc_idx.device)
        if return_last_logits
        else torch.empty(1, dtype=torch.float32, device=kc_idx.device)
    )
    import math

    log_gamma = math.log(max(min(gamma_fast, 1.0), 1e-6))

    _kc_online_stream_kernel[(1,)](
        kc_idx.contiguous(),
        kc_val.contiguous(),
        targets.contiguous(),
        w_slow,
        w_fast,
        kc_count,
        kc_last,
        bias,
        losses,
        last_logits,
        T,
        int(step_offset),
        V=V,
        K=K,
        BLOCK_V=block_v,
        LR_SLOW=float(lr_slow),
        LR_FAST=float(lr_fast),
        LR_BIAS=float(lr_bias),
        GAMMA_FAST=float(gamma_fast),
        LOG_GAMMA=float(log_gamma),
        CONSOL_ALPHA=float(consol_alpha),
        CONSOL_POWER=float(consol_power),
        SURPRISE_GAIN=float(surprise_gain),
        W_DECAY=float(w_decay),
        W_CLIP=float(w_clip),
        DO_LEARN=bool(do_learn),
        USE_FAST=bool(use_fast),
        UPDATE_FAST_ONLY=bool(update_fast_only),
        WRITE_LAST_LOGITS=bool(return_last_logits),
        num_warps=4 if block_v <= 512 else 8,
    )
    return losses, (last_logits if return_last_logits else None)


@triton.jit
def _reservoir_columns_kernel(
    u_ptr,         # [T, N_COL, COL_D] fp32: sensory drive per column
    w_ptr,         # [N_COL, COL_D, COL_D] fp32: per-column recurrent E/I weights
    alpha_ptr,     # [N_COL, COL_D] fp32: multi-timescale membrane leak alphas
    h_init_ptr,    # [N_COL, COL_D] fp32: initial reservoir state (updated in-place to final)
    h_out_ptr,     # [T, N_COL, COL_D] fp32: output reservoir trajectory
    T,
    N_COL: tl.constexpr,
    COL_D: tl.constexpr,
):
    """Parallel cortical E/I column recurrent scan: 1 program per column, weights pinned in SRAM."""
    col = tl.program_id(0)
    offs = tl.arange(0, COL_D)
    row_offs = offs[:, None]
    col_offs = offs[None, :]

    # Pin this column's recurrent weight matrix [COL_D, COL_D], leak alpha, and state in SRAM
    w_base = col * COL_D * COL_D
    W = tl.load(w_ptr + w_base + row_offs * COL_D + col_offs)
    a = tl.load(alpha_ptr + col * COL_D + offs)
    h = tl.load(h_init_ptr + col * COL_D + offs)

    stride_t = N_COL * COL_D
    col_off = col * COL_D
    for t in range(T):
        u = tl.load(u_ptr + t * stride_t + col_off + offs)
        rec = tl.sum(h[:, None] * W, axis=0)
        pre = u + rec
        # Exact tanh via exp2/exp: (e^{2x} - 1)/(e^{2x} + 1), clamped for numerical safety
        z = tl.maximum(tl.minimum(pre, 10.0), -10.0)
        e2z = tl.exp(2.0 * z)
        th = (e2z - 1.0) / (e2z + 1.0)
        h = (1.0 - a) * h + a * th
        tl.store(h_out_ptr + t * stride_t + col_off + offs, h)

    tl.store(h_init_ptr + col_off + offs, h)


def reservoir_columns_scan(
    u_in: torch.Tensor,
    w_cols: torch.Tensor,
    alpha_cols: torch.Tensor,
    h_state: torch.Tensor,
) -> torch.Tensor:
    """Run all cortical E/I reservoir columns across `T` tokens in parallel on GPU.

    Parameters
    ----------
    u_in : float32 `[T, N_COL, COL_D]`
    w_cols : float32 `[N_COL, COL_D, COL_D]`
    alpha_cols : float32 `[N_COL, COL_D]`
    h_state : float32 `[N_COL, COL_D]` (updated in-place with final state)
    """
    T, n_col, col_d = u_in.shape
    h_out = torch.empty_like(u_in)
    _reservoir_columns_kernel[(n_col,)](
        u_in.contiguous(),
        w_cols.contiguous(),
        alpha_cols.contiguous(),
        h_state,
        h_out,
        T,
        N_COL=n_col,
        COL_D=col_d,
        num_warps=4,
    )
    return h_out
