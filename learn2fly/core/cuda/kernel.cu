// N brains, one graph, one cooperative launch: lif.py's step order on the GPU, K steps at a time.
// Layout: state index = neuron * B + run; a warp owns 32 / B whole neurons and its lanes tile
// their runs, so a batch narrower than a warp still fills one.
// Runs are sorted by duration, so at step t only the first live[t] runs are touched.
// A block of K <= delay steps: every input that lands inside it comes from an event at least
// delay steps old, so it already sits in the ring. Per block: E build the block's inputs as
// per-neuron event lists from the ring and the forced raster -> sync -> I load each neuron
// once, gather the graded senders' drive, run K steps in registers (integrate, inputs,
// threshold, reset, ring push, record), store once -> sync. A graded sender never enters the
// ring: its targets read one drive each, which was 94% of the pool's traffic on the learning
// circuit. Bit-exact with the CPU kernel's per-step arithmetic. Kernel time is
// step0 + t: blocks align with the CPU kernel's delay blocks, so a launch continuing a state
// starts with a partial block up to the next boundary.
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdlib>

#include "batch.h"
#include "phase.cuh"

namespace cg = cooperative_groups;

constexpr int BLOCK = 256;

// The per-run constants every step reads, as struct-of-arrays in shared memory: lanes of a warp
// read different runs, and a shared gather over consecutive words is conflict-free where a
// global one is 32 sectors. The constant a spike reads (pre_half) stays in p.consts: spikes are
// rare, and 512 runs of them would push the f64 struct past 48 KB.
template <typename T>
struct Shared {
    T e_e[MAX_B], e_k[MAX_B], inh[MAX_B];
    float exc[MAX_B];
    int accumulate[MAX_B], steps[MAX_B], trial0[MAX_B], table_col[MAX_B];
};

template <typename T>
__device__ void load_shared(const Batch<T>& p, Shared<T>& s) {
    for (int b = threadIdx.x; b < p.B; b += blockDim.x) {
        const Consts<T>& c = p.consts[b];
        s.e_e[b] = c.e_e;
        s.e_k[b] = c.e_k;
        s.inh[b] = c.inh;
        s.exc[b] = c.exc;
        s.accumulate[b] = c.accumulate;
        s.steps[b] = c.steps;
        s.trial0[b] = c.trial0;
        s.table_col[b] = c.table_col;
    }
    __syncthreads();
}

// One slot of the run's slice per active lane with a single atomic per warp; every lane must
// call this. A full slice stops counting, so the counter never wraps and event() sees e >= cap.
__device__ inline int reserve(int* ev_n, int cap, bool active) {
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    const int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
    int base = cap;
    if (mask) {
        if (lane == leader && *ev_n < cap) base = atomicAdd(ev_n, __popc(mask));
        base = __shfl_sync(0xffffffffu, base, leader);
    }
    return active ? base + __popc(mask & ((1u << lane) - 1u)) : -1;
}

// Push one event onto idx's list for this block; gen tags heads so stale ones read as empty.
// ev_k holds the step within the block for an input, and -(k + 1) for a forced spike.
template <typename T>
__device__ inline void event(const Batch<T>& p, int gen, int b, int e, int idx, int k, float w, T x) {
    if (e >= p.ev_slice) {
        atomicOr(p.overflow + b, 4);
        return;
    }
    e += b * p.ev_slice;
    p.ev_k[e] = k;
    p.ev_w[e] = w;
    p.ev_x[e] = x;
    const unsigned long long old =
        atomicExch(&p.head[idx], ((unsigned long long)gen << 32) | (unsigned)e);
    p.ev_next[e] = (old >> 32) == (unsigned long long)gen ? (int)(old & 0xFFFFFFFFu) : -1;
}

// E: a group of blocks per (run, step) pair, one block once the pairs outnumber the grid;
// warps over that ring slot's senders, lanes over edges. One brain has K pairs a block, so
// without the groups 18 of the grid's blocks would walk every edge the block pushes.
template <typename T>
__device__ void build(const Batch<T>& p, const Shared<T>& s, int t0, int K, int live, int gen, int* ev_n) {
    const int warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5, lane = threadIdx.x & 31;
    const int items = live * K, per = items < (int)gridDim.x ? gridDim.x / items : 1;
    const int part = blockIdx.x % per;  // this block's share of its pair's work
    const int wq = part * nwarps + warp, wstride = per * nwarps;
    __shared__ int dead;  // read once per block: lanes that disagreed would deadlock the ballot
    for (int item = blockIdx.x / per; item < items; item += gridDim.x / per) {
        const int b = item / K, k = item % K;
        int* fill = ev_n + b;
        __syncthreads();  // the previous item's readers are done with `dead`
        if (threadIdx.x == 0) dead = p.overflow[b];
        __syncthreads();
        {
            const int t = t0 + k;
            if (t >= s.steps[b] || dead) continue;  // an overflowed run is dead
            const int slot = (p.step0 + t) % p.R_ring;
            const int count = min(p.ring_n[b * p.R_ring + slot], p.cap_ring);
            const int* ring = p.ring + (b * p.R_ring + slot) * p.cap_ring;
            const T* ring_x = p.ring_x + (b * p.R_ring + slot) * p.cap_ring;
            const T* ring_x2 = p.ring_x2 + (b * p.R_ring + slot) * p.cap_ring;
            for (int q = wq; q < count; q += wstride) {
                const int i = ring[q];
                const T x = ring_x[q], x2 = ring_x2[q];
                const int64_t e0 = p.ptr[i], e1 = p.ptr[i + 1];
                for (int64_t e = e0; e < e1; e += 32) {  // warp-convergent, so reserve() may ballot
                    const bool in = e + lane < e1;
                    float w = in ? p.weight[e + lane] : 0.f;
                    const float ws = in ? p.weight_slow[e + lane] : 0.f;
                    if (p.plastic_col != nullptr && in) {  // the run's efficacy, one float32 product
                        const int col = p.plastic_col[e + lane];
                        if (col >= 0) w *= p.eff[col * p.B + b];
                    }
                    const int slot_e = reserve(fill, p.ev_slice, w != 0.f);
                    if (w != 0.f) event(p, gen, b, slot_e, p.post[e + lane] * p.B + b, k, w, x);
                    const int slot_s = reserve(fill, p.ev_slice, ws != 0.f);
                    if (ws != 0.f) event(p, gen, b, slot_s, p.post[e + lane] * p.B + b, k | EV_SLOW, ws, x2);
                }
            }
            const int lo = p.force_ptr[b * (p.T_max + 1) + t], hi = p.force_ptr[b * (p.T_max + 1) + t + 1];
            for (int q = lo + part * blockDim.x; q < hi; q += per * blockDim.x) {
                const bool active = q + (int)threadIdx.x < hi;
                const int slot_e = reserve(fill, p.ev_slice, active);
                if (active) event(p, gen, b, slot_e, p.force_nrn[q + threadIdx.x] * p.B + b, -(k + 1), 0.f, (T)0);
            }
        }
    }
}

template <typename T>
__device__ inline void push(const Batch<T>& p, int b, int t, int j, T factor, T factor2) {
    const int fut = (p.step0 + t + p.delay) % p.R_ring;
    const int q = atomicAdd(&p.ring_n[b * p.R_ring + fut], 1);
    if (q < p.cap_ring) {
        p.ring[(b * p.R_ring + fut) * p.cap_ring + q] = j;
        p.ring_x[(b * p.R_ring + fut) * p.cap_ring + q] = factor;
        p.ring_x2[(b * p.R_ring + fut) * p.cap_ring + q] = factor2;
    } else {
        atomicOr(&p.overflow[b], 2);
    }
}

__device__ inline int64_t fixed(float w) { return __float2ll_rn(w * FIX); }
__device__ inline double fixed(double w) { return w; }
__device__ inline float unfixed(int64_t s) { return (float)s * (1.0f / FIX); }
__device__ inline double unfixed(double s) { return s; }

// I: a warp per `per` neurons, lanes over their runs; K steps in registers with the block's
// events applied. A batch narrower than a warp tiles whole neurons across the lanes: six
// replicates put 30 of 32 lanes to work over 30 consecutive state words, against 6 of 32 over 6.
template <typename T>
__device__ void integrate(const Batch<T>& p, const Shared<T>& s, int t0, int K, int live,
                          int gen, int blk) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5, lane = threadIdx.x & 31;
    const int per = p.B <= 32 ? 32 / p.B : 1;  // neurons a warp owns, at least one
    const int dj = per > 1 ? lane / p.B : 0, b0 = per > 1 ? lane % p.B : lane;
    const int b_step = per > 1 ? p.B : 32;  // a wider batch than a warp still strides its runs
    // The graded senders' drive lands on a delay boundary alone, and the block before wrote it.
    const bool gathering = p.G > 0 && (p.step0 + t0) % p.delay == 0;
    const int slot = ((((p.step0 + t0) / p.delay) & 1) ^ 1) * p.G;
    for (int j = warp * per + dj; j - dj < p.n; j += nwarps * per) {
        if (j >= p.n || lane >= per * p.B) continue;  // the lanes past the last whole neuron
        const int base = j * p.B;
        const int probe = p.probe_col[j];
        const int drive = p.drive_col[j];
        const int rrow = p.rule.on ? p.rule.rule_row[j] : -1;  // this cell's row in `fired`
        const int g0 = gathering ? p.grad_ptr[j] : 0, g1 = gathering ? p.grad_ptr[j + 1] : 0;
        for (int b = b0; b < live; b += b_step) {
            if (t0 >= s.steps[b] || p.overflow[b]) continue;  // an overflowed run is dead
            const int idx = base + b;
            const unsigned long long h = p.head[idx];
            const int first = (h >> 32) == (unsigned long long)gen ? (int)(h & 0xFFFFFFFFu) : -1;
            T v = p.v[idx], ge = p.ge[idx], gi = p.gi[idx], gs = p.gs[idx], gb = p.gb[idx];
            T x = p.x[idx], x2 = p.x2[idx];
            short r = p.ref[idx];
            const T e_e = s.e_e[b], e_k = s.e_k[b];
            const T* rule = p.table + (j * p.C + s.table_col[b]) * FIELDS;
            const T rin = rule[R], v_th = rule[V_TH], am = rule[AM], dt_tau = rule[DT_TAU];
            const T ag = rule[AG], agi = rule[AGI];  // the cell's family's (lif.TAU_S, TAU_I)
            const T release = rule[RELEASE], ad = rule[AD], agb = rule[AGB];
            const T release2 = rule[RELEASE2], ad2 = rule[AD2], ags = rule[AGS];
            const T v_rest = rule[V_REST], v_reset = rule[V_RESET], e_i = rule[E_I];
            const bool graded = rule[GRADED] != (T)0, presyn = rule[PRESYN] != (T)0;
            const bool accumulate = s.accumulate[b];
            const float exc = s.exc[b];
            const T inh = s.inh[b];
            const int end = min(K, s.steps[b] - t0);
            // The block's inputs per step, summed as batch.h's Sum, plus the forced steps.
            // Per synapse, lif.launch's float order: float32 weight * exc, * inh, * x_i. The
            // slow-route inputs land once, at the block's end, as lif._kernel's do.
            // The per-step accumulators are indexed at run time, so they live in local memory:
            // a lane with no event this block neither clears them nor reads them, and adding
            // their zeros is what it skips. Most lane-blocks carry no event (benchmarks.md).
            using S = typename Sum<T>::type;
            S acc_e[KMAX], acc_i[KMAX];
            S acc_b = p.pending_b[idx], acc_s = p.pending_s[idx];
            unsigned fired_at = 0;  // the rule's cells carry their spike steps to the rule phase
            // The graded senders' drive of the block before lands on this block's first step,
            // ahead of that step's own events as lif._kernel's queue puts it. A target reads one
            // drive per graded sender; the sender's fan-out never enters the pool. The float
            // order is phase E's and this phase's, in one place: weight x exc, the inhibitory
            // multiplier by sign, then the drive the ring carried as a factor.
            T gath_e = 0, gath_i = 0;
            for (int q = g0; q < g1; q++) {
                const T held = p.gdrive[(slot + p.grad_col[p.grad_pre[q]]) * p.B + b];
                float w32 = p.grad_w[q];
                if (p.grad_pc != nullptr) {
                    const int col = p.grad_pc[q];
                    if (col >= 0) w32 *= p.eff[col * p.B + b];
                }
                if (w32 != 0.f) {
                    T w = (T)(w32 * exc);
                    if (w32 < 0) w *= inh;
                    w *= held;
                    if (w32 < 0) gath_i -= w;
                    else gath_e += w;
                }
                const float ws32 = p.grad_ws[q];
                if (ws32 != 0.f) {
                    T ws = (T)(ws32 * exc);
                    if (ws32 < 0) ws *= inh;
                    ws *= held;
                    if (ws32 < 0) acc_b -= fixed(ws);
                    else acc_s += fixed(ws);
                }
            }
            unsigned forced_at = 0;
            const bool events = first >= 0;
            for (int k = 0; events && k < end; k++) acc_e[k] = acc_i[k] = 0;
            for (int e = first, hops = 0; e >= 0 && hops < p.ev_slice; e = p.ev_next[e], hops++) {
                const int ek = p.ev_k[e];
                if (ek < 0) {
                    forced_at |= 1u << (-ek - 1);
                } else {
                    const float w32 = p.ev_w[e];
                    T w = (T)(w32 * exc);
                    if (w32 < 0) w *= inh;
                    w *= p.ev_x[e];
                    if (ek & EV_SLOW) {
                        if (w32 < 0) acc_b -= fixed(w);
                        else acc_s += fixed(w);
                    } else if (w32 < 0) acc_i[ek] -= fixed(w);
                    else acc_e[ek] += fixed(w);
                }
            }
            for (int k = 0; k < end; k++) {
                const int t = t0 + k;
                bool crossed = false;
                x = (T)1 - ((T)1 - x) * ad;  // the release resources recover every step, frozen or not
                x2 = (T)1 - ((T)1 - x2) * ad2;
                const T gb_now = gb, gs_now = gs;  // the slow routes enter at the step's start, decay after
                gb *= agb;
                gs *= ags;
                if (r > 0) --r;
                if (r > 0) {  // refractory: v held, the conductances decay
                    ge *= ag;
                    gi *= agi;
                } else {
                    const T ge_now = ge + (drive >= 0 ? p.drive_g[((int64_t)drive * p.T_max + t) * p.B + b] : (T)0);
                    const T total = rin * (ge_now + gi + gb_now + gs_now);
                    const T v_inf = (v_rest + rin * ((ge_now + gs_now) * e_e + gi * e_i + gb_now * e_k)) / ((T)1 + total);
                    v = v_inf + (v - v_inf) * am * exp(-dt_tau * total);
                    ge *= ag;
                    gi *= agi;
                    crossed = v > v_th && !graded && p.frozen[idx] != 0;  // a forced cell never
                }
                if (probe >= 0 && t >= s.trial0[b]) {  // after the decay, before the deliveries
                    const int at = t - s.trial0[b];
                    const int64_t row = (int64_t)p.t_out * p.B;  // run-fastest: a warp's lanes coalesce
                    p.v_out[probe * row + (int64_t)at * p.B + b] = v;
                    T* g = p.g_out + 4 * probe * row + (int64_t)at * p.B + b;
                    g[0] = ge;
                    g[row] = gi;
                    g[2 * row] = gs;
                    g[3 * row] = gb;
                }
                if (graded && (p.step0 + t) % p.delay == 0) {
                    // what this cell's targets gather one block on, where the ring carried it
                    const T drive = max(v - v_rest, (T)0) / p.v_graded;
                    const int into = (((p.step0 + t) / p.delay) & 1) * p.G;
                    p.gdrive[(into + p.grad_col[j]) * p.B + b] = drive;
                }
                // the reset precedes the step's inputs: a spiking cell is refractory to the
                // input landing on its spike step (lif._kernel, Brian2's slot order)
                if (crossed || (forced_at >> k) & 1u) {
                    v = v_reset;  // the reset leaves ge and gi: a spike closes no receptor
                    r = p.frozen[idx];
                    // a terminal's slow conductance scales its release probability: each
                    // component carries less and depletes less (lif._kernel)
                    const T f = presyn ? (T)1 / ((T)1 + gb / p.consts[b].pre_half) : (T)1;
                    push(p, b, t, j, x * f, x2 * f);
                    x *= (T)1 - release * f;
                    x2 *= (T)1 - release2 * f;
                    fired_at |= 1u << k;
                    const int o = atomicAdd(&p.out_n[b], 1);
                    if (o < p.cap_out) {
                        p.out_step[b * p.cap_out + o] = t;
                        p.out_nrn[b * p.cap_out + o] = j;
                    } else {
                        atomicOr(&p.overflow[b], 1);
                    }
                }
                if (accumulate || r == 0) {
                    if (k == 0 && g1 > g0) {  // the graded drive first, as the queue orders it
                        ge += gath_e;
                        gi += gath_i;
                    }
                    if (events) {
                        ge += unfixed(acc_e[k]);
                        gi += unfixed(acc_i[k]);
                    }
                }
            }
            if ((p.step0 + t0 + end) % p.delay == 0) {
                gb += unfixed(acc_b);
                gs += unfixed(acc_s);
                acc_b = acc_s = 0;
            }
            p.pending_b[idx] = acc_b;
            p.pending_s[idx] = acc_s;
            p.v[idx] = v;
            p.ge[idx] = ge;
            p.gi[idx] = gi;
            p.gs[idx] = gs;
            p.gb[idx] = gb;
            p.x[idx] = x;
            p.x2[idx] = x2;
            p.ref[idx] = r;
            if (rrow >= 0) {
                p.rule.fired[(int64_t)rrow * p.B + b] = fired_at;
                if (fired_at && rrow >= p.rule.pairs.N)  // a DAN: the run carries a dose
                    atomicOr(&p.rule.dan_any[(blk & 1) * p.B + b], fired_at);
                else if (fired_at && p.rule.factored)  // a KC: its groups step to its spikes
                    for (int c = 0; c < p.rule.pairs.C; c++) {
                        const int g = p.rule.group_of[(int64_t)rrow * p.rule.pairs.C + c];
                        if (g >= 0)
                            atomicOr(&p.rule.member_steps[((blk & 1) * p.B + b) * p.rule.G + g],
                                     fired_at);
                    }
            }
        }
    }
}

// Registers, not shared memory, set this kernel's occupancy: at 65,536 registers per SM and
// 256 threads a block, three resident blocks need 85 each. The bound makes ptxas hit that
// instead of letting the integrate phase's live range decide it (benchmarks.md, the grid scan).
constexpr int PER_SM = 3;

// The rule's block: every KC row and run whose own cell or a dosing DAN fired in the block
// just integrated, advanced through its events in step order and composed onto its edges. The
// composed efficacy reaches phase E at the next block, the one-block lag the plan declares.
template <class M, typename T>
__device__ void rule_block(const Batch<T>& p, int t0, int K, int live, int blk,
                           cg::grid_group& grid) {
    const RuleIn& r = p.rule;
    const int stride = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // A pair with live dopamine and a warm KC trace accrues depression with no event of its
    // own, so a block crossing the sweep grid advances every pair, as the host rule's
    // `SWEEP_MS` does. Both bound how stale an event-less factor reaches phase E.
    const double t_start = phase::at_step(r, t0, 0), t_end = phase::at_step(r, t0, K);
    const bool sweep = r.sweep_ms > 0.0
                       && floor(t_end / r.sweep_ms) > floor(t_start / r.sweep_ms);
    if (r.factored) {  // each (group, run) once, before any row reads its events
        for (int item = tid; item < r.G * live; item += stride) {
            const int g = item / live, b = item % live;
            if (p.overflow[b]) r.ev_mask[(int64_t)b * r.G + g] = 0;
            else phase::group_block<M>(r, g, b, p.B, t0, blk, sweep, t_end);
        }
        grid.sync();
    }
    // A warp owns 32 / live whole rows and its lanes tile their runs, as phase I does, so
    // the walk costs two integer divisions a thread rather than two an item. A lane cannot
    // hold more than one run, so above 32 live runs the warp walks them in groups of 32:
    // without that loop every run past the thirty-second keeps a stale efficacy.
    const int warp = tid >> 5, nwarps = stride >> 5, lane = threadIdx.x & 31;
    const int rows = live <= 32 ? 32 / live : 1;
    const int di = live <= 32 ? lane / live : 0;
    const int groups = live <= 32 ? 1 : (live + 31) >> 5;
    for (int g = 0; g < groups; g++) {
        const int b = live <= 32 ? lane % live : (g << 5) + lane;
        if (b >= live) continue;  // the last group's spare lanes own no run
        for (int i = warp * rows + di; i - di < r.pairs.N; i += nwarps * rows) {
            if (i >= r.pairs.N || lane >= rows * live) continue;
            if (p.overflow[b]) continue;  // a dead run's `fired` is stale: phase I stopped it
            const Pairs pb = rule::at(r.pairs, b);
            bool moved;
            if (r.factored) {
                moved = phase::row_block<M>(r, pb, i, b, p.B, t0);
            } else {
                unsigned mask = r.fired[(int64_t)i * p.B + b];
                if (r.dan_any[(blk & 1) * p.B + b])  // most blocks carry no dose in this run
                    for (int64_t q = r.dose_ptr[i]; q < r.dose_ptr[i + 1]; q++)
                        mask |= r.fired[(int64_t)r.dose_dan[q] * p.B + b];
                if (!mask && !sweep) continue;
                moved = mask != 0 && phase::events<M>(r, pb, i, b, p.B, mask, t0);
                if (sweep) moved |= phase::sweep<M>(r, pb, i, b, t_end, false);
            }
            if (moved) rule::compose(r, pb, i, b, p.B, p.eff);
        }
    }
    // the parity the next block's phase I will OR into, idle now and read by nobody
    for (int q = tid; q < p.B; q += stride) r.dan_any[((blk + 1) & 1) * p.B + q] = 0;
    if (r.factored)
        for (int q = tid; q < p.B * r.G; q += stride)
            r.member_steps[((blk + 1) & 1) * p.B * r.G + q] = 0;
}

// The launch's end: every group to `t`, then every pair, then every row it moved composed.
template <class M>
__global__ void finish_groups(RuleIn r, int B, double t) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t item = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; item < (int64_t)r.G * B;
         item += stride) {
        const int g = (int)(item / B), b = (int)(item % B);
        double* s = r.gstate + ((int64_t)b * r.G + g) * GS_FIELDS;
        double* e = phase::record(r, b, g, 0);
        phase::anchored_to<M>(r, g, b, s, t, e);
        phase::settle(s, e);
        phase::reanchor(s, e);
    }
}

// The bulk pass over a launch the network ran frozen: each (group, run) through its events in
// step order, re-anchoring at the sweep grid between them, one record per event.
template <class M>
__global__ void replay_groups(RuleIn r, Replay q, int B) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t bg = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; bg < (int64_t)r.G * B;
         bg += stride) {
        const int b = (int)(bg / r.G), g = (int)(bg % r.G);
        double* s = r.gstate + bg * GS_FIELDS;
        r.epoch0[bg] = s[GS_EPOCH];
        for (int64_t e = q.gev_ptr[bg]; e < q.gev_ptr[bg + 1]; e++) {
            double* rec = q.rec + e * EV_FIELDS;
            phase::anchored_to<M>(r, g, b, s, phase::at_step(r, q.gev_step[e], 0), rec);
            for (int64_t d = q.gev_dose_ptr[e]; d < q.gev_dose_ptr[e + 1]; d++)
                s[GS_D] += q.gev_dose_amt[d];
            phase::settle(s, rec);
        }
    }
}

// The group's record at `step`, which its member KC's spike put there.
__device__ inline int64_t event_at(const Replay& q, int64_t lo, int64_t hi, int step) {
    while (hi - lo > 1) {
        const int64_t mid = (lo + hi) >> 1;
        if (q.gev_step[mid] <= step) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Then each (KC row, run) through its own spikes and its groups' doses in step order, as
// row_block walks a block's: a spike closes every compartment at its step and reads, a dose
// closes the dosed compartment. The launch's end is finish_rule's.
template <class M>
__global__ void replay_rows(RuleIn r, Replay q, int B) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int C = r.pairs.C;
    for (int64_t item = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
         item < (int64_t)r.pairs.N * B; item += stride) {
        const int b = (int)(item / r.pairs.N), i = (int)(item % r.pairs.N);
        const Pairs pb = rule::at(r.pairs, b);
        const int* grp = r.group_of + (int64_t)i * C;
        int64_t own = q.own_ptr[item];
        const int64_t own_end = q.own_ptr[item + 1];
        int64_t at[16];  // ceiling: 16 compartments; COMPARTMENTS has 9
        for (int c = 0; c < C; c++) at[c] = grp[c] >= 0 ? q.gdose_ptr[(int64_t)b * r.G + grp[c]] : 0;
        for (;;) {
            int k = own < own_end ? q.own_step[own] : INT_MAX;
            for (int c = 0; c < C; c++)
                if (grp[c] >= 0 && at[c] < q.gdose_ptr[(int64_t)b * r.G + grp[c] + 1])
                    k = min(k, q.gev_step[q.gdose_ev[at[c]]]);
            if (k == INT_MAX) break;
            const double t = phase::at_step(r, k, 0);
            const bool spike = own < own_end && q.own_step[own] == k;
            for (int c = 0; c < C; c++) {
                const int g = grp[c];
                const int64_t bg = (int64_t)b * r.G + g;
                const bool dosed = g >= 0 && at[c] < q.gdose_ptr[bg + 1]
                                   && q.gev_step[q.gdose_ev[at[c]]] == k;
                if (spike) {
                    if (g < 0) M::advance(r, pb, i, c, b, t);
                    else {
                        const int64_t e = dosed ? q.gdose_ev[at[c]]
                                                : event_at(q, q.gev_ptr[bg], q.gev_ptr[bg + 1], k);
                        phase::at_event<M>(r, pb, i, c, b, g, q.rec + e * EV_FIELDS);
                    }
                } else if (dosed) {
                    phase::at_event<M>(r, pb, i, c, b, g, q.rec + q.gdose_ev[at[c]] * EV_FIELDS);
                }
                if (dosed) at[c]++;
            }
            if (spike) {
                M::read(r, pb, i, b, t);
                own++;
            }
        }
    }
}

template <class M>
static void replay(const RuleIn& r, const Replay& q, int B, cudaStream_t stream) {
    const auto grid = [](int64_t items) { return (int)(items > 0 ? (items + BLOCK - 1) / BLOCK : 1); };
    replay_groups<M><<<grid((int64_t)r.G * B), BLOCK, 0, stream>>>(r, q, B);
    replay_rows<M><<<grid((int64_t)r.pairs.N * B), BLOCK, 0, stream>>>(r, q, B);
}

int replay_rule(const RuleIn& r, const Replay& q, int B, cudaStream_t stream) {
    if (r.causal) replay<phase::Causal>(r, q, B, stream);
    else replay<phase::Timing>(r, q, B, stream);
    return (int)cudaGetLastError();
}

template <class M>
__global__ void finish_rows(RuleIn r, float* eff, int B, double t) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t item = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
         item < (int64_t)r.pairs.N * B; item += stride) {
        const int i = (int)(item / B), b = (int)(item % B);
        const Pairs pb = rule::at(r.pairs, b);
        const bool moved = r.factored ? phase::row_finish<M>(r, pb, i, b, t)
                                      : phase::sweep<M>(r, pb, i, b, t, true);
        if (moved) rule::compose(r, pb, i, b, B, eff);
    }
}

template <class M>
static void finish(const RuleIn& r, float* eff, int B, double t, cudaStream_t stream) {
    const auto grid = [](int64_t items) { return (int)(items > 0 ? (items + BLOCK - 1) / BLOCK : 1); };
    if (r.factored) finish_groups<M><<<grid((int64_t)r.G * B), BLOCK, 0, stream>>>(r, B, t);
    finish_rows<M><<<grid((int64_t)r.pairs.N * B), BLOCK, 0, stream>>>(r, eff, B, t);
}

int finish_rule(const RuleIn& r, float* eff, int B, double t, cudaStream_t stream) {
    if (r.causal) finish<phase::Causal>(r, eff, B, t, stream);
    else finish<phase::Timing>(r, eff, B, t, stream);
    return (int)cudaGetLastError();
}

template <typename T>
__global__ void __launch_bounds__(BLOCK, PER_SM) step_loop(Batch<T> p) {
    __shared__ Shared<T> s;
    load_shared(p, s);
    cg::grid_group grid = cg::this_grid();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = 0;
    // the first block ends at the next kernel-time block boundary, the rest are K = delay long
    for (int t0 = 0, K = p.K - p.step0 % p.K; t0 < p.T_max; t0 += K, K = p.K, blk++) {
        K = min(K, p.T_max - t0);
        const int live = p.live[t0];
        const int gen = p.step0 + t0 + 1;  // kernel time, so an earlier launch's head is stale
        build(p, s, t0, K, live, gen, p.ev_n + (blk & 1) * p.B);
        grid.sync();
        if (tid < p.B) p.ev_n[((blk + 1) & 1) * p.B + tid] = 0;  // the next block's fills, idle now
        integrate(p, s, t0, K, live, gen, blk);
        // The K consumed ring slots are next written at step t0 + R_ring, two blocks away.
        for (int b = blockIdx.x; b < live; b += gridDim.x)
            for (int k = threadIdx.x; k < K; k += blockDim.x)
                p.ring_n[b * p.R_ring + (p.step0 + t0 + k) % p.R_ring] = 0;
        if (p.rule.on) {
            grid.sync();  // phase I's `fired` before the rule reads it
            if (p.rule.causal) rule_block<phase::Causal>(p, t0, K, live, blk, grid);
            else rule_block<phase::Timing>(p, t0, K, live, blk, grid);
        }
        grid.sync();
    }
}

// The cooperative grid: every SM's full occupancy for this instantiation, or 0 if it does not
// fit. L2F_GRID, when set, caps it below that for the grid.sync scan of gpu-design.md's
// milestone 2 (gpu_probe.py --grid); a cooperative launch needs every block resident, so the
// cap never rises above it. Registers decide `per_sm`, so a kernel edit can move the whole grid.
template <typename T>
static int blocks_for() {
    int device = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, step_loop<T>, BLOCK, 0);
    int blocks = sms * per_sm;
    if (const char* env = std::getenv("L2F_GRID")) {
        const int want = std::atoi(env);
        if (want > 0 && want < blocks) blocks = want;
    }
    return per_sm <= 0 ? 0 : blocks;
}

int grid_blocks(bool f64) { return f64 ? blocks_for<double>() : blocks_for<float>(); }

template <typename T>
static int launch(const Batch<T>& p, cudaStream_t stream, const char** what) {
    const int blocks = blocks_for<T>();
    if (blocks <= 0) {
        *what = "step_loop does not fit on this device";
        return 1;
    }
    const dim3 grid(blocks), block(BLOCK);
    Batch<T> arg = p;
    void* args[] = {&arg};
    const cudaError_t err =
        cudaLaunchCooperativeKernel((void*)step_loop<T>, grid, block, args, 0, stream);
    *what = cudaGetErrorString(err);
    return (int)err;
}

// One thread per (KC row, compartment): the device rule's advance over a whole pair array.
// tests/test_rule.py holds it against plasticity._advance on the same state.
__global__ void advance_all(Pairs p, const double* consts, double t, bool camp_on, bool ip3_on,
                            char* moved) {
    const int64_t n = (int64_t)p.N * p.C;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t q = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; q < n; q += stride) {
        const bool m = rule::advance(p, q / p.C, (int)(q % p.C), t, consts, camp_on, ip3_on);
        moved[q] = m ? 1 : 0;
    }
}

int advance_pairs(const Pairs& p, const double* consts, double t, bool camp_on, bool ip3_on,
                  char* moved, cudaStream_t stream) {
    const int64_t n = (int64_t)p.N * p.C;
    const int64_t blocks = (n + BLOCK - 1) / BLOCK;
    advance_all<<<(int)(blocks > 0 ? blocks : 1), BLOCK, 0, stream>>>(
        p, consts, t, camp_on, ip3_on, moved);
    return (int)cudaGetLastError();
}

int launch_f32(const Batch<float>& p, cudaStream_t stream, const char** what) {
    return launch<float>(p, stream, what);
}

int launch_f64(const Batch<double>& p, cudaStream_t stream, const char** what) {
    return launch<double>(p, stream, what);
}
