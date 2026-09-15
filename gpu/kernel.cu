// N brains, one graph, one cooperative launch: lif.py's step order on the GPU, K steps at a time.
// Layout: state index = neuron * B + run; a warp owns one neuron and its lanes stride the runs.
// Runs are sorted by duration, so at step t only the first live[t] runs are touched.
// A block of K <= delay steps: every input that lands inside it comes from an event at least
// delay steps old, so it already sits in the ring. Per block: E build the block's inputs as
// per-neuron event lists from the ring and the forced raster -> sync -> I load each neuron
// once, run K steps in registers (integrate, inputs, threshold, reset, ring push, record),
// store once -> sync. Bit-exact with the CPU kernel's per-step arithmetic. Kernel time is
// step0 + t: blocks align with the CPU kernel's delay blocks, so a launch continuing a state
// starts with a partial block up to the next boundary.
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdlib>

#include "batch.h"

namespace cg = cooperative_groups;

constexpr int BLOCK = 256;

// The per-run constants every step reads, as struct-of-arrays in shared memory: lanes of a warp
// read different runs, and a shared gather over consecutive words is conflict-free where a
// global one is 32 sectors. The constant a spike reads (pre_half) stays in p.consts: spikes are
// rare, and 512 runs of them would push the f64 struct past 48 KB.
template <typename T>
struct Shared {
    T e_e[MAX_B], e_i[MAX_B], e_k[MAX_B], amod[MAX_B], inh[MAX_B];
    float exc[MAX_B];
    int accumulate[MAX_B], steps[MAX_B], trial0[MAX_B], table_col[MAX_B];
};

template <typename T>
__device__ void load_shared(const Batch<T>& p, Shared<T>& s) {
    for (int b = threadIdx.x; b < p.B; b += blockDim.x) {
        const Consts<T>& c = p.consts[b];
        s.e_e[b] = c.e_e;
        s.e_i[b] = c.e_i;
        s.e_k[b] = c.e_k;
        s.amod[b] = c.amod;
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

// E: one block per (run, step) pair; warps over that ring slot's senders, lanes over edges.
template <typename T>
__device__ void build(const Batch<T>& p, const Shared<T>& s, int t0, int K, int live, int gen, int* ev_n) {
    const int warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5, lane = threadIdx.x & 31;
    __shared__ int dead;  // read once per block: lanes that disagreed would deadlock the ballot
    for (int item = blockIdx.x; item < live * K; item += gridDim.x) {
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
            for (int q = warp; q < count; q += nwarps) {
                const int i = ring[q];
                const T x = ring_x[q], x2 = ring_x2[q];
                const int kind = k | (p.mod_mask[i] ? EV_MOD : 0);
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
                    if (w != 0.f) event(p, gen, b, slot_e, p.post[e + lane] * p.B + b, kind, w, x);
                    const int slot_s = reserve(fill, p.ev_slice, ws != 0.f);
                    if (ws != 0.f) event(p, gen, b, slot_s, p.post[e + lane] * p.B + b, kind | EV_SLOW, ws, x2);
                }
            }
            const int lo = p.force_ptr[b * (p.T_max + 1) + t], hi = p.force_ptr[b * (p.T_max + 1) + t + 1];
            for (int q = lo; q < hi; q += blockDim.x) {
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

// I: a warp per neuron, lanes over runs; K steps in registers with the block's events applied.
template <typename T>
__device__ void integrate(const Batch<T>& p, const Shared<T>& s, int t0, int K, int live, int gen) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5, lane = threadIdx.x & 31;
    for (int j = warp; j < p.n; j += nwarps) {
        const int base = j * p.B;
        const int probe = p.probe_col[j];
        const int drive = p.drive_col[j];
        for (int b = lane; b < live; b += 32) {
            if (t0 >= s.steps[b] || p.overflow[b]) continue;  // an overflowed run is dead
            const int idx = base + b;
            const unsigned long long h = p.head[idx];
            const int first = (h >> 32) == (unsigned long long)gen ? (int)(h & 0xFFFFFFFFu) : -1;
            T v = p.v[idx], ge = p.ge[idx], gi = p.gi[idx], gs = p.gs[idx], gb = p.gb[idx], m = p.m[idx];
            T x = p.x[idx], x2 = p.x2[idx];
            short r = p.ref[idx];
            const T e_e = s.e_e[b], e_i = s.e_i[b], e_k = s.e_k[b], amod = s.amod[b];
            const T* rule = p.table + (j * p.C + s.table_col[b]) * FIELDS;
            const T rin = rule[R], v_th = rule[V_TH], am = rule[AM], dt_tau = rule[DT_TAU];
            const T ag = rule[AG];  // the fast decay is the cell's family's (lif.TAU_S)
            const T release = rule[RELEASE], ad = rule[AD], agb = rule[AGB];
            const T release2 = rule[RELEASE2], ad2 = rule[AD2], ags = rule[AGS];
            const T v_rest = rule[V_REST], v_reset = rule[V_RESET];
            const bool graded = rule[GRADED] != (T)0, presyn = rule[PRESYN] != (T)0;
            const bool accumulate = s.accumulate[b];
            const float exc = s.exc[b];
            const T inh = s.inh[b];
            const int end = min(K, s.steps[b] - t0);
            // The block's inputs per step, summed in the list's order, plus the forced steps.
            // Per synapse, lif.launch's float order: float32 weight * exc, * inh, * x_i. The
            // modulatory and slow-route inputs land once, at the block's end, as lif._kernel's do.
            T acc_e[KMAX], acc_i[KMAX];
            T acc_m = p.pending[idx], acc_b = p.pending_b[idx], acc_s = p.pending_s[idx];
            unsigned forced_at = 0;
            for (int k = 0; k < KMAX; k++) acc_e[k] = acc_i[k] = 0;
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
                        if (w32 < 0) acc_b -= w;
                        else acc_s += w;
                    } else if (ek & EV_MOD) acc_m += w;
                    else if (w32 < 0) acc_i[ek] -= w;
                    else acc_e[ek] += w;
                }
            }
            for (int k = 0; k < end; k++) {
                const int t = t0 + k;
                bool crossed = false;
                x = (T)1 - ((T)1 - x) * ad;  // the release resources recover every step, frozen or not
                x2 = (T)1 - ((T)1 - x2) * ad2;
                m *= amod;
                const T gb_now = gb, gs_now = gs;  // the slow routes enter at the step's start, decay after
                gb *= agb;
                gs *= ags;
                if (r > 0) --r;
                if (r > 0) {  // refractory: v held, the conductances decay
                    ge *= ag;
                    gi *= ag;
                } else {
                    const T ge_now = ge + (drive >= 0 ? p.drive_g[(drive * p.B + b) * p.T_max + t] : (T)0);
                    const T total = rin * (ge_now + gi + gb_now + gs_now);
                    const T v_inf = (v_rest + rin * ((ge_now + gs_now) * e_e + gi * e_i + gb_now * e_k)) / ((T)1 + total);
                    v = v_inf + (v - v_inf) * am * exp(-dt_tau * total);
                    ge *= ag;
                    gi *= ag;
                    crossed = v > v_th && !graded && p.frozen[idx] != 0;  // a forced cell never
                }
                if (probe >= 0 && t >= s.trial0[b]) {  // after the decay, before the deliveries
                    const int at = t - s.trial0[b];
                    p.v_out[(probe * p.B + b) * p.t_out + at] = v;
                    T* g = p.g_out + ((probe * p.B + b) * 4) * p.t_out + at;
                    g[0] = ge;
                    g[p.t_out] = gi;
                    g[2 * p.t_out] = gs;
                    g[3 * p.t_out] = gb;
                }
                if (graded && (p.step0 + t) % p.delay == 0) {
                    const T drive = max(v - v_rest, (T)0) / p.v_graded;
                    push(p, b, t, j, drive, drive);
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
                    const int o = atomicAdd(&p.out_n[b], 1);
                    if (o < p.cap_out) {
                        p.out_step[b * p.cap_out + o] = t;
                        p.out_nrn[b * p.cap_out + o] = j;
                    } else {
                        atomicOr(&p.overflow[b], 1);
                    }
                }
                if (accumulate || r == 0) {
                    ge += acc_e[k];
                    gi += acc_i[k];
                }
            }
            if ((p.step0 + t0 + end) % p.delay == 0) {
                m += acc_m;
                gb += acc_b;
                gs += acc_s;
                acc_m = acc_b = acc_s = 0;
            }
            p.pending[idx] = acc_m;
            p.pending_b[idx] = acc_b;
            p.pending_s[idx] = acc_s;
            p.v[idx] = v;
            p.ge[idx] = ge;
            p.gi[idx] = gi;
            p.gs[idx] = gs;
            p.gb[idx] = gb;
            p.m[idx] = m;
            p.x[idx] = x;
            p.x2[idx] = x2;
            p.ref[idx] = r;
        }
    }
}

template <typename T>
__global__ void step_loop(Batch<T> p) {
    __shared__ Shared<T> s;
    load_shared(p, s);
    cg::grid_group grid = cg::this_grid();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = 0;
    // the first block ends at the next kernel-time block boundary, the rest are K = delay long
    for (int t0 = 0, K = p.K - p.step0 % p.K; t0 < p.T_max; t0 += K, K = p.K, blk++) {
        K = min(K, p.T_max - t0);
        const int live = p.live[t0];
        const int gen = blk + 1;
        build(p, s, t0, K, live, gen, p.ev_n + (blk & 1) * p.B);
        grid.sync();
        if (tid < p.B) p.ev_n[((blk + 1) & 1) * p.B + tid] = 0;  // the next block's fills, idle now
        integrate(p, s, t0, K, live, gen);
        // The K consumed ring slots are next written at step t0 + R_ring, two blocks away.
        for (int b = blockIdx.x; b < live; b += gridDim.x)
            for (int k = threadIdx.x; k < K; k += blockDim.x)
                p.ring_n[b * p.R_ring + (p.step0 + t0 + k) % p.R_ring] = 0;
        grid.sync();
    }
}

template <typename T>
static int launch(const Batch<T>& p, cudaStream_t stream, const char** what) {
    int device = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, step_loop<T>, BLOCK, 0);
    if (per_sm <= 0) {
        *what = "step_loop does not fit on this device";
        return 1;
    }
    // L2F_GRID, when set, caps the grid below every SM's full occupancy: the grid.sync
    // scan of gpu-design.md's milestone 2 (gpu_probe.py --grid); a cooperative launch
    // needs every block resident, so the cap never rises above that.
    int blocks = sms * per_sm;
    if (const char* env = std::getenv("L2F_GRID")) {
        const int want = std::atoi(env);
        if (want > 0 && want < blocks) blocks = want;
    }
    const dim3 grid(blocks), block(BLOCK);
    Batch<T> arg = p;
    void* args[] = {&arg};
    const cudaError_t err =
        cudaLaunchCooperativeKernel((void*)step_loop<T>, grid, block, args, 0, stream);
    *what = cudaGetErrorString(err);
    return (int)err;
}

int launch_f32(const Batch<float>& p, cudaStream_t stream, const char** what) {
    return launch<float>(p, stream, what);
}

int launch_f64(const Batch<double>& p, cudaStream_t stream, const char** what) {
    return launch<double>(p, stream, what);
}
