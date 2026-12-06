// N brains, one graph, one cooperative launch: lif.py's step order on the GPU, a delay block
// at a time behind two grid barriers. Layout: state index = neuron * B + run.
// A block is K = delay steps aligned to kernel time step0 + t, so a spike at step t lands at
// the same offset of the next block: its edges scatter, as order-free atomic sums, into the
// inbox of the next block's parity while this block reads its own. Per block the warps take
// the bitmap's words off a counter and list the flagged lanes that are active (awake, with an
// inbox entry, or with a role); behind a barrier every CTA takes 32-lane chunks of the list a
// grid apart, runs each lane through K steps in registers as a PLAIN or a FULL lane from its
// two state records, scatters the spikes its lanes made, and arrives at the second barrier.
// Whatever can wake a lane sets its bitmap bit. A lane at a fixed point of the no-input map sleeps, which
// is exact: a skipped block is the identity on it. The ring carries only the spikes delivered
// at or after T_max, and the next launch's prologue expands them with the efficacy then in
// force, which is where host updates and the rule's finish land. Bit-exact with the CPU
// kernel's per-step arithmetic; the f32 sums are exact integers, so the bytes survive any
// order. A block is a chain of memory round trips, so each phase issues its loads together:
// the scan reads only flagged lanes' masks, a spike carries its edge range onto the queue, the
// forced raster comes pre-bucketed by block, and the next block's constants load before the
// barriers.
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdlib>

#include "batch.h"
#include "phase.cuh"

namespace cg = cooperative_groups;

constexpr int BLOCK = 256;  // the rule's own kernels
// The network kernel's CTA: one per SM, its thread count the register budget's (65,536 per SM),
// so each lane gets 128 registers and spills nothing.
template <typename T> struct Cta;
template <> struct Cta<float> { static constexpr int THREADS = 512; };
template <> struct Cta<double> { static constexpr int THREADS = 512; };
// The scan: a warp takes GRAB of the bitmap's 64-lane words off the block's counter, lists their
// flagged lanes with the whole warp a word at a time, reads those lanes' masks UNROLL a thread in
// flight, and keeps WOUT active lanes of each kind before it appends them to the block's list.
constexpr int GRAB = 8, WCAND = GRAB * 64, WOUT = 128, UNROLL = 4;
constexpr int FLAGGED = 1 << 30;
constexpr int HUB = 64;  // a spike's fan-out from which its edges go to the grid-wide queue
constexpr unsigned long long PAIRS = (1ull << 40) - 1ull;  // a hub word's pair count  // a candidate's bit: the dynamic bitmap (not only sbits) named it
constexpr size_t DRIVE_SMEM_MAX = 8192;  // cache gdrive in shared memory when it fits
constexpr size_t FAM_SMEM_MAX = 24576;   // cache fam in shared memory when it fits

// The per-run constants every step reads, in shared memory: lanes of a warp read different
// runs, and a shared gather over consecutive words is conflict-free where a global one is 32
// sectors.
template <typename T>
struct Run {
    T e_e, e_k, inh;
    float exc;
    int accumulate, steps, trial0, col, seed;
    int dead;  // read once per block by one thread (the ballot rule in TRAPS.md)
};

// A queued spike: a PLAIN lane's spikes of the block in one entry, since its x is 1, or a FULL
// lane's one spike with its two release factors. `bits` holds the steps, and bit 31 `defer`.
constexpr unsigned DEFER = 1u << 31;
struct PlainSpike {
    int idx;
    unsigned bits;
    int e0, e1;  // the sender's edges
};

template <typename T>
struct Spike {
    int idx;
    unsigned bits;
    int e0, e1;
    T x, x2;
};

struct Rec {  // a spike's record, buffered per CTA so its atomic leaves the lane's chain
    int b, t, j;
};

// The CTA's shared memory: the batch, the per-run constants, the family table, the two lane
// lists, the two spike queues and the hubs among them. The batch is copied here once, so the
// `__noinline__` lanes read it through a plain pointer instead of a local copy each.
template <typename T>
struct Smem {
    Batch<T> p;
    int nq_plain, nq_full, nrec;
    long long hub_at;  // the drain's chunk, read by the CTA
    int t0;  // the block's first step, read by the lanes here so it crosses no call
    int wsum[2][32], woff[2][32], tot[2];
    unsigned long long clk[CL_FIELDS];  // CTA 0's phase clock: in shared, so it holds no registers
    Run<T>* run;         // [B]
    T* fam;              // [F][NFAM]
    T* drive;            // [G][B] the graded senders' drive from the block before
    int* cand;           // [warps][WCAND] a warp's candidate lanes
    int* out;            // [warps][2][WOUT] a warp's active PLAIN, then FULL, lanes
    PlainSpike* qplain;  // [THREADS]
    Spike<T>* qfull;     // [THREADS]
    int* qoff;           // [2 THREADS] each queue entry's first (spike, edge) pair
    Rec* rec;            // [THREADS]
};

__host__ __device__ inline size_t aligned(size_t at) { return (at + 15) & ~(size_t)15; }

__device__ inline unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
    return t;
}

// The layout, on both sides: `off` takes the nine arrays' offsets, the return is the total.
// `cand`/`out` (scan phase) and `qplain`/`qfull`/`qoff`/`rec` (lane+scatter phase) are separated
// by grid barriers and share the same scratch region, saving ~34 KB of shared memory.
template <typename T>
__host__ __device__ inline size_t smem_layout(int B, int F, int G, size_t* off) {
    constexpr int THREADS = Cta<T>::THREADS;
    size_t at = aligned(sizeof(Smem<T>));
    off[0] = at, at = aligned(at + (size_t)B * sizeof(Run<T>));
    const size_t fam_bytes = (size_t)F * NFAM * sizeof(T);
    off[1] = at, at = aligned(at + (fam_bytes <= FAM_SMEM_MAX ? fam_bytes : 0));
    const size_t drive_bytes = (size_t)G * B * sizeof(T);
    off[7] = at, at = aligned(at + (drive_bytes <= DRIVE_SMEM_MAX ? drive_bytes : 0));
    size_t scan_end = at;
    off[2] = scan_end, scan_end = aligned(scan_end + (THREADS / 32) * WCAND * sizeof(int));
    off[3] = scan_end, scan_end = aligned(scan_end + (THREADS / 32) * 2 * WOUT * sizeof(int));
    size_t lane_end = at;
    off[4] = lane_end, lane_end = aligned(lane_end + THREADS * sizeof(PlainSpike));
    off[5] = lane_end, lane_end = aligned(lane_end + THREADS * sizeof(Spike<T>));
    off[6] = lane_end, lane_end = aligned(lane_end + 2 * THREADS * sizeof(int));
    off[8] = lane_end, lane_end = aligned(lane_end + THREADS * sizeof(Rec));
    return scan_end > lane_end ? scan_end : lane_end;
}

// Deterministic per-(seed, neuron, absolute step) uniform sample in [-1, 1): bit-identical to lif.py.
__device__ inline double noise_u(int seed, int j, int abs_step) {
    unsigned long long z = ((unsigned long long)(unsigned int)seed * 0x9E3779B97F4A7C15ull)
                         ^ ((unsigned long long)(unsigned int)j * 0xBF58476D1CE4E5B9ull)
                         ^ ((unsigned long long)(unsigned int)abs_step * 0x94D049BB133111EBull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

// Deterministic per-(seed, neuron, absolute step) uniform sample in [0, 1) for quantal release.
__device__ inline double quantal_u(int seed, int j, int abs_step) {
    unsigned long long z = ((unsigned long long)(unsigned int)seed * 0x9E3779B97F4A7C15ull)
                         ^ ((unsigned long long)(unsigned int)j * 0xBF58476D1CE4E5B9ull)
                         ^ ((unsigned long long)(unsigned int)abs_step * 0x94D049BB133111EBull)
                         ^ 0xD1B54A32D192ED03ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

__device__ inline int64_t fixed(float w) { return __float2ll_rn(w * FIX); }
__device__ inline double fixed(double w) { return w; }
__device__ inline float unfixed(int64_t s) { return (float)s * (1.0f / FIX); }
__device__ inline double unfixed(double s) { return s; }
__device__ inline void add(int64_t* at, int64_t v) {
    atomicAdd(reinterpret_cast<unsigned long long*>(at), (unsigned long long)v);
}
__device__ inline void add(double* at, double v) { atomicAdd(at, v); }
__device__ inline int32_t inbox(float w) { return __float2int_rn(w * FIX_IN); }
__device__ inline double inbox(double w) { return w; }
__device__ inline float unfixed(int32_t s) { return (float)s * (1.0f / FIX_IN); }
// An inbox sum, whose events on one key all carry one sign: past int32's range the run censors.
__device__ inline void add_in(int32_t* at, int32_t v, int* overflow) {
    const int32_t old = atomicAdd(at, v);
    if ((v > 0 && old > INT_MAX - v) || (v < 0 && old < INT_MIN - v)) atomicOr(overflow, 4);
}
__device__ inline void add_in(double* at, double v, int*) { atomicAdd(at, v); }

// A line's keys word: SLOTS six-bit fields filled from the bottom. The slot holding `key`, or
// -1; and the slots in use.
__device__ inline int slot_of(unsigned long long keys, int key) {
    int s = -1;
#pragma unroll
    for (int i = 0; i < SLOTS; i++)
        if ((int)((keys >> (6 * i)) & 63ull) == key) s = i;
    return s;
}
__device__ inline int slots_used(unsigned long long keys) {
    int n = 0;
#pragma unroll
    for (int i = 0; i < SLOTS; i++) n += ((keys >> (6 * i)) & 63ull) != 0ull;
    return n;
}

// One event onto lane `idx` of parity `par` at key 2 ka + route + 1: into the slot of its line
// that holds the key, into a free slot claimed by CAS, or past SLOTS keys into the dense entry,
// flagged in the mask; then the lane's bit in the bitmap. Order-free: a key's whole sum lands
// in one place, and which place changes no sum.
template <typename T>
__device__ inline void land(const Batch<T>& p, int par, int idx, int key,
                            typename Inbox<T>::type v) {
    using S = typename Inbox<T>::type;
    const int64_t nB = (int64_t)p.n * p.B;
    unsigned long long* line = p.front + ((int64_t)par * nB + idx) * Inbox<T>::LINE;
    unsigned long long keys = __ldcg(line);  // L2's word: a stale L1 line could name a cleared slot
    int s;
    for (;;) {
        s = slot_of(keys, key);
        if (s >= 0) break;
        const int n = slots_used(keys);
        if (n == SLOTS) break;
        const unsigned long long want = keys | ((unsigned long long)key << (6 * n));
        const unsigned long long got = atomicCAS(line, keys, want);
        if (got == keys) {
            s = n;
            break;
        }
        keys = got;
    }
    int* overflow = p.overflow + idx % p.B;
    if (s >= 0) {
        add_in(reinterpret_cast<S*>(line + 1) + s, v, overflow);
    } else {
        const int ka = (key - 1) >> 1, route = (key - 1) & 1;
        add_in(p.acc + ((int64_t)par * nB + idx) * (2 * p.delay) + (key - 1), v, overflow);
        atomicOr(p.mask + (int64_t)par * nB + idx, 1ull << (route * KBITS + ka));
    }
    atomicOr(p.bitmap + (int64_t)par * p.bwords + (idx >> 6), 1ull << (idx & 63));
}

// A spike delivered at or after T_max: into the ring, for the next launch's prologue.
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

// One synapse into the inbox of parity `par` at step ka. Per synapse, lif.launch's float
// order: float32 weight (times the run's efficacy on a plastic edge), * exc, * inh, * the
// release factor. `defer` leaves a plastic edge's fast weight to the rule phase, which
// scatters it with the efficacy it has just composed.
template <typename T>
__device__ __noinline__ void deliver(const Batch<T>& p, const Run<T>& r, int64_t e, int b, int ka,
                               int par, T x, T x2, bool defer) {
    const int64_t nB = (int64_t)p.n * p.B;
    unsigned long long* mask = p.mask + (int64_t)par * nB;
    const int idx = p.post[e] * p.B + b;
    float w32 = p.weight[e];
    if (p.plastic_col != nullptr) {
        const int col = p.plastic_col[e];
        if (col >= 0) w32 = defer ? 0.f : w32 * p.eff[(int64_t)col * p.B + b];
    }
    if (w32 != 0.f) {
        T w = (T)(w32 * r.exc);
        if (w32 < 0) w *= r.inh;
        const float ex = p.edge_x == nullptr ? -1.f : p.edge_x[e];
        w *= ex >= 0.f ? (T)ex : ex == -2.f ? x2 : x;
        const int route = w32 < 0 ? 1 : 0;
        land(p, par, idx, 2 * ka + route + 1, route ? -inbox(w) : inbox(w));
    }
    const float ws = p.weight_slow[e];
    if (ws != 0.f) {
        T w = (T)(ws * r.exc);
        if (ws < 0) w *= r.inh;
        w *= x2;
        if (ws < 0) {
            add(p.pending_b + par * nB + idx, -fixed(w));
            atomicOr(mask + idx, M_PEND_B);
        } else {
            add(p.pending_s + par * nB + idx, fixed(w));
            atomicOr(mask + idx, M_PEND_S);
        }
        atomicOr(p.bitmap + (int64_t)par * p.bwords + (idx >> 6), 1ull << (idx & 63));
    }
}

// One spike at step k of the block from t0, its edge `e` of [e0, e1): to the ring past T_max
// (once, on the first edge), else into the next block.
template <typename T>
__device__ inline void send(const Batch<T>& p, const Run<T>& r, int j, int64_t e0, int64_t e,
                            int b, int t0, int k, int phi0, int par_next, T x, T x2, bool defer) {
    const int t = t0 + k;
    if (t + p.delay >= p.T_max) {
        if (e == e0) push(p, b, t, j, x, x2);
    } else {
        deliver(p, r, e, b, phi0 + k, par_next, x, x2, defer);
    }
}

// A lane's rare paths in their own frames, so their pointers stay out of the step loop's
// registers: the spike's record, the probe's write, the graded push, and the spike onto the
// CTA's queue with its edge range and release factors, or scattered alone when the queue is
// full.
template <typename T>
__device__ inline void record_now(const Batch<T>& p, int b, int j, int t) {
    const int o = atomicAdd(&p.out_n[b], 1);
    if (o < p.cap_out) {
        p.out_step[b * p.cap_out + o] = t;
        p.out_nrn[b * p.cap_out + o] = j;
    } else {
        atomicOr(&p.overflow[b], 1);
    }
}

template <typename T>
__device__ __noinline__ void record(Smem<T>& s, int b, int j, int t) {
    const int q = atomicAdd(&s.nrec, 1);
    if (q < Cta<T>::THREADS) s.rec[q] = Rec{b, t, j};
    else record_now(s.p, b, j, t);
}

// The CTA's buffered records into the runs' output, a thread per record.
template <typename T>
__device__ void flush_records(Smem<T>& s) {
    const int n = min(s.nrec, Cta<T>::THREADS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const Rec r = s.rec[i];
        record_now(s.p, r.b, r.j, r.t);
    }
}

template <typename T>
__device__ __noinline__ void probe_write(const Batch<T>& p, int probe, int at, int b, T v, T ge,
                                         T gi, T gs, T gb) {
    const int64_t row = (int64_t)p.t_out * p.B;  // run-fastest: a warp's lanes coalesce
    p.v_out[probe * row + (int64_t)at * p.B + b] = v;
    T* g = p.g_out + 4 * probe * row + (int64_t)at * p.B + b;
    g[0] = ge;
    g[row] = gi;
    g[2 * row] = gs;
    g[3 * row] = gb;
}

template <typename T>
__device__ __noinline__ void deliver_gap(const Batch<T>& p, int j, int b, int ka, int par) {
    for (int q = p.gap_ptr[j]; q < p.gap_ptr[j + 1]; q++) {
        const float sp = p.gap_sp[q];
        if (sp > 0.f)
            land(p, par, p.gap_nrn[p.gap_row[q]] * p.B + b, 2 * ka + 1, inbox((T)sp));
    }
}

template <typename T>
__device__ inline void push_long(const Batch<T>& p, int b, int abs_due, int j, T factor, T factor2) {
    const int slot = (abs_due / p.delay) % p.long_slots;
    const int q = atomicAdd(&p.long_n[b * p.long_slots + slot], 1);
    if (q < p.cap_long) {
        const int64_t at = ((int64_t)b * p.long_slots + slot) * p.cap_long + q;
        p.long_nrn[at] = j;
        p.long_step[at] = abs_due;
        p.long_x[at] = factor;
        p.long_x2[at] = factor2;
    } else {
        atomicOr(&p.overflow[b], 2);
    }
}

template <typename T>
__device__ __noinline__ void graded_push(const Batch<T>& p, int j, int b, int par, T v, T v_rest, T v0) {
    p.gdrive[(par * p.G + p.grad_col[j]) * p.B + b] = max(v - (v_rest + v0), (T)0) / p.v_graded;
}

// A hub spike onto the grid-wide queue; false when the queue is full and the caller keeps it.
// One 64-bit add reserves the entry and its pairs, so entries and first pairs rise together.
template <typename T>
__device__ inline bool hub_push(const Batch<T>& p, int par, int idx, unsigned bits, int e0, int e1, T x,
                                T x2) {
    const unsigned long long pairs = (unsigned long long)__popc(bits & ~DEFER) * (unsigned)(e1 - e0);
    const unsigned long long old = atomicAdd(p.hub + par, (1ull << 40) | pairs);
    const int entry = (int)(old >> 40);
    if (entry >= p.hubcap) return false;
    static_cast<Spike<T>*>(p.hubq)[entry] = Spike<T>{idx, bits, e0, e1, x, x2};
    p.hubp[entry] = (long long)(old & PAIRS);
    return true;
}

template <typename T>
__device__ __noinline__ void enqueue(Smem<T>& s, int idx, int j, int b, int e0, int e1, int t0,
                                     int k, int phi0, int par, T xf, T x2f, bool defer) {
    const Batch<T>& p = s.p;
    if (p.has_long && p.delay_blk[j] > 1) {
        if (e1 > e0) push_long(p, b, p.step0 + t0 + k + p.delay_blk[j] * p.delay, j, xf, x2f);
        return;
    }
    const unsigned bits = (1u << k) | (defer ? DEFER : 0u);
    if (e1 - e0 >= HUB && hub_push(p, par, idx, bits, e0, e1, xf, x2f)) return;
    const int q = atomicAdd(&s.nq_full, 1);
    if (q < Cta<T>::THREADS) {
        s.qfull[q] = Spike<T>{idx, bits, e0, e1, xf, x2f};
        return;
    }
    for (int e = e0; e < e1; e++) send(p, s.run[b], j, e0, e, b, t0, k, phi0, par ^ 1, xf, x2f, defer);
}

template <typename T>
__device__ __noinline__ void enqueue_plain(Smem<T>& s, int idx, int j, int b, int e0, int e1,
                                           unsigned bits, int t0, int phi0, int par, bool defer) {
    const Batch<T>& p = s.p;
    if (p.has_long && p.delay_blk[j] > 1) {
        if (e1 > e0) {
            const int d_steps = p.delay_blk[j] * p.delay;
            for (unsigned m = bits; m; m &= m - 1)
                push_long(p, b, p.step0 + t0 + (__ffs((int)m) - 1) + d_steps, j, (T)1, (T)1);
        }
        return;
    }
    if (e1 - e0 >= HUB && hub_push(p, par, idx, bits | (defer ? DEFER : 0u), e0, e1, (T)1, (T)1)) return;
    const int q = atomicAdd(&s.nq_plain, 1);
    if (q < Cta<T>::THREADS) {
        s.qplain[q] = PlainSpike{idx, bits | (defer ? DEFER : 0u), e0, e1};
        return;
    }
    for (unsigned m = bits; m; m &= m - 1)
        for (int e = e0; e < e1; e++)
            send(p, s.run[b], j, e0, e, b, t0, __ffs((int)m) - 1, phi0, par ^ 1, (T)1, (T)1, defer);
}

// One lane through the block's K steps, lif._kernel's order: integrate, threshold, reset,
// record, then the step's inputs. PLAIN holds v, ge, gi and ref: with e_e = 0, no slow route
// and x = 1 (gpu.prepare's kind), the terms it drops are adds of zero and products by one, so
// its arithmetic is FULL's to the bit. The lane reads the inbox entries its mask flags and
// stores zeros back, and sets its awake bit for the next block only when the last step moved
// it or an input landed there, so a block it skips would be the identity.
template <typename T, bool FULL>
__device__ __noinline__ void lane(Smem<T>& s, int idx) {
    using S = typename Sum<T>::type;
    using I = typename Inbox<T>::type;
    const Batch<T>& p = s.p;
    // the block's phase, parity, index and length from its first step: nothing else crosses
    // the call, so the caller's spills stay its own
    const int t0 = s.t0;
    const int phi0 = (p.step0 + t0) % p.delay, par = ((p.step0 + t0) / p.delay) & 1;
    const int blk = (p.step0 + t0) / p.delay - p.step0 / p.delay;
    const int K = min(p.delay - phi0, p.T_max - t0);
    const int B = p.B, j = idx / B, b = idx - j * B;
    const Run<T>& r = s.run[b];
    const int64_t nB = (int64_t)p.n * B;
    const T* cell = p.cell + ((int64_t)j * p.C + r.col) * CELL_FIELDS;
    const T rin = cell[C_R], v_th = cell[C_V_TH], v_rest = cell[C_V_REST];
    const T v_reset = cell[C_V_RESET];
    const T* f = s.fam + p.fam_id[(int64_t)j * p.C + r.col] * NFAM;
    const T am = f[F_AM], dt_tau = f[F_DT_TAU], ag = f[F_AG], agi = f[F_AGI], e_i = f[F_E_I];
    const T agb = FULL ? f[F_AGB] : (T)0, ags = FULL ? f[F_AGS] : (T)0;
    const T ad = FULL ? f[F_AD] : (T)0, ad2 = FULL ? f[F_AD2] : (T)0;
    // the release factors are read from the family row at a spike, so they hold no register
    const bool graded = FULL && f[F_GRADED] != (T)0, presyn = FULL && f[F_PRESYN] != (T)0;
    const T e_e = r.e_e, inh = r.inh;
    const float exc = r.exc;
    const bool accumulate = r.accumulate;
    const Hot<T> hot = p.hot[idx];
    const short frozen = hot.frozen;
    const int e0 = (int)p.ptr[j], e1 = (int)p.ptr[j + 1];  // a spike's edges, loaded with the state
    const int end = min(K, r.steps - t0);
    T v = hot.v, ge = hot.ge, gi = hot.gi;
    const Slow<T> slow = FULL ? p.slow[idx] : Slow<T>{(T)0, (T)0, (T)1, (T)1};
    T gs = slow.gs, gb = slow.gb, x = slow.x, x2 = slow.x2;
    const bool has_aux = FULL && (f[F_CA_INC] != (T)0 || f[F_BK] != (T)0
                                  || f[F_E_COST] != (T)0 || f[F_G_KATP] != (T)0);
    const bool has_ext = FULL && (has_aux || f[F_DESENS] != (T)0 || f[F_GPCR] != (T)0
                                  || f[F_R_AX] != (T)0 || f[F_G_ADO] != (T)0
                                  || f[F_GA] != (T)0 || f[F_NOISE] != (T)0);
    const bool has_ih = FULL && f[F_IH] != (T)0;
    const Aux<T> aux = has_aux ? p.aux[idx] : Aux<T>{(T)0, (T)1};
    T ca = aux.ca, atp = aux.atp;
    short rf = hot.ref;
    // The lane's words of the parity: its mask, its pending sums and its dense spill entries,
    // each addressed where it is used, so no pointer to them holds registers through the steps.
    auto at = [&]() -> int64_t { return (int64_t)par * ((int64_t)p.n * B) + idx; };
    auto dense = [&](int e) -> I* { return p.acc + at() * (2 * p.delay) + e; };
    const unsigned long long m = p.mask[(int64_t)par * nB + idx];
    I* vals = reinterpret_cast<I*>(p.front + ((int64_t)par * nB + idx) * Inbox<T>::LINE + 1);
    const unsigned long long keys = reinterpret_cast<unsigned long long*>(vals)[-1];
    const unsigned forced_at = (unsigned)(m >> BIT_FORCED) & ((1u << KBITS) - 1u);
    const bool rec = (m & M_RECORD) != 0ull;
    const int probe = FULL ? p.probe_col[j] : -1, drive = FULL ? p.drive_col[j] : -1;
    const T* drive_at = FULL && drive >= 0 ? p.drive_g + ((int64_t)drive * p.T_max + t0) * B + b : nullptr;
    const int rrow = p.rule.on ? p.rule.rule_row[j] : -1;  // this cell's row in `fired`
    // a live KC row: the rule scatters its plastic edges; a frozen twin's keep their efficacy
    const bool defer = rrow >= 0 && rrow < p.rule.pairs.N && p.rule.live[b];
    // The graded senders' drive of the block before lands on this block's first step, ahead of
    // that step's own events as lif._kernel's queue puts it: weight x exc, the inhibitory
    // multiplier by sign, then the drive the ring carried as a factor. A slow graded weight
    // makes its target FULL (gpu.prepare), so a PLAIN lane gathers fast weights alone.
    const bool gathering = p.G > 0 && phi0 == 0;
    const int g0 = gathering ? p.grad_ptr[j] : 0, g1 = gathering ? p.grad_ptr[j + 1] : 0;
    T gath_e = 0, gath_i = 0;
    S acc_b = FULL ? p.pending_b[at()] : (S)0, acc_s = FULL ? p.pending_s[at()] : (S)0;
    const bool drive_in_smem = (size_t)p.G * B * sizeof(T) <= DRIVE_SMEM_MAX;
    const T* gdrive_prev = drive_in_smem ? s.drive : p.gdrive + (int64_t)(par ^ 1) * p.G * B;
    for (int q = g0; q < g1; q++) {
        const T held = gdrive_prev[p.grad_row[q] * B + b];
        float w32 = p.grad_w[q];
        if (p.grad_pc != nullptr) {
            const int col = p.grad_pc[q];
            if (col >= 0) w32 *= p.eff[(int64_t)col * B + b];
        }
        if (w32 != 0.f) {
            T w = (T)(w32 * exc);
            if (w32 < 0) w *= inh;
            w *= held;
            if (w32 < 0) gath_i -= w;
            else gath_e += w;
        }
        if (FULL) {
            const float ws32 = p.grad_ws[q];
            if (ws32 != 0.f) {
                T ws = (T)(ws32 * exc);
                if (ws32 < 0) ws *= inh;
                ws *= held;
                if (ws32 < 0) acc_b -= fixed(ws);
                else acc_s += fixed(ws);
            }
        }
    }
    if (FULL) {  // the slow sums wait in their pending words through the steps, not in registers
        p.pending_b[at()] = acc_b;
        p.pending_s[at()] = acc_s;
    }
    // Electrical coupling: the partners' voltages at the block before's first step, held as a
    // conductance sum g at its reversal through this block (lif._kernel's order: g, then g V).
    T gc = 0, gcv = 0;
    const int gap_row = FULL && p.Gc > 0 ? p.gap_col[j] : -1;
    if (gap_row >= 0) {
        const T* vprev = p.vgap + (int64_t)(par ^ 1) * p.Gc * B;
        for (int q = p.gap_ptr[j]; q < p.gap_ptr[j + 1]; q++) {
            const T gq = (T)p.gap_g[q];
            gc += gq;
            gcv += gq * vprev[(int64_t)p.gap_row[q] * B + b];
        }
    }
    unsigned fired_at = 0;
    // Where each key's sum sits, 3 bits per step and route: its slot, 6 for the dense spill
    // the mask's low bits name, 7 for none; a step shifts both tables down by one field.
    unsigned long long tab_e = ~0ull, tab_i = ~0ull;
    auto place = [&](int f, unsigned long long where) {
        const int k = 3 * (f >> 1);
        if (f & 1) tab_i = (tab_i & ~(7ull << k)) | (where << k);
        else tab_e = (tab_e & ~(7ull << k)) | (where << k);
    };
#pragma unroll
    for (int s = 0; s < SLOTS; s++) {
        const int f = (int)((keys >> (6 * s)) & 63ull) - 1;  // the key's field, -1 empty
        if (f >= 0) place(f, (unsigned long long)s);
    }
    for (unsigned long long d = m & ((1ull << (2 * KBITS)) - 1ull); d; d &= d - 1) {
        const int bit = __ffsll((long long)d) - 1;  // route KBITS + step, as the mask lays it out
        place(bit < KBITS ? 2 * bit : 2 * (bit - KBITS) + 1, 6ull);
    }
    tab_e >>= 3 * phi0;
    tab_i >>= 3 * phi0;
    const bool gather = g1 > g0;
    // A step's entries are read one step ahead, so the load is in flight through the step
    // before it lands; the steps wait on no load. A key in its slot is one predicated load;
    // a spilled key first reads the line's zero pad, then its dense entry behind a branch the
    // warp skips unless one of its lanes spilled.
    T ev_e = 0, ev_i = 0;
    auto fetch = [&](int ka) {
        ev_e = ev_i = (T)0;
        const int se = (int)tab_e & 7, si = (int)tab_i & 7;
        tab_e >>= 3;
        tab_i >>= 3;
        if (se < SLOTS) ev_e = unfixed(vals[se]);
        if (si < SLOTS) ev_i = unfixed(vals[si]);
        if (__any_sync(__activemask(), se == 6 || si == 6)) {
            if (se == 6) ev_e = unfixed(*dense(2 * ka));
            if (si == 6) ev_i = unfixed(*dense(2 * ka + 1));
        }
    };
    fetch(phi0);
    // One step, without branches on the common path: a held cell's update is computed and
    // dropped, so the division and the exponential do not wait on the refractory test, and
    // the step's inputs land under predicates. A lone lane's block is this chain 18 times.
    auto step = [&](int k) {
        const int t = t0 + k, ka = phi0 + k;
        if (FULL) {  // the release resources and metabolic energy recover every step, frozen or not
            x = (T)1 - ((T)1 - x) * ad;
            x2 = (T)1 - ((T)1 - x2) * ad2;
            if (has_aux) atp = (T)1 - ((T)1 - atp) * f[F_A_ATP];
        }
        const T gb_now = gb, gs_now = gs, ca_now = ca;  // slow routes & [Ca2+] enter at step start, decay after
        if (FULL) {
            gb *= agb;
            gs *= ags;
            if (has_aux) ca *= f[F_ACA];
        }
        rf = rf > 0 ? rf - 1 : rf;
        const bool held = rf > 0;  // refractory: v held, the conductances decay
        T ge_now = ge, gi_now = gi;
        if (FULL && drive_at != nullptr) {
            const T light = drive_at[k * B];
            ge_now = ge + (light > (T)0 ? light : (T)0);
            gi_now = gi - (light < (T)0 ? light : (T)0);
        }
        T total, v_inf;
        if (FULL) {
            if (!has_ext) {
                const T ge_eff = ge_now + gs_now;
                const T e_k = f[F_E_K];
                total = rin * (ge_eff + gi_now + gb_now + gc);
                v_inf = (v_rest + rin * (ge_eff * e_e + gi_now * e_i + gb_now * e_k + gcv))
                        / ((T)1 + total);
            } else {
                const T desens = f[F_DESENS];
                const T ge_d = desens > (T)0 ? ge_now / ((T)1 + desens * ge_now) : ge_now;
                const T gpcr = f[F_GPCR];
                T ge_eff;
                if (gpcr > (T)0) {
                    const T gpcr_k = f[F_GPCR_K];
                    ge_eff = ge_d * ((T)1 + (gpcr_k > (T)0 ? gpcr * gs_now / (gpcr_k + gs_now) : gpcr * gs_now));
                } else {
                    ge_eff = ge_d + gs_now;
                }
                T gi_eff = gi_now, gb_eff = gb_now;
                const T r_ax = f[F_R_AX];
                if (r_ax > (T)0) {
                    const T inv_d = (T)1 / ((T)1 + r_ax * (ge_eff + gi_eff + gb_eff));
                    ge_eff *= inv_d;
                    gi_eff *= inv_d;
                    gb_eff *= inv_d;
                }
                T g_k_int = f[F_G_ADO];
                const T bk = f[F_BK];
                if (bk > (T)0 && ca_now > (T)0) g_k_int += bk * ca_now / (f[F_CA_HALF] + ca_now);
                const T ga = f[F_GA];
                if (ga > (T)0 && v > v_rest && v_th > v_rest) {
                    T u = (v - v_rest) / (v_th - v_rest);
                    if (u > (T)1) u = (T)1;
                    g_k_int += ga * u * u;
                }
                const T g_katp = f[F_G_KATP];
                if (g_katp > (T)0 && atp < (T)1) g_k_int += g_katp * ((T)1 - atp);
                const T gb_tot = gb_eff + g_k_int;
                const T e_k = f[F_E_K];
                const T noise = f[F_NOISE];
                const T v_noise = noise > (T)0 ? noise * (T)noise_u(r.seed, j, p.step0 + t) : (T)0;
                total = rin * (ge_eff + gi_eff + gb_tot + gc);
                v_inf = (v_rest + v_noise + rin * (ge_eff * e_e + gi_eff * e_i + gb_tot * e_k + gcv))
                        / ((T)1 + total);
            }
        } else {
            total = rin * (ge_now + gi);
            v_inf = (v_rest + rin * (gi * e_i)) / ((T)1 + total);
        }
        const T v_new = v_inf + (v - v_inf) * am * exp(-dt_tau * total);
        v = held ? v : v_new;
        if (has_ih && !held && v < v_rest) gs += f[F_IH] * (v_rest - v);
        ge *= ag;
        gi *= agi;
        const bool crossed = !held && v_new > v_th && !graded && frozen != 0;  // a forced cell never
        if (FULL && probe >= 0 && t >= r.trial0)  // after the decay, before the deliveries
            probe_write(p, probe, t - r.trial0, b, v, ge, gi, gs, gb);
        if (FULL && graded && ka == 0)  // what this cell's targets gather one block on
            graded_push(p, j, b, par, v, v_rest, f[F_GRADED_V0]);
        if (gap_row >= 0 && ka == 0)  // what its partners hold through the next block
            p.vgap[((int64_t)par * p.Gc + gap_row) * B + b] = v;
        // the reset precedes the step's inputs: a spiking cell is refractory to the
        // input landing on its spike step (lif._kernel, Brian2's slot order)
        if (crossed || ((forced_at >> ka) & 1u)) {
            v = v_reset;  // the reset leaves ge and gi: a spike closes no receptor
            rf = frozen;
            fired_at |= 1u << k;
            if (rec) record(s, b, j, t);
            if (FULL) {
                // a terminal's gb at the field's strength divides its release probability, and
                // its gs multiplies the event alone, as efficacy does (lif._kernel)
                const T ph = p.consts[b].pre_half;
                const T fp = presyn ? (T)1 / ((T)1 + f[F_PRESYN] * gb / ph) : (T)1;
                T eff = f[F_GAIN] * (presyn ? (T)1 + gs / ph : (T)1);  // the event, not the depletion
                const T p_rel = f[F_P_REL], q_sigma = f[F_Q_SIGMA];
                if (p_rel < (T)1 || q_sigma > (T)0) {
                    const T u = (T)quantal_u(r.seed, j, p.step0 + t);
                    if (p_rel < (T)1) {
                        if (u >= p_rel) {
                            eff = (T)0;
                        } else if (q_sigma > (T)0) {
                            const T q = (T)1 + q_sigma * (u / p_rel - (T)0.5);
                            eff *= q > (T)0 ? q : (T)0;
                        }
                    } else {
                        const T q = (T)1 + q_sigma * (u - (T)0.5);
                        eff *= q > (T)0 ? q : (T)0;
                    }
                }
                const T e_cost = f[F_E_COST];
                if (e_cost > (T)0) eff *= atp;
                const T fac = f[F_FAC];
                const T fx = fac > (T)0 ? x * x2 * fp * eff : x * fp * eff;
                const T fx2 = fac > (T)0 ? fx : x2 * fp * eff;
                enqueue(s, idx, j, b, e0, e1, t0, k, phi0, par, fx, fx2, defer);
                if (gap_row >= 0) {
                    if (t + p.delay < p.T_max) deliver_gap(p, j, b, ka, par ^ 1);
                    else if (e0 == e1) push(p, b, t, j, fx, fx2);
                }
                x *= (T)1 - f[F_RELEASE] * fp;
                if (fac > (T)0) x2 += fac * (f[F_FAC_MAX] - x2);
                else x2 *= (T)1 - f[F_RELEASE2] * fp;
                gb += f[F_ADAPT] / rin;  // spike-frequency adaptation onto the cell's own slow K+
                ca += f[F_CA_INC];
                if (e_cost > (T)0) atp *= (T)1 - e_cost;
            }
        }
        const T in_e = ev_e, in_i = ev_i;
        fetch(ka + 1);
        if (accumulate || rf == 0) {
            if (k == 0 && gather) {  // the graded drive first, as the queue orders it
                ge += gath_e;
                gi += gath_i;
            }
            ge += in_e;  // zero where no entry landed, which is exact: 0 + x is x
            gi += in_i;
        }
    };
    for (int k = 0; k < end - 1; k++) step(k);
    // the state the last step starts from, for the fixed-point test
    const T pv = v, pge = ge, pgi = gi, pgs = gs, pgb = gb, px = x, px2 = x2, pca = ca, patp = atp;
    const short pr = rf;
    step(end - 1);
    const int ka_last = phi0 + end - 1;
    // an input at the last step: a key on the line, still there, or a dense entry the mask flags
    const unsigned long long keys1 = reinterpret_cast<unsigned long long*>(vals)[-1];
    const unsigned long long m1 = p.mask[at()];  // the lane's own word, unchanged since its load
    const bool input_last = slot_of(keys1, 2 * ka_last + 1) >= 0
                            || slot_of(keys1, 2 * ka_last + 2) >= 0
                            || ((m1 >> ka_last) & 1ull) || ((m1 >> (KBITS + ka_last)) & 1ull)
                            || ((forced_at >> ka_last) & 1u) || (end == 1 && gather);
    bool landed = false;
    const bool boundary = (p.step0 + t0 + end) % p.delay == 0;
    if (FULL) {  // the slow inputs land at the delay block's end, as lif._kernel's do
        acc_b = p.pending_b[at()];
        acc_s = p.pending_s[at()];
        if (boundary) {
            gb += unfixed(acc_b);
            gs += unfixed(acc_s);
            landed = acc_b != 0 || acc_s != 0;
            acc_b = acc_s = 0;
        }
        p.pending_b[at()] = acc_b;
        p.pending_s[at()] = acc_s;
        p.slow[idx] = Slow<T>{gs, gb, x, x2};
        if (has_aux) p.aux[idx] = Aux<T>{ca, atp};
    }
    p.hot[idx] = Hot<T>{v, ge, gi, rf, frozen};
    if (keys1 != 0ull) {  // the line read, cleared in one store; then the dense spill
        unsigned long long* line = reinterpret_cast<unsigned long long*>(vals) - 1;
#pragma unroll
        for (int q = 0; q < Inbox<T>::LINE; q++) line[q] = 0ull;
    }
    unsigned long long* mask_at = p.mask + at();
    for (unsigned long long d = m1 & ((1ull << (2 * KBITS)) - 1ull); d; d &= d - 1) {
        const int bit = __ffsll((long long)d) - 1;  // route KBITS + step, as the mask lays it out
        *dense(bit < KBITS ? 2 * bit : 2 * (bit - KBITS) + 1) = 0;
    }
    const bool same = v == pv && ge == pge && gi == pgi && rf == pr
                      && (!FULL || (gs == pgs && gb == pgb && x == px && x2 == px2
                                    && ca == pca && atp == patp));
    const bool awake = !same || rf > 0 || fired_at != 0 || input_last || landed
                       || (FULL && (acc_b != 0 || acc_s != 0));
    // The verdict goes to the block that integrates next: the next parity after a boundary,
    // this one when the launch ends inside the block, whose next launch resumes it.
    if (boundary) {
        *mask_at = m1 & M_STATIC;
        if (awake) atomicOr(p.mask + (int64_t)(par ^ 1) * ((int64_t)p.n * B) + idx, M_AWAKE);
    } else {
        *mask_at = (m1 & M_STATIC) | (awake ? M_AWAKE : 0ull);
    }
    {  // the verdict's bitmap bit, one OR per word the warp's converged lanes share
        unsigned long long* word = p.bitmap + (int64_t)(boundary ? par ^ 1 : par) * p.bwords + (idx >> 6);
        const unsigned long long bit = awake ? 1ull << (idx & 63) : 0ull;
        const unsigned peers = __match_any_sync(__activemask(), (unsigned long long)word);
        const unsigned lo = __reduce_or_sync(peers, (unsigned)bit);
        const unsigned hi = __reduce_or_sync(peers, (unsigned)(bit >> 32));
        if ((lo | hi) && (int)(threadIdx.x & 31) == __ffs(peers) - 1)
            atomicOr(word, ((unsigned long long)hi << 32) | lo);
    }
    if (rrow >= 0) {
        p.rule.fired[(int64_t)rrow * B + b] = fired_at;
        if (fired_at && rrow >= p.rule.pairs.N)  // a DAN: the run carries a dose
            atomicOr(&p.rule.dan_any[(blk & 1) * B + b], fired_at);
        else if (fired_at && p.rule.factored)  // a KC: its groups step to its spikes
            for (int c = 0; c < p.rule.pairs.C; c++) {
                const int g = p.rule.group_of[(int64_t)rrow * p.rule.pairs.C + c];
                if (g >= 0)
                    atomicOr(&p.rule.member_steps[((blk & 1) * B + b) * p.rule.G + g], fired_at);
            }
    }
    if (p.count != nullptr && fired_at) {  // the lane's own word: no other thread writes it
        const int lo = r.trial0 - t0;
        const unsigned kept = fired_at & (lo <= 0 ? ~0u : lo >= 32 ? 0u : ~((1u << lo) - 1u));
        if (kept) p.count[idx] += __popc(kept);
    }
    if (!FULL && fired_at) enqueue_plain(s, idx, j, b, e0, e1, fired_at, t0, phi0, par, defer);
}

// An exclusive prefix over the CTA's threads; `total` takes the sum. Three barriers.
template <typename T>
__device__ inline int exclusive(Smem<T>& s, int v, int& total) {
    const int tid = threadIdx.x, warp = tid >> 5, lane_id = tid & 31, nwarps = blockDim.x >> 5;
    int inc = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane_id >= o) inc += a;
    }
    if (lane_id == 31) s.wsum[0][warp] = inc;
    __syncthreads();
    if (tid < 32) {
        int w = tid < nwarps ? s.wsum[0][tid] : 0;
        const int own = w;
        for (int o = 1; o < 32; o <<= 1) {
            const int a = __shfl_up_sync(0xffffffffu, w, o);
            if (tid >= o) w += a;
        }
        s.woff[0][tid] = w - own;
        if (tid == 31) s.tot[0] = w;
    }
    __syncthreads();
    const int out = s.woff[0][warp] + inc - v;
    total = s.tot[0];
    __syncthreads();
    return out;
}

// A warp's active lanes of one kind onto the block's list: one reservation, then the copy.
template <typename T>
__device__ inline void append(const Batch<T>& p, const int* out, int& n, int kind, int list) {
    const int lane_id = threadIdx.x & 31;
    int base = 0;
    if (lane_id == 0 && n) base = atomicAdd(&p.acount[list * 2 + kind], n);
    base = __shfl_sync(0xffffffffu, base, 0);
    for (int i = lane_id; i < n; i += 32) p.alist[(int64_t)kind * p.n * p.B + base + i] = out[i];
    n = 0;
    __syncwarp();
}

// P0: the block's active lanes, PLAIN then FULL, onto alist. A lane is a candidate when its bit is
// set in the bitmap (an input, a forced step, a pending route or its awake verdict) or in sbits (a
// role or a graded target); only candidates' masks are read. A candidate is active when its mask
// carries the awake bit, an input, a forced step or a pending route, when its cell's role bit is
// set, or when it is a graded target whose run's drive is nonzero. First the block's constants:
// the next block's forced bits (P3), the per-run flags and the graded drives one thread each
// loaded. The list's order is free: the lanes' sums are integers and the records are sorted after.
template <typename T>
__device__ __noinline__ void scan(Smem<T>& s, int live, int t0, int par, int list, int dead, T held,
                                  int flo, int fhi) {
    constexpr int THREADS = Cta<T>::THREADS;
    const Batch<T>& p = s.p;
    const int tid = threadIdx.x, warp = tid >> 5, lane_id = tid & 31;
    const int64_t nB = (int64_t)p.n * p.B;
    const bool gathering = (p.step0 + t0) % p.delay == 0;
    for (int q = flo + blockIdx.x * THREADS + tid; q < fhi; q += gridDim.x * THREADS) {
        const int lane = p.force_lane[q];
        atomicOr(p.mask + (int64_t)(par ^ 1) * nB + lane, (unsigned long long)p.force_bit[q]);
        atomicOr(p.bitmap + (int64_t)(par ^ 1) * p.bwords + (lane >> 6), 1ull << (lane & 63));
    }
    if (tid < p.B) s.run[tid].dead = dead;
    const bool drive_in_smem = (size_t)p.G * p.B * sizeof(T) <= DRIVE_SMEM_MAX;
    const T* gdrive_prev = drive_in_smem ? s.drive : p.gdrive + (int64_t)(par ^ 1) * p.G * p.B;
    if (drive_in_smem) {
        if (tid < p.G * p.B) s.drive[tid] = held;
        for (int q = tid + THREADS; q < p.G * p.B; q += THREADS)  // past one per thread
            s.drive[q] = p.gdrive[(par ^ 1) * p.G * p.B + q];
    }
    __syncthreads();
    int* cand = s.cand + warp * WCAND;
    int* out = s.out + warp * 2 * WOUT;
    int np = 0, nf = 0;
    const unsigned before = (1u << lane_id) - 1u;
    for (;;) {  // GRAB words a take, so a dense region costs its taker alone
        int chunk = 0;
        if (lane_id == 0) chunk = atomicAdd(&p.acount[4 + list], 1);
        const int64_t w0 = (int64_t)__shfl_sync(0xffffffffu, chunk, 0) * GRAB;
        if (w0 >= p.bwords) break;
        const int64_t w = w0 + lane_id;
        unsigned long long bm = 0ull, word = 0ull;
        if (lane_id < GRAB && w < p.bwords) {
            bm = __ldcg(p.bitmap + par * p.bwords + w);  // L2's word: other CTAs set its bits
            word = p.force_awake ? ~0ull : bm | p.sbits[w];
            if ((w + 1) * 64 > nB) word &= (1ull << (nB - w * 64)) - 1ull;  // the last word's tail
            if (bm) p.bitmap[par * p.bwords + w] = 0ull;  // read: this block's bits are spent
        }
        int nr = 0;  // the take's candidates, in lane order
        for (int k = 0; k < GRAB; k++) {
            const unsigned long long wk = __shfl_sync(0xffffffffu, word, k);
            const unsigned long long bk = __shfl_sync(0xffffffffu, bm, k);
            if (!wk) continue;
            for (int h = 0; h < 64; h += 32) {
                const int bit = h + lane_id;
                const bool set = (wk >> bit) & 1ull;
                const unsigned ball = __ballot_sync(0xffffffffu, set);
                if (set) cand[nr + __popc(ball & before)] = (int)((w0 + k) * 64 + bit) | ((bk >> bit) & 1ull ? FLAGGED : 0);
                nr += __popc(ball);
            }
        }
        __syncwarp();
        for (int j0 = 0; j0 < nr; j0 += 32 * UNROLL) {
            int id[UNROLL];
            unsigned long long m[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; u++) {
                const int e = j0 + 32 * u + lane_id;
                id[u] = e < nr ? cand[e] : -1;
                m[u] = id[u] >= 0 ? __ldcg(p.mask + par * nB + (id[u] & ~FLAGGED))
                                        | (id[u] & FLAGGED ? M_BOXED : 0ull) : 0ull;
            }
#pragma unroll
            for (int u = 0; u < UNROLL; u++) {
                bool active = false, full = false;
                const int idx = id[u] & ~FLAGGED;
                if (id[u] >= 0) {
                    const int b = idx % p.B;
                    const Run<T>& r = s.run[b];
                    if (b < live && t0 < r.steps && !r.dead) {
                        bool drive = false;
                        if ((m[u] & M_GTARGET) && gathering)
                            for (int g = 0; g < p.G; g++) drive |= gdrive_prev[g * p.B + b] != (T)0;
                        active = p.force_awake || (m[u] & (M_AWAKE | M_ALWAYS | M_INPUT | M_BOXED)) || drive;
                        full = active && (m[u] & M_FULL);
                    }
                }
                const unsigned bp = __ballot_sync(0xffffffffu, active && !full);
                const unsigned bf = __ballot_sync(0xffffffffu, full);
                if (np + 32 > WOUT) append(p, out, np, 0, list);
                if (nf + 32 > WOUT) append(p, out + WOUT, nf, 1, list);
                if ((bp >> lane_id) & 1u) out[np + __popc(bp & before)] = idx;
                if ((bf >> lane_id) & 1u) out[WOUT + nf + __popc(bf & before)] = idx;
                np += __popc(bp);
                nf += __popc(bf);
            }
        }
        __syncwarp();
    }
    append(p, out, np, 0, list);
    append(p, out + WOUT, nf, 1, list);
}

// P2: the CTA's queued spikes, those under HUB edges, as (spike, edge) pairs over the whole CTA
// behind a prefix of their counts, so every thread's loads are in flight together; a pair finds
// its entry by bisection over the prefix. The hubs' pairs are `drain`'s, shared by the grid.
template <typename T>
__device__ void scatter(Smem<T>& s, int t0, int phi0, int par_next) {
    constexpr int THREADS = Cta<T>::THREADS;
    const Batch<T>& p = s.p;
    const int tid = threadIdx.x;
    const int nqp = min(s.nq_plain, THREADS), nqf = min(s.nq_full, THREADS), nq = nqp + nqf;
    // a thread owns two consecutive entries, so the offsets stay monotone in entry order for
    // the bisection below once a CTA has queued more than THREADS spikes
    int cnt[2];
    for (int u = 0; u < 2; u++) {
        const int q = 2 * tid + u;
        cnt[u] = 0;
        if (q < nqp) cnt[u] = __popc(s.qplain[q].bits & ~DEFER) * (s.qplain[q].e1 - s.qplain[q].e0);
        else if (q < nq) cnt[u] = s.qfull[q - nqp].e1 - s.qfull[q - nqp].e0;
    }
    int total;
    const int base = exclusive(s, cnt[0] + cnt[1], total);
    if (2 * tid < nq) s.qoff[2 * tid] = base;
    if (2 * tid + 1 < nq) s.qoff[2 * tid + 1] = base + cnt[0];
    __syncthreads();
    for (int P = tid; P < total; P += THREADS) {
        int lo = 0, hi = nq;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (s.qoff[mid] <= P) lo = mid;
            else hi = mid;
        }
        int idx, e0, e1;
        unsigned bits;
        T x, x2;
        if (lo < nqp) {
            const PlainSpike e = s.qplain[lo];
            idx = e.idx, bits = e.bits, e0 = e.e0, e1 = e.e1, x = x2 = (T)1;
        } else {
            const Spike<T> e = s.qfull[lo - nqp];
            idx = e.idx, bits = e.bits, e0 = e.e0, e1 = e.e1, x = e.x, x2 = e.x2;
        }
        const int j = idx / p.B, b = idx - j * p.B, deg = e1 - e0;
        const int local = P - s.qoff[lo], spike = local / deg, edge = local - spike * deg;
        const int k = __fns(bits & ~DEFER, 0, spike + 1);
        send(p, s.run[b], j, e0, e0 + edge, b, t0, k, phi0, par_next, x, x2, (bits & DEFER) != 0);
    }
}

// The hub queue's pairs, THREADS at a time off the drain's cursor, once every CTA's lanes are
// done; an entry past the queue's capacity was scattered by its own lane and is skipped.
template <typename T>
__device__ void drain(Smem<T>& s, int t0, int phi0, int par) {
    constexpr int THREADS = Cta<T>::THREADS;
    const Batch<T>& p = s.p;
    volatile unsigned long long* hub = p.hub;
    if (threadIdx.x == 0)
        while (hub[4 + par] < gridDim.x) {}
    __syncthreads();
    const unsigned long long word = hub[par];
    const int nh = min((int)(word >> 40), p.hubcap);
    const long long total = (long long)(word & PAIRS);
    const Spike<T>* q = static_cast<const Spike<T>*>(p.hubq);
    for (;;) {
        if (threadIdx.x == 0) s.hub_at = (long long)atomicAdd(p.hub + 2 + par, (unsigned long long)THREADS);
        __syncthreads();
        const long long at = s.hub_at;
        __syncthreads();
        if (at >= total) break;
        const long long P = at + threadIdx.x;
        if (P >= total) continue;
        int lo = 0, hi = nh;
        while (hi - lo > 1) {  // L2's words throughout: other CTAs wrote the queue this block
            const int mid = (lo + hi) >> 1;
            if (__ldcg(p.hubp + mid) <= P) lo = mid;
            else hi = mid;
        }
        Spike<T> e;
        e.idx = __ldcg(&q[lo].idx), e.bits = __ldcg(&q[lo].bits), e.e0 = __ldcg(&q[lo].e0);
        e.e1 = __ldcg(&q[lo].e1), e.x = __ldcg(&q[lo].x), e.x2 = __ldcg(&q[lo].x2);
        const int deg = e.e1 - e.e0;
        const long long local = P - __ldcg(p.hubp + lo);
        if (local >= (long long)__popc(e.bits & ~DEFER) * deg) continue;  // an overflowed entry's pairs
        const int j = e.idx / p.B, b = e.idx - j * p.B, spike = (int)(local / deg), edge = (int)(local - (long long)spike * deg);
        const int k = __fns(e.bits & ~DEFER, 0, spike + 1);
        send(p, s.run[b], j, e.e0, e.e0 + edge, b, t0, k, phi0, par ^ 1, e.x, e.x2, (e.bits & DEFER) != 0);
    }
}

// The prologue's expansion of the ring: the spikes the last launch delivered at or after its
// end land in this launch's first delay steps, with the efficacy in force now; a CTA per
// (run, step), warps over the senders, lanes over the edges, then the slot is emptied.
template <typename T>
__device__ void expand_ring(Smem<T>& s) {
    const Batch<T>& p = s.p;
    const int W = min(p.delay, p.T_max);
    const int warp = threadIdx.x >> 5, lane_id = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    for (int item = blockIdx.x; item < p.B * W; item += gridDim.x) {
        const int b = item / W, t = item % W;
        const int slot = (p.step0 + t) % p.R_ring;
        int* n_at = p.ring_n + b * p.R_ring + slot;
        if (t < s.run[b].steps) {
            const int count = min(*n_at, p.cap_ring);
            const int par = ((p.step0 + t) / p.delay) & 1, ka = (p.step0 + t) % p.delay;
            const int* ring = p.ring + (b * p.R_ring + slot) * p.cap_ring;
            const T* ring_x = p.ring_x + (b * p.R_ring + slot) * p.cap_ring;
            const T* ring_x2 = p.ring_x2 + (b * p.R_ring + slot) * p.cap_ring;
            for (int q = warp; q < count; q += nwarps) {
                const int j = ring[q];
                for (int64_t e = p.ptr[j] + lane_id; e < p.ptr[j + 1]; e += 32)
                    deliver(p, s.run[b], e, b, ka, par, ring_x[q], ring_x2[q], false);
                if (lane_id == 0 && p.Gc > 0 && p.gap_col[j] >= 0)
                    deliver_gap(p, j, b, ka, par);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) *n_at = 0;
    }
}

// Multi-block axonal conduction delays: expand every long-axon spike due in `target_blk` into
// inbox parity `par_target`, then clear the slot.
template <typename T>
__device__ void expand_long(Smem<T>& s, int target_blk, int par_target) {
    const Batch<T>& p = s.p;
    const int slot = target_blk % p.long_slots;
    const int warp = threadIdx.x >> 5, lane_id = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    for (int b = blockIdx.x; b < p.B; b += gridDim.x) {
        int* n_at = p.long_n + b * p.long_slots + slot;
        const int count = min(*n_at, p.cap_long);
        if (count > 0) {
            const int64_t base = ((int64_t)b * p.long_slots + slot) * p.cap_long;
            for (int q = warp; q < count; q += nwarps) {
                const int j = p.long_nrn[base + q];
                const int ka = p.long_step[base + q] % p.delay;
                const T lx = p.long_x[base + q], lx2 = p.long_x2[base + q];
                for (int64_t e = p.ptr[j] + lane_id; e < p.ptr[j + 1]; e += 32)
                    deliver(p, s.run[b], e, b, ka, par_target, lx, lx2, false);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) *n_at = 0;
    }
}

// A KC row's plastic edges for each of its spikes in the block, with the efficacy the rule has
// just composed, into the next block's inbox: the one-block lag the plan declares. A plastic
// sender carries no release (gpu.prepare's guard), so its factor is 1 and w * x is w.
template <typename T>
__device__ inline void deferred(const Batch<T>& p, const Run<T>& r, int i, int b, unsigned own,
                                int t0, int phi0, int par_next) {
    const RuleIn& ru = p.rule;
    for (unsigned m = own; m; m &= m - 1) {
        const int k = __ffs((int)m) - 1, t = t0 + k;
        if (t + p.delay >= p.T_max) continue;  // the ring carried the whole spike
        const int ka = phi0 + k;
        for (int64_t q = ru.edge_ptr[i]; q < ru.edge_ptr[i + 1]; q++) {
            const int e = ru.edge_of[q], pe = p.pushed_of_eff[e];
            if (pe < 0) continue;
            const float w32 = p.weight[pe] * p.eff[(int64_t)e * p.B + b];
            if (w32 == 0.f) continue;
            T w = (T)(w32 * r.exc);
            if (w32 < 0) w *= r.inh;
            const int idx = p.post[pe] * p.B + b, route = w32 < 0 ? 1 : 0;
            land(p, par_next, idx, 2 * ka + route + 1, route ? -inbox(w) : inbox(w));
        }
    }
}

// The rule's block: every KC row and run whose own cell or a dosing DAN fired in the block
// just integrated, advanced through its events in step order and composed onto its edges, then
// each fired row's plastic edges scattered with the fresh efficacy. Two barriers of its own.
template <class M, typename T>
__device__ __noinline__ void rule_block(const Batch<T>& p, const Run<T>* run, int t0, int K,
                                        int live, int blk, int phi0, int par_next,
                                        cg::grid_group& grid) {
    const RuleIn& r = p.rule;
    const int stride = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // A pair with live dopamine and a warm KC trace accrues depression with no event of its
    // own, so a block crossing the sweep grid advances every pair, as the host rule's
    // `SWEEP_MS` does. Both bound how stale an event-less factor reaches the scatter.
    const double t_start = phase::at_step(r, t0, 0), t_end = phase::at_step(r, t0, K);
    const bool sweep = r.sweep_ms > 0.0
                       && floor(t_end / r.sweep_ms) > floor(t_start / r.sweep_ms);
    if (r.factored) {  // each (group, run) once, before any row reads its events
        for (int item = tid; item < r.G * live; item += stride) {
            const int g = item / live, b = item % live;
            if (!r.live[b]) continue;  // a frozen twin
            if (p.overflow[b]) r.ev_mask[(int64_t)b * r.G + g] = 0;
            else phase::group_block<M>(r, g, b, p.B, t0, blk, sweep, t_end);
        }
        grid.sync();
    }
    // A warp owns 32 / live whole rows and its lanes tile their runs, so the walk costs two
    // integer divisions a thread rather than two an item. A lane cannot hold more than one run,
    // so above 32 live runs the warp walks them in groups of 32: without that loop every run
    // past the thirty-second keeps a stale efficacy.
    const int warp = tid >> 5, nwarps = stride >> 5, lane_id = threadIdx.x & 31;
    const int rows = live <= 32 ? 32 / live : 1;
    const int di = live <= 32 ? lane_id / live : 0;
    const int groups = live <= 32 ? 1 : (live + 31) >> 5;
    for (int g = 0; g < groups; g++) {
        const int b = live <= 32 ? lane_id % live : (g << 5) + lane_id;
        if (b >= live) continue;  // the last group's spare lanes own no run
        for (int i = warp * rows + di; i - di < r.pairs.N; i += nwarps * rows) {
            if (i >= r.pairs.N || lane_id >= rows * live) continue;
            // a dead run's `fired` is stale, since the lanes stopped it; a frozen twin takes no write
            if (p.overflow[b] || !r.live[b]) continue;
            const Pairs pb = rule::at(r.pairs, b);
            const unsigned own = r.fired[(int64_t)i * p.B + b];
            bool moved;
            if (r.factored) {
                moved = phase::row_block<M>(r, pb, i, b, p.B, t0);
            } else {
                unsigned mask = own;
                if (r.dan_any[(blk & 1) * p.B + b])  // most blocks carry no dose in this run
                    for (int64_t q = r.dose_ptr[i]; q < r.dose_ptr[i + 1]; q++)
                        mask |= r.fired[(int64_t)r.dose_dan[q] * p.B + b];
                if (!mask && !sweep) continue;
                moved = mask != 0 && phase::events<M>(r, pb, i, b, p.B, mask, t0);
                if (sweep) moved |= phase::sweep<M>(r, pb, i, b, t_end, false);
            }
            if (moved) rule::compose(r, pb, i, b, p.B, p.eff);
            if (own && p.pushed_of_eff != nullptr) deferred(p, run[b], i, b, own, t0, phi0, par_next);
        }
    }
    // the parity the next block's lanes will OR into, idle now and read by nobody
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
        if (!r.live[b]) continue;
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
        if (!r.live[b]) continue;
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
        if (!r.live[b]) continue;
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
        if (!r.live[b]) continue;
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
__global__ void __launch_bounds__(Cta<T>::THREADS, 1) step_loop(Batch<T> arg) {
    constexpr int THREADS = Cta<T>::THREADS;
    extern __shared__ __align__(16) unsigned char dyn[];
    Smem<T>& s = *reinterpret_cast<Smem<T>*>(dyn);
    const int tid = threadIdx.x;
    if (tid == 0) {
        size_t off[9];
        smem_layout<T>(arg.B, arg.F, arg.G, off);
        s.p = arg;
        s.run = reinterpret_cast<Run<T>*>(dyn + off[0]);
        const bool fam_in_smem = (size_t)arg.F * NFAM * sizeof(T) <= FAM_SMEM_MAX;
        s.fam = fam_in_smem ? reinterpret_cast<T*>(dyn + off[1]) : const_cast<T*>(arg.fam);
        s.drive = reinterpret_cast<T*>(dyn + off[7]);
        s.cand = reinterpret_cast<int*>(dyn + off[2]);
        s.out = reinterpret_cast<int*>(dyn + off[3]);
        s.qplain = reinterpret_cast<PlainSpike*>(dyn + off[4]);
        s.qfull = reinterpret_cast<Spike<T>*>(dyn + off[5]);
        s.qoff = reinterpret_cast<int*>(dyn + off[6]);
        s.rec = reinterpret_cast<Rec*>(dyn + off[8]);
    }
    __syncthreads();
    const Batch<T>& p = s.p;
    for (int b = tid; b < p.B; b += THREADS) {
        const Consts<T>& c = p.consts[b];
        Run<T>& r = s.run[b];
        r.e_e = c.e_e, r.e_k = c.e_k, r.inh = c.inh, r.exc = c.exc;
        r.accumulate = c.accumulate, r.steps = c.steps, r.trial0 = c.trial0, r.col = c.table_col;
        r.seed = c.seed, r.dead = 0;
    }
    if ((size_t)p.F * NFAM * sizeof(T) <= FAM_SMEM_MAX)
        for (int q = tid; q < p.F * NFAM; q += THREADS) s.fam[q] = p.fam[q];
    __syncthreads();
    cg::grid_group grid = cg::this_grid();
    const int gtid = blockIdx.x * THREADS + tid, gstride = gridDim.x * THREADS;
    const int64_t nB = (int64_t)p.n * p.B;
    const int nblocks = (p.step0 % p.delay + p.T_max + p.delay - 1) / p.delay;
    // Prologue: the rule's spike words, the ring's spikes into the first blocks' inbox, the
    // first block's forced bits. Then a barrier.
    // CTA 0's thread 0 times the phases in shared memory and writes the sums once at the end:
    // a read-modify-write of global memory per phase would put its own round trips on the
    // clock, and nine counters in registers would sit in every thread through the lanes
    const bool timing = gtid == 0;
    unsigned long long c0 = timing ? now_ns() : 0, c1;
    if (timing)
        for (int f = 0; f < CL_FIELDS; f++) s.clk[f] = 0;
    if (p.rule.on)
        for (int64_t q = gtid; q < (int64_t)p.rule.R * p.B; q += gstride) p.rule.fired[q] = 0;
    if (gtid < 6) p.acount[gtid] = 0, p.hub[gtid] = 0;
    expand_ring(s);
    if (p.has_long) expand_long(s, p.step0 / p.delay, (p.step0 / p.delay) & 1);
    for (int q = p.force_ptr[0] + gtid; q < p.force_ptr[1]; q += gstride) {
        const int par0 = (p.step0 / p.delay) & 1, lane = p.force_lane[q];
        atomicOr(p.mask + (int64_t)par0 * nB + lane, (unsigned long long)p.force_bit[q]);
        atomicOr(p.bitmap + (int64_t)par0 * p.bwords + (lane >> 6), 1ull << (lane & 63));
    }
    // the next block's constants load before each barrier, so no round trip starts a block
    int live = p.live[0], flo = p.force_ptr[1], fhi = p.force_ptr[nblocks > 1 ? 2 : 1];
    grid.sync();
    if (timing) c1 = now_ns(), s.clk[CL_PROLOGUE] += c1 - c0;
    int blk = 0;
    // the first block ends at the next kernel-time block boundary, the rest are K = delay long
    for (int t0 = 0, K = p.K - p.step0 % p.K; t0 < p.T_max; t0 += K, K = p.K, blk++) {
        K = min(K, p.T_max - t0);
        const int phi0 = (p.step0 + t0) % p.delay, par = ((p.step0 + t0) / p.delay) & 1;
        if (tid == 0) s.nq_plain = s.nq_full = s.nrec = 0, s.t0 = t0;
        // W: the per-run flags and the graded drives, one thread each, for the first scan;
        // MAX_B is THREADS, and a second graded sender's tail loads in the scan
        const int dead = tid < p.B ? p.overflow[tid] : 0;
        const bool drive_in_smem = (size_t)p.G * p.B * sizeof(T) <= DRIVE_SMEM_MAX;
        const T held = drive_in_smem && tid < p.G * p.B ? p.gdrive[(par ^ 1) * p.G * p.B + tid] : (T)0;
        if (gtid < 2) p.acount[((blk + 1) & 1) * 2 + gtid] = 0;  // idle now: block blk - 1 read it
        if (gtid == 2) p.acount[4 + ((blk + 1) & 1)] = 0;  // the scan's counter, likewise
        if (gtid >= 3 && gtid < 6) p.hub[2 * (gtid - 3) + (par ^ 1)] = 0;  // the hub queue's, by parity
        // the next block's constants, loaded now and read after the barriers
        const bool another = t0 + K < p.T_max;
        const int live1 = another ? p.live[t0 + K] : 0;
        const int flo1 = another ? p.force_ptr[blk + 2] : 0;
        const int fhi1 = another ? p.force_ptr[blk + 3 < nblocks + 1 ? blk + 3 : blk + 2] : 0;
        __syncthreads();
        if (timing) c0 = now_ns();
        scan(s, live, t0, par, blk & 1, dead, held, flo, fhi);
        if (timing) c1 = now_ns(), s.clk[CL_SCAN] += c1 - c0, c0 = c1;
        grid.sync();
        if (timing) c1 = now_ns(), s.clk[CL_GATHER] += c1 - c0, c0 = c1;
        // P1 over this CTA's share of each list, 32-lane chunks a grid apart so every CTA
        // samples the whole list and a warp's lanes stay neighbours; then P2 over the spikes
        const int tp = p.acount[(blk & 1) * 2], tf = p.acount[(blk & 1) * 2 + 1];
        const int cp = (tp + 31) >> 5, cf = (tf + 31) >> 5;
        const int mp = cp > (int)blockIdx.x ? (cp - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
        const int mf = cf > (int)blockIdx.x ? (cf - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
        if (timing) s.clk[CL_ACTIVE] += tp + tf;
        for (int j = tid >> 5; j < mp + mf; j += THREADS >> 5) {
            const bool full = j >= mp;
            const int e = ((int)blockIdx.x + (full ? j - mp : j) * (int)gridDim.x) * 32 + (tid & 31);
            if (!full && e < tp) lane<T, false>(s, p.alist[e]);
            else if (full && e < tf) lane<T, true>(s, p.alist[nB + e]);
        }
        __syncthreads();
        if (tid == 0) {  // this CTA's hubs are queued
            __threadfence();
            atomicAdd(p.hub + 4 + par, 1ull);
        }
        if (timing) c1 = now_ns(), s.clk[CL_LANES] += c1 - c0, c0 = c1;
        if (s.nrec > 0) flush_records(s);
        if (s.nq_plain + s.nq_full > 0) {
            scatter(s, t0, phi0, par ^ 1);
            __syncthreads();
        }
        drain(s, t0, phi0, par);
        if (p.has_long && another) expand_long(s, (p.step0 + t0 + K) / p.delay, par ^ 1);
        if (timing) c1 = now_ns(), s.clk[CL_SCATTER] += c1 - c0, c0 = c1;
        if (timing) c1 = now_ns(), s.clk[CL_LANES] += c1 - c0, c0 = c1;
        grid.sync();
        if (timing) c1 = now_ns(), s.clk[CL_BARRIER] += c1 - c0, c0 = c1, s.clk[CL_BLOCKS] += 1;
        if (p.rule.on) {  // this block's live runs, before the next block's take over
            if (p.rule.causal) rule_block<phase::Causal>(p, s.run, t0, K, live, blk, phi0, par ^ 1, grid);
            else rule_block<phase::Timing>(p, s.run, t0, K, live, blk, phi0, par ^ 1, grid);
            grid.sync();
            if (timing) c1 = now_ns(), s.clk[CL_RULE] += c1 - c0;
        }
        live = live1, flo = flo1, fhi = fhi1;
    }
    if (timing)
        for (int f = 0; f < CL_FIELDS; f++) p.clocks[f] += s.clk[f];
}

// The cooperative grid: one CTA per SM for this instantiation, or 0 if it does not fit.
// L2F_GRID, when set, caps it below that (gpu_probe.py --grid); a cooperative launch needs
// every block resident, so the cap never rises above it.
template <typename T>
static int blocks_for(int B, int F, int G) {
    size_t off[9];
    const size_t smem = smem_layout<T>(B, F, G, off);
    int device = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaFuncSetAttribute(step_loop<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, step_loop<T>, Cta<T>::THREADS, smem);
    int blocks = sms * per_sm;
    if (const char* env = std::getenv("L2F_GRID")) {
        const int want = std::atoi(env);
        if (want > 0 && want < blocks) blocks = want;
    }
    return per_sm <= 0 ? 0 : blocks;
}

int grid_blocks(bool f64) { return f64 ? blocks_for<double>(1, 16, 2) : blocks_for<float>(1, 16, 2); }

template <typename T>
static int launch(const Batch<T>& p, cudaStream_t stream, const char** what) {
    const int blocks = blocks_for<T>(p.B, p.F, p.G);
    if (blocks <= 0) {
        *what = "step_loop does not fit on this device";
        return 1;
    }
    size_t off[9];
    const size_t smem = smem_layout<T>(p.B, p.F, p.G, off);
    const dim3 grid(blocks), block(Cta<T>::THREADS);
    Batch<T> arg = p;
    void* args[] = {&arg};
    const cudaError_t err =
        cudaLaunchCooperativeKernel((void*)step_loop<T>, grid, block, args, smem, stream);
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
