// The batch the kernel steps: raw device pointers only, so kernel.cu never sees torch headers.
#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

constexpr int MAX_B = 512;  // runs per batch; the per-run constants live in shared memory
constexpr int KMAX = 32;    // steps per block at most, so delay <= 3.2 ms at dt 0.1

// Per-neuron rule fields, one table column per distinct rule set in the batch (gpu._tables).
constexpr int FIELDS = 3;
enum Field { SCALE = 0, RELEASE = 1, AD = 2 };  // lif.scale, release fraction, exp(-dt / tau_rec)

template <typename T>
struct Consts {
    T v_rest, v_th, v_reset, am, ag, coupling, inh;  // inh: inhibitory multiplier, 1 if none
    T modulatory;                                    // lif.Params.modulatory
    float exc;                                       // float32(gain * w_syn), as lif.run rounds it
    int ref_steps, accumulate, steps, step0;
    int table_col;  // this run's column of Batch::table
};

template <typename T>
struct Batch {
    // graph
    const int64_t* ptr;
    const int* post;
    const float* weight;
    int n;
    // runs
    int B;
    const Consts<T>* consts;
    int delay, K, R, T_max;  // K = delay steps per block; R = K + delay + 1 ring slots
    const int* live;         // per step: 1 + the highest run index still running (runs sorted by length)
    // per-neuron rules: table [n][C][FIELDS], one column per distinct rule set in the batch, read
    // by Consts::table_col; mod_mask marks the neurons whose spikes carry Consts::modulatory
    const T* table;
    int C;
    const bool* mod_mask;
    // state, index = neuron * B + run
    T* v;
    T* g;
    T* x;  // release resource in 0-1
    short* ref;
    const short* frozen;
    // forced raster: per run (T_max + 1) offsets into force_nrn
    const int* force_ptr;
    const int* force_nrn;
    // delay ring [B][R][cap_ring]: spikers, and the factor x_i * mod_i each spike carries
    int* ring;
    T* ring_x;
    int* ring_n;
    int cap_ring;
    // this block's inputs as linked lists per state index: head = generation << 32 | first event
    unsigned long long* head;
    int* ev_next;
    int* ev_k;  // step within the block, or FORCED
    float* ev_w;
    T* ev_x;  // the spike's factor, from ring_x
    int* ev_n;     // [2][B], each run's fill of its slice, alternating by block parity
    int ev_slice;  // events per run per block: run b owns [b * ev_slice, (b + 1) * ev_slice)
    // output [B][cap_out]
    int* out_step;
    int* out_nrn;
    int* out_n;
    int cap_out;
    int* overflow;  // per run: bit 0 spike cap, bit 1 ring cap, bit 2 event pool
};

// Returns a cudaError_t; the launcher in kernel.cu, called from binding.cpp.
int launch_f32(const Batch<float>& p, cudaStream_t stream, const char** what);
int launch_f64(const Batch<double>& p, cudaStream_t stream, const char** what);
