// Part B's S0 microbenchmarks (docs/plans/2026-09-18-part-b.md): what one grid barrier and one
// 64-bit reduction cost on this card, the two figures its cost model assumes.
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

#include <cstdint>

namespace cg = cooperative_groups;

template <int THREADS>
__global__ void __launch_bounds__(THREADS) grid_syncs(int iters) {
    cg::grid_group grid = cg::this_grid();
    for (int i = 0; i < iters; i++) grid.sync();
}

// A monotonic arrive counter: each block's thread 0 arrives and spins until every block has.
template <int THREADS>
__global__ void __launch_bounds__(THREADS) counter_syncs(int iters, unsigned* count) {
    for (int i = 0; i < iters; i++) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(count, 1u);
            const unsigned target = gridDim.x * (unsigned)(i + 1);
            while (*(volatile unsigned*)count < target) {}
            __threadfence();
        }
        __syncthreads();
    }
}

__global__ void reductions(unsigned long long* cells, uint64_t n, int iters, bool bitwise) {
    const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t h = tid * 0x9E3779B97F4A7C15ull + 1;
    for (int i = 0; i < iters; i++) {
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
        unsigned long long* at = cells + (h % n);
        if (bitwise) atomicOr(at, 1ull << (h & 63));
        else atomicAdd(at, 1ull);
    }
}

template <typename F>
static double timed_ms(F&& launch) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    launch();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms;
}

// Microseconds per barrier on `blocks` x THREADS, grid.sync or the counter, net of an empty launch.
template <int THREADS>
static double barrier_us(int blocks, int iters, bool counter) {
    unsigned* count = nullptr;
    cudaMalloc(&count, sizeof(unsigned));
    auto run = [&](int n) {
        cudaMemset(count, 0, sizeof(unsigned));
        return timed_ms([&] {
            if (counter) {
                void* args[] = {&n, &count};
                cudaLaunchCooperativeKernel((void*)counter_syncs<THREADS>, blocks, THREADS, args);
            } else {
                void* args[] = {&n};
                cudaLaunchCooperativeKernel((void*)grid_syncs<THREADS>, blocks, THREADS, args);
            }
        });
    };
    run(10);  // warm
    const double empty = run(0), full = run(iters);
    cudaFree(count);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 1000.0 * (full - empty) / iters : -1.0;
}

// 64-bit reductions per second into `n` cells, adds or ORs, from 84 x 1024 x 4 threads.
static double reduction_rate(uint64_t n, int iters, bool bitwise) {
    unsigned long long* cells = nullptr;
    cudaMalloc(&cells, n * sizeof(unsigned long long));
    cudaMemset(cells, 0, n * sizeof(unsigned long long));
    const int blocks = 84 * 4, threads = 1024;
    reductions<<<blocks, threads>>>(cells, n, 1, bitwise);  // warm
    const double ms = timed_ms([&] { reductions<<<blocks, threads>>>(cells, n, iters, bitwise); });
    cudaFree(cells);
    return cudaGetLastError() == cudaSuccess ? (double)blocks * threads * iters / (ms * 1e-3) : -1.0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("barrier_us", [](int blocks, int threads, int iters, bool counter) {
        return threads == 1024 ? barrier_us<1024>(blocks, iters, counter)
                               : barrier_us<256>(blocks, iters, counter);
    }, "microseconds per grid barrier");
    m.def("reduction_rate", &reduction_rate, "64-bit reductions per second into n cells");
}
