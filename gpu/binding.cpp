// Tensor plumbing for kernel.cu: fills a Batch from torch tensors and launches on torch's stream.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "batch.h"

struct Tensors {  // every device tensor the kernel reads or writes, in Batch order
    torch::Tensor ptr, post, weight, consts, live, table, mod_mask, v, g, x, ref, frozen, force_ptr,
        force_nrn, ring, ring_x, ring_n, head, ev_next, ev_k, ev_w, ev_x, ev_n, out_step, out_nrn,
        out_n, overflow;
};

template <typename T>
static void run_typed(const Tensors& x, int delay, int T_max) {
    Batch<T> p;
    p.ptr = x.ptr.data_ptr<int64_t>();
    p.post = x.post.data_ptr<int>();
    p.weight = x.weight.data_ptr<float>();
    p.n = (int)(x.ptr.size(0) - 1);
    p.B = (int)x.v.size(1);
    p.consts = reinterpret_cast<const Consts<T>*>(x.consts.data_ptr());
    p.live = x.live.data_ptr<int>();
    p.delay = delay;
    p.K = delay;
    p.R = 2 * delay + 1;
    p.T_max = T_max;
    p.table = x.table.data_ptr<T>();
    p.C = (int)x.table.size(1);
    p.mod_mask = x.mod_mask.data_ptr<bool>();
    p.v = x.v.data_ptr<T>();
    p.g = x.g.data_ptr<T>();
    p.x = x.x.data_ptr<T>();
    p.ref = x.ref.data_ptr<short>();
    p.frozen = x.frozen.data_ptr<short>();
    p.force_ptr = x.force_ptr.data_ptr<int>();
    p.force_nrn = x.force_nrn.data_ptr<int>();
    p.ring = x.ring.data_ptr<int>();
    p.ring_x = x.ring_x.data_ptr<T>();
    p.ring_n = x.ring_n.data_ptr<int>();
    p.cap_ring = (int)x.ring.size(2);
    p.head = reinterpret_cast<unsigned long long*>(x.head.data_ptr<int64_t>());
    p.ev_next = x.ev_next.data_ptr<int>();
    p.ev_k = x.ev_k.data_ptr<int>();
    p.ev_w = x.ev_w.data_ptr<float>();
    p.ev_x = x.ev_x.data_ptr<T>();
    p.ev_n = x.ev_n.data_ptr<int>();
    p.ev_slice = (int)(x.ev_next.size(0) / p.B);
    p.out_step = x.out_step.data_ptr<int>();
    p.out_nrn = x.out_nrn.data_ptr<int>();
    p.out_n = x.out_n.data_ptr<int>();
    p.cap_out = (int)x.out_step.size(1);
    p.overflow = x.overflow.data_ptr<int>();
    TORCH_CHECK((size_t)x.consts.nbytes() == sizeof(Consts<T>) * p.B, "consts layout mismatch");
    TORCH_CHECK(p.B <= MAX_B && x.live.size(0) == T_max, "batch too wide or live mismatch");
    TORCH_CHECK(x.ring.size(1) == p.R && x.ev_n.size(0) == 2 && x.ev_n.size(1) == p.B, "ring or pool layout");
    TORCH_CHECK(x.head.numel() == (int64_t)p.n * p.B, "head layout mismatch");
    TORCH_CHECK(p.K >= 1 && p.K <= KMAX, "delay must be 1..KMAX steps");
    TORCH_CHECK(x.table.size(0) == p.n && x.table.size(2) == FIELDS && x.mod_mask.numel() == p.n,
                "per-neuron rule layout");
    TORCH_CHECK(x.x.sizes() == x.v.sizes() && x.ring_x.sizes() == x.ring.sizes(), "x layout");
    TORCH_CHECK(x.ev_x.numel() == x.ev_next.numel(), "event pool layout");
    const char* what = "";
    const int err = std::is_same<T, double>::value
        ? launch_f64(*reinterpret_cast<const Batch<double>*>(&p), c10::cuda::getCurrentCUDAStream().stream(), &what)
        : launch_f32(*reinterpret_cast<const Batch<float>*>(&p), c10::cuda::getCurrentCUDAStream().stream(), &what);
    TORCH_CHECK(err == 0, "kernel launch failed: ", what);
}

void run(
    torch::Tensor ptr, torch::Tensor post, torch::Tensor weight, torch::Tensor consts,
    torch::Tensor live, int delay, int T_max, torch::Tensor table, torch::Tensor mod_mask,
    torch::Tensor v, torch::Tensor g, torch::Tensor x_, torch::Tensor ref, torch::Tensor frozen,
    torch::Tensor force_ptr, torch::Tensor force_nrn, torch::Tensor ring, torch::Tensor ring_x,
    torch::Tensor ring_n, torch::Tensor head, torch::Tensor ev_next, torch::Tensor ev_k,
    torch::Tensor ev_w, torch::Tensor ev_x, torch::Tensor ev_n, torch::Tensor out_step,
    torch::Tensor out_nrn, torch::Tensor out_n, torch::Tensor overflow) {
    const Tensors x{ptr, post, weight, consts, live, table, mod_mask, v, g, x_, ref, frozen,
                    force_ptr, force_nrn, ring, ring_x, ring_n, head, ev_next, ev_k, ev_w, ev_x,
                    ev_n, out_step, out_nrn, out_n, overflow};
    if (v.scalar_type() == torch::kFloat64) run_typed<double>(x, delay, T_max);
    else run_typed<float>(x, delay, T_max);
}

int consts_bytes(bool f64) { return f64 ? (int)sizeof(Consts<double>) : (int)sizeof(Consts<float>); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "step N brains over one graph in one cooperative launch");
    m.def("consts_bytes", &consts_bytes, "sizeof(Consts<T>) so Python packs the struct exactly");
}
