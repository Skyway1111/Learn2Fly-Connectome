// Tensor plumbing for kernel.cu: fills a Batch from torch tensors and launches on torch's stream.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "batch.h"

struct Tensors {  // every device tensor the kernel reads or writes, in Batch order
    torch::Tensor ptr, post, weight, weight_slow, consts, live, cell, fam_id, fam, hot, slow, aux,
        pending_b, pending_s, mask, force_ptr, force_lane, force_bit,
        ring, ring_x, ring_x2, ring_n, acc, front, bitmap, probe_col, v_out, g_out, out_step,
        out_nrn, out_n, overflow, drive_col, drive_g, grad_col, grad_ptr, grad_pre, grad_w,
        grad_ws, grad_pc, gdrive, plastic_col, eff, pushed_of_eff, edge_x, clocks, alist, acount,
        count, sbits, hub, hubq, hubp, gap_col, gap_ptr, gap_row, gap_g, gap_sp, gap_nrn, vgap,
        delay_blk, long_nrn, long_step, long_x, long_x2, long_n;
};

// plasticity.DEVICE_STATE then the maps, in the order gpu.prepare_rule packs them: nine pair
// arrays, the KC trace and its stamp, the strengths, the causal rule's three M2 arrays, the
// runs the rule writes, then fired, rule_row, the dose CSR, the edge CSR, the shares, the
// constants, the collocation table, the first labelled edges, then the dose groups' maps, state and event buffers, and
// last the bulk pass's epoch table and base epochs. Empty when the launch carries no rule; the
// M2 arrays, the table and the edges are empty under the timing rule, and the groups' nine when
// the rule is not factored. `bulk` hands the epoch table to the kernel; the per-block path
// leaves it null.
enum RuleArg {
    R_DOP, R_G, R_IP3, R_CAMP, R_ER, R_ALPHA, R_BETA, R_TS, R_COIN, R_K, R_TK, R_W,
    R_PROT, R_TAG, R_LATENT, R_LIVE,
    R_FIRED, R_DAN_ANY, R_ROW, R_DOSE_PTR, R_DOSE_DAN, R_DOSE_COL, R_DOSE_AMT, R_EDGE_PTR,
    R_EDGE_OF,
    R_SHARE, R_CONSTS, R_COLLOCATION, R_FIRST,
    R_GROUP_OF, R_GDOSE_PTR, R_GDOSE_DAN, R_GDOSE_AMT, R_GROUP_COL, R_GSTATE, R_EV, R_EV_MASK,
    R_DOSE_STEPS, R_MEMBER_STEPS, R_CACHE, R_EP_TABLE, R_EPOCH0, R_COUNT
};

static RuleIn rule_in(const std::vector<torch::Tensor>& r, int B, double t_ms, int trial_step,
                      double dt_ms, double sweep_ms, int camp_on, int ip3_on, bool bulk = false) {
    RuleIn out{};
    out.on = r.empty() ? 0 : 1;
    if (!out.on) return out;
    TORCH_CHECK((int)r.size() == R_COUNT, "the rule takes ", (int)R_COUNT, " tensors");
    out.pairs.dop = r[R_DOP].data_ptr<double>();
    out.pairs.g = r[R_G].data_ptr<double>();
    out.pairs.ip3 = r[R_IP3].data_ptr<double>();
    out.pairs.camp = r[R_CAMP].data_ptr<double>();
    out.pairs.er = r[R_ER].data_ptr<double>();
    out.pairs.alpha = r[R_ALPHA].data_ptr<double>();
    out.pairs.beta = r[R_BETA].data_ptr<double>();
    out.pairs.ts = r[R_TS].data_ptr<double>();
    out.pairs.coin = r[R_COIN].data_ptr<double>();
    out.causal = r[R_COLLOCATION].numel() > 0 ? 1 : 0;
    out.pairs.prot = out.causal ? r[R_PROT].data_ptr<double>() : nullptr;
    out.pairs.tag = out.causal ? r[R_TAG].data_ptr<double>() : nullptr;
    out.pairs.latent = out.causal ? r[R_LATENT].data_ptr<double>() : nullptr;
    out.collocation = out.causal ? r[R_COLLOCATION].data_ptr<double>() : nullptr;
    out.first = out.causal ? r[R_FIRST].data_ptr<int>() : nullptr;
    out.factored = r[R_GROUP_OF].numel() > 0 ? 1 : 0;
    out.G = (int)r[R_GROUP_COL].numel();
    if (out.factored) {
        out.group_of = r[R_GROUP_OF].data_ptr<int>();
        out.gdose_ptr = r[R_GDOSE_PTR].data_ptr<int64_t>();
        out.gdose_dan = r[R_GDOSE_DAN].data_ptr<int>();
        out.gdose_amt = r[R_GDOSE_AMT].data_ptr<double>();
        out.group_col = r[R_GROUP_COL].data_ptr<int>();
        out.gstate = r[R_GSTATE].data_ptr<double>();
        out.ev = r[R_EV].data_ptr<double>();
        out.ev_mask = reinterpret_cast<unsigned long long*>(r[R_EV_MASK].data_ptr<int64_t>());
        out.dose_steps = reinterpret_cast<unsigned*>(r[R_DOSE_STEPS].data_ptr<int>());
        out.member_steps = reinterpret_cast<unsigned*>(r[R_MEMBER_STEPS].data_ptr<int>());
        out.cache = r[R_CACHE].data_ptr<double>();
        if (bulk) {
            out.ep_table = r[R_EP_TABLE].data_ptr<double>();
            out.epoch0 = r[R_EPOCH0].data_ptr<double>();
            out.ep_stride = (int)r[R_EP_TABLE].size(2);
            TORCH_CHECK(r[R_EP_TABLE].dim() == 4 && r[R_EP_TABLE].size(0) == B
                            && r[R_EP_TABLE].size(1) == out.G && r[R_EP_TABLE].size(3) == EP_FIELDS
                            && r[R_EPOCH0].numel() == (int64_t)B * out.G,
                        "epoch table layout");
        }
        TORCH_CHECK(r[R_GROUP_OF].numel() == (int64_t)r[R_DOP].size(1) * r[R_DOP].size(2)
                        && r[R_GDOSE_PTR].numel() == out.G + 1
                        && r[R_GSTATE].numel() == (int64_t)B * out.G * GS_FIELDS
                        && r[R_EV].numel() == (int64_t)B * out.G * (KMAX + 1) * EV_FIELDS
                        && r[R_EV_MASK].numel() == (int64_t)B * out.G
                        && r[R_DOSE_STEPS].numel() == (int64_t)B * out.G
                        && r[R_MEMBER_STEPS].numel() == 2 * (int64_t)B * out.G
                        && r[R_CACHE].numel() == r[R_DOP].numel() * PC_FIELDS,
                    "dose group layout");
    }
    out.live = r[R_LIVE].data_ptr<int>();
    out.pairs.k = r[R_K].data_ptr<double>();
    out.pairs.tk = r[R_TK].data_ptr<double>();
    out.pairs.N = (int)r[R_DOP].size(1);
    out.pairs.C = (int)r[R_DOP].size(2);
    out.w = r[R_W].data_ptr<double>();
    out.E = (int)r[R_W].size(1);
    out.R = (int)r[R_FIRED].size(0);
    out.fired = reinterpret_cast<unsigned*>(r[R_FIRED].data_ptr<int>());
    out.dan_any = reinterpret_cast<unsigned*>(r[R_DAN_ANY].data_ptr<int>());
    out.rule_row = r[R_ROW].data_ptr<int>();
    out.dose_ptr = r[R_DOSE_PTR].data_ptr<int64_t>();
    out.dose_dan = r[R_DOSE_DAN].data_ptr<int>();
    out.dose_col = r[R_DOSE_COL].data_ptr<int>();
    out.dose_amt = r[R_DOSE_AMT].data_ptr<double>();
    out.edge_ptr = r[R_EDGE_PTR].data_ptr<int64_t>();
    out.edge_of = r[R_EDGE_OF].data_ptr<int>();
    out.share = r[R_SHARE].data_ptr<double>();
    out.consts = r[R_CONSTS].data_ptr<double>();
    out.t_ms = t_ms;
    out.trial_step = trial_step;
    out.dt_ms = dt_ms;
    out.sweep_ms = sweep_ms;
    out.camp_on = camp_on;
    out.ip3_on = ip3_on;
    TORCH_CHECK(r[R_DOP].size(0) == B && r[R_W].size(0) == B && r[R_FIRED].size(1) == B
                    && r[R_LIVE].numel() == B
                    && r[R_K].size(1) == out.pairs.N && r[R_SHARE].size(0) == out.E
                    && r[R_SHARE].size(1) == out.pairs.C
                    && (out.causal ? r[R_CONSTS].numel() == out.pairs.C * CAUSAL_CONSTS + 1
                                         && r[R_COLLOCATION].numel() == 75
                                         && r[R_FIRST].numel() == (int64_t)out.pairs.N * out.pairs.C
                                         && r[R_PROT].numel() == r[R_DOP].numel()
                                         && r[R_TAG].numel() == r[R_DOP].numel()
                                         && r[R_LATENT].numel() == r[R_DOP].numel()
                                   : r[R_CONSTS].numel() == RULE_CONSTS + 1)
                    && r[R_DOSE_PTR].numel() == out.pairs.N + 1
                    && r[R_EDGE_PTR].numel() == out.pairs.N + 1,
                "rule layout");
    return out;
}

// The launch's end: every pair swept to `t` and every row it moved composed onto `eff`.
void rule_finish(std::vector<torch::Tensor> r, torch::Tensor eff, int B, double t,
                 double sweep_ms, int camp_on, int ip3_on, bool bulk) {
    const RuleIn in = rule_in(r, B, 0.0, 0, 0.1, sweep_ms, camp_on, ip3_on, bulk);
    const int err = finish_rule(in, eff.data_ptr<float>(), B, t,
                                c10::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(err == 0, "rule finish failed: ", cudaGetErrorString((cudaError_t)err));
}

// The bulk pass over a launch's spike record (gpu._replay): the (run, group) event lists with
// their doses and dosed subsets, the (run, KC row) spike lists, and a record per event.
void rule_replay(std::vector<torch::Tensor> r, std::vector<torch::Tensor> q, int B, double t_ms,
                 int trial_step, double dt_ms, double sweep_ms, int camp_on, int ip3_on) {
    const RuleIn in = rule_in(r, B, t_ms, trial_step, dt_ms, sweep_ms, camp_on, ip3_on, true);
    TORCH_CHECK(in.factored, "the bulk pass takes a factored rule");
    TORCH_CHECK(q.size() == 9, "the replay takes 9 tensors");
    Replay lists{};
    lists.gev_ptr = q[0].data_ptr<int64_t>();
    lists.gev_step = q[1].data_ptr<int>();
    lists.gev_dose_ptr = q[2].data_ptr<int64_t>();
    lists.gev_dose_amt = q[3].data_ptr<double>();
    lists.gdose_ptr = q[4].data_ptr<int64_t>();
    lists.gdose_ev = q[5].data_ptr<int>();
    lists.own_ptr = q[6].data_ptr<int64_t>();
    lists.own_step = q[7].data_ptr<int>();
    lists.rec = q[8].data_ptr<double>();
    const int64_t events = q[1].numel();
    TORCH_CHECK(q[0].numel() == (int64_t)B * in.G + 1 && q[2].numel() == events + 1
                    && q[4].numel() == (int64_t)B * in.G + 1
                    && q[6].numel() == (int64_t)B * in.pairs.N + 1
                    && q[8].numel() == events * EV_FIELDS && in.pairs.C <= 16,
                "replay layout");
    const int err = replay_rule(in, lists, B, c10::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(err == 0, "rule replay failed: ", cudaGetErrorString((cudaError_t)err));
}

template <typename T>
static void run_typed(const Tensors& x, int delay, int T_max, int t_out, double v_graded,
                      int step0, int force_awake, const RuleIn& rule) {
    Batch<T> p;
    p.ptr = x.ptr.data_ptr<int64_t>();
    p.post = x.post.data_ptr<int>();
    p.weight = x.weight.data_ptr<float>();
    p.weight_slow = x.weight_slow.data_ptr<float>();
    p.n = (int)(x.ptr.size(0) - 1);
    p.B = (int)x.hot.size(1);
    p.consts = reinterpret_cast<const Consts<T>*>(x.consts.data_ptr());
    p.live = x.live.data_ptr<int>();
    p.delay = delay;
    p.K = delay;
    p.R_ring = delay;
    p.T_max = T_max;
    p.step0 = step0;
    p.v_graded = (T)v_graded;
    p.cell = x.cell.data_ptr<T>();
    p.fam_id = x.fam_id.data_ptr<unsigned char>();
    p.fam = x.fam.data_ptr<T>();
    p.F = (int)x.fam.size(0);
    p.C = (int)x.cell.size(1);
    p.force_awake = force_awake;
    p.hot = reinterpret_cast<Hot<T>*>(x.hot.data_ptr<T>());
    p.slow = reinterpret_cast<Slow<T>*>(x.slow.data_ptr<T>());
    p.aux = reinterpret_cast<Aux<T>*>(x.aux.data_ptr<T>());
    using S = typename Sum<T>::type;  // int64 under f32 (batch.h)
    p.pending_b = x.pending_b.data_ptr<S>();
    p.pending_s = x.pending_s.data_ptr<S>();
    p.mask = reinterpret_cast<unsigned long long*>(x.mask.data_ptr<int64_t>());
    p.force_ptr = x.force_ptr.data_ptr<int>();
    p.force_lane = x.force_lane.data_ptr<int>();
    p.force_bit = x.force_bit.data_ptr<int64_t>();
    p.ring = x.ring.data_ptr<int>();
    p.ring_x = x.ring_x.data_ptr<T>();
    p.ring_x2 = x.ring_x2.data_ptr<T>();
    p.ring_n = x.ring_n.data_ptr<int>();
    p.cap_ring = (int)x.ring.size(2);
    p.acc = x.acc.data_ptr<typename Inbox<T>::type>();
    p.front = reinterpret_cast<unsigned long long*>(x.front.data_ptr<int64_t>());
    p.bitmap = reinterpret_cast<unsigned long long*>(x.bitmap.data_ptr<int64_t>());
    p.sbits = reinterpret_cast<const unsigned long long*>(x.sbits.data_ptr<int64_t>());
    p.hub = reinterpret_cast<unsigned long long*>(x.hub.data_ptr<int64_t>());
    p.hubq = x.hubq.data_ptr();
    p.hubp = reinterpret_cast<long long*>(x.hubp.data_ptr<int64_t>());
    p.hubcap = (int)x.hubp.numel();
    TORCH_CHECK(x.hub.numel() == 6 && x.hubq.nbytes() >= (size_t)p.hubcap * 32, "hub queue layout");
    p.alist = x.alist.data_ptr<int>();
    p.acount = x.acount.data_ptr<int>();
    p.probe_col = x.probe_col.data_ptr<int>();
    p.v_out = x.v_out.data_ptr<T>();
    p.g_out = x.g_out.data_ptr<T>();
    p.t_out = t_out;
    p.out_step = x.out_step.data_ptr<int>();
    p.out_nrn = x.out_nrn.data_ptr<int>();
    p.out_n = x.out_n.data_ptr<int>();
    p.cap_out = (int)x.out_step.size(1);
    p.overflow = x.overflow.data_ptr<int>();
    p.drive_col = x.drive_col.data_ptr<int>();
    p.drive_g = x.drive_g.data_ptr<T>();
    p.grad_col = x.grad_col.data_ptr<int>();
    p.grad_ptr = x.grad_ptr.data_ptr<int>();
    p.grad_row = x.grad_pre.numel() ? x.grad_pre.data_ptr<int>() : nullptr;
    p.grad_w = x.grad_w.numel() ? x.grad_w.data_ptr<float>() : nullptr;
    p.grad_ws = x.grad_ws.numel() ? x.grad_ws.data_ptr<float>() : nullptr;
    p.grad_pc = x.grad_pc.numel() ? x.grad_pc.data_ptr<int>() : nullptr;
    p.G = (int)x.gdrive.size(1);
    p.gdrive = x.gdrive.numel() ? x.gdrive.data_ptr<T>() : nullptr;
    p.gap_col = x.gap_col.data_ptr<int>();
    p.gap_ptr = x.gap_ptr.data_ptr<int>();
    p.gap_row = x.gap_row.numel() ? x.gap_row.data_ptr<int>() : nullptr;
    p.gap_g = x.gap_g.numel() ? x.gap_g.data_ptr<float>() : nullptr;
    p.gap_sp = x.gap_sp.numel() ? x.gap_sp.data_ptr<float>() : nullptr;
    p.gap_nrn = x.gap_nrn.numel() ? x.gap_nrn.data_ptr<int>() : nullptr;
    p.Gc = (int)x.vgap.size(1);
    p.vgap = x.vgap.numel() ? x.vgap.data_ptr<T>() : nullptr;
    p.delay_blk = x.delay_blk.numel() ? x.delay_blk.data_ptr<int>() : nullptr;
    p.has_long = x.delay_blk.numel() > 0 && x.long_nrn.numel() > 0 ? 1 : 0;
    p.long_slots = p.has_long ? (int)x.long_nrn.size(1) : 0;
    p.cap_long = p.has_long ? (int)x.long_nrn.size(2) : 0;
    p.long_nrn = p.has_long ? x.long_nrn.data_ptr<int>() : nullptr;
    p.long_step = p.has_long ? x.long_step.data_ptr<int>() : nullptr;
    p.long_x = p.has_long ? x.long_x.data_ptr<T>() : nullptr;
    p.long_x2 = p.has_long ? x.long_x2.data_ptr<T>() : nullptr;
    p.long_n = p.has_long ? x.long_n.data_ptr<int>() : nullptr;
    p.plastic_col = x.plastic_col.numel() ? x.plastic_col.data_ptr<int>() : nullptr;
    p.eff = x.eff.numel() ? x.eff.data_ptr<float>() : nullptr;
    p.pushed_of_eff = x.pushed_of_eff.numel() ? x.pushed_of_eff.data_ptr<int>() : nullptr;
    p.edge_x = x.edge_x.numel() ? x.edge_x.data_ptr<float>() : nullptr;
    p.clocks = reinterpret_cast<unsigned long long*>(x.clocks.data_ptr<int64_t>());
    p.count = x.count.numel() ? x.count.data_ptr<int>() : nullptr;
    TORCH_CHECK(x.count.numel() == 0 || x.count.numel() == (int64_t)p.n * p.B, "count layout");
    p.rule = rule;
    const int64_t nB = (int64_t)p.n * p.B;
    p.bwords = (int)((nB + 63) / 64);
    TORCH_CHECK((size_t)x.consts.nbytes() == sizeof(Consts<T>) * p.B, "consts layout mismatch");
    TORCH_CHECK((p.plastic_col == nullptr) == (p.eff == nullptr)
                    && (p.eff == nullptr || (x.plastic_col.numel() == x.weight.numel()
                                             && x.eff.size(0) == x.eff.numel() / p.B
                                             && x.eff.size(1) == p.B
                                             && x.pushed_of_eff.numel() == x.eff.size(0))),
                "plastic layout");
    TORCH_CHECK(p.edge_x == nullptr || x.edge_x.numel() == x.weight.numel(), "edge_x layout");
    TORCH_CHECK(p.B <= MAX_B && x.live.size(0) == T_max, "batch too wide or live mismatch");
    TORCH_CHECK(step0 >= 0, "step0 must be a step count");
    TORCH_CHECK(p.K >= 1 && p.K <= KBITS, "delay must be 1..KBITS steps");
    TORCH_CHECK(x.ring.size(1) == p.R_ring, "ring layout");
    const int nblocks = (step0 % delay + T_max + delay - 1) / delay;
    TORCH_CHECK(x.acc.numel() == 2 * nB * 2 * delay && x.mask.numel() == 2 * nB
                    && x.front.numel() == 2 * nB * Inbox<T>::LINE && x.bitmap.numel() == 2 * p.bwords
                    && x.sbits.numel() == p.bwords,
                "inbox layout");
    TORCH_CHECK(x.force_ptr.numel() == nblocks + 1 && x.force_lane.numel() == x.force_bit.numel(),
                "forced raster layout");
    TORCH_CHECK(x.cell.size(0) == p.n && x.cell.size(2) == CELL_FIELDS && x.fam_id.size(0) == p.n
                    && x.fam_id.size(1) == p.C && x.fam.size(1) == NFAM && p.F >= 1 && p.F <= 255,
                "per-neuron rule layout");
    TORCH_CHECK(x.hot.is_contiguous() && x.hot.numel() == nB * 4 && x.hot.size(2) == 4
                    && sizeof(Hot<T>) == 4 * sizeof(T) && sizeof(Slow<T>) == 4 * sizeof(T)
                    && x.slow.is_contiguous() && x.slow.sizes() == x.hot.sizes()
                    && x.aux.is_contiguous() && x.aux.numel() == nB * 2 && x.aux.size(2) == 2
                    && sizeof(Aux<T>) == 2 * sizeof(T)
                    && x.pending_b.numel() == 2 * nB && x.pending_s.numel() == 2 * nB
                    && x.ring_x.sizes() == x.ring.sizes() && x.ring_x2.sizes() == x.ring.sizes(), "state layout");
    TORCH_CHECK(x.weight_slow.numel() == x.weight.numel(), "the two route weights differ in length");
    TORCH_CHECK(x.clocks.numel() == CL_FIELDS && x.alist.numel() == 2 * nB && x.acount.numel() == 6,
                "clocks or active list layout");
    TORCH_CHECK(x.probe_col.numel() == p.n && (x.v_out.numel() == 0 || (x.v_out.size(1) == t_out
                    && x.v_out.size(2) == p.B)), "probe layout");
    TORCH_CHECK(x.g_out.numel() == 4 * x.v_out.numel() && (x.g_out.numel() == 0
                    || (x.g_out.size(1) == 4 && x.g_out.size(2) == t_out && x.g_out.size(3) == p.B)),
                "conductance probe layout");
    TORCH_CHECK(x.drive_col.numel() == p.n && x.drive_g.size(1) == T_max
                    && x.drive_g.size(2) == p.B, "drive layout");
    TORCH_CHECK(x.grad_col.numel() == p.n && x.grad_ptr.numel() == p.n + 1
                    && x.grad_pre.numel() == x.grad_w.numel()
                    && x.grad_pre.numel() == x.grad_ws.numel()
                    && (x.grad_pc.numel() == 0 || x.grad_pc.numel() == x.grad_pre.numel())
                    && x.gdrive.size(0) == 2
                    && x.gdrive.size(2) == p.B, "graded gather layout");
    TORCH_CHECK(x.gap_col.numel() == p.n && x.gap_ptr.numel() == p.n + 1
                    && x.gap_row.numel() == x.gap_g.numel() && x.gap_sp.numel() == x.gap_g.numel()
                    && x.gap_nrn.numel() == p.Gc && x.vgap.size(0) == 2
                    && x.vgap.size(2) == p.B, "electrical coupling layout");
    TORCH_CHECK(!p.has_long || (x.delay_blk.numel() == p.n && x.long_nrn.size(0) == p.B
                    && x.long_step.sizes() == x.long_nrn.sizes()
                    && x.long_x.sizes() == x.long_nrn.sizes()
                    && x.long_x2.sizes() == x.long_nrn.sizes()
                    && x.long_n.size(0) == p.B && x.long_n.size(1) == p.long_slots),
                "long delay ring layout");
    const char* what = "";
    const int err = std::is_same<T, double>::value
        ? launch_f64(*reinterpret_cast<const Batch<double>*>(&p), c10::cuda::getCurrentCUDAStream().stream(), &what)
        : launch_f32(*reinterpret_cast<const Batch<float>*>(&p), c10::cuda::getCurrentCUDAStream().stream(), &what);
    TORCH_CHECK(err == 0, "kernel launch failed: ", what);
}

void run(
    torch::Tensor ptr, torch::Tensor post, torch::Tensor weight, torch::Tensor weight_slow,
    torch::Tensor consts, torch::Tensor live, int delay, int T_max, int t_out, double v_graded,
    int step0, int force_awake, torch::Tensor cell, torch::Tensor fam_id, torch::Tensor fam,
    torch::Tensor hot, torch::Tensor slow, torch::Tensor aux, torch::Tensor pending_b,
    torch::Tensor pending_s, torch::Tensor mask, torch::Tensor force_ptr,
    torch::Tensor force_lane, torch::Tensor force_bit, torch::Tensor ring, torch::Tensor ring_x,
    torch::Tensor ring_x2, torch::Tensor ring_n, torch::Tensor acc, torch::Tensor front,
    torch::Tensor bitmap, torch::Tensor probe_col, torch::Tensor v_out,
    torch::Tensor g_out, torch::Tensor out_step, torch::Tensor out_nrn, torch::Tensor out_n,
    torch::Tensor overflow, torch::Tensor drive_col, torch::Tensor drive_g, torch::Tensor grad_col,
    torch::Tensor grad_ptr, torch::Tensor grad_pre, torch::Tensor grad_w, torch::Tensor grad_ws,
    torch::Tensor grad_pc, torch::Tensor gdrive, torch::Tensor plastic_col, torch::Tensor eff,
    torch::Tensor pushed_of_eff, torch::Tensor edge_x, torch::Tensor clocks, torch::Tensor alist,
    torch::Tensor acount, torch::Tensor count, torch::Tensor sbits, torch::Tensor hub,
    torch::Tensor hubq, torch::Tensor hubp, torch::Tensor gap_col, torch::Tensor gap_ptr,
    torch::Tensor gap_row, torch::Tensor gap_g, torch::Tensor gap_sp, torch::Tensor gap_nrn,
    torch::Tensor vgap, torch::Tensor delay_blk, torch::Tensor long_nrn, torch::Tensor long_step,
    torch::Tensor long_x, torch::Tensor long_x2, torch::Tensor long_n,
    std::vector<torch::Tensor> rule, double rule_t_ms, int rule_trial_step, double rule_dt_ms,
    double sweep_ms, int camp_on, int ip3_on) {
    const Tensors x{ptr, post, weight, weight_slow, consts, live, cell, fam_id, fam, hot, slow, aux,
                    pending_b, pending_s, mask, force_ptr,
                    force_lane, force_bit, ring, ring_x, ring_x2, ring_n, acc, front, bitmap,
                    probe_col, v_out, g_out, out_step, out_nrn, out_n, overflow, drive_col,
                    drive_g, grad_col, grad_ptr, grad_pre, grad_w, grad_ws, grad_pc, gdrive,
                    plastic_col, eff, pushed_of_eff, edge_x, clocks, alist, acount, count, sbits,
                    hub, hubq, hubp, gap_col, gap_ptr, gap_row, gap_g, gap_sp, gap_nrn, vgap,
                    delay_blk, long_nrn, long_step, long_x, long_x2, long_n};
    const RuleIn in =
        rule_in(rule, (int)hot.size(1), rule_t_ms, rule_trial_step, rule_dt_ms, sweep_ms, camp_on,
                ip3_on);
    if (hot.scalar_type() == torch::kFloat64)
        run_typed<double>(x, delay, T_max, t_out, v_graded, step0, force_awake, in);
    else run_typed<float>(x, delay, T_max, t_out, v_graded, step0, force_awake, in);
}

// The device rule over one replicate's pair state, the entry the parity test drives.
void rule_advance(
    torch::Tensor dop, torch::Tensor g, torch::Tensor ip3, torch::Tensor camp, torch::Tensor er,
    torch::Tensor alpha, torch::Tensor beta, torch::Tensor ts, torch::Tensor coin,
    torch::Tensor k, torch::Tensor tk, torch::Tensor consts, double t, bool camp_on, bool ip3_on,
    torch::Tensor moved) {
    Pairs p{};  // no M2 state: the timing rule's advance
    p.dop = dop.data_ptr<double>();
    p.g = g.data_ptr<double>();
    p.ip3 = ip3.data_ptr<double>();
    p.camp = camp.data_ptr<double>();
    p.er = er.data_ptr<double>();
    p.alpha = alpha.data_ptr<double>();
    p.beta = beta.data_ptr<double>();
    p.ts = ts.data_ptr<double>();
    p.coin = coin.data_ptr<double>();
    p.k = k.data_ptr<double>();
    p.tk = tk.data_ptr<double>();
    p.N = (int)dop.size(0);
    p.C = (int)dop.size(1);
    TORCH_CHECK(k.numel() == p.N && tk.numel() == p.N && moved.numel() == (int64_t)p.N * p.C
                    && consts.numel() >= 13, "rule state layout");
    const int err = advance_pairs(p, consts.data_ptr<double>(), t, camp_on, ip3_on,
                                  reinterpret_cast<char*>(moved.data_ptr<int8_t>()),
                                  c10::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(err == 0, "rule advance failed: ", cudaGetErrorString((cudaError_t)err));
}

int blocks(bool f64) { return grid_blocks(f64); }

int consts_bytes(bool f64) { return f64 ? (int)sizeof(Consts<double>) : (int)sizeof(Consts<float>); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "step N brains over one graph in one cooperative launch");
    m.def("rule_finish", &rule_finish, "sweep every pair to a time and compose what moved");
    m.def("rule_replay", &rule_replay, "the bulk pass over a frozen launch's spike record");
    m.def("rule_advance", &rule_advance, "advance one replicate's rule pairs to a time");
    m.def("blocks", &blocks, "the cooperative grid this build resolves to on this device");
    m.def("consts_bytes", &consts_bytes, "sizeof(Consts<T>) so Python packs the struct exactly");
}
