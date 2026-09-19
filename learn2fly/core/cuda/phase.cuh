// The rule phase over either rule. A model gives a pair's own advance, a KC spike's reads, a
// dose group's step and a waiting pair's closed form. Factored, each (dose group, run) steps once
// to each of its block's doses and member KC spikes and to the sweep, where it re-anchors its
// running integrals; each (KC row, run) then closes its pairs at its spikes, its groups' doses
// and the sweep by differencing them against the pair's cache.
#pragma once
#include <cstdint>

#include "batch.h"
#include "causal.cuh"
#include "rule.cuh"

namespace phase {

__device__ inline double at_step(const RuleIn& r, int t0, int k) {
    return r.t_ms + (double)(t0 + k - r.trial_step) * r.dt_ms;
}

struct Timing {  // plasticity.Rule
    static __device__ bool advance(const RuleIn& r, const Pairs& pb, int i, int c, int, double t) {
        return rule::advance(pb, i, c, t, r.consts, r.camp_on != 0, r.ip3_on != 0);
    }
    static __device__ bool read(const RuleIn& r, const Pairs& pb, int i, int, double t) {
        bool moved = false;
        for (int c = 0; c < pb.C; c++) moved |= rule::spike_read(pb, i, c, r.consts);
        pb.k[i] = pb.k[i] * exp(-(t - pb.tk[i]) / r.consts[rule::TAU_K]) + 1.0;
        pb.tk[i] = t;
        return moved;
    }
    static __device__ void group(const RuleIn& r, int, double dt, double w, double* s) {
        rule::group_step(r.consts, dt, w, s, r.ip3_on != 0);
    }
    static __device__ bool closed(const RuleIn& r, const Pairs& pb, int i, int c, int,
                                  const double* rec, double acc, double camp_add) {
        return rule::closed(pb, i, c, rec, acc, camp_add, r.consts, r.camp_on != 0,
                            r.ip3_on != 0);
    }
    // the KC trace's and cAMP's rates and the DAN-alone cAMP drive a closed form sums with
    static __device__ void rates(const RuleIn& r, int, double& rk, double& ra, double& drive) {
        rk = 1.0 / r.consts[rule::TAU_K];
        ra = 1.0 / r.consts[rule::TAU_A];
        drive = r.consts[rule::CAMP_D];
    }
    static __device__ bool swept(const RuleIn&, const Pairs& pb, int64_t at, int) {
        return pb.dop[at] > 0.0;  // no dopamine accrues nothing: the stamp waits, exactly
    }
    static __device__ bool cascade(const RuleIn& r) { return r.ip3_on != 0; }
};

struct Causal {  // causal.CausalRule
    static __device__ bool advance(const RuleIn& r, const Pairs& pb, int i, int c, int b,
                                   double t) {
        return causal::advance(pb, i, c, t, causal::col(r, c), r.collocation,
                               causal::strength(r, i, c, b));
    }
    static __device__ bool read(const RuleIn& r, const Pairs& pb, int i, int b, double t) {
        return causal::read(r, pb, i, b, t);
    }
    static __device__ void group(const RuleIn& r, int g, double dt, double w, double* s) {
        causal::group_step(causal::col(r, r.group_col[g]), dt, w, s);
    }
    static __device__ bool closed(const RuleIn& r, const Pairs& pb, int i, int c, int b,
                                  const double* rec, double acc, double camp_add) {
        return causal::closed(r, pb, i, c, b, rec, acc, camp_add);
    }
    static __device__ void rates(const RuleIn& r, int c, double& rk, double& ra, double& drive) {
        const double* cs = causal::col(r, c);
        rk = 1.0 / cs[causal::TAU_K];
        ra = 1.0 / cs[causal::TAU_A];
        drive = cs[causal::BETA];
    }
    static __device__ bool swept(const RuleIn& r, const Pairs& pb, int64_t at, int c) {
        return pb.dop[at] > 0.0 || (causal::col(r, c)[causal::LEVEL] != 0.0 && pb.camp[at] > 0.0);
    }
    static __device__ bool cascade(const RuleIn&) { return true; }
};

// A KC spike on the per-pair walk: every compartment to t, then the reads.
template <class M>
__device__ bool spike(const RuleIn& r, const Pairs& pb, int i, int b, double t) {
    bool moved = false;
    for (int c = 0; c < pb.C; c++) moved |= M::advance(r, pb, i, c, b, t);
    return M::read(r, pb, i, b, t) || moved;
}

// Per pair, for a rule the groups cannot factor: own spikes, then doses in ascending DAN row.
template <class M>
__device__ bool events(const RuleIn& r, const Pairs& pb, int i, int b, int B, unsigned mask,
                       int t0) {
    const unsigned own = r.fired[(int64_t)i * B + b];
    const int64_t q0 = r.dose_ptr[i], q1 = r.dose_ptr[i + 1];
    bool moved = false;
    while (mask) {
        const int k = __ffs((int)mask) - 1;
        mask &= mask - 1;
        const double t = at_step(r, t0, k);
        if ((own >> k) & 1u) moved |= spike<M>(r, pb, i, b, t);
        for (int64_t q = q0; q < q1; q++)
            if ((r.fired[(int64_t)r.dose_dan[q] * B + b] >> k) & 1u) {
                const int c = r.dose_col[q];
                moved |= M::advance(r, pb, i, c, b, t);
                pb.dop[(int64_t)i * pb.C + c] += r.dose_amt[q];
            }
    }
    return moved;
}

// Every column of row i to t: the sweep's where it can move, or all at the launch's end.
template <class M>
__device__ bool sweep(const RuleIn& r, const Pairs& pb, int i, int b, double t, bool all) {
    bool moved = false;
    for (int c = 0; c < pb.C; c++)
        if (all || M::swept(r, pb, (int64_t)i * pb.C + c, c)) moved |= M::advance(r, pb, i, c, b, t);
    return moved;
}

// A group to t, and the record of what a pair differences there.
template <class M>
__device__ void step_to(const RuleIn& r, int g, double* s, double t, double* rec) {
    const double dt = t - s[GS_TS];
    // Nothing accrued since the anchor, so every cached integral is zero from any later anchor
    // too: moving it to the stamp keeps the epoch and bounds the weights' exponents.
    if (s[GS_C] == 0.0 && s[GS_CA] == 0.0 && s[GS_CC] == 0.0) s[GS_ANCHOR] = s[GS_TS];
    if (dt > 0.0) {
        M::group(r, g, dt, s[GS_TS] - s[GS_ANCHOR], s);
        s[GS_TS] = t;
    }
    rec[EV_T] = t;
    rec[EV_ANCHOR] = s[GS_ANCHOR];
    rec[EV_EPOCH] = s[GS_EPOCH];
    rec[EV_C] = s[GS_C];
    rec[EV_CA] = s[GS_CA];
    rec[EV_CC] = s[GS_CC];
    rec[EV_NEXT] = 0.0;
}

__device__ inline void settle(const double* s, double* rec) {
    rec[EV_D] = s[GS_D];
    rec[EV_G] = s[GS_G];
    rec[EV_IP3] = s[GS_IP3];
}

// A record that closes the old anchor's integrals and starts new ones at its time.
__device__ inline void reanchor(double* s, double* rec) {
    rec[EV_NEXT] = 1.0;
    s[GS_ANCHOR] = s[GS_TS];
    s[GS_EPOCH] += 1.0;
    s[GS_C] = s[GS_CA] = s[GS_CC] = 0.0;
}

// A group to t on the bulk pass: while it holds dopamine or an open integral, each sweep grid
// time before t closes an epoch onto the table, so no record stands more than a grid from its
// anchor and a pair trailing several epochs closes over the table (terms). Then step_to.
template <class M>
__device__ void anchored_to(const RuleIn& r, int g, int b, double* s, double t, double* rec) {
    if (r.ep_table != nullptr && r.sweep_ms > 0.0) {
        const int64_t bg = (int64_t)b * r.G + g;
        double* table = r.ep_table + bg * r.ep_stride * EP_FIELDS;
        for (double m = floor(s[GS_TS] / r.sweep_ms) + 1.0; m * r.sweep_ms < t; m += 1.0) {
            if (s[GS_D] == 0.0 && s[GS_C] == 0.0 && s[GS_CA] == 0.0 && s[GS_CC] == 0.0) break;
            step_to<M>(r, g, s, m * r.sweep_ms, rec);
            const int e = (int)(s[GS_EPOCH] - r.epoch0[bg]);
            if (e < r.ep_stride) {
                double* row = table + (int64_t)e * EP_FIELDS;
                row[EP_ANCHOR] = s[GS_ANCHOR];
                row[EP_C] = s[GS_C];
                row[EP_CA] = s[GS_CA];
                row[EP_CC] = s[GS_CC];
            }
            reanchor(s, rec);
        }
    }
    step_to<M>(r, g, s, t, rec);
}

__device__ inline double* record(const RuleIn& r, int b, int g, int j) {
    return r.ev + (((int64_t)b * r.G + g) * (KMAX + 1) + j) * EV_FIELDS;
}

// (group g, run b) through the block: its doses and member spikes in step order, then the sweep.
template <class M>
__device__ void group_block(const RuleIn& r, int g, int b, int B, int t0, int blk, bool sweep,
                            double t_end) {
    double* s = r.gstate + ((int64_t)b * r.G + g) * GS_FIELDS;
    const int64_t q0 = r.gdose_ptr[g], q1 = r.gdose_ptr[g + 1];
    unsigned doses = 0;
    if (r.dan_any[(blk & 1) * B + b])
        for (int64_t q = q0; q < q1; q++) doses |= r.fired[(int64_t)r.gdose_dan[q] * B + b];
    const unsigned steps = doses | r.member_steps[((blk & 1) * B + b) * r.G + g];
    int j = 0;
    for (unsigned m = steps; m; m &= m - 1, j++) {
        const int k = __ffs((int)m) - 1;
        double* rec = record(r, b, g, j);
        step_to<M>(r, g, s, at_step(r, t0, k), rec);
        if ((doses >> k) & 1u)
            for (int64_t q = q0; q < q1; q++)
                if ((r.fired[(int64_t)r.gdose_dan[q] * B + b] >> k) & 1u) s[GS_D] += r.gdose_amt[q];
        settle(s, rec);
    }
    unsigned long long mask = steps;
    if (sweep) {  // every group, so an anchor is never older than the sweep's grid
        double* rec = record(r, b, g, j);
        step_to<M>(r, g, s, t_end, rec);
        settle(s, rec);
        reanchor(s, rec);
        mask |= 1ull << EV_SWEEP;
    }
    r.ev_mask[(int64_t)b * r.G + g] = mask;
    r.dose_steps[(int64_t)b * r.G + g] = doses;
}

// What a pair closes over from its cache to the record: its coincidence, the KC trace at each
// epoch's anchor times that epoch's difference of C, and the cAMP its production leaves at the
// record's time. One epoch reads the record alone; several read the closed ones off the table.
template <class M>
__device__ void terms(const RuleIn& r, const Pairs& pb, int i, int c, int b, int g,
                      const double* rec, const double* pc, double& acc, double& camp_add) {
    double rk, ra, drive;
    M::rates(r, c, rk, ra, drive);
    const double t = rec[EV_T], last = rec[EV_EPOCH];
    if (pc[PC_EPOCH] == last) {
        const double kan = pb.k[i] * exp(-(rec[EV_ANCHOR] - pb.tk[i]) * rk);
        acc = kan * (rec[EV_C] - pc[PC_C]);
        camp_add = exp(-(t - rec[EV_ANCHOR]) * ra)
                   * (kan * (rec[EV_CA] - pc[PC_CA]) + drive * (rec[EV_CC] - pc[PC_CC]));
        return;
    }
    acc = camp_add = 0.0;
    const int64_t bg = (int64_t)b * r.G + g;
    const double* table = r.ep_table + bg * r.ep_stride * EP_FIELDS;
    const double base = r.epoch0[bg];
    for (double e = pc[PC_EPOCH]; e <= last; e += 1.0) {
        // a closed epoch's entry off the table, or the record's own open one
        const double* row = table + (int)(e - base) * EP_FIELDS;
        const double anchor = e < last ? row[EP_ANCHOR] : rec[EV_ANCHOR];
        const double end_c = e < last ? row[EP_C] : rec[EV_C];
        const double end_ca = e < last ? row[EP_CA] : rec[EV_CA];
        const double end_cc = e < last ? row[EP_CC] : rec[EV_CC];
        const bool first = e == pc[PC_EPOCH];
        const double dc = end_c - (first ? pc[PC_C] : 0.0);
        const double dca = end_ca - (first ? pc[PC_CA] : 0.0);
        const double dcc = end_cc - (first ? pc[PC_CC] : 0.0);
        if (dc == 0.0 && dca == 0.0 && dcc == 0.0) continue;
        const double kan = pb.k[i] * exp(-(anchor - pb.tk[i]) * rk);
        acc += kan * dc;
        camp_add += exp(-(t - anchor) * ra) * (kan * dca + drive * dcc);
    }
}

// A pair at its group's record: closed form from its cache where the epochs between are this
// one or on the table, else its own advance; then the cache takes the record's integrals, or
// the new anchor's zeros.
template <class M>
__device__ bool at_event(const RuleIn& r, const Pairs& pb, int i, int c, int b, int g,
                         const double* rec) {
    const int64_t at = (int64_t)i * pb.C + c;
    double* pc = r.cache + (((int64_t)b * pb.N + i) * pb.C + c) * PC_FIELDS;
    bool moved;
    const bool tabled = r.ep_table != nullptr && pc[PC_EPOCH] >= r.epoch0[(int64_t)b * r.G + g]
                        && rec[EV_EPOCH] - r.epoch0[(int64_t)b * r.G + g] <= r.ep_stride;
    if (pc[PC_EPOCH] == rec[EV_EPOCH] || (tabled && pc[PC_EPOCH] < rec[EV_EPOCH])) {
        double acc, camp_add;
        terms<M>(r, pb, i, c, b, g, rec, pc, acc, camp_add);
        moved = M::closed(r, pb, i, c, b, rec, acc, camp_add);
    } else {
        moved = M::advance(r, pb, i, c, b, rec[EV_T]);
        pb.dop[at] = rec[EV_D];
        if (M::cascade(r)) {
            pb.g[at] = rec[EV_G];
            pb.ip3[at] = rec[EV_IP3];
        }
    }
    const bool next = rec[EV_NEXT] != 0.0;
    pc[PC_EPOCH] = rec[EV_EPOCH] + (next ? 1.0 : 0.0);
    pc[PC_C] = next ? 0.0 : rec[EV_C];
    pc[PC_CA] = next ? 0.0 : rec[EV_CA];
    pc[PC_CC] = next ? 0.0 : rec[EV_CC];
    return moved;
}

// (KC row i, run b) through the block: its spikes, its groups' doses and the sweep in order.
template <class M>
__device__ bool row_block(const RuleIn& r, const Pairs& pb, int i, int b, int B, int t0) {
    const unsigned own = r.fired[(int64_t)i * B + b];
    const int* grp = r.group_of + (int64_t)i * pb.C;
    const unsigned long long* masks = r.ev_mask + (int64_t)b * r.G;
    const unsigned* doses = r.dose_steps + (int64_t)b * r.G;
    unsigned long long steps = own;
    for (int c = 0; c < pb.C; c++)
        if (grp[c] >= 0) steps |= doses[grp[c]] | (masks[grp[c]] & (1ull << EV_SWEEP));
    bool moved = false;
    while (steps) {
        const int k = __ffsll((long long)steps) - 1;
        steps &= steps - 1;
        const unsigned long long before = (1ull << k) - 1;
        if (k < EV_SWEEP && ((own >> k) & 1u)) {  // every compartment to the spike, then its reads
            const double t = at_step(r, t0, k);
            for (int c = 0; c < pb.C; c++) {
                const int g = grp[c];
                moved |= g < 0 ? M::advance(r, pb, i, c, b, t)
                               : at_event<M>(r, pb, i, c, b, g,
                                             record(r, b, g, __popcll(masks[g] & before)));
            }
            moved |= M::read(r, pb, i, b, t);
            continue;
        }
        for (int c = 0; c < pb.C; c++) {
            const int g = grp[c];
            if (g < 0) continue;
            const bool here = k == EV_SWEEP ? (masks[g] >> EV_SWEEP) & 1ull : (doses[g] >> k) & 1u;
            if (here)
                moved |= at_event<M>(r, pb, i, c, b, g,
                                     record(r, b, g, __popcll(masks[g] & before)));
        }
    }
    return moved;
}

// The launch's end for (row i, run b): every pair to its group's final record or, undosed, to
// t. A map the bulk pass moved and nothing composed since is not the identity, so it counts.
template <class M>
__device__ bool row_finish(const RuleIn& r, const Pairs& pb, int i, int b, double t) {
    bool moved = false;
    for (int c = 0; c < pb.C; c++) {
        const int64_t at = (int64_t)i * pb.C + c;
        moved |= pb.alpha[at] != 1.0 || pb.beta[at] != 0.0;
        const int g = r.group_of[at];
        moved |= g < 0 ? M::advance(r, pb, i, c, b, t)
                       : at_event<M>(r, pb, i, c, b, g, record(r, b, g, 0));
    }
    return moved;
}

}  // namespace phase
