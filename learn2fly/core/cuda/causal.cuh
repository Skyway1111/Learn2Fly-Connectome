// 9R's causal rule on the card, term for term with learning/causal.py's numba loop, which stays
// the oracle at a strength's 1e-9 (tests/test_rule_device.py). Constants are per column.
#pragma once
#include <math_constants.h>

#include <cstdint>

#include "batch.h"
#include "rule.cuh"

namespace causal {

constexpr int NKEYS = 28;  // causal.KEYS, in order
enum Key {
    TAU_K, TAU_D, TAU_I, TAU_A, TAU_E, BETA, ETA_A, ETA_E, W_MAX, KM, VMAX, SCALE, EC50_1S,
    EC50_2S, EC50_2Q, DAMB_GS, ON_1, ON_2, ON_Q, ELIG_M, ELIG_K, LEVEL, LAM, TAU_P, RHO, K_R,
    TAU_T, THETA
};
constexpr double TAIL_EPS = 1e-16, TAIL_FLOOR = 1e-300;  // causal.TAIL_EPS, TAIL_FLOOR

__device__ inline double sensor(double k, double m, double kh) {
    if (m == 0.0) return 1.0;
    if (k <= 0.0) return 0.0;
    const double x = pow(k / kh, m);
    return x / (1.0 + x);
}

__device__ inline double receptor(double d, double s, double ec50) {
    return ec50 == 0.0 ? d : s * d / (s * d + ec50);
}

__device__ inline double tail(double a0, double k0, double span, const double* cs) {
    const double ra = 1.0 / cs[TAU_A], rk = 1.0 / cs[TAU_K], m = cs[ELIG_M], kh = cs[ELIG_K];
    if (a0 <= 0.0 || k0 <= 0.0 || span <= 0.0) return 0.0;
    if (m == 0.0) return a0 * k0 * -expm1(-span * (ra + rk)) / (ra + rk);
    const double h = 0.5 / ((m + 1.0) * rk + ra);
    const double first = a0 * k0 * sensor(k0, m, kh) / (ra + rk);
    double acc = 0.0, a = 0.0;
    while (a < span) {
        const double b = a + h < span ? a + h : span;
        const double hh = b - a;
        for (int j = 0; j < 5; j++) {
            const double s = a + 0.5 * hh * (1.0 + rule::GL_X[0][j]);
            const double kk = k0 * exp(-s * rk);
            acc += 0.5 * hh * rule::GL_W[0][j] * a0 * exp(-s * ra) * kk * sensor(kk, m, kh);
        }
        const double kk = k0 * exp(-b * rk);
        const double rest = a0 * exp(-b * ra) * kk * sensor(kk, m, kh) / (ra + rk);
        if (rest < TAIL_EPS * (acc > first ? acc : first) || rest < TAIL_FLOOR) break;
        a = b;
    }
    return acc;
}

// (i, c) over dt: D exact at every node, cAMP collocated; the depression exponent it wrote.
__device__ inline double interval(const Pairs& p, int64_t at, double dt, double k0,
                                  const double* cs, double sus, const double* coll, bool& moved) {
    const double tau_k = cs[TAU_K], tau_d = cs[TAU_D], tau_i = cs[TAU_I], tau_a = cs[TAU_A];
    const double beta_d = cs[BETA], km = cs[KM], vmax = cs[VMAX], m = cs[ELIG_M], kh = cs[ELIG_K];
    const double s1 = cs[SCALE], on_2 = cs[ON_2];
    const bool level = cs[LEVEL] != 0.0;
    const double r = 1.0 / tau_i, ra = 1.0 / tau_a, rk = 1.0 / tau_k;
    const double g0 = p.g[at];
    double cam = p.camp[at], acc = 0.0, sg = 0.0, si = 0.0, a = 0.0, d = p.dop[at];
    double src[5], el[5], sn[5];
    if (d > rule::FLUSH) {
        const double tau_low = km > 0.0 ? km / vmax : tau_d;
        const double h = 0.5 * fmin(fmin(tau_low, tau_i), fmin(tau_k, tau_a));
        while (a < dt && d > rule::FLUSH) {
            const double b = a + h < dt ? a + h : dt;
            const double hh = b - a;
            const int q = hh > 0.5 * h ? 0 : (hh > h / 16.0 ? 1 : 2);
            const int n = rule::GL_N[q];
            for (int j = 0; j < n; j++) {
                const double s = a + 0.5 * hh * (1.0 + rule::GL_X[q][j]);
                const double w = 0.5 * hh * rule::GL_W[q][j];
                const double ds = km > 0.0 ? rule::cleared(d, s - a, km, vmax)
                                           : d * exp(-(s - a) / tau_d);
                const double gs = cs[ON_1] * receptor(ds, s1, cs[EC50_1S])
                                  + cs[DAMB_GS] * on_2 * receptor(ds, s1, cs[EC50_2S]);
                const double gq = on_2 * cs[ON_Q] * receptor(ds, s1, cs[EC50_2Q]);
                const double kk = k0 * exp(-s * rk);
                const double e = kk * sensor(kk, m, kh);
                src[j] = gs * (e + beta_d);
                el[j] = e;
                sn[j] = s;
                const double back = dt - s;
                const double e_i = exp(-back * r);
                sg += w * e_i * gq;
                si += w * back * e_i * gq;
                if (!level) acc += w * gs * e;
            }
            if (level)  // cAMP at each node: the start's decayed, plus the collocated production
                for (int j = 0; j < n; j++) {
                    double x = 0.0;
                    for (int mm = 0; mm < n; mm++)
                        x += coll[(q * 5 + j) * 5 + mm] * src[mm] * exp(-(sn[j] - sn[mm]) * ra);
                    const double at_j = cam * exp(-(sn[j] - a) * ra) + hh * x;
                    acc += 0.5 * hh * rule::GL_W[q][j] * at_j * el[j];
                }
            double end = cam * exp(-hh * ra);
            for (int j = 0; j < n; j++)
                end += 0.5 * hh * rule::GL_W[q][j] * exp(-(b - sn[j]) * ra) * src[j];
            cam = end;
            d = km > 0.0 ? rule::cleared(d, hh, km, vmax) : d * exp(-hh / tau_d);
            a = b;
        }
    }
    if (a < dt) {  // no dopamine left: cAMP decays and, in the level form, still meets the trace
        if (level) acc += tail(cam, k0 * exp(-a * rk), dt - a, cs);
        cam *= exp(-(dt - a) * ra);
    }
    const double a_i = exp(-dt * r);
    p.g[at] = g0 * a_i + r * sg;
    p.ip3[at] = p.ip3[at] * a_i + g0 * r * dt * a_i + r * r * si;
    p.camp[at] = cam;
    p.dop[at] = d > rule::FLUSH ? d : 0.0;
    p.er[at] *= exp(-dt / cs[TAU_E]);
    p.coin[at] += acc;
    const double x = cs[ETA_A] * acc * sus;
    const double f = exp(-x);
    moved |= f != 1.0;
    p.alpha[at] *= f;
    p.beta[at] *= f;
    return x;
}

// A write of exponent `x` raises the protection and the tag, and over theta copies the latent.
__device__ inline void wrote(const Pairs& p, int64_t at, double x, const double* cs, double wp) {
    if (cs[LAM] > 0.0) p.prot[at] += (1.0 - p.prot[at]) * -expm1(-cs[LAM] * x);
    p.tag[at] += x;
    if (cs[RHO] > 0.0 && p.tag[at] > cs[THETA]) p.latent[at] = p.alpha[at] * wp + p.beta[at];
}

// (i, c) from its stamp to t; the protection and the tag decay on the pair's own clock.
__device__ inline bool advance(const Pairs& p, int64_t row, int c, double t, const double* cs,
                               const double* coll, double wp) {
    const int64_t at = row * p.C + c;
    const double dt = t - p.ts[at];
    if (dt <= 0.0) return false;
    const double k0 = p.k[row] * exp(-(p.ts[at] - p.tk[row]) / cs[TAU_K]);
    p.ts[at] = t;
    const double sus = 1.0 - p.prot[at];  // the interval's susceptibility, from its start
    if (cs[LAM] > 0.0) p.prot[at] *= exp(-dt / cs[TAU_P]);
    p.tag[at] *= exp(-dt / cs[TAU_T]);
    if (p.dop[at] == 0.0 && p.g[at] == 0.0 && p.ip3[at] == 0.0 && p.camp[at] == 0.0
        && p.er[at] == 0.0)
        return false;
    bool moved = false;
    const double x = interval(p, at, dt, k0, cs, sus, coll, moved);
    wrote(p, at, x, cs, wp);
    return moved;
}

// The pair's strength as `apply` last left it: its first labelled edge's, NaN with none.
__device__ inline double strength(const RuleIn& r, int i, int c, int b) {
    const int e = r.first[(int64_t)i * r.pairs.C + c];
    return e < 0 ? CUDART_NAN : r.w[((int64_t)b * r.E + e) * r.pairs.C + c];
}

__device__ inline const double* col(const RuleIn& r, int c) { return r.consts + c * NKEYS; }

// A dose group's D, G and IP3 over dt, and the running integrals of G_s its waiting pairs
// difference, weighted as rule::group_step's: interval() with the KC trace factored out, which
// the production form without a sensor allows (m 0). `w` is the time since the anchor.
__device__ inline void group_step(const double* cs, double dt, double w, double* s) {
    const double tau_k = cs[TAU_K], tau_d = cs[TAU_D], tau_i = cs[TAU_I], tau_a = cs[TAU_A];
    const double km = cs[KM], vmax = cs[VMAX], s1 = cs[SCALE], on_2 = cs[ON_2];
    const double r = 1.0 / tau_i, ra = 1.0 / tau_a, rk = 1.0 / tau_k;
    const double g0 = s[GS_G];
    double c = 0.0, ca = 0.0, cc = 0.0, sg = 0.0, si = 0.0, a = 0.0, d = s[GS_D];
    if (d > rule::FLUSH) {
        const double tau_low = km > 0.0 ? km / vmax : tau_d;
        const double h = 0.5 * fmin(fmin(tau_low, tau_i), fmin(tau_k, tau_a));
        while (a < dt && d > rule::FLUSH) {
            const double b = a + h < dt ? a + h : dt;
            const double hh = b - a;
            const int n = hh > 0.5 * h ? 0 : (hh > h / 16.0 ? 1 : 2);
            for (int j = 0; j < rule::GL_N[n]; j++) {
                const double t = a + 0.5 * hh * (1.0 + rule::GL_X[n][j]);
                const double wt = 0.5 * hh * rule::GL_W[n][j];
                const double ds = km > 0.0 ? rule::cleared(d, t - a, km, vmax)
                                           : d * exp(-(t - a) / tau_d);
                const double gs = wt * (cs[ON_1] * receptor(ds, s1, cs[EC50_1S])
                                        + cs[DAMB_GS] * on_2 * receptor(ds, s1, cs[EC50_2S]));
                const double gq = wt * on_2 * cs[ON_Q] * receptor(ds, s1, cs[EC50_2Q]);
                const double back = dt - t, e_i = exp(-back * r);
                const double up = exp(t * ra), down = exp(-t * rk);
                c += down * gs;
                ca += up * down * gs;
                cc += up * gs;
                sg += e_i * gq;
                si += back * e_i * gq;
            }
            d = km > 0.0 ? rule::cleared(d, hh, km, vmax) : d * exp(-hh / tau_d);
            a = b;
        }
    }
    s[GS_C] += exp(-w * rk) * c;
    s[GS_CA] += exp(w * (ra - rk)) * ca;
    s[GS_CC] += exp(w * ra) * cc;
    const double a_i = exp(-dt * r);
    s[GS_G] = g0 * a_i + r * sg;
    s[GS_IP3] = s[GS_IP3] * a_i + g0 * r * dt * a_i + r * r * si;
    s[GS_D] = d > rule::FLUSH ? d : 0.0;
}

// A pair whose cache holds its group's integrals at its stamp: advance() to the record's time
// in closed form, the coincidence the KC trace at the anchor times the difference of C.
__device__ inline bool closed(const RuleIn& r, const Pairs& p, int i, int c, int b,
                              const double* rec, const double* pc) {
    const double* cs = col(r, c);
    const int64_t at = (int64_t)i * p.C + c;
    const double t = rec[EV_T], dt = t - p.ts[at];
    bool moved = false;
    if (dt > 0.0) {
        const double rk = 1.0 / cs[TAU_K], ra = 1.0 / cs[TAU_A];
        const double kan = p.k[i] * exp(-(rec[EV_ANCHOR] - p.tk[i]) * rk);
        p.ts[at] = t;
        const double sus = 1.0 - p.prot[at];
        if (cs[LAM] > 0.0) p.prot[at] *= exp(-dt / cs[TAU_P]);
        p.tag[at] *= exp(-dt / cs[TAU_T]);
        if (p.dop[at] != 0.0 || p.g[at] != 0.0 || p.ip3[at] != 0.0 || p.camp[at] != 0.0
            || p.er[at] != 0.0) {
            const double acc = kan * (rec[EV_C] - pc[PC_C]);
            p.camp[at] = p.camp[at] * exp(-dt * ra)
                         + exp(-(t - rec[EV_ANCHOR]) * ra)
                               * (kan * (rec[EV_CA] - pc[PC_CA]) + cs[BETA] * (rec[EV_CC] - pc[PC_CC]));
            p.er[at] *= exp(-dt / cs[TAU_E]);
            p.coin[at] += acc;
            const double x = cs[ETA_A] * acc * sus;
            const double f = exp(-x);
            moved = f != 1.0;
            p.alpha[at] *= f;
            p.beta[at] *= f;
            wrote(p, at, x, cs, strength(r, i, c, b));
        }
    }
    p.dop[at] = rec[EV_D];
    p.g[at] = rec[EV_G];
    p.ip3[at] = rec[EV_IP3];
    return moved;
}

// A KC spike's reads once every compartment stands at its time: ER release in proportion to IP3
// and the sensor, the potentiation it writes, and past k_r the pull toward the latent.
__device__ inline bool read(const RuleIn& r, const Pairs& pb, int i, int b, double t) {
    bool moved = false;
    const double kp = pb.k[i] * exp(-(t - pb.tk[i]) / r.consts[TAU_K]) + 1.0;
    for (int c = 0; c < pb.C; c++) {
        const double* cs = col(r, c);
        const int64_t at = (int64_t)i * pb.C + c;
        const double wp = strength(r, i, c, b);
        const double release = pb.ip3[at] * sensor(kp, cs[ELIG_M], cs[ELIG_K]);
        const double ee = cs[ETA_E] * release * (1.0 - pb.prot[at]);
        moved |= ee != 0.0;
        const double f = exp(-ee);
        pb.alpha[at] *= f;
        pb.beta[at] = pb.beta[at] * f + cs[W_MAX] * -expm1(-ee);
        pb.er[at] += release;
        wrote(pb, at, ee, cs, wp);
        if (cs[RHO] > 0.0 && kp >= cs[K_R] && pb.alpha[at] * wp + pb.beta[at] != pb.latent[at]) {
            const double rr = exp(-cs[RHO]);  // a retrieving spike, where there is a gap
            moved = true;
            pb.alpha[at] *= rr;
            pb.beta[at] = pb.beta[at] * rr + (1.0 - rr) * pb.latent[at];
        }
    }
    pb.k[i] = kp;
    pb.tk[i] = t;
    return moved;
}

}  // namespace causal
