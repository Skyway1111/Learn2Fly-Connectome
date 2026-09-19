// The bounded timing rule's state and its advance, in f64, term for term with plasticity.py's
// `_advance` and `_transduced`. Those numba functions stay the oracle: numba's libm and CUDA's
// differ by ulps, so the declared tolerance is 1e-9 on a strength, not bit equality.
#pragma once
#include <cstdint>

#include "batch.h"

namespace rule {

constexpr int NEWTON = 60;      // plasticity.NEWTON
constexpr double FLUSH = 1e-10; // plasticity.FLUSH
constexpr int NCONST = 13;

// plasticity.Rule.consts in order, the two gains and the ceiling among them.
enum Const {
    TAU_K = 0, TAU_D = 1, TAU_I = 2, TAU_A = 3, TAU_E = 4, CAMP_D = 5, ETA_A = 6, ETA_E = 7,
    W_MAX = 8, KM = 9, VMAX = 10, N_HILL = 11, K_HILL = 12
};

// plasticity.GL_N, GL_X and GL_W: five nodes on a sub-interval over half the width, three over
// a sixteenth, two under it.
__device__ __constant__ int GL_N[3] = {5, 3, 2};
__device__ __constant__ double GL_X[3][5] = {
    {-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640},
    {-0.7745966692414834, 0.0, 0.7745966692414834, 0.0, 0.0},
    {-0.5773502691896257, 0.5773502691896257, 0.0, 0.0, 0.0}};
__device__ __constant__ double GL_W[3][5] = {
    {0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665,
     0.2369268850561891},
    {0.5555555555555556, 0.8888888888888888, 0.5555555555555556, 0.0, 0.0},
    {1.0, 1.0, 0.0, 0.0, 0.0}};

using ::Pairs;

__device__ inline double lag(double x, double y, double dt) {
    if (x == y) return dt * exp(-x * dt);
    return (exp(-x * dt) - exp(-y * dt)) / (y - x);
}

// D after dt under dD/dt = -vmax D / (km + D), the implicit solution to a relative 1e-15.
__device__ inline double cleared(double d0, double dt, double km, double vmax) {
    if (d0 <= 0.0 || dt <= 0.0) return d0;
    const double z = vmax * dt;
    double lo = z / (d0 + km), hi = z / km;
    if (lo > 700.0) return 0.0;
    double u = lo;
    for (int it = 0; it < NEWTON; it++) {
        const double e = exp(-u);
        const double residual = -d0 * expm1(-u) + km * u - z;
        if (residual > 0.0) hi = u;
        else lo = u;
        const double step = residual / (d0 * e + km);
        if (fabs(step) <= 1e-15 * u) break;
        u -= step;
        if (!(lo < u && u < hi)) u = 0.5 * (lo + hi);
    }
    return d0 * exp(-u);
}

// The receptor read of D: D itself, or D^n / (K^n + D^n) through the logistic in log D.
__device__ inline double read_of(double d, double n, double k) {
    if (n == 0.0) return d;
    if (d <= 0.0) return 0.0;
    const double x = n * (log(d) - log(k));
    return x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
}

// (i, c) over dt with D exact at every node and the drives by composite Gauss-Legendre.
__device__ inline void transduced(
    const Pairs& p, int64_t at, int64_t row, double dt, double k0, double d0, double g0,
    const double* consts, bool camp_on, bool ip3_on
) {
    const double tau_d = consts[TAU_D], tau_e = consts[TAU_E], camp_d = consts[CAMP_D];
    const double km = consts[KM], vmax = consts[VMAX];
    const double tau_low = km > 0.0 ? km / vmax : tau_d;
    double h = tau_low;
    if (consts[TAU_I] < h) h = consts[TAU_I];
    if (consts[TAU_K] < h) h = consts[TAU_K];
    if (consts[TAU_A] < h) h = consts[TAU_A];
    h *= 0.5;
    const double r = 1.0 / consts[TAU_I], ra = 1.0 / consts[TAU_A], rk = 1.0 / consts[TAU_K];
    double acc = 0.0, sg = 0.0, si = 0.0, sa = 0.0;
    double a = 0.0, d = d0;
    while (a < dt && d > FLUSH) {
        const double b = a + h < dt ? a + h : dt;
        const double hh = b - a;
        const int q = hh > 0.5 * h ? 0 : (hh > h / 16.0 ? 1 : 2);
        for (int j = 0; j < GL_N[q]; j++) {
            const double s = a + 0.5 * hh * (1.0 + GL_X[q][j]);
            const double w = 0.5 * hh * GL_W[q][j];
            const double ds = km > 0.0 ? cleared(d, s - a, km, vmax) : d * exp(-(s - a) / tau_d);
            const double x = read_of(ds, consts[N_HILL], consts[K_HILL]);
            const double kx = k0 * exp(-s * rk) * x;
            const double back = dt - s;
            const double e_i = exp(-back * r);
            acc += w * kx;
            sg += w * e_i * x;
            si += w * back * e_i * x;
            sa += w * exp(-back * ra) * (kx + camp_d * x);
        }
        d = km > 0.0 ? cleared(d, hh, km, vmax) : d * exp(-hh / tau_d);
        a = b;
    }
    const double a_i = exp(-dt * r);
    p.coin[at] += acc;
    const double f = exp(-consts[ETA_A] * acc);
    p.alpha[at] *= f;
    p.beta[at] *= f;
    if (camp_on) p.camp[at] = p.camp[at] * exp(-dt * ra) + sa;
    if (ip3_on) {
        p.g[at] = g0 * a_i + r * sg;
        p.ip3[at] = p.ip3[at] * a_i + g0 * r * dt * a_i + r * r * si;
    }
    p.dop[at] = d > FLUSH ? d : 0.0;
    p.er[at] *= exp(-dt / tau_e);
}

// (i, c) from its stamp to t: the drives and the observables accrue. Returns whether the pair's
// affine map moved, which is the only thing the composition has to touch.
__device__ inline bool advance(
    const Pairs& p, int64_t row, int c, double t, const double* consts, bool camp_on, bool ip3_on
) {
    const int64_t at = row * p.C + c;
    const double dt = t - p.ts[at];
    if (dt <= 0.0) return false;
    p.ts[at] = t;
    double d0 = p.dop[at];
    const double g0 = p.g[at];
    if (d0 == 0.0 && g0 == 0.0 && p.ip3[at] == 0.0 && p.camp[at] == 0.0 && p.er[at] == 0.0)
        return false;  // nothing to decay and nothing to accrue
    const double tau_k = consts[TAU_K], tau_d = consts[TAU_D], tau_e = consts[TAU_E];
    const double eta_a = consts[ETA_A], camp_d = consts[CAMP_D];
    const double k0 = p.k[row] * exp(-(p.ts[at] - dt - p.tk[row]) / tau_k);
    // the transduction path is on for saturable clearance or the cooperative read, either one
    if (consts[KM] > 0.0 || consts[N_HILL] > 0.0) {  // no closed form while D lasts
        if (d0 > FLUSH) {
            const double before = p.alpha[at];
            transduced(p, at, row, dt, k0, d0, g0, consts, camp_on, ip3_on);
            return p.alpha[at] != before;
        }
        d0 = 0.0;  // spent: the forms below decay the cascade and the observables alone
    }
    const double d = 1.0 / tau_d, r = 1.0 / consts[TAU_I], kd = 1.0 / tau_k + 1.0 / tau_d;
    const double a_d = exp(-dt * d), a_i = exp(-dt * r);
    const double acc = k0 * d0 * -expm1(-dt * kd) / kd;
    p.coin[at] += acc;
    const double f = exp(-eta_a * acc);
    p.alpha[at] *= f;
    p.beta[at] *= f;
    if (camp_on)
        p.camp[at] = p.camp[at] * exp(-dt / consts[TAU_A])
                     + d0 * (k0 * lag(kd, 1.0 / consts[TAU_A], dt)
                             + camp_d * lag(d, 1.0 / consts[TAU_A], dt));
    if (ip3_on) {  // the two-stage cascade D -> G -> I at one constant
        const double e21 = r * lag(d, r, dt);
        const double e31 = r == d ? 0.5 * r * r * dt * dt * a_i
                                  : r * r * (lag(d, r, dt) - dt * a_i) / (r - d);
        p.g[at] = g0 * a_i + d0 * e21;
        p.ip3[at] = p.ip3[at] * a_i + g0 * r * dt * a_i + d0 * e31;
    }
    p.dop[at] = d0 * a_d;
    p.er[at] *= exp(-dt / tau_e);
    return f != 1.0;
}

// A KC spike reads the IP3 each compartment holds; the caller jumps the trace after the loop.
__device__ inline bool spike_read(const Pairs& p, int64_t row, int c, const double* consts) {
    const int64_t at = row * p.C + c;
    const double x = consts[ETA_E] * p.ip3[at];
    const double f = exp(-x);
    p.alpha[at] *= f;
    p.beta[at] = p.beta[at] * f + consts[W_MAX] * -expm1(-x);
    p.er[at] += p.ip3[at];
    return x != 0.0;
}

// int_0^dt exp(-a s) ds, a of either sign.
__device__ inline double decayed(double a, double dt) { return a == 0.0 ? dt : -expm1(-a * dt) / a; }

// A dose group's D, G and IP3 over dt, and the running integrals of the read x(D) its waiting
// pairs difference: C, CA and CC weigh it by exp(-u rk), exp(u (ra - rk)) and exp(u ra), u the
// time since the group's anchor, `w` of it at the step's start (phase.cuh).
__device__ inline void group_step(const double* consts, double dt, double w, double* s,
                                  bool ip3_on) {
    const double tau_k = consts[TAU_K], tau_d = consts[TAU_D];
    const double rk = 1.0 / tau_k, ra = 1.0 / consts[TAU_A], r = 1.0 / consts[TAU_I];
    double d0 = s[GS_D];
    const double g0 = s[GS_G], a_i = exp(-dt * r);
    const double ec = exp(-w * rk), ea = exp(w * (ra - rk)), ecc = exp(w * ra);
    if ((consts[KM] > 0.0 || consts[N_HILL] > 0.0) && d0 > FLUSH) {  // transduced()'s nodes
        const double km = consts[KM], vmax = consts[VMAX];
        double h = km > 0.0 ? km / vmax : tau_d;
        if (consts[TAU_I] < h) h = consts[TAU_I];
        if (tau_k < h) h = tau_k;
        if (consts[TAU_A] < h) h = consts[TAU_A];
        h *= 0.5;
        double c = 0.0, ca = 0.0, cc = 0.0, sg = 0.0, si = 0.0, a = 0.0, d = d0;
        while (a < dt && d > FLUSH) {
            const double b = a + h < dt ? a + h : dt;
            const double hh = b - a;
            const int n = hh > 0.5 * h ? 0 : (hh > h / 16.0 ? 1 : 2);
            for (int j = 0; j < GL_N[n]; j++) {
                const double t = a + 0.5 * hh * (1.0 + GL_X[n][j]);
                const double wt = 0.5 * hh * GL_W[n][j];
                const double ds = km > 0.0 ? cleared(d, t - a, km, vmax) : d * exp(-(t - a) / tau_d);
                const double x = wt * read_of(ds, consts[N_HILL], consts[K_HILL]);
                const double back = dt - t, e_i = exp(-back * r);
                const double up = exp(t * ra), down = exp(-t * rk);
                c += down * x;
                ca += up * down * x;
                cc += up * x;
                sg += e_i * x;
                si += back * e_i * x;
            }
            d = km > 0.0 ? cleared(d, hh, km, vmax) : d * exp(-hh / tau_d);
            a = b;
        }
        s[GS_C] += ec * c;
        s[GS_CA] += ea * ca;
        s[GS_CC] += ecc * cc;
        if (ip3_on) {
            s[GS_G] = g0 * a_i + r * sg;
            s[GS_IP3] = s[GS_IP3] * a_i + g0 * r * dt * a_i + r * r * si;
        }
        s[GS_D] = d > FLUSH ? d : 0.0;
        return;
    }
    if (consts[KM] > 0.0 || consts[N_HILL] > 0.0) d0 = 0.0;  // spent: the closed forms decay
    const double d = 1.0 / tau_d, kd = rk + d;
    if (d0 != 0.0) {
        s[GS_C] += ec * d0 * decayed(kd, dt);
        s[GS_CA] += ea * d0 * decayed(kd - ra, dt);
        s[GS_CC] += ecc * d0 * decayed(d - ra, dt);
    }
    if (ip3_on) {
        const double e21 = r * lag(d, r, dt);
        const double e31 = r == d ? 0.5 * r * r * dt * dt * a_i
                                  : r * r * (lag(d, r, dt) - dt * a_i) / (r - d);
        s[GS_G] = g0 * a_i + d0 * e21;
        s[GS_IP3] = s[GS_IP3] * a_i + g0 * r * dt * a_i + d0 * e31;
    }
    s[GS_D] = d0 * exp(-dt * d);
}

// A pair whose cache holds its group's integrals at its stamp: advance() to the record's time
// in closed form. The KC trace since its last spike is k exp(-(u - tk) rk), so the coincidence
// is the trace at the anchor times the difference of C.
__device__ inline bool closed(const Pairs& p, int64_t row, int c, const double* rec,
                              const double* pc, const double* consts, bool camp_on, bool ip3_on) {
    const int64_t at = row * p.C + c;
    const double t = rec[EV_T], dt = t - p.ts[at];
    bool moved = false;
    if (dt > 0.0) {
        const double rk = 1.0 / consts[TAU_K], ra = 1.0 / consts[TAU_A];
        const double kan = p.k[row] * exp(-(rec[EV_ANCHOR] - p.tk[row]) * rk);
        const double acc = kan * (rec[EV_C] - pc[PC_C]);
        p.ts[at] = t;
        p.coin[at] += acc;
        const double f = exp(-consts[ETA_A] * acc);
        p.alpha[at] *= f;
        p.beta[at] *= f;
        if (camp_on)
            p.camp[at] = p.camp[at] * exp(-dt * ra)
                         + exp(-(t - rec[EV_ANCHOR]) * ra)
                               * (kan * (rec[EV_CA] - pc[PC_CA])
                                  + consts[CAMP_D] * (rec[EV_CC] - pc[PC_CC]));
        p.er[at] *= exp(-dt / consts[TAU_E]);
        moved = f != 1.0;
    }
    if (ip3_on) {
        p.g[at] = rec[EV_G];
        p.ip3[at] = rec[EV_IP3];
    }
    p.dop[at] = rec[EV_D];
    return moved;
}

// One replicate's slice of the stack.
__device__ inline Pairs at(const Pairs& p, int b) {
    Pairs q = p;
    const long long o = (long long)b * p.N * p.C, ok = (long long)b * p.N;
    q.dop += o; q.g += o; q.ip3 += o; q.camp += o; q.er += o;
    q.alpha += o; q.beta += o; q.ts += o; q.coin += o;
    if (q.prot) { q.prot += o; q.tag += o; q.latent += o; }
    q.k += ok; q.tk += ok;
    return q;
}

// Compose one KC row's affine map onto its edges' labelled strengths, clip, rewrite their
// efficacy, and reset the map. An unmoved pair holds alpha 1 and beta 0, so composing a whole
// row when any of its compartments moved is the identity on the rest (plasticity.Rule.apply).
__device__ inline void compose(const RuleIn& r, const Pairs& pb, int i, int b, int B, float* eff) {
    const int C = pb.C;
    const double w_max = r.consts[W_MAX];
    for (long long q = r.edge_ptr[i]; q < r.edge_ptr[i + 1]; q++) {
        const int e = r.edge_of[q];
        double* w = r.w + ((long long)b * r.E + e) * C;
        const double* sh = r.share + (long long)e * C;
        double f = 1.0;
        for (int c = 0; c < C; c++) {
            if (sh[c] > 0.0) {
                const long long at_c = (long long)i * C + c;
                const double v = pb.alpha[at_c] * w[c] + pb.beta[at_c];
                w[c] = v < 0.0 ? 0.0 : (v > w_max ? w_max : v);
            }
            f += sh[c] * (w[c] - 1.0);
        }
        eff[(long long)e * B + b] = (float)f;
    }
    for (int c = 0; c < C; c++) {
        pb.alpha[(long long)i * C + c] = 1.0;
        pb.beta[(long long)i * C + c] = 0.0;
    }
}

}  // namespace rule
