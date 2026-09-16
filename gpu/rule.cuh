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

}  // namespace rule
