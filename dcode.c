/* dcode.c -- explicit hybrid deferred-correction integrator DC(q)RK2 and baselines.
 *
 *  DC step (h = k/5, w_0 = y_n, w_{i+1} = RK_q(w_i, h)):
 *     a = 125/384 (-3 w0 - w1 + 18 w2 - 18 w3 + w4 + 3 w5)
 *     b =  25/768 (145 w0 - 387 w1 + 402 w2 - 238 w3 + 93 w4 - 15 w5)
 *     y_{n+1} = y_n + a + k f(t_n + k/2, y_n + (k/2) f(t_n, y_n) + b)
 *  embedded solution: w5 (q-th order RK with 5 substeps).
 *
 *  Build:  gcc -O2 -shared -fPIC -o libdcode.so dcode.c -lm
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define MAXD 8
#define MAXS 7
static long nfe_counter = 0;
long get_nfe(void) { return nfe_counter; }
void reset_nfe(void) { nfe_counter = 0; }

/* ------------------------------------------------------------ problems */
int prob_dim(int prob) {
    switch (prob) {
    case 0: return 1;  /* Prothero-Robinson          */
    case 1: return 1;  /* Bernoulli, stiff           */
    case 2: return 6;  /* B5 type, complex eigenvalues */
    case 3: return 2;  /* Kaps                       */
    case 4: return 2;  /* van der Pol                */
    case 5: return 3;  /* Robertson                  */
    case 6: return 3;  /* Oregonator                 */
    case 7: return 2;  /* harmonic oscillator        */
    }
    return 0;
}

static void rhs(int prob, double t, const double *y, double *f, const double *p) {
    nfe_counter++;
    switch (prob) {
    case 0: f[0] = p[0] * (y[0] - sin(t)) + cos(t); break;
    case 1: {
        double y2 = y[0] * y[0], y4 = y2 * y2, y5 = y4 * y[0], y10 = y5 * y5, y20 = y10 * y10;
        f[0] = p[0] * y[0] + p[1] * y20; break; }
    case 2: {
        double al = p[0];
        f[0] = -10.0 * y[0] + al * y[1];
        f[1] = -al * y[0] - 10.0 * y[1];
        f[2] = -4.0 * y[2]; f[3] = -1.0 * y[3]; f[4] = -0.5 * y[4]; f[5] = -0.1 * y[5];
        break; }
    case 3: {
        double e = p[0];
        f[0] = -(1.0 / e + 2.0) * y[0] + y[1] * y[1] / e;
        f[1] = y[0] - y[1] - y[1] * y[1];
        break; }
    case 4: f[0] = y[1]; f[1] = p[0] * (1.0 - y[0] * y[0]) * y[1] - y[0]; break;
    case 5:
        f[0] = -0.04 * y[0] + 1.0e4 * y[1] * y[2];
        f[1] = 0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1];
        f[2] = 3.0e7 * y[1] * y[1];
        break;
    case 6:
        f[0] = 77.27 * (y[1] + y[0] * (1.0 - 8.375e-6 * y[0] - y[1]));
        f[1] = (y[2] - (1.0 + y[0]) * y[1]) / 77.27;
        f[2] = 0.161 * (y[0] - y[2]);
        break;
    case 7: f[0] = y[1]; f[1] = -y[0]; break;
    }
}
void rhs_export(int prob, double t, const double *y, const double *p, double *f) { rhs(prob, t, y, f, p); }

/* Jacobian (only for problems used with BDF6) */
static int jac(int prob, double t, const double *y, double *J, const double *p) {
    switch (prob) {
    case 0: J[0] = p[0]; return 1;
    case 1: {
        double y2 = y[0] * y[0], y4 = y2 * y2, y8 = y4 * y4, y16 = y8 * y8, y19 = y16 * y2 * y[0];
        J[0] = p[0] + 20.0 * p[1] * y19; return 1; }
    case 2: {
        memset(J, 0, 36 * sizeof(double));
        J[0] = -10; J[1] = p[0]; J[6] = -p[0]; J[7] = -10;
        J[14] = -4; J[21] = -1; J[28] = -0.5; J[35] = -0.1; return 1; }
    case 3: {
        double e = p[0];
        J[0] = -(1.0 / e + 2.0); J[1] = 2.0 * y[1] / e; J[2] = 1.0; J[3] = -1.0 - 2.0 * y[1]; return 1; }
    case 4: J[0] = 0; J[1] = 1; J[2] = -2.0 * p[0] * y[0] * y[1] - 1.0; J[3] = p[0] * (1.0 - y[0] * y[0]); return 1;
    case 5:
        J[0] = -0.04; J[1] = 1e4 * y[2]; J[2] = 1e4 * y[1];
        J[3] = 0.04; J[4] = -1e4 * y[2] - 6e7 * y[1]; J[5] = -1e4 * y[1];
        J[6] = 0; J[7] = 6e7 * y[1]; J[8] = 0; return 1;
    case 7: J[0] = 0; J[1] = 1; J[2] = -1; J[3] = 0; return 1;
    }
    return 0;
}

/* exact solutions (return 1 if available).  Initial data fixed by exact_y0(). */
void problem_y0(int prob, double *y0, const double *p) {
    switch (prob) {
    case 0: y0[0] = 1.0; break;
    case 1: y0[0] = 1.0; break;
    case 2: for (int i = 0; i < 6; i++) y0[i] = 1.0; break;
    case 3: y0[0] = 1.0; y0[1] = 1.0; break;
    case 4: y0[0] = 2.0; y0[1] = 0.0; break;
    case 5: y0[0] = 1.0; y0[1] = 0.0; y0[2] = 0.0; break;
    case 6: y0[0] = 1.0; y0[1] = 2.0; y0[2] = 3.0; break;
    case 7: y0[0] = 1.0; y0[1] = 0.0; break;
    }
}
int exact_sol(int prob, double t, double *y, const double *p) {
    switch (prob) {
    case 0: y[0] = sin(t) + exp(p[0] * t); return 1;
    case 1: {
        double a = p[0], b = p[1];
        double v = (1.0 + b / a) * exp(-19.0 * a * t) - b / a;   /* v = y^{-19} */
        y[0] = pow(v, -1.0 / 19.0); return 1; }
    case 2: {
        double al = p[0], e = exp(-10.0 * t), c = cos(al * t), s = sin(al * t);
        y[0] = e * (c + s); y[1] = e * (c - s);
        y[2] = exp(-4.0 * t); y[3] = exp(-t); y[4] = exp(-0.5 * t); y[5] = exp(-0.1 * t); return 1; }
    case 3: y[0] = exp(-2.0 * t); y[1] = exp(-t); return 1;
    case 7: y[0] = cos(t); y[1] = -sin(t); return 1;
    }
    return 0;
}

/* ---------------------------------------------------------- RK tableaux */
typedef struct { int s; double A[MAXS][MAXS]; double b[MAXS]; double c[MAXS]; } Tab;
static Tab T2 = {2, {{0}, {0.5}}, {0.0, 1.0}, {0.0, 0.5}};
static Tab T3 = {3, {{0}, {0.5}, {-1.0, 2.0}}, {1.0 / 6, 2.0 / 3, 1.0 / 6}, {0.0, 0.5, 1.0}};
static Tab T4 = {4, {{0}, {0.5}, {0.0, 0.5}, {0.0, 0.0, 1.0}}, {1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6}, {0.0, 0.5, 0.5, 1.0}};
static Tab T6 = {7,
    {{0}, {1. / 3}, {0, 2. / 3}, {1. / 12, 1. / 3, -1. / 12}, {-1. / 16, 9. / 8, -3. / 16, -3. / 8},
     {0, 9. / 8, -3. / 8, -3. / 4, 1. / 2}, {9. / 44, -9. / 11, 63. / 44, 18. / 11, 0, -16. / 11}},
    {11. / 120, 0, 27. / 40, 27. / 40, -4. / 15, -4. / 15, 11. / 120},
    {0, 1. / 3, 2. / 3, 1. / 3, 1. / 2, 1. / 2, 1.}};
static Tab *get_tab(int q) { return q == 2 ? &T2 : q == 3 ? &T3 : q == 4 ? &T4 : &T6; }

/* one explicit RK step; k1in (optional) = f(t,y) already available */
static void rk_step(int q, int prob, double t, const double *y, double h, const double *p, double *yn, const double *k1in) {
    Tab *T = get_tab(q);
    int d = prob_dim(prob);
    double K[MAXS][MAXD], Y[MAXD];
    for (int s = 0; s < T->s; s++) {
        if (s == 0 && k1in) { for (int i = 0; i < d; i++) K[0][i] = k1in[i]; continue; }
        for (int i = 0; i < d; i++) {
            double acc = 0; for (int j = 0; j < s; j++) acc += T->A[s][j] * K[j][i];
            Y[i] = y[i] + h * acc;
        }
        rhs(prob, t + T->c[s] * h, Y, K[s], p);
    }
    for (int i = 0; i < d; i++) {
        double acc = 0; for (int s = 0; s < T->s; s++) acc += T->b[s] * K[s][i];
        yn[i] = y[i] + h * acc;
    }
}

/* ------------------------------------------------------------ DC step */
static const double CA[6] = {-3.0 * 125 / 384, -1.0 * 125 / 384, 18.0 * 125 / 384, -18.0 * 125 / 384, 1.0 * 125 / 384, 3.0 * 125 / 384};
static const double CB[6] = {145.0 * 25 / 768, -387.0 * 25 / 768, 402.0 * 25 / 768, -238.0 * 25 / 768, 93.0 * 25 / 768, -15.0 * 25 / 768};

/* est_mode 0: embedded = w5 (q-th order, 5 substeps); est_mode 1: embedded = Richardson extrapolation of w5 and one RK_q step of size k */
static void dc_core(int prob, int q, double t, const double *y, double k, const double *p, int use_a, int use_b, int est_mode,
                    double *ynew, double *emb) {
    int d = prob_dim(prob);
    double w[6][MAXD], f0[MAXD], a[MAXD], b[MAXD], Z[MAXD], fz[MAXD];
    double h = k / 5.0;
    for (int i = 0; i < d; i++) { w[0][i] = y[i]; Z[i] = 0.0; }
    rhs(prob, t, y, f0, p);
    for (int s = 0; s < 5; s++) rk_step(q, prob, t + s * h, w[s], h, p, w[s + 1], s == 0 ? f0 : NULL);
    for (int i = 0; i < d; i++) {
        double sa = 0, sb = 0;
        for (int s = 0; s < 6; s++) { sa += CA[s] * w[s][i]; sb += CB[s] * w[s][i]; }
        a[i] = use_a ? sa : 0.0; b[i] = use_b ? sb : 0.0;
        Z[i] = y[i] + 0.5 * k * f0[i] + b[i];
    }
    rhs(prob, t + 0.5 * k, Z, fz, p);
    for (int i = 0; i < d; i++) ynew[i] = y[i] + a[i] + k * fz[i];
    if (emb) {
        if (est_mode == 0) { for (int i = 0; i < d; i++) emb[i] = w[5][i]; }
        else {
            double wb[MAXD], fac = pow(5.0, (double)q);
            rk_step(q, prob, t, y, k, p, wb, f0);
            for (int i = 0; i < d; i++) emb[i] = (fac * w[5][i] - wb[i]) / (fac - 1.0);
        }
    }
}
void dc_step(int prob, int q, double t, const double *y, double k, const double *p, int use_a, int use_b, double *ynew, double *w5out) {
    dc_core(prob, q, t, y, k, p, use_a, use_b, 0, ynew, w5out);
}
void dc_step_est(int prob, int q, double t, const double *y, double k, const double *p, int est_mode, double *ynew, double *emb) {
    dc_core(prob, q, t, y, k, p, 1, 1, est_mode, ynew, emb);
}

/* ------------------------------------------------------ fixed-step driver
 *  meth: 0 = plain RK (tableau q in {2,3,4,6});  1 = DC(q)
 *  returns 0 ok, 1 blow-up
 */
int integrate_fixed(int prob, int meth, int q, int use_a, int use_b, double t0, double T, long N,
                    const double *y0, const double *p, double *yend, double *errmax, double *errfinal, long errevery, long *nfe) {
    int d = prob_dim(prob);
    double y[MAXD], yn[MAXD], ye[MAXD];
    double k = (T - t0) / (double)N, t = t0, emax = 0.0;
    int have_exact = exact_sol(prob, t0, ye, p);
    for (int i = 0; i < d; i++) y[i] = y0[i];
    nfe_counter = 0;
    int blown = 0;
    for (long n = 0; n < N; n++) {
        if (meth == 0) rk_step(q, prob, t, y, k, p, yn, NULL);
        else dc_step(prob, q, t, y, k, p, use_a, use_b, yn, NULL);
        t = t0 + (double)(n + 1) * k;
        for (int i = 0; i < d; i++) y[i] = yn[i];
        for (int i = 0; i < d; i++) if (!(fabs(y[i]) < 1e60)) blown = 1;
        if (blown) break;
        if (have_exact && ((n + 1) % errevery == 0 || n + 1 == N)) {
            exact_sol(prob, t, ye, p);
            for (int i = 0; i < d; i++) { double e = fabs(y[i] - ye[i]); if (e > emax) emax = e; }
        }
    }
    if (nfe) *nfe = nfe_counter;
    for (int i = 0; i < d; i++) yend[i] = y[i];
    if (have_exact && !blown) {
        exact_sol(prob, T, ye, p); double e = 0;
        for (int i = 0; i < d; i++) { double ee = fabs(y[i] - ye[i]); if (ee > e) e = ee; }
        *errfinal = e; *errmax = emax;
    } else { *errfinal = NAN; *errmax = blown ? INFINITY : NAN; }
    return blown;
}

/* ------------------------------------------------------ adaptive driver */
static double scaled_err(int d, const double *y, const double *yn, const double *w5, double rtol, double atol) {
    double m = 0.0;
    for (int i = 0; i < d; i++) {
        double sc = atol + rtol * fmax(fabs(y[i]), fabs(yn[i]));
        double e = fabs(yn[i] - w5[i]) / sc;
        if (!(e == e)) return 1e300;
        if (e > m) m = e;
    }
    return m;
}

/* returns 0 ok, 1 maxsteps exceeded, 2 step underflow / nonfinite.
 * history (optional): every `stride`-th attempted step is stored: t, signed k (negative = rejected), scaled error, y(before step).
 * emax_out (optional): max-norm error against the exact solution over accepted steps (NaN if no exact solution). */
int integrate_adapt(int prob, int q, double t0, double T, const double *y0, const double *p,
                    double rtol, double atol, double kinit, double kmax, double theta, double gmin, double gmax,
                    long maxsteps, double *yend, long *nfe, long *nacc, long *nrej,
                    double *ht, double *hk, double *herr, double *hy, long histcap, long stride, int use_a, int use_b, int est_mode, double *emax_out) {
    int d = prob_dim(prob);
    double y[MAXD], yn[MAXD], w5[MAXD], f0[MAXD], ye[MAXD], t = t0;
    for (int i = 0; i < d; i++) y[i] = y0[i];
    nfe_counter = 0;
    long acc = 0, rej = 0, steps = 0, stored = 0, att = 0; int lastrej = 0, status = 0;
    int have_exact = exact_sol(prob, t0, ye, p); double emax = 0.0;
    double k = kinit;
    if (k <= 0) { /* Hairer-Norsett-Wanner starting step */
        rhs(prob, t0, y, f0, p);
        double d0 = 0, d1 = 0;
        for (int i = 0; i < d; i++) { double sc = atol + rtol * fabs(y[i]); d0 = fmax(d0, fabs(y[i]) / sc); d1 = fmax(d1, fabs(f0[i]) / sc); }
        k = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
        if (k > kmax) k = kmax;
    }
    double expo = -1.0 / (double)(q + 1 + (est_mode == 1 ? 1 : 0));
    while (t < T) {
        if (steps++ >= maxsteps) { status = 1; break; }
        if (t + k > T) k = T - t;
        if (k < 1e-14 * fmax(1.0, fabs(t))) { status = 2; break; }
        dc_core(prob, q, t, y, k, p, use_a, use_b, est_mode, yn, w5);
        double err = scaled_err(d, y, yn, w5, rtol, atol);
        double fac = (err <= 0.0) ? gmax : theta * pow(err, expo);
        if (fac > gmax) fac = gmax;
        if (fac < gmin) fac = gmin;
        if (ht && att % stride == 0 && stored < histcap) {
            ht[stored] = t; hk[stored] = (err <= 1.0) ? k : -k; herr[stored] = err;
            if (hy) for (int i = 0; i < d; i++) hy[stored * d + i] = y[i];
            stored++;
        }
        att++;
        if (err <= 1.0) {
            t += k; for (int i = 0; i < d; i++) y[i] = yn[i]; acc++;
            if (have_exact) { exact_sol(prob, t, ye, p); for (int i = 0; i < d; i++) emax = fmax(emax, fabs(y[i] - ye[i])); }
            if (lastrej && fac > 1.0) fac = 1.0;
            lastrej = 0;
            k *= fac;
            if (k > kmax) k = kmax;
        } else {
            rej++; lastrej = 1;
            if (fac > 1.0) fac = 1.0;
            k *= fac;
        }
        for (int i = 0; i < d; i++) if (!(fabs(y[i]) < 1e60)) { status = 2; break; }
        if (status) break;
    }
    for (int i = 0; i < d; i++) yend[i] = y[i];
    *nfe = nfe_counter; *nacc = acc; *nrej = rej;
    if (emax_out) *emax_out = have_exact ? emax : NAN;
    return status;
}

/* ------------------------------------------------------------ BDF6 */
static int solve_lin(int d, double *A, double *b) { /* Gaussian elimination, A row-major, overwritten */
    for (int c = 0; c < d; c++) {
        int piv = c; double mx = fabs(A[c * d + c]);
        for (int r = c + 1; r < d; r++) if (fabs(A[r * d + c]) > mx) { mx = fabs(A[r * d + c]); piv = r; }
        if (mx == 0.0) return 1;
        if (piv != c) { for (int j = 0; j < d; j++) { double tmp = A[c * d + j]; A[c * d + j] = A[piv * d + j]; A[piv * d + j] = tmp; }
                        double tb = b[c]; b[c] = b[piv]; b[piv] = tb; }
        for (int r = c + 1; r < d; r++) {
            double m = A[r * d + c] / A[c * d + c];
            for (int j = c; j < d; j++) A[r * d + j] -= m * A[c * d + j];
            b[r] -= m * b[c];
        }
    }
    for (int r = d - 1; r >= 0; r--) {
        double s = b[r]; for (int j = r + 1; j < d; j++) s -= A[r * d + j] * b[j];
        b[r] = s / A[r * d + r];
    }
    return 0;
}

/* fixed-step BDF6, starting values taken from the exact solution (problems 0-3) */
int integrate_bdf6(int prob, double t0, double T, long N, const double *p,
                   double *yend, double *errmax, double *errfinal, long errevery, long *nfe, long *newton_fail) {
    int d = prob_dim(prob);
    static const double al[7] = {1.0 / 6, -6.0 / 5, 15.0 / 4, -20.0 / 3, 15.0 / 2, -6.0, 49.0 / 20}; /* y_n .. y_{n+6} */
    double k = (T - t0) / (double)N;
    double (*Y)[MAXD] = malloc(sizeof(double) * MAXD * 7);
    double ye[MAXD], J[MAXD * MAXD], Mx[MAXD * MAXD], g[MAXD], f[MAXD], Yc[MAXD];
    nfe_counter = 0; long nf = 0; double emax = 0.0; int blown = 0;
    for (int s = 0; s < 6; s++) { exact_sol(prob, t0 + s * k, ye, p); for (int i = 0; i < d; i++) Y[s][i] = ye[i]; }
    for (long n = 0; n + 6 <= N; n++) {
        double tn6 = t0 + (double)(n + 6) * k;
        for (int i = 0; i < d; i++) Yc[i] = Y[5][i];
        int ok = 0;
        for (int it = 0; it < 30; it++) {
            rhs(prob, tn6, Yc, f, p);
            for (int i = 0; i < d; i++) {
                double s = al[6] * Yc[i]; for (int j = 0; j < 6; j++) s += al[j] * Y[j][i];
                g[i] = s - k * f[i];
            }
            jac(prob, tn6, Yc, J, p);
            for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) Mx[i * d + j] = (i == j ? al[6] : 0.0) - k * J[i * d + j];
            if (solve_lin(d, Mx, g)) break;
            double nrm = 0, ny = 0;
            for (int i = 0; i < d; i++) { Yc[i] -= g[i]; nrm = fmax(nrm, fabs(g[i])); ny = fmax(ny, fabs(Yc[i])); }
            if (!(nrm == nrm) || ny > 1e60) break;
            if (nrm <= 1e-14 * (1.0 + ny)) { ok = 1; break; }
        }
        if (!ok) { (*newton_fail)++; }
        for (int i = 0; i < d; i++) if (!(fabs(Yc[i]) < 1e60)) blown = 1;
        if (blown) break;
        for (int s = 0; s < 5; s++) for (int i = 0; i < d; i++) Y[s][i] = Y[s + 1][i];
        for (int i = 0; i < d; i++) Y[5][i] = Yc[i];
        if (((n + 6) % errevery == 0) || n + 6 == N) {
            exact_sol(prob, tn6, ye, p);
            for (int i = 0; i < d; i++) emax = fmax(emax, fabs(Y[5][i] - ye[i]));
        }
    }
    nf = nfe_counter;
    for (int i = 0; i < d; i++) yend[i] = Y[5][i];
    exact_sol(prob, T, ye, p);
    double e = 0; for (int i = 0; i < d; i++) e = fmax(e, fabs(Y[5][i] - ye[i]));
    *errfinal = blown ? INFINITY : e; *errmax = blown ? INFINITY : emax;
    *nfe = nf; free(Y);
    return blown;
}

/* ------------------------------------------------------------ Gragg extrapolated midpoint (GBS), order 2K
 * sequence n_j = 2j (j=1..K), Gragg smoothing, Aitken-Neville in h^2.
 * cost per step: 1 + sum n_j evaluations (f0 shared).  estimate: |T_KK - T_K,K-1|. */
#define MAXK 6
static void gbs_step(int prob, int K, double t, const double *y, double H, const double *p, const double *f0, double *ynew, double *emb) {
    int d = prob_dim(prob); double T[MAXK][MAXK][MAXD];
    for (int j = 0; j < K; j++) {
        int n = 2 * (j + 1); double h = H / n, ym[MAXD], yp[MAXD], yc[MAXD], f[MAXD];
        for (int i = 0; i < d; i++) { ym[i] = y[i]; yc[i] = y[i] + h * f0[i]; }
        for (int m = 1; m < n; m++) {
            rhs(prob, t + m * h, yc, f, p);
            for (int i = 0; i < d; i++) { yp[i] = ym[i] + 2 * h * f[i]; ym[i] = yc[i]; yc[i] = yp[i]; }
        }
        rhs(prob, t + H, yc, f, p);
        for (int i = 0; i < d; i++) T[j][0][i] = 0.5 * (yc[i] + ym[i] + h * f[i]);
        for (int l = 1; l <= j; l++) {
            double r = (double)(n) / (double)(2 * (j - l + 1)); double c = 1.0 / (r * r - 1.0);
            for (int i = 0; i < d; i++) T[j][l][i] = T[j][l-1][i] + c * (T[j][l-1][i] - T[j-1][l-1][i]);
        }
    }
    for (int i = 0; i < d; i++) { ynew[i] = T[K-1][K-1][i]; emb[i] = T[K-1][K-2][i]; }
}
void gbs_step_export(int prob, int K, double t, const double *y, double H, const double *p, double *ynew, double *emb) {
    int d = prob_dim(prob); double f0[MAXD]; nfe_counter = 0; rhs(prob, t, y, f0, p); gbs_step(prob, K, t, y, H, p, f0, ynew, emb);
}
int integrate_gbs(int prob, int K, double t0, double T, const double *y0, const double *p, double rtol, double atol,
                  double theta, double gmin, double gmax, long maxsteps, double *yend, long *nfe, long *nacc, long *nrej, double *emax_out) {
    int d = prob_dim(prob); double y[MAXD], yn[MAXD], em[MAXD], f0[MAXD], ye[MAXD], t = t0; double emax = 0.0; int have_exact = exact_sol(prob, t0, ye, p);
    for (int i = 0; i < d; i++) y[i] = y0[i];
    nfe_counter = 0; long acc = 0, rej = 0, steps = 0; int lastrej = 0, status = 0;
    rhs(prob, t0, y, f0, p);
    double d0 = 0, d1 = 0;
    for (int i = 0; i < d; i++) { double sc = atol + rtol * fabs(y[i]); d0 = fmax(d0, fabs(y[i]) / sc); d1 = fmax(d1, fabs(f0[i]) / sc); }
    double H = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    double expo = -1.0 / (double)(2 * K - 1);
    while (t < T) {
        if (steps++ >= maxsteps) { status = 1; break; }
        if (t + H > T) H = T - t;
        if (H < 1e-14 * fmax(1.0, fabs(t))) { status = 2; break; }
        gbs_step(prob, K, t, y, H, p, f0, yn, em);
        double err = scaled_err(d, y, yn, em, rtol, atol);
        double fac = (err <= 0.0) ? gmax : theta * pow(err, expo);
        if (fac > gmax) fac = gmax; if (fac < gmin) fac = gmin;
        if (err <= 1.0) {
            t += H; for (int i = 0; i < d; i++) y[i] = yn[i]; acc++;
            if (have_exact) { exact_sol(prob, t, ye, p); for (int i = 0; i < d; i++) emax = fmax(emax, fabs(y[i] - ye[i])); }
            rhs(prob, t, y, f0, p);
            if (lastrej && fac > 1.0) fac = 1.0; lastrej = 0; H *= fac;
        } else { rej++; lastrej = 1; if (fac > 1.0) fac = 1.0; H *= fac; }
        for (int i = 0; i < d; i++) if (!(fabs(y[i]) < 1e60)) { status = 2; break; }
        if (status) break;
    }
    for (int i = 0; i < d; i++) yend[i] = y[i];
    *nfe = nfe_counter; *nacc = acc; *nrej = rej; if (emax_out) *emax_out = have_exact ? emax : NAN; return status;
}
