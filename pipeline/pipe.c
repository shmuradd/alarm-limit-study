/* Isothermal gas flow in one pipe (mass + momentum with friction, inertia neglected: parabolic model used for slow pipeline transients).
   Unknown: pressure p at N+1 nodes. Mass:  (A dx / c2) dp/dt = m_in - m_out - leak,  c2 = Z R T.
   Momentum: m |m| = (A^2 D / (lambda c2)) * (p_i^2 - p_{i+1}^2) / dx.   Fully implicit, Newton, tridiagonal.
   Inlet: pressure given. Outlet: mass flow given (customer demand). Leak: choked orifice, m = Cd a p sqrt(k/c2)*(2/(k+1))^((k+1)/(2(k-1))). */
#include <math.h>
#include <string.h>
#define NM 512
int simulate(int N, double dx, double A, double D, const double *lam, double c2, double kap, double Cd, double dt, long nt,
             const double *pin, const double *mout, const double *leak_area, int leak_node, double *p, int ns, const int *snode, double *out, double *mflow)
{ double pn[NM], g[NM], dgl[NM], dgr[NM], a[NM], b[NM], c[NM], r[NM]; double cap = A * dx / c2;
  double ck = Cd * sqrt(kap / c2) * pow(2 / (kap + 1), (kap + 1) / (2 * (kap - 1)));
  for (long t = 0; t < nt; t++) { memcpy(pn, p, sizeof(double) * (N + 1)); p[0] = pin[t]; int it;
    for (it = 0; it < 60; it++) {
      for (int i = 0; i < N; i++) { double G = A * A * D / (lam[i] * c2 * dx), d = G * (p[i] * p[i] - p[i + 1] * p[i + 1]), e = 1e-6;
        double s = sqrt(fabs(d) + e), dm = 0.5 * (fabs(d) + 2 * e) / (s * s * s); g[i] = d / s; dgl[i] = dm * G * 2 * p[i]; dgr[i] = -dm * G * 2 * p[i + 1]; }
      double err = 0;
      for (int i = 1; i <= N; i++) { double w = (i == N) ? 0.5 : 1.0, q = (i == N) ? mout[t] : g[i], lk = (i == leak_node) ? ck * leak_area[t] : 0;
        r[i] = -(w * cap * (p[i] - pn[i]) / dt - g[i - 1] + q + lk * p[i]);
        a[i] = -dgl[i - 1]; b[i] = w * cap / dt - dgr[i - 1] + lk + (i < N ? dgl[i] : 0); c[i] = (i < N) ? dgr[i] : 0; }
      for (int i = 2; i <= N; i++) { double f = a[i] / b[i - 1]; b[i] -= f * c[i - 1]; r[i] -= f * r[i - 1]; }
      r[N] /= b[N]; for (int i = N - 1; i >= 1; i--) r[i] = (r[i] - c[i] * r[i + 1]) / b[i];
      for (int i = 1; i <= N; i++) { p[i] += r[i]; if (fabs(r[i]) > err) err = fabs(r[i]); }
      if (err < 1e-3) break; }
    if (it >= 60 || !(p[N] > 1e5)) return (int)(t + 1 < 2147483647 ? t + 1 : -1);
    if (out) for (int k = 0; k < ns; k++) out[t * ns + k] = p[snode[k]];
    if (mflow) { double G = A * A * D / (lam[0] * c2 * dx), d = G * (p[0] * p[0] - p[1] * p[1]); mflow[t] = d / sqrt(fabs(d) + 1e-6); } }
  return 0; }
