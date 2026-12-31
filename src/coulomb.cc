// Density-fitted Coulomb matrix without stored three-centre integrals.
// d_P = sum_ab (P|ab) D_ab and J_ab = sum_P (ab|P) c_P, both through the Hermite Gaussians of each
// primitive pair, so that the cost per pair and fitting function does not depend on the number of ab.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <thread>
#include <vector>
#include "isa.h"
namespace {
int ncart(int l) { return (l + 1) * (l + 2) / 2; }
std::vector<std::array<int, 3>> cart(int l) {
  std::vector<std::array<int, 3>> v;
  for (int x = l; x >= 0; x--) for (int y = l - x; y >= 0; y--) v.push_back({x, y, l - x - y});
  return v;
}
constexpr int NH = (2 * LMAX + 1) * (2 * LMAX + 2) * (2 * LMAX + 3) / 6;  // Hermite functions of a (gg) pair
struct Prim { double P[3], PA[3], PB[3], p, pref, amp; };
struct Pair { int la, lb, oa, ob, off, K; double factor; };
struct Aux {  // fitting primitives of one degree
  int n = 0, ld = 0;
  std::vector<double> Q, w;  // [4][ld]; weight of each primitive
  std::vector<int> loc;      // first Cartesian function of the shell
};
struct Coulomb {
  std::vector<Pair> pair; std::vector<Prim> prims; Aux aux[LAUX + 1]; int naux = 0;
  int hermite[2 * LMAX + 1][2 * LMAX + 1][2 * LMAX + 1];
};
// E[i][j][t] for one direction
using Table = double[LMAX + 1][LMAX + 1][2 * LMAX + 2];
void expansion(int la, int lb, double pa, double pb, double p, Table E) {
  const double h = .5 / p;
  auto step = [&](const double *f, double x, int n, double *g) {
    for (int t = 0; t <= n + 1; t++) g[t] = (t ? h * f[t - 1] : 0) + (t <= n ? x * f[t] : 0) + (t < n ? (t + 1) * f[t + 1] : 0);
  };
  E[0][0][0] = 1;
  for (int i = 0; i <= la; i++) {
    if (i) step(E[i - 1][0], pa, i - 1, E[i][0]);
    for (int j = 1; j <= lb; j++) step(E[i][j - 1], pb, i + j - 1, E[i][j]);
  }
}
// Visit every Hermite term of every product a*b: f(a, b, hermite index, coefficient)
template <class F> void expand(const Coulomb &S, const Pair &s, const Prim &u, const std::array<int, 3> *ca, const std::array<int, 3> *cb, F f) {
  Table E[3];
  for (int d = 0; d < 3; d++) expansion(s.la, s.lb, u.PA[d], u.PB[d], u.p, E[d]);
  for (int a = 0; a < ncart(s.la); a++) for (int b = 0; b < ncart(s.lb); b++) {
    const double *x = E[0][ca[a][0]][cb[b][0]], *y = E[1][ca[a][1]][cb[b][1]], *z = E[2][ca[a][2]][cb[b][2]];
    for (int i = 0; i <= ca[a][0] + cb[b][0]; i++) for (int j = 0; j <= ca[a][1] + cb[b][1]; j++) {
      const double xy = x[i] * y[j]; const int *h = S.hermite[i][j];
      for (int k = 0; k <= ca[a][2] + cb[b][2]; k++) f(a, b, h[k], xy * z[k]);
    }
  }
}
void parallel(int nthread, int n, const std::function<void(int, std::atomic<int> &)> &f) {
  std::atomic<int> next{0}; std::vector<std::thread> pool;
  for (int t = 1; t < nthread; t++) pool.emplace_back([&, t] { f(t, next); });
  f(0, next);
  for (auto &t : pool) t.join();
}
}  // namespace

extern "C" {
int gridk_laux() { return LAUX; }
// Orbital shells as in gridk_pairs(), then the fitting shells in the same form.
void *gridk_j_new(int nsh, const int *l, const int *loc, const int *ptr, const double *ex, const double *co, const double *xyz,
                  int nax, const int *al, const int *aloc, const int *aptr, const double *aex, const double *aco, const double *axyz, double cutoff) {
  auto *S = new Coulomb;
  int n = 0;
  for (int k = 0; k <= 2 * LMAX; k++) for (auto &t : cart(k)) S->hermite[t[0]][t[1]][t[2]] = n++;
  for (int i = 0; i < nsh; i++) for (int j = 0; j <= i; j++) {
    const double *A = xyz + 3 * i, *B = xyz + 3 * j;
    Pair s{l[i], l[j], loc[i], loc[j], int(S->prims.size()), 0, i == j ? 1. : 2.};
    double r2 = 0;
    for (int d = 0; d < 3; d++) r2 += (A[d] - B[d]) * (A[d] - B[d]);
    for (int x = ptr[i]; x < ptr[i + 1]; x++) for (int y = ptr[j]; y < ptr[j + 1]; y++) {
      Prim u; u.p = ex[x] + ex[y]; u.pref = std::exp(-ex[x] * ex[y] / u.p * r2) * co[x] * co[y];
      double da = 0, db = 0;
      for (int d = 0; d < 3; d++) {
        u.P[d] = (ex[x] * A[d] + ex[y] * B[d]) / u.p; u.PA[d] = u.P[d] - A[d]; u.PB[d] = u.P[d] - B[d];
        da += u.PA[d] * u.PA[d]; db += u.PB[d] * u.PB[d];
      }
      const double w = std::sqrt((s.la + s.lb + 1) / (2 * u.p));
      u.amp = 2 * M_PI / u.p * std::fabs(u.pref) * std::pow(std::sqrt(da) + w, s.la) * std::pow(std::sqrt(db) + w, s.lb);
      if (u.amp >= cutoff) S->prims.push_back(u);
    }
    s.K = int(S->prims.size()) - s.off;
    if (s.K) S->pair.push_back(s);
  }
  // heavy pairs first, so that no thread is left with one at the end
  std::stable_sort(S->pair.begin(), S->pair.end(), [](const Pair &a, const Pair &b) { return a.la + a.lb > b.la + b.lb; });
  for (int k = 0; k <= LAUX; k++) {
    Aux &a = S->aux[k];
    for (int i = 0; i < nax; i++) if (al[i] == k) a.n += aptr[i + 1] - aptr[i];
    a.ld = (a.n + 7) / 8 * 8; a.Q.assign(4 * size_t(a.ld), 1.);
    for (int i = 0, m = 0; i < nax; i++) if (al[i] == k) for (int x = aptr[i]; x < aptr[i + 1]; x++, m++) {
      for (int d = 0; d < 3; d++) a.Q[d * a.ld + m] = axyz[3 * i + d];
      a.Q[3 * a.ld + m] = aex[x]; a.loc.push_back(aloc[i]);
      a.w.push_back(2 * std::pow(M_PI, 2.5) / aex[x] * aco[x] / std::pow(-2 * aex[x], k));
    }
  }
  for (int i = 0; i < nax; i++) S->naux = std::max(S->naux, aloc[i] + ncart(al[i]));
  return S;
}
void gridk_j_free(void *h) { delete static_cast<Coulomb *>(h); }

// out[P] = sum_ab (P|ab) D_ab; D symmetric, both Cartesian
void gridk_j_density(void *h, int nc, const double *D, double *out, double thr, int nthread) {
  const Coulomb &S = *static_cast<Coulomb *>(h); const auto &tab = (*current_isa().jtable)[0];
  std::vector<std::vector<double>> acc(nthread);
  parallel(nthread, int(S.pair.size()), [&](int me, std::atomic<int> &next) {
    std::vector<std::array<int, 3>> c[LMAX + 1];
    for (int k = 0; k <= LMAX; k++) c[k] = cart(k);
    size_t off[LAUX + 2] = {0};
    for (int k = 0; k <= LAUX; k++) off[k + 1] = off[k] + size_t(ncart(k)) * S.aux[k].ld;
    std::vector<double> d(off[LAUX + 1], 0.); double H[NH];
    for (int i; (i = next++) < int(S.pair.size());) {
      const Pair &s = S.pair[i]; const int L = s.la + s.lb, nh = (L + 1) * (L + 2) * (L + 3) / 6; double m = 0;
      for (int a = 0; a < ncart(s.la); a++) for (int b = 0; b < ncart(s.lb); b++) m = std::max(m, std::fabs(D[size_t(s.oa + a) * nc + s.ob + b]));
      for (int k = s.off; k < s.off + s.K; k++) {
        const Prim &u = S.prims[k];
        if (m * u.amp < thr) continue;
        std::fill(H, H + nh, 0.);
        const double f = s.factor * u.pref;
        expand(S, s, u, c[s.la].data(), c[s.lb].data(), [&](int a, int b, int t, double e) { H[t] += e * D[size_t(s.oa + a) * nc + s.ob + b]; });
        for (int t = 0; t < nh; t++) H[t] *= f;
        for (int l = 0; l <= LAUX; l++) if (S.aux[l].n) tab[L][l](S.aux[l].ld, u.p, u.P, S.aux[l].Q.data(), S.aux[l].ld, H, d.data() + off[l]);
      }
    }
    auto &o = acc[me]; o.assign(S.naux, 0.);
    for (int l = 0; l <= LAUX; l++) for (int j = 0; j < ncart(l); j++) for (int m = 0; m < S.aux[l].n; m++)
      o[S.aux[l].loc[m] + j] += S.aux[l].w[m] * d[off[l] + size_t(j) * S.aux[l].ld + m];
  });
  std::fill(out, out + S.naux, 0.);
  for (auto &o : acc) for (int i = 0; i < S.naux; i++) out[i] += o[i];
}

// J[ab] = sum_P (ab|P) c_P, full symmetric Cartesian matrix
void gridk_j_potential(void *h, int nc, const double *cin, double *J, double thr, int nthread) {
  const Coulomb &S = *static_cast<Coulomb *>(h); const auto &tab = (*current_isa().jtable)[1];
  std::vector<double> cp[LAUX + 1];
  for (int l = 0; l <= LAUX; l++) {
    const Aux &a = S.aux[l]; cp[l].assign(size_t(ncart(l)) * a.ld, 0.);
    for (int j = 0; j < ncart(l); j++) for (int m = 0; m < a.n; m++) cp[l][size_t(j) * a.ld + m] = a.w[m] * cin[a.loc[m] + j];
  }
  std::fill(J, J + size_t(nc) * nc, 0.);
  parallel(nthread, int(S.pair.size()), [&](int, std::atomic<int> &next) {
    std::vector<std::array<int, 3>> c[LMAX + 1];
    for (int k = 0; k <= LMAX; k++) c[k] = cart(k);
    double V[NH], v[(LMAX + 1) * (LMAX + 2) / 2][(LMAX + 1) * (LMAX + 2) / 2];
    for (int i; (i = next++) < int(S.pair.size());) {
      const Pair &s = S.pair[i]; const int L = s.la + s.lb, nh = (L + 1) * (L + 2) * (L + 3) / 6;
      for (auto &r : v) std::fill(std::begin(r), std::end(r), 0.);
      for (int k = s.off; k < s.off + s.K; k++) {
        const Prim &u = S.prims[k];
        if (u.amp < thr) continue;
        std::fill(V, V + nh, 0.);
        for (int l = 0; l <= LAUX; l++) if (S.aux[l].n) tab[L][l](S.aux[l].ld, u.p, u.P, S.aux[l].Q.data(), S.aux[l].ld, cp[l].data(), V);
        for (int t = 0; t < nh; t++) V[t] *= u.pref;
        expand(S, s, u, c[s.la].data(), c[s.lb].data(), [&](int a, int b, int t, double e) { v[a][b] += e * V[t]; });
      }
      for (int a = 0; a < ncart(s.la); a++) for (int b = 0; b < ncart(s.lb); b++)
        J[size_t(s.oa + a) * nc + s.ob + b] = J[size_t(s.ob + b) * nc + s.oa + a] = v[a][b];
    }
  });
}
}
