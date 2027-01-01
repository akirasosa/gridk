// The density-fitted Coulomb matrix on the GPU, by the method of src/coulomb.cc. Part of seminumerical.cu.
//
// density:   d_P = sum_ab (P|ab) D_ab. Each thread owns one fitting primitive and goes through a run of pairs.
// potential: J_ab = sum_P (ab|P) c_P. Each thread owns one primitive pair and goes through the fitting functions.
// Sums of single-precision terms are short, and their totals are added in double precision.
namespace {
BOTH constexpr int nherm(int L) { return (L + 1) * (L + 2) * (L + 3) / 6; }
template <class T> DEV void boys_j(int L, T p, T q, T r2, T *B) {
  const T s = T(1) / (p + q), a = p * q * s;
  boys_scaled<T>(L, a * r2, T(sqrt(s) / p), T(-2) * a, B);
}
#include "kernels_j_gpu.inc"

struct JPrim { double P[3], PA[3], PB[3], p, pref, amp, alpha; int pair; };
struct JPair { int oa, ob, off, K; double factor; int sa, sb; };
struct JAux { double Q[3], q; };
constexpr int RUN = 256, SUM = 32;  // pairs of one run, and single-precision terms of one sum

#ifdef __CUDACC__
template <class F> __global__ void over(F f, long long n) { for (long long i = (long long)blockIdx.x * BLK + threadIdx.x; i < n; i += (long long)gridDim.x * BLK) f(i); }
template <class F> void each(F f, long long n) { if (n && !failed) { over<<<int(std::min<long long>((n + BLK - 1) / BLK, 1 << 20)), BLK>>>(f, n); CHECK(cudaGetLastError()); } }
DEV void add(double *p, double x) { atomicAdd(p, x); }
#else
template <class F> void each(F f, long long n) {
#pragma omp parallel for schedule(dynamic, 64)
  for (long long i = 0; i < n; i++) f(i);
}
DEV void add(double *p, double x) {
#pragma omp atomic
  *p += x;
}
#endif

DEV int hermite(int x, int y, int z) {  // place in the order of comps() of tools/gen.py, degree by degree
  const int n = x + y + z, r = y + z;
  return n * (n + 1) * (n + 2) / 6 + r * (r + 1) / 2 + z;
}
template <int LA, int LB> struct Expansion {
  double e[3][LA + 1][LB + 1][LA + LB + 1];
  DEV Expansion(const JPrim &u) {
    const double h = .5 / u.p;
    for (int d = 0; d < 3; d++) for (int i = 0; i <= LA; i++) for (int j = 0; j <= LB; j++) {
      double *g = e[d][i][j];
      for (int t = 0; t <= LA + LB; t++) g[t] = 0;
      if (i + j == 0) { g[0] = 1; continue; }
      const double *f = j ? e[d][i][j - 1] : e[d][i - 1][0]; const double x = j ? u.PB[d] : u.PA[d]; const int n = i + j;
      for (int t = 0; t <= n; t++) g[t] = (t ? h * f[t - 1] : 0) + x * f[t] + (t < n ? (t + 1) * f[t + 1] : 0);
    }
  }
  template <class G> DEV void terms(G g) const {
    for (int ax = LA, a = 0; ax >= 0; ax--) for (int ay = LA - ax; ay >= 0; ay--, a++) for (int bx = LB, b = 0; bx >= 0; bx--) for (int by = LB - bx; by >= 0; by--, b++) {
      const int az = LA - ax - ay, bz = LB - bx - by;
      for (int i = 0; i <= ax + bx; i++) for (int j = 0; j <= ay + by; j++) {
        const double xy = e[0][ax][bx][i] * e[1][ay][by][j];
        for (int k = 0; k <= az + bz; k++) g(a, b, hermite(i, j, k), xy * e[2][az][bz][k]);
      }
    }
  }
};
// Hermite density of one primitive pair, and a bound on what it does to d.
template <int LA, int LB> struct Spread {
  const JPair *pair; const JPrim *prim; const double *D; int nc; double *H; double *bound;
  DEV void operator()(long long i) const {
    constexpr int NH = nherm(LA + LB); const JPrim &u = prim[i]; const JPair &s = pair[u.pair]; double h[NH], m = 0;
    const double *d = D + size_t(s.oa) * nc + s.ob;
    for (int a = 0; a < ncart(LA); a++) for (int b = 0; b < ncart(LB); b++) m = fmax(m, fabs(d[size_t(a) * nc + b]));
    bound[i] = m * u.amp;
    for (int t = 0; t < NH; t++) h[t] = 0;
    const Expansion<LA, LB> E(u);
    E.terms([&](int a, int b, int t, double e) { h[t] += e * d[size_t(a) * nc + b]; });
    for (int t = 0; t < NH; t++) H[i * NH + t] = h[t] * s.factor * u.pref;
  }
};
template <int LA, int LB> struct Gather {
  const JPair *pair; const JPrim *prim; const double *V; double *J; int nc;
  DEV void operator()(long long i) const {
    constexpr int NH = nherm(LA + LB), NB = ncart(LB); const JPair &s = pair[i]; double v[ncart(LA) * NB];
    for (double &x : v) x = 0;
    for (int k = s.off; k < s.off + s.K; k++) {
      const Expansion<LA, LB> E(prim[k]); const double *h = V + size_t(k) * NH, f = prim[k].pref;
      E.terms([&](int a, int b, int t, double e) { v[a * NB + b] += e * f * h[t]; });
    }
    for (int a = 0; a < ncart(LA); a++) for (int b = 0; b < NB; b++)
      J[size_t(s.oa + a) * nc + s.ob + b] = J[size_t(s.ob + b) * nc + s.oa + a] = v[a * NB + b];
  }
};
// Derivatives by the two centres of a pair, from the Hermite potential of one degree more.
template <int LA, int LB> struct Pull {
  const int *list; const JPair *pair; const JPrim *prim; const double *D, *V; double *fo; int nc;
  DEV void operator()(long long i) const {
    const JPrim &u = prim[list[i]]; const JPair &s = pair[u.pair]; const double *v = V + size_t(list[i]) * nherm(LA + LB + 1);
    const Expansion<LA + 1, LB> E(u); const double f = s.factor * u.pref; double fa[3] = {0, 0, 0}, fp[3] = {0, 0, 0};
    for (int ax = LA, a = 0; ax >= 0; ax--) for (int ay = LA - ax; ay >= 0; ay--, a++) for (int bx = LB, b = 0; bx >= 0; bx--) for (int by = LB - bx; by >= 0; by--, b++) {
      const int p[3] = {ax, ay, LA - ax - ay}, q[3] = {bx, by, LB - bx - by}; const double d = f * D[size_t(s.oa + a) * nc + s.ob + b];
      // sum over t of the coefficients of x^p (x-A) times x^q (x-B), times the potential of degree t + e
      auto sum = [&](int p0, int p1, int p2, int e0, int e1, int e2) {
        double r = 0;
        for (int j = 0; j <= p0 + q[0]; j++) for (int k = 0; k <= p1 + q[1]; k++) {
          const double xy = E.e[0][p0][q[0]][j] * E.e[1][p1][q[1]][k];
          for (int l = 0; l <= p2 + q[2]; l++) r += xy * E.e[2][p2][q[2]][l] * v[hermite(j + e0, k + e1, l + e2)];
        }
        return r;
      };
      for (int x = 0; x < 3; x++) {
        const int ex = x == 0, ey = x == 1, ez = x == 2;
        fp[x] += d * sum(p[0], p[1], p[2], ex, ey, ez);
        fa[x] += d * 2 * u.alpha * sum(p[0] + ex, p[1] + ey, p[2] + ez, 0, 0, 0);
        if (p[x]) fa[x] -= d * p[x] * sum(p[0] - ex, p[1] - ey, p[2] - ez, 0, 0, 0);
      }
    }
    for (int x = 0; x < 3; x++) { add(fo + 3 * s.sa + x, fa[x]); add(fo + 3 * s.sb + x, fp[x] - fa[x]); }
  }
};
template <int L, int A, class T> struct Density {
  const int *list; const JPrim *prim; const double *H; const JAux *aux; int n, naux; double *d;
  DEV void operator()(long long i) const {  // threads of a CUDA block: one run of pairs, neighbouring fitting functions
    constexpr int NH = nherm(L), NA = ncart(A); const int wide = (naux + BLK - 1) / BLK * BLK, m = int(i % wide), r = int(i / wide) * RUN;
    if (m >= naux) return;
    const JAux &Q = aux[m]; double sum[NA]; const int end = r + RUN < n ? r + RUN : n;
    for (double &x : sum) x = 0;
    for (int k0 = r; k0 < end; k0 += SUM) {
      T s[NA]; for (T &x : s) x = 0;
      for (int k = k0; k < k0 + SUM && k < end; k++) {
        const JPrim &u = prim[list[k]]; const double *g = H + size_t(list[k]) * NH; T h[NH];
#pragma unroll
        for (int t = 0; t < NH; t++) h[t] = T(g[t]);
        jd<L, A, T>(T(u.P[0] - Q.Q[0]), T(u.P[1] - Q.Q[1]), T(u.P[2] - Q.Q[2]), T(u.p), T(Q.q), h, s);
      }
      for (int c = 0; c < NA; c++) sum[c] += double(s[c]);
    }
    for (int c = 0; c < NA; c++) add(d + size_t(m) * NA + c, sum[c]);
  }
};
template <int L, int A, class T> struct Potential {
  const int *list; const JPrim *prim; double *V; const JAux *aux; int naux; const double *c;
  DEV void operator()(long long i) const {
    constexpr int NH = nherm(L), NA = ncart(A); const JPrim &u = prim[list[i]]; double *out = V + size_t(list[i]) * NH;
    for (int m0 = 0; m0 < naux; m0 += SUM) {
      T v[NH]; for (T &x : v) x = 0;
      for (int m = m0; m < m0 + SUM && m < naux; m++) {
        const JAux &Q = aux[m]; T w[NA];
#pragma unroll
        for (int k = 0; k < NA; k++) w[k] = T(c[size_t(m) * NA + k]);
        jv<L, A, T>(T(u.P[0] - Q.Q[0]), T(u.P[1] - Q.Q[1]), T(u.P[2] - Q.Q[2]), T(u.p), T(Q.q), w, v);
      }
      for (int t = 0; t < NH; t++) out[t] += double(v[t]);
    }
  }
};

struct JContext {
  int nc, naux, nc2[NCLS]; JPair *pair[NCLS]; JPrim *prim[NCLS]; int np[NCLS], nprim[NCLS]; std::vector<double> amp[NCLS], slope[NCLS]; std::vector<char> large[2][NCLS];  // [forces]
  JAux *aux[JAUX + 1]; int na[JAUX + 1]; std::vector<double> w[JAUX + 1]; std::vector<int> loc[JAUX + 1], shell[JAUX + 1];
};
template <int LA, int LB, class T> void attract(const JContext &c, int k, const int *list, int n, double *H, double *const *d, double *const *cp, double *V) {
  auto one = [&](auto I) {
    constexpr int A = decltype(I)::value;
    if (!c.na[A] || !n) return;
    if constexpr (LA > LMAX || LA + LB > 2 * LMAX) each(Potential<LA + LB, A, T>{list, c.prim[k], V, c.aux[A], c.na[A], cp[A]}, n);
    else if (V) each(Potential<LA + LB, A, T>{list, c.prim[k], V, c.aux[A], c.na[A], cp[A]}, n);
    else each(Density<LA + LB, A, T>{list, c.prim[k], H, c.aux[A], n, c.na[A], d[A]}, (long long)((n + RUN - 1) / RUN) * ((c.na[A] + BLK - 1) / BLK * BLK));
  };
  one(std::integral_constant<int, 0>()); one(std::integral_constant<int, 1>()); one(std::integral_constant<int, 2>());
  one(std::integral_constant<int, 3>()); one(std::integral_constant<int, 4>()); one(std::integral_constant<int, 5>());
}
// Primitives with a bound of at least split or too large for float, then those of at least thr.
int *sorted(const double *bound, const char *large, double scale, int n, double thr, double split, int &nd, int &ns) {
  std::vector<int> v, f;
  for (int i = 0; i < n; i++) { const double b = bound[i] * scale; if (b >= thr) (b >= split || large[i] ? v : f).push_back(i); }
  nd = int(v.size()); ns = int(f.size()); v.insert(v.end(), f.begin(), f.end());
  return up(v.data(), v.size());
}
template <int LA, int LB> void j_class(const JContext &c, int k, const double *D, double *const *d, double *const *cp, double cmax, double *J, double thr, double split, long long *count) {
  const int n = c.nprim[k]; int nd, ns;
  if (!n) return;
  double *H = take<double>(size_t(n) * nherm(LA + LB)); int *list;
  if (D) {
    double *bound = take<double>(n); std::vector<double> b(n);
    each(Spread<LA, LB>{c.pair[k], c.prim[k], D, c.nc, H, bound}, n); down(b.data(), bound, n); drop(bound);
    list = sorted(b.data(), c.large[0][k].data(), 1., n, thr, split, nd, ns);
    attract<LA, LB, double>(c, k, list, nd, H, d, nullptr, nullptr); attract<LA, LB, float>(c, k, list + nd, ns, H, d, nullptr, nullptr);
  } else {
    clear(H, size_t(n) * nherm(LA + LB)); list = sorted(c.amp[k].data(), c.large[0][k].data(), cmax, n, thr, split, nd, ns);
    attract<LA, LB, double>(c, k, list, nd, nullptr, nullptr, cp, H); attract<LA, LB, float>(c, k, list + nd, ns, nullptr, nullptr, cp, H);
    each(Gather<LA, LB>{c.pair[k], c.prim[k], H, J, c.nc}, c.np[k]);
  }
  count[0] += nd; count[1] += ns; drop(H); drop(list);
}
template <int LA, int LB> void j_force(const JContext &c, const double *D, double *const *d, double *const *cp, double *fo, double thr, double split, long long *count) {
  constexpr int k = LA * (LA + 1) / 2 + LB, L = LA + LB; const int n = c.nprim[k]; int nd, ns;
  if (!n) return;
  double *H = take<double>(size_t(n) * nherm(L)), *bound = take<double>(n); std::vector<double> b(n);
  each(Spread<LA, LB>{c.pair[k], c.prim[k], D, c.nc, H, bound}, n); down(b.data(), bound, n); drop(bound);
  for (int i = 0; i < n; i++) b[i] *= c.slope[k][i];
  int *list = sorted(b.data(), c.large[1][k].data(), 1., n, thr, split, nd, ns);
  auto pass = [&](auto zero, int *list, int n) {
    using T = decltype(zero);
    auto one = [&](auto I) {
      constexpr int A = decltype(I)::value;
      if (c.na[A] && n) each(Density<L, A + 1, T>{list, c.prim[k], H, c.aux[A], n, c.na[A], d[A]}, (long long)((n + RUN - 1) / RUN) * ((c.na[A] + BLK - 1) / BLK * BLK));
    };
    one(std::integral_constant<int, 0>()); one(std::integral_constant<int, 1>()); one(std::integral_constant<int, 2>());
    one(std::integral_constant<int, 3>()); one(std::integral_constant<int, 4>()); one(std::integral_constant<int, 5>());
  };
  pass(0., list, nd); pass(0.f, list + nd, ns); finish(); drop(H);
  double *V = take<double>(size_t(n) * nherm(L + 1)); clear(V, size_t(n) * nherm(L + 1));
  attract<LA + 1, LB, double>(c, k, list, nd, nullptr, nullptr, cp, V); attract<LA + 1, LB, float>(c, k, list + nd, ns, nullptr, nullptr, cp, V);
  each(Pull<LA, LB>{list, c.pair[k], c.prim[k], D, V, fo, c.nc}, nd + ns); finish();
  count[0] += nd; count[1] += ns; drop(V); drop(list);
}
void j_all(const JContext &c, const double *D, double *const *d, double *const *cp, double cmax, double *J, double thr, double split, long long *n) {
#define J_CLASS(LA, LB) j_class<LA, LB>(c, LA * (LA + 1) / 2 + LB, D, d, cp, cmax, J, thr, split, n);
  J_CLASS(0, 0) J_CLASS(1, 0) J_CLASS(1, 1) J_CLASS(2, 0) J_CLASS(2, 1) J_CLASS(2, 2) J_CLASS(3, 0) J_CLASS(3, 1) J_CLASS(3, 2) J_CLASS(3, 3)
}
}  // namespace

extern "C" {
// Arguments as for gridk_j_new.
void *gpu_j_create(int nc, int nsh, const int *l, const int *loc, const int *ptr, const double *ex, const double *co, const double *xyz,
                   int nax, const int *al, const int *aloc, const int *aptr, const double *aex, const double *aco, const double *axyz, double cutoff) {
  auto *c = new JContext; c->nc = nc; c->naux = 0; std::vector<JPair> pair[NCLS]; std::vector<JPrim> prim[NCLS];
  for (int i = 0; i < nsh; i++) for (int j = 0; j < nsh; j++) {
    if (l[i] < l[j] || (l[i] == l[j] && i < j)) continue;
    const int k = l[i] * (l[i] + 1) / 2 + l[j]; const double *A = xyz + 3 * i, *B = xyz + 3 * j; double r2 = 0;
    JPair s{loc[i], loc[j], int(prim[k].size()), 0, i == j ? 1. : 2., i, j};
    for (int d = 0; d < 3; d++) r2 += (A[d] - B[d]) * (A[d] - B[d]);
    for (int x = ptr[i]; x < ptr[i + 1]; x++) for (int y = ptr[j]; y < ptr[j + 1]; y++) {
      JPrim u; u.p = ex[x] + ex[y]; u.pref = std::exp(-ex[x] * ex[y] / u.p * r2) * co[x] * co[y]; u.alpha = ex[x]; u.pair = int(pair[k].size()); double da = 0, db = 0;
      for (int d = 0; d < 3; d++) {
        u.P[d] = (ex[x] * A[d] + ex[y] * B[d]) / u.p; u.PA[d] = u.P[d] - A[d]; u.PB[d] = u.P[d] - B[d]; da += u.PA[d] * u.PA[d]; db += u.PB[d] * u.PB[d];
      }
      const double w = std::sqrt((l[i] + l[j] + 1) / (2 * u.p));
      u.amp = 2 * M_PI / u.p * std::fabs(u.pref) * std::pow(std::sqrt(da) + w, l[i]) * std::pow(std::sqrt(db) + w, l[j]);
      if (u.amp >= cutoff) { prim[k].push_back(u); c->amp[k].push_back(u.amp); c->slope[k].push_back(std::max(1., std::sqrt(u.p))); }
    }
    s.K = int(prim[k].size()) - s.off;
    if (s.K) pair[k].push_back(s);
  }
  for (int k = 0; k < NCLS; k++) { c->np[k] = int(pair[k].size()); c->nprim[k] = int(prim[k].size()); c->pair[k] = up(pair[k].data(), pair[k].size()); c->prim[k] = up(prim[k].data(), prim[k].size()); }
  for (int k = 0; k <= JAUX; k++) {
    std::vector<JAux> a;
    for (int i = 0; i < nax; i++) if (al[i] == k) for (int x = aptr[i]; x < aptr[i + 1]; x++) {
      a.push_back({{axyz[3 * i], axyz[3 * i + 1], axyz[3 * i + 2]}, aex[x]}); c->loc[k].push_back(aloc[i]); c->shell[k].push_back(i);
      c->w[k].push_back(2 * std::pow(M_PI, 2.5) / aex[x] * aco[x] / std::pow(-2 * aex[x], k));
    }
    c->na[k] = int(a.size()); c->aux[k] = up(a.data(), a.size());
  }
  double qmax[JAUX + 1] = {0};
  for (int i = 0; i < nax; i++) for (int x = aptr[i]; x < aptr[i + 1] && al[i] <= JAUX; x++) qmax[al[i]] = std::max(qmax[al[i]], aex[x]);
  // The Boys functions carry a factor (2 p q / (p + q))^L, which can leave the range of float.
  for (int la = 0, k = 0; la <= LMAX; la++) for (int lb = 0; lb <= la; lb++, k++) for (const JPrim &u : prim[k]) {
    double m[2] = {0, 0};
    for (int gr = 0; gr < 2; gr++) for (int A = 0; A <= JAUX; A++) m[gr] = std::max(m[gr], (la + lb + A + gr) * std::log10(2 * u.p * qmax[A] / (u.p + qmax[A]) + 1));
    for (int gr = 0; gr < 2; gr++) c->large[gr][k].push_back(m[gr] > 30);
  }
  for (int i = 0; i < nax; i++) { c->naux = std::max(c->naux, aloc[i] + ncart(al[i])); if (al[i] > JAUX) { fprintf(stderr, "fitting function of degree %d\n", al[i]); failed = true; } }
  return c;
}
// d[P] = sum_ab (P|ab) D_ab. D in device memory, d in host memory, both Cartesian. count: primitive pairs [double, single].
void gpu_j_density(void *h, const double *D, double *out, double thr, double split, long long *count) {
  const JContext &c = *static_cast<JContext *>(h); double *d[JAUX + 1];
  for (int l = 0; l <= JAUX; l++) { const size_t n = size_t(c.na[l]) * ncart(l); d[l] = take<double>(n); clear(d[l], n); }
  j_all(c, D, d, nullptr, 0, nullptr, thr, split, count);
  std::fill(out, out + c.naux, 0.);
  for (int l = 0; l <= JAUX; l++) {
    std::vector<double> v(size_t(c.na[l]) * ncart(l)); down(v.data(), d[l], v.size()); drop(d[l]);
    for (int m = 0; m < c.na[l]; m++) for (int j = 0; j < ncart(l); j++) out[c.loc[l][m] + j] += c.w[l][m] * v[size_t(m) * ncart(l) + j];
  }
}
// J[ab] = sum_P (ab|P) c_P. cin in host memory, J in device memory, both Cartesian.
void gpu_j_potential(void *h, const double *cin, double *J, double thr, double split, long long *count) {
  const JContext &c = *static_cast<JContext *>(h); double *cp[JAUX + 1], most = 0;
  for (int l = 0; l <= JAUX; l++) {
    std::vector<double> v;
    for (int m = 0; m < c.na[l]; m++) for (int j = 0; j < ncart(l); j++) v.push_back(c.w[l][m] * cin[c.loc[l][m] + j]);
    cp[l] = up(v.data(), v.size());
  }
  for (int i = 0; i < c.naux; i++) most = std::max(most, std::fabs(cin[i]));
  clear(J, size_t(c.nc) * c.nc);
  j_all(c, nullptr, nullptr, cp, most, J, thr, split, count);
  for (double *p : cp) drop(p);
}
// Derivatives of sum_P c_P sum_ab (P|ab) D_ab for the centres of the orbital shells (fo) and of the fitting shells (fx).
void gpu_j_force(void *h, const double *D, const double *cin, int nsh, int nax, double *fo, double *fx, double thr, double split, long long *count) {
  const JContext &c = *static_cast<JContext *>(h); double *d[JAUX + 1], *cp[JAUX + 1], *dfo = take<double>(3 * size_t(nsh)); std::vector<double> w[JAUX + 1];
  clear(dfo, 3 * size_t(nsh)); std::fill(fx, fx + 3 * size_t(nax), 0.);
  for (int l = 0; l <= JAUX; l++) {
    const size_t n = size_t(c.na[l]) * ncart(l + 1); d[l] = take<double>(n); clear(d[l], n);
    for (int m = 0; m < c.na[l]; m++) for (int j = 0; j < ncart(l); j++) w[l].push_back(c.w[l][m] * cin[c.loc[l][m] + j]);
    cp[l] = up(w[l].data(), w[l].size());
  }
#define J_FORCE(LA, LB) j_force<LA, LB>(c, D, d, cp, dfo, thr, split, count);
  J_FORCE(0, 0) J_FORCE(1, 0) J_FORCE(1, 1) J_FORCE(2, 0) J_FORCE(2, 1) J_FORCE(2, 2) J_FORCE(3, 0) J_FORCE(3, 1) J_FORCE(3, 2) J_FORCE(3, 3)
  down(fo, dfo, 3 * size_t(nsh)); drop(dfo);
  for (int l = 0; l <= JAUX; l++) {
    const int nc = ncart(l), nu = ncart(l + 1); std::vector<double> v(size_t(c.na[l]) * nu); down(v.data(), d[l], v.size()); drop(d[l]); drop(cp[l]);
    for (int m = 0; m < c.na[l]; m++) for (int x = l, j = 0; x >= 0; x--) for (int y = l - x; y >= 0; y--, j++) {
      const int z = l - x - y, r = y + z; const double a = w[l][size_t(m) * nc + j], *u = &v[size_t(m) * nu]; double *f = fx + 3 * size_t(c.shell[l][m]);
      f[0] -= a * u[r * (r + 1) / 2 + z]; f[1] -= a * u[(r + 1) * (r + 2) / 2 + z]; f[2] -= a * u[(r + 1) * (r + 2) / 2 + z + 1];
    }
  }
}
// Most device memory that a call needs besides its arguments.
long long gpu_j_bytes(void *h) {
  const JContext &c = *static_cast<JContext *>(h); long long m = 0;
  for (int la = 0, k = 0; la <= LMAX; la++) for (int lb = 0; lb <= la; lb++, k++) m = std::max(m, (long long)c.nprim[k] * (nherm(la + lb + 1) * 8 + 12));
  return m;
}
void gpu_j_destroy(void *h) {
  auto *c = static_cast<JContext *>(h);
  for (int k = 0; k < NCLS; k++) { drop(c->pair[k]); drop(c->prim[k]); }
  for (JAux *p : c->aux) drop(p);
  delete c;
}
}
