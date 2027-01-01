// Shell pairs, screening and threading. No external dependencies.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#include "pairs.h"
extern "C" {
#define DECL(isa) extern const ktab gridk_table_##isa[3]; extern const jtab *const gridk_jtable_##isa; \
  extern const gtab gridk_gtable_##isa[3]; extern const jgtab *const gridk_jgtable_##isa; \
  extern const ktab32 gridk_table32_##isa[3]; extern const gtab32 gridk_gtable32_##isa[3];
#define TABLES(isa) {#isa, gridk_table_##isa, gridk_jtable_##isa, gridk_gtable_##isa, gridk_jgtable_##isa, gridk_table32_##isa, gridk_gtable32_##isa}
#ifdef HAVE_avx512
DECL(avx512)
#endif
#ifdef HAVE_avx2
DECL(avx2)
#endif
DECL(generic)
}
namespace {
int ncart(int l) { return (l + 1) * (l + 2) / 2; }
std::vector<Isa> isas() {
  std::vector<Isa> v;
#if defined(__x86_64__)
  __builtin_cpu_init();
#ifdef HAVE_avx512
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
      __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512cd"))
    v.push_back(TABLES(avx512));
#endif
#ifdef HAVE_avx2
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi2"))
    v.push_back(TABLES(avx2));
#endif
#endif
  v.push_back(TABLES(generic));
  return v;
}
std::atomic<int> isa_index{0};
}  // namespace
Isa current_isa() { return isas()[isa_index]; }

extern "C" {
int gridk_lmax() { return LMAX; }
int gridk_blk() { return BLK; }
// Select an instruction set by name; null keeps the current one. Returns the name in use, or null if unavailable.
const char *gridk_isa(const char *name) {
  auto v = isas();
  if (!name) return v[isa_index].name;
  for (size_t i = 0; i < v.size(); i++) if (!std::strcmp(v[i].name, name)) { isa_index = int(i); return v[i].name; }
  return nullptr;
}

// Operator a/r + b erf(omega r)/r. Shell i has angular momentum l[i], Cartesian offset loc[i],
// primitives ptr[i]..ptr[i+1]-1 (coefficients include normalisation) and centre xyz[3i..].
void *gridk_pairs(int nsh, const int *l, const int *loc, const int *ptr, const double *ex, const double *co,
                  const double *xyz, double a, double b, double omega, double cutoff) {
  auto *S = new Pairs;
  S->op = b == 0 ? 0 : a == 0 ? 1 : 2; S->omega = omega; S->sr = b != 0 && a == -b;
  const auto &tab = current_isa().table[S->op];
  for (int i = 0; i < nsh; i++) for (int j = 0; j <= i; j++) {
    const int s = l[i] >= l[j] ? i : j, t = s == i ? j : i;
    const double *A = xyz + 3 * s, *B = xyz + 3 * t;
    Pair P{}; P.la = l[s]; P.lb = l[t]; P.oa = loc[s]; P.ob = loc[t]; P.same_shell = i == j; P.A_shell = s; P.B_shell = t; P.off = int(S->prims.size());
    double r2 = 0, cen[3] = {0, 0, 0};
    for (int d = 0; d < 3; d++) { P.AB[d] = A[d] - B[d]; r2 += P.AB[d] * P.AB[d]; }
    for (int x = ptr[s]; x < ptr[s + 1]; x++) for (int y = ptr[t]; y < ptr[t + 1]; y++) {
      const double p = ex[x] + ex[y], pf = 2 * M_PI / p * std::exp(-ex[x] * ex[y] / p * r2) * co[x] * co[y];
      prim u; double da = 0, db = 0;
      for (int d = 0; d < 3; d++) {
        u.P[d] = (ex[x] * A[d] + ex[y] * B[d]) / p; u.PA[d] = u.P[d] - A[d];
        da += u.PA[d] * u.PA[d]; db += (u.P[d] - B[d]) * (u.P[d] - B[d]);
      }
      const double w = std::sqrt((P.la + P.lb + 1) / (2 * p));
      const double amp = std::fabs(pf) * std::pow(std::sqrt(da) + w, P.la) * std::pow(std::sqrt(db) + w, P.lb) * (std::fabs(a) + (S->sr ? 0 : std::fabs(b)));
      if (amp < cutoff) continue;
      u.h = .5 / p; u.p = p; u.th2 = omega * omega / (omega * omega + p); u.pref = a * pf; u.plr = b * pf * std::sqrt(u.th2);
      S->prims.push_back(u); S->b2.push_back(2 * ex[y]); P.q += amp;
      P.dq += amp * (2 * ex[x] * (std::sqrt(da) + w) + P.la / (std::sqrt(da) + w) + 2 * ex[y] * (std::sqrt(db) + w) + P.lb / (std::sqrt(db) + w)); P.ext = std::max(P.ext, 3 / std::sqrt(p));
      for (int d = 0; d < 3; d++) cen[d] += amp * u.P[d];
    }
    P.K = int(S->prims.size()) - P.off;
    if (!P.K) continue;
    for (int d = 0; d < 3; d++) P.C[d] = cen[d] / P.q;
    P.same_centre = r2 < 1e-20;
    P.f = tab[P.la * (P.la + 1) / 2 + P.lb][P.K == 1][P.same_centre];
    S->pair.push_back(P);
  }
  return S;
}
void gridk_free(void *h) { delete static_cast<Pairs *>(h); }
long gridk_npair(void *h) { return long(static_cast<Pairs *>(h)->pair.size()); }

// G_a(g) = sum_b A_ab(g) F_b(g). R: [nblk][3][BLK]; F, G: [nblk][nc][BLK]. A pair is skipped in a block
// when (bound on A) * max|F| * wmax[block] < thr, and computed in single precision when that is < single.
// Returns the number of primitive pairs evaluated.
long gridk_apply(void *h, int nblk, int nc, const double *R, const double *F, double *G, const double *wmax, double thr, double single, int nthread) {
  const Pairs &S = *static_cast<Pairs *>(h); const auto &tab32 = current_isa().table32[S.op];
  std::atomic<int> next{0}; std::atomic<long> count{0};
  auto run = [&] {
    std::vector<double> fm(nc); alignas(64) double sink[(LMAX + 1) * (LMAX + 2) / 2 * BLK]; long n = 0;
    Single s(S, nc);
    for (int b; (b = next++) < nblk;) {
      const double *r = R + size_t(b) * 3 * BLK, *f = F + size_t(b) * nc * BLK; double *g = G + size_t(b) * nc * BLK;
      std::memset(g, 0, sizeof(double) * nc * BLK);
      double lo[3], hi[3];
      for (int d = 0; d < 3; d++) { lo[d] = *std::min_element(r + d * BLK, r + (d + 1) * BLK); hi[d] = *std::max_element(r + d * BLK, r + (d + 1) * BLK); }
      for (int c = 0; c < nc; c++) { double m = 0; for (int i = 0; i < BLK; i++) m = std::max(m, std::fabs(f[size_t(c) * BLK + i])); fm[c] = m; }
      s.start(r, f, lo, hi);
      for (const Pair &p : S.pair) {
        double m = 0, d2 = 0;
        for (int i = 0; i < ncart(p.la); i++) m = std::max(m, fm[p.oa + i]);
        for (int i = 0; i < ncart(p.lb); i++) m = std::max(m, fm[p.ob + i]);
        m *= p.q * wmax[b];
        if (m < thr) continue;
        for (int d = 0; d < 3; d++) { const double x = std::max(0., std::max(lo[d] - p.C[d], p.C[d] - hi[d])); d2 += x * x; }
        const double far = std::sqrt(d2) - p.ext;
        if (far > 1) m /= far;
        if (S.sr && far > 0) m *= std::erfc(S.omega * far);
        if (m < thr) continue;
        n += p.K;
        if (m < single) {
          s.load(p);
          tab32[p.la * (p.la + 1) / 2 + p.lb][p.K == 1][p.same_centre](s.R, p.K, s.prims.data(), s.AB, &s.F[size_t(p.oa) * BLK], &s.F[size_t(p.ob) * BLK],
              &s.G[size_t(p.oa) * BLK], p.same_shell ? s.sink : &s.G[size_t(p.ob) * BLK]);
          continue;
        }
        double *ga = g + size_t(p.oa) * BLK, *gb = g + size_t(p.ob) * BLK;
        p.f(r, p.K, S.prims.data() + p.off, p.AB, f + size_t(p.oa) * BLK, f + size_t(p.ob) * BLK, ga, p.same_shell ? sink : gb);
      }
      s.finish(g);
    }
    count += n;
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < std::min(nthread, nblk); t++) pool.emplace_back(run);
  run();
  for (auto &t : pool) t.join();
  return count;
}
}
