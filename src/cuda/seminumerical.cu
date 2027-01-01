// Integrals of the seminumerical exchange on an NVIDIA GPU, in double precision, in single precision, or in both.
//
// One CUDA block works on one block of 128 grid points and goes through all shell pairs of one kind, so no two CUDA
// blocks write to the same place. Each thread owns one grid point. The shells of a pair class are cut into small tiles
// whose F and G stay in shared memory. A tile sums G in the precision T of the integrals, and every total that leaves
// a tile is added in double precision.
//
// Pairs are split by a bound on what they add: [lo, hi) selects the pairs of one launch, so large ones can run in double
// and small ones in single precision. Compiled as C++ it runs on the CPU, to check values where there is no GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEV __device__ __forceinline__
#define BOTH __host__ __device__
#else
#include <cstdlib>
#define DEV inline
#define BOTH
#endif
#include "pairs.h"
#undef LMAX
#define LMAX 3
#define JAUX 5  // highest degree of a fitting function
#undef __AVX512F__  // the tables have another layout for AVX-512
#include "boys_tables.h"

namespace {
constexpr int NT = 144;       // intervals of 1/4 below t = 36
template <class T> constexpr int DEG = sizeof(T) == 8 ? 8 : 5;  // coefficients per interval
BOTH constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
// Shells in one tile. Shared memory and the number of CUDA blocks at a time decide.
// Double precision is for few pairs, and needs twice the memory.
#ifndef SMALL_TILES
#define SMALL_TILES 0
#endif
template <class T> BOTH constexpr int tile(int l) {
  return sizeof(T) == 8 || SMALL_TILES ? (l == 0 ? 4 : l == 1 ? 2 : 1) : (l == 0 ? 8 : l == 1 ? 4 : l == 2 ? 2 : 1);
}

template <class T> struct Point { T h[3], l[3]; };  // h + l: a float pair keeps P - R exact where it matters
template <class T> struct Prim { T P[3], Pl[3], PA[3], h, p, pref, pth, plr, th2, b2; };
struct Task {
  int sa, sb, off, K, tile_a, tile_b;
  short ia, ib; int same;
  double AB[3]; float C[3], q, ext, dq;
};

#ifdef __CUDACC__
__device__ const float *table_f; __device__ const double *table_d; __device__ const double *exp_d;
DEV const float *table(float) { return table_f; }
DEV const double *table(double) { return table_d; }
#else
std::vector<float> host_f; std::vector<double> host_d;
const float *table(float) { return host_f.data(); }
const double *table(double) { return host_d.data(); }
const double *exp_d = expgrid;
#endif
DEV float decay(float t, int, float) { return expf(-t); }
DEV double decay(double, int i, double x) {
  const double d = x * -.125; double q = 1. / 362880;
  q = q * d + 1. / 40320; q = q * d + 1. / 5040; q = q * d + 1. / 720; q = q * d + 1. / 120; q = q * d + 1. / 24;
  q = q * d + 1. / 6; q = q * d + .5; q = q * d + 1.; q = q * d + 1.;
  return q * exp_d[i];
}
// B[m] = pr s^m F_m(t)
template <class T> DEV void boys_scaled(int L, T t, T pr, T s, T *B) {
  if (t < T(36)) {
    const T u = t * T(4); const int i = int(u); const T x = (u - T(i)) * T(2) - T(1);
    const T *c = table(T()) + (L * NT + i) * DEG<T>;
    T f = c[DEG<T> - 1];
#pragma unroll
    for (int k = DEG<T> - 2; k >= 0; k--) f = f * x + c[k];
    B[L] = f;
    if (L) {
      const T e = decay(t, i, x), t2 = t + t;
#pragma unroll
      for (int m = L - 1; m >= 0; m--) B[m] = f = (t2 * f + e) * T(1. / (2 * m + 1));
    }
  } else {
    const T ti = T(.5) / t; B[0] = sqrt(T(3.14159265358979323846 / 2) * ti);
#pragma unroll
    for (int m = 1; m <= L; m++) B[m] = B[m - 1] * (T(2 * m - 1) * ti);
  }
#pragma unroll
  for (int m = 0; m <= L; m++) { B[m] *= pr; pr *= s; }
}
// Operators as in src/kernels.c: 0 is 1/r, 1 is erf(w r)/r, 2 is a/r + b erf(w r)/r.
template <int OP, class T> DEV void boys(int L, T r2, const Prim<T> *q, T *B) {
  if constexpr (OP != 1) boys_scaled<T>(L, q->p * r2, q->pref, T(1), B);
  if constexpr (OP == 1) boys_scaled<T>(L, q->pth * r2, q->plr, q->th2, B);
  if constexpr (OP == 2) {
    T C[2 * LMAX + 2]; boys_scaled<T>(L, q->pth * r2, q->plr, q->th2, C);
#pragma unroll
    for (int m = 0; m <= L; m++) B[m] += C[m];
  }
}
#include "kernels_gpu.inc"

template <class T> struct Args {
  int nblk, nc, nsh, begin, end; double lo, hi; float omega; int sr;
  const double *R, *W; const T *F; double *G, *fS, *gR;
  const float *fm, *wmax, *wt, *box;
  const Task *task; const Prim<T> *prim;
  const int *loc_a, *sh_a, *loc_b, *sh_b; int na, nb;  // shells of each side by position: function offset and number
  long long *count;
};

template <bool GR, class T> DEV bool wanted(const Args<T> &a, int b, const Task &t) {
  const float fa = a.fm[size_t(b) * a.nsh + t.sa], fb = a.fm[size_t(b) * a.nsh + t.sb];
  float m = t.q * fmaxf(fa, fb) * a.wmax[b];
  if (GR) m = fmaxf(m, t.dq * fa * fb * a.wt[b]);
  if (m < a.lo) return false;
  const float *x = a.box + 6 * size_t(b); float d2 = 0;
#pragma unroll
  for (int d = 0; d < 3; d++) { const float y = fmaxf(0.f, fmaxf(x[d] - t.C[d], t.C[d] - x[3 + d])); d2 += y * y; }
  const float far = sqrtf(d2) - t.ext;
  if (far > 1) m /= far;
  if (a.sr && far > 0) m *= erfcf(a.omega * far);
  return m >= a.lo && m < a.hi;
}
template <class T> DEV Point<T> point(const double *R, int g) {
  Point<T> r;
#pragma unroll
  for (int d = 0; d < 3; d++) { const double x = R[d * BLK + g]; r.h[d] = T(x); r.l[d] = T(x - double(r.h[d])); }
  return r;
}

#ifdef __CUDACC__
template <class T, int LA, int LB, int OP, bool GR> __global__ void run(const Args<T> a) {
  constexpr int NA = ncart(LA), NB = ncart(LB), TA = tile<T>(LA), TB = tile<T>(LB), X = GR ? 3 : 0;
  constexpr int SA = TA * NA, SB = TB * NB, HA = TA * (NA + X), HB = TB * (NB + X);
  __shared__ T f[SA + SB][BLK], s[HA + HB][BLK]; __shared__ unsigned mask[BLK / 32];
  const int b = blockIdx.x, g = threadIdx.x;
  const Point<T> r = point<T>(a.R + size_t(b) * 3 * BLK, g);
  const T *F = a.F + size_t(b) * a.nc * BLK + g; double *G = a.G + size_t(b) * a.nc * BLK + g;
  double *fS = GR ? a.fS + size_t(b) * 3 * a.nsh * BLK + g : nullptr, sum[3] = {0, 0, 0};
  int ta = -1, tb = -1; long long n = 0;
  auto swap = [&](int side, int &cur, int next) {
    const int TN = side ? TB : TA, N = side ? NB : NA, f0 = side ? SA : 0, s0 = side ? HA : 0, all = side ? a.nb : a.na;
    const int *loc = side ? a.loc_b : a.loc_a, *sh = side ? a.sh_b : a.sh_a;
    for (int i = 0; i < TN; i++) {
      if (cur >= 0 && cur * TN + i < all) {
        const int o = loc[cur * TN + i], k = sh[cur * TN + i];
        for (int c = 0; c < N; c++) G[size_t(o + c) * BLK] += double(s[s0 + i * (N + X) + c][g]);
        for (int c = 0; c < X; c++) fS[size_t(3 * k + c) * BLK] += double(s[s0 + i * (N + X) + N + c][g]);
      }
      for (int c = 0; c < N + X; c++) s[s0 + i * (N + X) + c][g] = 0;
      if (next >= 0 && next * TN + i < all) {
        const int o = loc[next * TN + i];
        for (int c = 0; c < N; c++) f[f0 + i * N + c][g] = F[size_t(o + c) * BLK];
      }
    }
    cur = next;
  };
  for (int t0 = a.begin; t0 < a.end; t0 += BLK) {
    if (g < BLK / 32) mask[g] = 0;
    __syncthreads();
    if (t0 + g < a.end && wanted<GR>(a, b, a.task[t0 + g])) atomicOr(&mask[g >> 5], 1u << (g & 31));
    __syncthreads();
    unsigned m[BLK / 32];
#pragma unroll
    for (int i = 0; i < BLK / 32; i++) m[i] = mask[i];
    __syncthreads();
    for (int i = 0; i < BLK / 32; i++) for (unsigned w = m[i]; w; w &= w - 1) {
      const Task &t = a.task[t0 + 32 * i + __ffs(w) - 1];
      if (t.tile_a != ta) swap(0, ta, t.tile_a);
      if (t.tile_b != tb) swap(1, tb, t.tile_b);
      const int ia = t.ia, ib = t.ib, K = t.K; n += K;
      const T AB[3] = {T(t.AB[0]), T(t.AB[1]), T(t.AB[2])}, sb = t.same ? T(0) : T(1);
      const T *Fa = &f[ia * NA][g], *Fb = &f[SA + ib * NB][g]; T *Ga = &s[ia * (NA + X)][g], *Gb = &s[HA + ib * (NB + X)][g];
      if constexpr (GR) {
        T gr[3] = {0, 0, 0};
        force_kernel<LA, LB, OP, T>(r, K, a.prim + t.off, AB, t.same ? T(1) : T(2), Fa, Fb, Ga, Gb, gr, Ga + NA * BLK, Gb + NB * BLK, sb, BLK);
#pragma unroll
        for (int d = 0; d < 3; d++) sum[d] += double(gr[d]);
      } else energy_kernel<LA, LB, OP, T>(r, K, a.prim + t.off, AB, Fa, Fb, Ga, Gb, sb, BLK);
    }
  }
  if (ta >= 0) swap(0, ta, -1);
  if (tb >= 0) swap(1, tb, -1);
  if (GR) for (int d = 0; d < 3; d++) a.gR[(size_t(b) * 3 + d) * BLK + g] += sum[d];
  if (g == 0) atomicAdd((unsigned long long *)a.count, (unsigned long long)n);
}
__global__ void largest(int nc, int nsh, const double *F, const int *loc, const int *nf, float *fm) {
  const int b = blockIdx.x;
  for (int s = threadIdx.x; s < nsh; s += BLK) {
    double m = 0; const double *f = F + (size_t(b) * nc + loc[s]) * BLK;
    for (int i = 0; i < nf[s] * BLK; i++) m = fmax(m, fabs(f[i]));
    fm[size_t(b) * nsh + s] = float(m);
  }
}
__global__ void narrow(const double *F, float *f, size_t n) {
  for (size_t i = size_t(blockIdx.x) * BLK + threadIdx.x; i < n; i += size_t(gridDim.x) * BLK) f[i] = float(F[i]);
}
__global__ void weigh(int nsh, const double *fS, const double *W, double *out) {  // forces of each block, without sharing
  const int b = blockIdx.x;
  for (int i = threadIdx.x; i < 3 * nsh; i += BLK) {
    double v = 0;
    for (int g = 0; g < BLK; g++) v += fS[(size_t(b) * 3 * nsh + i) * BLK + g] * W[size_t(b) * BLK + g];
    out[size_t(b) * 3 * nsh + i] = v;
  }
}
__global__ void tables(const float *f, const double *d, const double *e) { table_f = f; table_d = d; exp_d = e; }
bool failed;
void check(int e, int line) { if (e && !failed) { fprintf(stderr, "cuda error %d (%s) at line %d\n", e, cudaGetErrorString(cudaError_t(e)), line); failed = true; } }
#define CHECK(e) check(e, __LINE__)
template <class T> T *take(size_t n) { void *p = nullptr; CHECK(cudaMalloc(&p, n * sizeof(T) + 8)); return (T *)p; }
void drop(void *p) { if (p) cudaFree(p); }
template <class T> T *up(const T *h, size_t n) { T *p = take<T>(n); if (!failed) CHECK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> void down(T *h, const T *p, size_t n) { if (!failed) CHECK(cudaMemcpy(h, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
template <class T> void clear(T *p, size_t n) { if (!failed) CHECK(cudaMemset(p, 0, n * sizeof(T))); }
void finish() { CHECK(cudaDeviceSynchronize()); }
template <class T, int LA, int LB, int OP, bool GR> void launch(const Args<T> &a) { if (!failed) { run<T, LA, LB, OP, GR><<<a.nblk, BLK>>>(a); CHECK(cudaGetLastError()); } }
#else
bool failed = false;
template <class T> T *take(size_t n) { return (T *)calloc(n + 1, sizeof(T)); }
void drop(void *p) { free(p); }
template <class T> T *up(const T *h, size_t n) { T *p = take<T>(n); memcpy(p, h, n * sizeof(T)); return p; }
template <class T> void down(T *h, const T *p, size_t n) { memcpy(h, p, n * sizeof(T)); }
template <class T> void clear(T *p, size_t n) { memset(p, 0, n * sizeof(T)); }
void finish() {}
// The same kernels one point after another. Totals leave a pair, not a tile, in double precision.
template <class T, int LA, int LB, int OP, bool GR> void launch(const Args<T> &a) {
  constexpr int NA = ncart(LA), NB = ncart(LB); long long n = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : n)
  for (int b = 0; b < a.nblk; b++) for (int i = a.begin; i < a.end; i++) {
    const Task &t = a.task[i];
    if (!wanted<GR>(a, b, t)) continue;
    n += t.K; const int oa = a.loc_a[t.tile_a * tile<T>(LA) + t.ia], ob = a.loc_b[t.tile_b * tile<T>(LB) + t.ib];
    const T AB[3] = {T(t.AB[0]), T(t.AB[1]), T(t.AB[2])}, sb = t.same ? T(0) : T(1);
    for (int g = 0; g < BLK; g++) {
      const Point<T> r = point<T>(a.R + size_t(b) * 3 * BLK, g);
      const T *F = a.F + size_t(b) * a.nc * BLK + g; double *G = a.G + size_t(b) * a.nc * BLK + g;
      T Ga[NA] = {}, Gb[NB] = {}, fa[NA], fb[NB], gr[3] = {}, xa[3] = {}, xb[3] = {};
      for (int c = 0; c < NA; c++) fa[c] = F[size_t(oa + c) * BLK];
      for (int c = 0; c < NB; c++) fb[c] = F[size_t(ob + c) * BLK];
      if constexpr (GR) force_kernel<LA, LB, OP, T>(r, t.K, a.prim + t.off, AB, t.same ? T(1) : T(2), fa, fb, Ga, Gb, gr, xa, xb, sb, 1);
      else energy_kernel<LA, LB, OP, T>(r, t.K, a.prim + t.off, AB, fa, fb, Ga, Gb, sb, 1);
      for (int c = 0; c < NA; c++) G[size_t(oa + c) * BLK] += Ga[c];
      for (int c = 0; c < NB; c++) G[size_t(ob + c) * BLK] += Gb[c];
      if (GR) for (int d = 0; d < 3; d++) {
        a.gR[(size_t(b) * 3 + d) * BLK + g] += gr[d];
        double *fS = a.fS + size_t(b) * 3 * a.nsh * BLK + g; fS[size_t(3 * t.sa + d) * BLK] += xa[d]; fS[size_t(3 * t.sb + d) * BLK] += xb[d];
      }
    }
  }
  *a.count += n;
}
#endif

template <class T> using Launcher = void (*)(const Args<T> &);
constexpr int NCLS = (LMAX + 1) * (LMAX + 2) / 2;
#ifndef OPERATOR
#define OPERATOR 2
#endif
#define ROW(T, GR) {launch<T, 0, 0, OPERATOR, GR>, launch<T, 1, 0, OPERATOR, GR>, launch<T, 1, 1, OPERATOR, GR>, launch<T, 2, 0, OPERATOR, GR>, launch<T, 2, 1, OPERATOR, GR>, \
  launch<T, 2, 2, OPERATOR, GR>, launch<T, 3, 0, OPERATOR, GR>, launch<T, 3, 1, OPERATOR, GR>, launch<T, 3, 2, OPERATOR, GR>, launch<T, 3, 3, OPERATOR, GR>}
const Launcher<double> launch_d[2][NCLS] = {ROW(double, false), ROW(double, true)};
const Launcher<float> launch_f[2][NCLS] = {ROW(float, false), ROW(float, true)};

struct Context {
  int nsh, nc, first[NCLS + 1], n[LMAX + 1]; float omega; bool sr;
  Task *task_d, *task_f; Prim<double> *pd; Prim<float> *pf; int *loc[LMAX + 1], *sh[LMAX + 1], *oloc, *nf;
};
template <class T> std::vector<Prim<T>> convert(const Pairs &S) {
  std::vector<Prim<T>> v;
  for (size_t i = 0; i < S.prims.size(); i++) {
    const prim &u = S.prims[i]; Prim<T> q;
    for (int d = 0; d < 3; d++) { q.P[d] = T(u.P[d]); q.Pl[d] = T(u.P[d] - double(q.P[d])); q.PA[d] = T(u.PA[d]); }
    q.h = T(u.h); q.p = T(u.p); q.pref = T(u.pref); q.pth = T(u.p * u.th2); q.plr = T(u.plr); q.th2 = T(u.th2); q.b2 = T(S.b2[i]);
    v.push_back(q);
  }
  return v;
}
// Pairs by class and tile.
template <class T> Task *tasks(const Pairs &S, const std::vector<int> &where, int *first) {
  std::vector<Task> v[NCLS], all;
  for (const Pair &p : S.pair) {
    Task t; t.sa = p.A_shell; t.sb = p.B_shell; t.off = p.off; t.K = p.K; t.same = p.same_shell;
    const int ta = tile<T>(p.la), tb = tile<T>(p.lb);
    t.tile_a = where[t.sa] / ta; t.ia = short(where[t.sa] % ta); t.tile_b = where[t.sb] / tb; t.ib = short(where[t.sb] % tb);
    for (int d = 0; d < 3; d++) { t.AB[d] = p.AB[d]; t.C[d] = float(p.C[d]); }
    t.q = float(p.q); t.ext = float(p.ext); t.dq = float(p.dq); v[p.la * (p.la + 1) / 2 + p.lb].push_back(t);
  }
  for (int k = 0; k < NCLS; k++) {
    std::stable_sort(v[k].begin(), v[k].end(), [](const Task &x, const Task &y) { return x.tile_a != y.tile_a ? x.tile_a < y.tile_a : x.tile_b < y.tile_b; });
    first[k] = int(all.size()); all.insert(all.end(), v[k].begin(), v[k].end());
  }
  first[NCLS] = int(all.size());
  return up(all.data(), all.size());
}
// Degree 7 to degree 4 by dropping the last Chebyshev terms.
void shorten(const double *c, float *o) {
  double a[8]; for (int i = 0; i < 8; i++) a[i] = c[i];
  const double u = a[7] / 64; a[5] += 112 * u; a[3] -= 56 * u; a[1] += 7 * u;
  const double v = a[6] / 32; a[4] += 48 * v; a[2] -= 18 * v; a[0] += v;
  const double w = a[5] / 16; a[3] += 20 * w; a[1] -= 5 * w;
  for (int i = 0; i < 5; i++) o[i] = float(a[i]);
}
}  // namespace

extern "C" {
int gpu_failed() { return failed; }
// Tables of the Boys functions, for both kinds of integrals.
void gpu_init() {
  constexpr int NL = 2 * LMAX + JAUX + 2;  // the forces of J need one more
  std::vector<double> bd(NL * NT * 8); std::vector<float> bf(NL * NT * 5);
  for (int L = 0; L < NL; L++) for (int i = 0; i < NT; i++) { memcpy(&bd[(L * NT + i) * 8], boysrow[L][i], 64); shorten(boysrow[L][i], &bf[(L * NT + i) * 5]); }
#ifdef __CUDACC__
  tables<<<1, 1>>>(up(bf.data(), bf.size()), up(bd.data(), bd.size()), up(expgrid, NT)); finish();
#else
  host_f = bf; host_d = bd;
#endif
}
// pairs: the handle of gridk.Engine. l, loc: momentum and Cartesian offset of each shell.
void *gpu_create(void *pairs, int nsh, const int *l, const int *loc, int nc) {
  const Pairs &S = *static_cast<Pairs *>(pairs); auto *c = new Context; c->nsh = nsh; c->nc = nc; c->omega = float(S.omega); c->sr = S.sr;
  if (S.op != OPERATOR) { fprintf(stderr, "built for operator %d, not %d\n", OPERATOR, S.op); failed = true; }
  std::vector<int> where(nsh), ls[LMAX + 1], lo[LMAX + 1], nf(nsh);
  for (int i = 0; i < nsh; i++) { where[i] = int(ls[l[i]].size()); ls[l[i]].push_back(i); lo[l[i]].push_back(loc[i]); nf[i] = ncart(l[i]); }
  c->task_d = tasks<double>(S, where, c->first); c->task_f = tasks<float>(S, where, c->first);
  auto d = convert<double>(S); auto f = convert<float>(S);
  c->pd = up(d.data(), d.size()); c->pf = up(f.data(), f.size()); c->oloc = up(loc, nsh); c->nf = up(nf.data(), nsh);
  for (int k = 0; k <= LMAX; k++) { c->n[k] = int(ls[k].size()); c->loc[k] = up(lo[k].data(), lo[k].size()); c->sh[k] = up(ls[k].data(), ls[k].size()); }
  return c;
}
void gpu_destroy(void *h) {
  auto *c = static_cast<Context *>(h);
  for (void *p : {(void *)c->task_d, (void *)c->task_f, (void *)c->pd, (void *)c->pf, (void *)c->oloc, (void *)c->nf}) drop(p);
  for (int k = 0; k <= LMAX; k++) { drop(c->loc[k]); drop(c->sh[k]); }
  delete c;
}
// As gridk_apply and gridk_grad_k, with arrays in host memory. Pairs whose bound is at least `split` run in double
// precision and the rest in single. classes: bit la(la+1)/2+lb. seconds, prims: [double, single][class].
// fsh is null for G alone. on_device: F and G are in device memory.
void gpu_run(void *h, int nblk, const double *R, const double *W, const double *F, double *G, double *gR, double *fsh,
             const double *wmax, double thr, double split, int classes, double *seconds, long long *prims, int on_device) {
  const Context &c = *static_cast<Context *>(h); const bool gr = fsh; const size_t n = size_t(nblk) * c.nc * BLK, nf = size_t(nblk) * 3 * c.nsh;
  std::vector<float> wm(nblk), wt(nblk), box(6 * size_t(nblk));
  for (int b = 0; b < nblk; b++) {
    wm[b] = float(wmax[b]); double m = 0;
    for (int g = 0; g < BLK && W; g++) m = std::max(m, std::fabs(W[size_t(b) * BLK + g]));
    wt[b] = float(m);
    for (int d = 0; d < 3; d++) { const double *x = R + (size_t(b) * 3 + d) * BLK; box[6 * b + d] = float(*std::min_element(x, x + BLK)); box[6 * b + 3 + d] = float(*std::max_element(x, x + BLK)); }
  }
  double *dR = up(R, size_t(nblk) * 3 * BLK), *dF = on_device ? const_cast<double *>(F) : up(F, n), *dG = on_device ? G : take<double>(n), *dgR = nullptr, *dfS = nullptr; float *dFf = take<float>(n);
  float *dwm = up(wm.data(), nblk), *dwt = up(wt.data(), nblk), *dbox = up(box.data(), box.size()), *dfm = take<float>(size_t(nblk) * c.nsh);
  long long zero = 0, *count = up(&zero, 1);
  clear(dG, n);
  if (gr) { dgR = take<double>(size_t(nblk) * 3 * BLK); dfS = take<double>(nf * BLK); clear(dgR, size_t(nblk) * 3 * BLK); clear(dfS, nf * BLK); }
#ifdef __CUDACC__
  if (!failed) { largest<<<nblk, BLK>>>(c.nc, c.nsh, dF, c.oloc, c.nf, dfm); narrow<<<int(std::min<size_t>((n + BLK - 1) / BLK, 65536)), BLK>>>(dF, dFf, n); }
#else
  for (size_t i = 0; i < n; i++) dFf[i] = float(dF[i]);
  for (int b = 0; b < nblk; b++) for (int s = 0; s < c.nsh; s++) {
    double m = 0; for (int i = 0; i < c.nf[s] * BLK; i++) m = std::max(m, std::fabs(dF[(size_t(b) * c.nc + c.oloc[s]) * BLK + i]));
    dfm[size_t(b) * c.nsh + s] = float(m);
  }
#endif
  auto each = [&](auto *f, const Task *task, const auto *prim, const auto &table, double lo, double hi, int which) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(f)>>;
    for (int la = 0, k = 0; la <= LMAX; la++) for (int lb = 0; lb <= la; lb++, k++) {
      if (!(classes >> k & 1) || lo >= hi || c.first[k] == c.first[k + 1]) continue;
      Args<T> a{nblk, c.nc, c.nsh, c.first[k], c.first[k + 1], lo, hi, c.omega, c.sr, dR, nullptr, f, dG, dfS, dgR, dfm, dwm, dwt, dbox,
                task, prim, c.loc[la], c.sh[la], c.loc[lb], c.sh[lb], c.n[la], c.n[lb], count};
      finish(); const auto t0 = std::chrono::steady_clock::now();
      table[gr][k](a); finish();
      seconds[which * NCLS + k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      long long m; down(&m, count, 1); prims[which * NCLS + k] += m; clear(count, 1);
    }
  };
  each(dF, c.task_d, c.pd, launch_d, std::max(thr, split), 1e300, 0);
  each(dFf, c.task_f, c.pf, launch_f, thr, std::max(thr, split), 1);
  if (!on_device) { down(G, dG, n); drop(dF); drop(dG); }
  if (gr) {
    down(gR, dgR, size_t(nblk) * 3 * BLK); std::vector<double> o(nf);
#ifdef __CUDACC__
    double *dW = up(W, size_t(nblk) * BLK), *out = take<double>(nf);
    if (!failed) weigh<<<nblk, BLK>>>(c.nsh, dfS, dW, out);
    down(o.data(), out, nf); drop(dW); drop(out);
#else
    for (size_t i = 0; i < nf; i++) for (int g = 0; g < BLK; g++) o[i] += dfS[i * BLK + g] * W[i / (3 * size_t(c.nsh)) * BLK + g];
#endif
    std::fill(fsh, fsh + 3 * size_t(c.nsh), 0.);
    for (size_t i = 0; i < nf; i++) fsh[i % (3 * size_t(c.nsh))] += o[i];
  }
  for (void *p : {(void *)dR, (void *)dgR, (void *)dfS, (void *)dFf, (void *)dwm, (void *)dwt, (void *)dbox, (void *)dfm, (void *)count}) drop(p);
}
}
#include "coulomb.cuh"
