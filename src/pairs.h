// Shell pairs of the exchange integrals, shared by the energy and force drivers.
#pragma once
#include <algorithm>
#include <vector>
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif
#include "isa.h"
struct Pair {
  int la, lb, oa, ob, K, off;  // la >= lb; oa, ob: Cartesian offsets
  int A_shell, B_shell;
  bool same_shell, same_centre;
  kfun f;
  double AB[3], C[3];  // C: amplitude-weighted centre
  double q, ext;       // summed amplitude, and extent beyond which 1/d decay is assumed
  double dq;           // the same as q for the derivatives
};
struct Pairs { int op; double omega; bool sr; std::vector<Pair> pair; std::vector<prim> prims; std::vector<double> b2; };  // b2: twice the exponent on B

// The arrays of one block in single precision. Coordinates are relative to the centre of the block, because their
// differences would lose digits otherwise. Sums over shell pairs stay short: G goes back to double after each block.
class Single {
 public:
  Single(const Pairs &S, int nc) : S_(S), F(size_t(nc) * BLK), G(F.size()) {
    int k = 1;
    for (const Pair &p : S.pair) k = std::max(k, p.K);
    prims.resize(k); b2.resize(k);
#if defined(__x86_64__)
    csr_ = _mm_getcsr(); _mm_setcsr(csr_ | 0x8040);  // denormal numbers are slow
#endif
  }
  Single(const Single &) = delete;
  ~Single() {
#if defined(__x86_64__)
    _mm_setcsr(csr_);
#endif
  }
  void start(const double *r, const double *f, const double *lo, const double *hi) {
    for (int d = 0; d < 3; d++) { cen_[d] = .5 * (lo[d] + hi[d]); for (int i = 0; i < BLK; i++) R[d * BLK + i] = float(r[d * BLK + i] - cen_[d]); }
    for (size_t i = 0; i < F.size(); i++) { F[i] = float(f[i]); G[i] = 0; }
  }
  void load(const Pair &p) {
    for (int k = 0; k < p.K; k++) {
      const prim &q = S_.prims[p.off + k]; prim32 &u = prims[k];
      for (int d = 0; d < 3; d++) { u.P[d] = float(q.P[d] - cen_[d]); u.PA[d] = float(q.PA[d]); }
      u.h = float(q.h); u.p = float(q.p); u.pref = float(q.pref); u.plr = float(q.plr); u.th2 = float(q.th2); b2[k] = float(S_.b2[p.off + k]);
    }
    for (int d = 0; d < 3; d++) AB[d] = float(p.AB[d]);
  }
  void finish(double *g) const { for (size_t i = 0; i < G.size(); i++) g[i] += G[i]; }

 private:
  const Pairs &S_; double cen_[3] = {}; unsigned csr_ = 0;

 public:
  std::vector<float> F, G, b2; std::vector<prim32> prims; float AB[3];
  alignas(64) float R[3 * BLK], sink[(LMAX + 1) * (LMAX + 2) / 2 * BLK] = {};
};
