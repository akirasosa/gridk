// Forces of the exchange and Coulomb energies at a fixed density matrix.
#include <cstring>
#include "coulomb.h"
#include "pairs.h"
using coulomb::cart; using coulomb::ncart; using coulomb::parallel;

extern "C" {
// Grid term E = sum_g W(g) sum_ab F_a(g) A_ab(g) F_b(g). Writes G = A F (as gridk_apply), gR[blk][3][BLK] = minus the
// derivative for each grid point without its weight, and fsh[3*shell] = derivatives for the shell centres.
// A pair is skipped in a block when its contributions to both G*wmax and the forces are below thr, and computed in
// single precision when they are below single.
long gridk_grad_k(void *h, int nblk, int nc, int nsh, const double *R, const double *W, const double *F, double *G, double *gR, double *fsh,
                  const double *wmax, double thr, double single, int nthread) {
  const Pairs &S = *static_cast<Pairs *>(h); const auto &tab = current_isa().gtable[S.op]; const auto &tab32 = current_isa().gtable32[S.op];
  std::vector<std::vector<double>> acc(nthread); std::atomic<long> count{0};
  parallel(nthread, nblk, [&](int me, std::atomic<int> &next) {
    std::vector<double> fm(nc), f1(3 * size_t(nsh), 0.); alignas(64) double sink[(LMAX + 1) * (LMAX + 2) / 2 * BLK] = {}; long n = 0;
    Single s(S, nc); alignas(64) float w32[BLK], gr32[3 * BLK];
    for (int b; (b = next++) < nblk;) {
      const double *r = R + size_t(b) * 3 * BLK, *w = W + size_t(b) * BLK, *f = F + size_t(b) * nc * BLK;
      double *g = G + size_t(b) * nc * BLK, *gr = gR + size_t(b) * 3 * BLK, lo[3], hi[3], wt = 0;
      std::memset(g, 0, sizeof(double) * nc * BLK); std::memset(gr, 0, sizeof(double) * 3 * BLK);
      for (int d = 0; d < 3; d++) { lo[d] = *std::min_element(r + d * BLK, r + (d + 1) * BLK); hi[d] = *std::max_element(r + d * BLK, r + (d + 1) * BLK); }
      for (int i = 0; i < BLK; i++) wt = std::max(wt, std::fabs(w[i]));
      for (int c = 0; c < nc; c++) { double m = 0; for (int i = 0; i < BLK; i++) m = std::max(m, std::fabs(f[size_t(c) * BLK + i])); fm[c] = m; }
      s.start(r, f, lo, hi); std::copy(w, w + BLK, w32); std::fill(gr32, gr32 + 3 * BLK, 0.f);
      for (const Pair &p : S.pair) {
        double fa = 0, fb = 0, d2 = 0;
        for (int i = 0; i < ncart(p.la); i++) fa = std::max(fa, fm[p.oa + i]);
        for (int i = 0; i < ncart(p.lb); i++) fb = std::max(fb, fm[p.ob + i]);
        double m = std::max(p.q * std::max(fa, fb) * wmax[b], p.dq * fa * fb * wt);
        if (m < thr) continue;
        for (int d = 0; d < 3; d++) { const double x = std::max(0., std::max(lo[d] - p.C[d], p.C[d] - hi[d])); d2 += x * x; }
        const double far = std::sqrt(d2) - p.ext;
        if (far > 1) m /= far;
        if (S.sr && far > 0) m *= std::erfc(S.omega * far);
        if (m < thr) continue;
        n += p.K;
        if (m < single) {
          s.load(p); float fA[3] = {}, fB[3] = {};
          tab32[p.la * (p.la + 1) / 2 + p.lb][p.K == 1][p.same_centre](s.R, w32, p.K, s.prims.data(), s.b2.data(), s.AB, p.same_shell ? 1.f : 2.f,
              &s.F[size_t(p.oa) * BLK], &s.F[size_t(p.ob) * BLK], &s.G[size_t(p.oa) * BLK], p.same_shell ? s.sink : &s.G[size_t(p.ob) * BLK], gr32, fA, fB);
          for (int d = 0; d < 3; d++) { f1[3 * p.A_shell + d] += fA[d]; f1[3 * p.B_shell + d] += fB[d]; }
          continue;
        }
        tab[p.la * (p.la + 1) / 2 + p.lb][p.K == 1][p.same_centre](r, w, p.K, S.prims.data() + p.off, S.b2.data() + p.off, p.AB, p.same_shell ? 1. : 2.,
            f + size_t(p.oa) * BLK, f + size_t(p.ob) * BLK, g + size_t(p.oa) * BLK, p.same_shell ? sink : g + size_t(p.ob) * BLK, gr,
            f1.data() + 3 * p.A_shell, f1.data() + 3 * p.B_shell);
      }
      s.finish(g);
      for (int i = 0; i < 3 * BLK; i++) gr[i] += gr32[i];
    }
    count += n; acc[me] = std::move(f1);
  });
  std::fill(fsh, fsh + 3 * size_t(nsh), 0.);
  for (auto &a : acc) for (size_t i = 0; i < a.size(); i++) fsh[i] += a[i];
  return count;
}

// Derivatives of sum_P c_P sum_ab (P|ab) D_ab for the centres of the orbital shells (fo) and fitting shells (fx).
void gridk_grad_j(void *h, int nc, int nsh, int nax, const double *D, const double *cin, double *fo, double *fx, double thr, int nthread) {
  using namespace coulomb;
  const Coulomb &S = *static_cast<Coulomb *>(h); const auto &tab = *current_isa().jgtable;
  constexpr int NV = (2 * LMAX + 2) * (2 * LMAX + 3) * (2 * LMAX + 4) / 6;
  static const auto index = [] { std::vector<std::array<int, 3>> v; for (int k = 0; k <= 2 * LMAX + 1; k++) for (auto &t : cart(k)) v.push_back(t); return v; }();
  static const auto where = [] {
    std::vector<int> w((2 * LMAX + 3) * (2 * LMAX + 3) * (2 * LMAX + 3), -1);
    for (int i = 0; i < int(index.size()); i++) w[(index[i][0] * (2 * LMAX + 3) + index[i][1]) * (2 * LMAX + 3) + index[i][2]] = i;
    return w; }();
  auto at = [&](int x, int y, int z) { return where[(x * (2 * LMAX + 3) + y) * (2 * LMAX + 3) + z]; };
  std::vector<double> cp[LAUX + 1];
  for (int l = 0; l <= LAUX; l++) {
    const Aux &a = S.aux[l]; cp[l].assign(size_t(ncart(l)) * a.ld, 0.);
    for (int j = 0; j < ncart(l); j++) for (int m = 0; m < a.n; m++) cp[l][size_t(j) * a.ld + m] = a.w[m] * cin[a.loc[m] + j];
  }
  std::vector<std::vector<double>> acc(nthread);
  parallel(nthread, int(S.pair.size()), [&](int me, std::atomic<int> &next) {
    std::vector<std::array<int, 3>> c[LMAX + 1];
    for (int k = 0; k <= LMAX; k++) c[k] = cart(k);
    std::vector<double> o(3 * size_t(nsh + nax), 0.), fq[LAUX + 1];
    for (int l = 0; l <= LAUX; l++) fq[l].assign(3 * size_t(S.aux[l].ld), 0.);
    double H[NV], V[NV];
    for (int i; (i = next++) < int(S.pair.size());) {
      const coulomb::Pair &s = S.pair[i]; const int L = s.la + s.lb, nh = (L + 1) * (L + 2) * (L + 3) / 6, nv = nh + ncart(L + 1); double m = 0;
      for (int a = 0; a < ncart(s.la); a++) for (int b = 0; b < ncart(s.lb); b++) m = std::max(m, std::fabs(D[size_t(s.oa + a) * nc + s.ob + b]));
      for (int k = s.off; k < s.off + s.K; k++) {
        const Prim &u = S.prims[k];
        if (m * u.amp * std::max(1., std::sqrt(u.p)) < thr) continue;
        Table E[3];
        for (int d = 0; d < 3; d++) expansion(s.la + 1, s.lb, u.PA[d], u.PB[d], u.p, E[d]);
        std::fill(H, H + nh, 0.); std::fill(V, V + nv, 0.);
        const double f = s.factor * u.pref;
        auto terms = [&](int ax, int ay, int az, const std::array<int, 3> &b, auto &&fn) {
          const double *x = E[0][ax][b[0]], *y = E[1][ay][b[1]], *z = E[2][az][b[2]];
          for (int tx = 0; tx <= ax + b[0]; tx++) for (int ty = 0; ty <= ay + b[1]; ty++) { const double xy = x[tx] * y[ty]; for (int tz = 0; tz <= az + b[2]; tz++) fn(at(tx, ty, tz), xy * z[tz]); }
        };
        for (int a = 0; a < ncart(s.la); a++) for (int b = 0; b < ncart(s.lb); b++) {
          const auto &ca = c[s.la][a]; const double dab = f * D[size_t(s.oa + a) * nc + s.ob + b];
          terms(ca[0], ca[1], ca[2], c[s.lb][b], [&](int t, double e) { H[t] += e * dab; });
        }
        for (int l = 0; l <= LAUX; l++) if (S.aux[l].n) tab[L][l](S.aux[l].ld, u.p, u.P, S.aux[l].Q.data(), S.aux[l].ld, cp[l].data(), H, V, fq[l].data());
        double fp[3] = {0, 0, 0}, fa[3] = {0, 0, 0};
        for (int t = 0; t < nh; t++) for (int d = 0; d < 3; d++) fp[d] += H[t] * V[at(index[t][0] + (d == 0), index[t][1] + (d == 1), index[t][2] + (d == 2))];
        for (int a = 0; a < ncart(s.la); a++) for (int b = 0; b < ncart(s.lb); b++) {
          const double dab = f * D[size_t(s.oa + a) * nc + s.ob + b];
          for (int d = 0; d < 3; d++) {
            auto q = c[s.la][a]; double up = 0, down = 0; const int n = q[d];
            q[d]++; terms(q[0], q[1], q[2], c[s.lb][b], [&](int t, double e) { up += e * V[t]; });
            if (n) { q[d] -= 2; terms(q[0], q[1], q[2], c[s.lb][b], [&](int t, double e) { down += e * V[t]; }); }
            fa[d] += dab * (2 * u.alpha * up - n * down);
          }
        }
        for (int d = 0; d < 3; d++) { o[3 * s.A_shell + d] += fa[d]; o[3 * s.B_shell + d] += fp[d] - fa[d]; }
      }
    }
    for (int l = 0; l <= LAUX; l++) for (int m = 0; m < S.aux[l].n; m++) for (int d = 0; d < 3; d++) o[3 * size_t(nsh + S.aux[l].shell[m]) + d] += fq[l][size_t(d) * S.aux[l].ld + m];
    acc[me] = std::move(o);
  });
  std::fill(fo, fo + 3 * size_t(nsh), 0.); std::fill(fx, fx + 3 * size_t(nax), 0.);
  for (auto &a : acc) { for (int i = 0; i < 3 * nsh; i++) fo[i] += a[i]; for (int i = 0; i < 3 * nax; i++) fx[i] += a[3 * size_t(nsh) + i]; }
}

// sum_g e_g dw_g/dR for the molecular weights of Becke, J. Chem. Phys. 88, 2547 (1988), or with lko those of Laqua,
// Kussmann and Ochsenfeld, J. Chem. Phys. 149, 204111 (2018), with the constants of PySCF: distances between atoms
// saturate at 5 bohr. adj[i*natm+j], i > j: size adjustment.
// Point g moves with atom owner[g].
void gridk_weight_grad(int natm, const double *A, const double *adj, long ng, const double *R, const double *w, const int *owner,
                       const double *e, double *out, int lko, int nthread) {
  constexpr double RC = 5, NEGLIGIBLE = 1e-15;  // share of an atom in a point, relative to the largest
  constexpr int MC = 12;
  std::vector<double> inv(size_t(natm) * natm), ds(3 * size_t(natm) * natm), q(size_t(natm) * natm);  // for a pair of atoms: 1/s, grad(s)/s, size adjustment
  for (int i = 0; i < natm; i++) for (int j = 0; j < natm; j++) if (i != j) {
    double d[3], r = 0, t = 0, dt = 0, xm = 1;
    for (int k = 0; k < 3; k++) { d[k] = A[3 * i + k] - A[3 * j + k]; r += d[k] * d[k]; }
    r = std::sqrt(r);
    for (int m = 1; m <= MC; m++) { dt += xm; xm *= r / RC; t += xm / m; }
    const double s = lko ? RC * (1 - std::exp(-t)) : r, slope = lko ? std::exp(-t) * dt : 1; const size_t ij = size_t(i) * natm + j;
    inv[ij] = 1 / s; q[ij] = i > j ? adj[ij] : -adj[size_t(j) * natm + i];
    for (int k = 0; k < 3; k++) ds[3 * ij + k] = slope * d[k] / (r * s);
  }
  std::vector<std::vector<double>> acc(nthread); const long step = 512;
  parallel(nthread, int((ng + step - 1) / step), [&](int me, std::atomic<int> &next) {
    struct Term { int a, k; double mu, d; };  // d: derivative of log p[a] for mu
    std::vector<double> o(3 * size_t(natm), 0.), r(natm), u(3 * size_t(natm)), p(natm); std::vector<Term> term; std::vector<int> order(natm);
    for (int b; (b = next++) < int((ng + step - 1) / step);) for (long g = b * step; g < std::min(ng, (b + 1) * step); g++) {
      const double we = w[g] * e[g]; const int own = owner[g];
      if (we == 0) continue;
      for (int i = 0; i < natm; i++) {
        double d2 = 0;
        for (int k = 0; k < 3; k++) { u[3 * i + k] = R[3 * g + k] - A[3 * i + k]; d2 += u[3 * i + k] * u[3 * i + k]; }
        r[i] = std::sqrt(d2);
        for (int k = 0; k < 3; k++) u[3 * i + k] /= std::max(r[i], 1e-100);
      }
      for (int i = 0; i < natm; i++) order[i] = i;
      std::sort(order.begin(), order.end(), [&](int x, int y) { return r[x] < r[y]; });
      term.clear(); double sum = 0, top = 0;
      for (int a : order) {  // the nearest atoms have the smallest factors, so a negligible product shows early
        const size_t first = term.size(); p[a] = 1;
        for (int k : order) if (k != a) {
          const size_t ak = size_t(a) * natm + k; const double mu = (r[a] - r[k]) * inv[ak], m = std::max(-1., std::min(1., mu));
          // lo = 1 - f and hi = 1 + f are iterated in place of f, because lo is far below the rounding error of f near the ends
          double lo = (1 - m) * (1 - q[ak] * (1 + m)), hi = (1 + m) * (1 + q[ak] * (1 - m)), d = 1 - 2 * q[ak] * m;
          for (int n = 0; n < 3; n++) { const double x = lo, y = hi; d *= 1.5 * x * y; lo = .5 * x * x * (1 + y); hi = .5 * y * y * (1 + x); }
          p[a] *= .5 * lo;
          if (p[a] < NEGLIGIBLE * top && a != own) break;
          if (lo > 0 && std::fabs(mu) < 1) term.push_back({a, k, mu, -d / lo});
        }
        if (p[a] < NEGLIGIBLE * top && a != own) { term.resize(first); p[a] = 0; }
        sum += p[a]; top = std::max(top, p[a]);
      }
      for (const Term &t : term) {
        const size_t ak = size_t(t.a) * natm + t.k; const double v = we * t.d * ((t.a == own) - p[t.a] / sum), h = v * inv[ak];
        for (int k = 0; k < 3; k++) {
          const double ua = h * u[3 * t.a + k], uk = h * u[3 * t.k + k], s = v * t.mu * ds[3 * ak + k];
          o[3 * t.a + k] -= ua + s; o[3 * t.k + k] += uk + s; o[3 * own + k] += ua - uk;
        }
      }
    }
    acc[me] = std::move(o);
  });
  std::fill(out, out + 3 * size_t(natm), 0.);
  for (auto &a : acc) for (size_t i = 0; i < a.size(); i++) out[i] += a[i];
}
}
