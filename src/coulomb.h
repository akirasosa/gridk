// Data and helpers of the density-fitted Coulomb term, shared by the energy and force drivers.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <thread>
#include <vector>
#include "isa.h"
namespace coulomb {
inline int ncart(int l) { return (l + 1) * (l + 2) / 2; }
inline std::vector<std::array<int, 3>> cart(int l) {
  std::vector<std::array<int, 3>> v;
  for (int x = l; x >= 0; x--) for (int y = l - x; y >= 0; y--) v.push_back({x, y, l - x - y});
  return v;
}
constexpr int NH = (2 * LMAX + 1) * (2 * LMAX + 2) * (2 * LMAX + 3) / 6;  // Hermite functions of a (gg) pair
struct Prim { double P[3], PA[3], PB[3], p, pref, amp, alpha; };  // alpha: exponent on A
struct Pair { int la, lb, oa, ob, off, K; double factor; int A_shell, B_shell; };
struct Aux {  // fitting primitives of one degree
  int n = 0, ld = 0;
  std::vector<double> Q, w;  // [4][ld]; weight of each primitive
  std::vector<int> loc, shell;  // first Cartesian function, and number, of the shell
};
struct Coulomb {
  std::vector<Pair> pair; std::vector<Prim> prims; Aux aux[LAUX + 1]; int naux = 0;
  int hermite[2 * LMAX + 1][2 * LMAX + 1][2 * LMAX + 1];
};
// E[i][j][t] for one direction; i goes one higher for derivatives
using Table = double[LMAX + 2][LMAX + 1][2 * LMAX + 3];
inline void expansion(int la, int lb, double pa, double pb, double p, Table E) {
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
inline void parallel(int nthread, int n, const std::function<void(int, std::atomic<int> &)> &f) {
  std::atomic<int> next{0}; std::vector<std::thread> pool;
  for (int t = 1; t < nthread; t++) pool.emplace_back([&, t] { f(t, next); });
  f(0, next);
  for (auto &t : pool) t.join();
}
}  // namespace coulomb
