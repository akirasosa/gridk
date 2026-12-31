// Shell pairs of the exchange integrals, shared by the energy and force drivers.
#pragma once
#include <vector>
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
