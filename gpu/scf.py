"""A whole SCF and its forces with the integrals in a given split, against gridk in double precision.

    python gpu/scf.py LIBRARY|cpu molecule.xyz split[,split...] [basis]
"""
import sys
import time

import numpy as np
from pyscf import gto

import gridk
from gridk import pyscf_plugin
from device import Library

path, xyz, splits = sys.argv[1:4]
mol = gto.M(atom=xyz, basis=sys.argv[4] if len(sys.argv) > 4 else 'def2-tzvpd')
ref = None
for split in [None]+[float(s) for s in splits.split(',')]:
    lib = Library(path)
    made = pyscf_plugin.GridK._get_engine

    def engine(self, op):
        e = made(self, op)
        if split is not None and op[0] and op[1] and not hasattr(e, 'patched'):
            e.patched, get = True, e.get_k

            def get_k(dm):
                with lib.replacing(e, split=split):
                    return get(dm)
            e.get_k = get_k
        return e
    pyscf_plugin.GridK._get_engine = engine
    try:
        t = time.time()
        mf = gridk.cosx(mol.KS(xc='wb97x'))
        mf.grids.level, mf.conv_tol = 1, 1e-8
        norms = []
        mf.callback = lambda envs: norms.append(float(envs['norm_gorb']))
        e = mf.kernel()
        g = mf.nuc_grad_method()
        g.grid_response = True
        if split is None:
            f = g.kernel()
        else:
            eng = next(x for op, x in mf.with_df._engines.items() if op[0] and op[1])
            with lib.replacing(eng, split=split):
                f = g.kernel()
    finally:
        pyscf_plugin.GridK._get_engine = made
    if ref is None:
        ref = e, f
    n = lib.prims.sum(axis=1)
    print(f'split {split}: converged {mf.converged} in {mf.cycles} cycles, last orbital gradient {norms[-1]:.1e}, '
          f'energy {e-ref[0]:+.1e} Eh, force max {abs(f-ref[1]).max():.1e} Eh/bohr, double {n[0]/max(1, n.sum()):.1%}, {time.time()-t:.0f} s', flush=True)
