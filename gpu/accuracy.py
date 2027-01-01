"""Errors of K, of the exchange energy and of its forces against gridk on the CPU, for several splits.

    python gpu/accuracy.py LIBRARY molecule.xyz [basis] [level]
"""
import sys
import time

import numpy as np
from pyscf import gto

import gridk
from gridk import grad
from device import Library

lib = Library(sys.argv[1])
mol = gto.M(atom=sys.argv[2], basis=sys.argv[3] if len(sys.argv) > 3 else 'def2-tzvpd')
mf = gridk.cosx(mol.KS(xc='wb97x'), level=int(sys.argv[4]) if len(sys.argv) > 4 else 0)
dm = mf.get_init_guess(key='vsap')
omega, long, short = mf._numint.rsh_and_hybrid_coeff('wb97x')
eng = mf.with_df._get_engine((1., (long-short)/short, omega))
print(mol.natm, 'atoms', mol.nao, 'functions', eng.nblk, 'blocks', flush=True)


def both():
    k = eng.get_k(dm)
    return k, -short*np.vdot(k, dm)/4, -short*grad.exchange(eng, dm, mf.with_df.grids)/4


t = time.time()
k0, e0, f0 = both()
print(f'gridk {time.time()-t:.2f} s', flush=True)
for split in (0., 1e-3, 1e-2, 1e-1, 1., np.inf):
    lib.clear()
    with lib.replacing(eng, split=split):
        k, e, f = both()
    n = lib.prims.sum(axis=1)
    print(f'split {split:5.0e}: K max {abs(k-k0).max():.1e}  energy {e-e0:+.1e} Eh  force max {abs(f-f0).max():.1e} Eh/bohr  '
          f'double {n[0]/n.sum():6.2%}  kernels {lib.seconds.sum():.1f} s', flush=True)
