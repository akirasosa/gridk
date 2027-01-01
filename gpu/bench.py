"""Time the integrals of K and of its forces on a GPU in double, mixed and single precision.

    python gpu/bench.py LIBRARY MOLECULE LEVEL [--cpu]

The kernels are timed on the device alone. The basis functions on the grid, the matrix products and the copies are
done by gridk on the CPU and are not part of the times.
"""
import os
import sys
import time

import numpy as np
from pyscf import gto

import gridk
from gridk import engine, grad
from device import NAMES, Library

path, name, level = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
lib = Library(path)
mol = gto.M(atom=f'{here}/../bench/molecules/{name}.xyz', basis='def2-tzvpd')
mf = gridk.cosx(mol.KS(xc='wb97x'), level=int(level))
t = time.time()
# The same density for every run. Without the inverse of the overlap fit for big molecules: it takes long on two cores.
cache = f'/tmp/dm-{name}.npy'
if os.path.exists(cache):
    dm = np.load(cache)
else:
    dm = np.asarray(mf.get_init_guess(key='vsap'))
    np.save(cache, dm)
omega, long, short = mf._numint.rsh_and_hybrid_coeff('wb97x')
mf.with_df.fit_ovlp = mol.natm < 100
eng = mf.with_df._get_engine((1., (long-short)/short, omega))
print(f'{name}: {mol.natm} atoms, {mol.nao} functions, level {level}, {eng.nblk} blocks of 128 points, set up in {time.time()-t:.0f} s', flush=True)
engine._CHUNK, grad._CHUNK = 512, 128


def table(what, split):
    s, n = lib.seconds, lib.prims
    print(f'{what} split {split:5.0e}: {s.sum():8.3f} s (double {s[0].sum():.3f}, single {s[1].sum():.3f}), double {n[0].sum()/n.sum():6.2%} of {n.sum()*128:.3e} primitive pairs x points', flush=True)
    for w, p in enumerate(('double', 'single')):
        if n[w].any():
            print(f'   {p} ms: '+' '.join(f'{c} {1e3*x:.0f}' for c, x in zip(NAMES, s[w]))+' | ps each: '+' '.join(f'{c} {1e12*x/(m*128):.0f}' for c, x, m in zip(NAMES, s[w], n[w]) if m), flush=True)


ref = {}
if '--cpu' in sys.argv:
    t = time.time(); ref['K'] = eng.get_k(dm); print(f'gridk on {gridk.num_threads()} threads ({gridk.isa()}): K {time.time()-t:.1f} s', flush=True)
for split in (0., 1e-1, 1., 10., np.inf):
    for what in ('K', 'force') if '--force' in sys.argv else ('K',):
        lib.clear()
        t = time.time()
        with lib.replacing(eng, split=split):
            r = eng.get_k(dm) if what == 'K' else grad.exchange(eng, dm, mf.with_df.grids)
        t = time.time()-t
        table(what, split)
        r0 = ref.setdefault(what, r)
        if what == 'K':
            print(f'   largest error of K {abs(r-r0).max():.1e}, exchange energy {-short*np.vdot(r-r0, dm)/4:+.1e} Eh; {t:.0f} s with the CPU parts', flush=True)
        else:
            print(f'   largest error of the force {short*abs(r-r0).max()/4:.1e} Eh/bohr; {t:.0f} s with the CPU parts', flush=True)
