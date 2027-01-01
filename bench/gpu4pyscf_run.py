"""The SCF and the forces of GPU4PySCF with the settings of device_scf.py: compare.py MOLECULE df|direct [--force]"""
import os
import sys
import time

import cupy
from gpu4pyscf import dft
from pyscf import gto

name, method = sys.argv[1:3]
water = gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59', basis='def2-tzvpd', verbose=0)


def make(mol):
    mf = dft.RKS(mol, xc='wb97x')
    mf.grids.level, mf.conv_tol = 1, 1e-6
    return mf.density_fit() if method == 'df' else mf


def done():
    cupy.cuda.Stream.null.synchronize()
    return time.time()


w = make(water)  # starts CUDA
w.kernel()
w.nuc_grad_method().kernel()
mol = gto.M(atom=f'{os.path.dirname(os.path.abspath(__file__))}/../bench/molecules/{name}.xyz', basis='def2-tzvpd', verbose=0)
print(f'GPU4PySCF {method}, {name}: {mol.natm} atoms, {mol.nao} functions', flush=True)
mf = make(mol)
t = done()
mf.callback = lambda e: print(f"{e['cycle']+1:3d} {float(e['e_tot']):.8f} {done()-t:.1f} s", flush=True)
mf.kernel()
print(f'converged {mf.converged}, E {float(mf.e_tot):.8f}, {done()-t:.1f} s; memory pool {cupy.get_default_memory_pool().total_bytes()/2**30:.1f} GiB', flush=True)
if '--force' in sys.argv:
    t = done()
    mf.nuc_grad_method().kernel()
    print(f'forces {done()-t:.1f} s', flush=True)
