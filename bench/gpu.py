"""Time of an energy, and of its forces, with gridk.cuda: gpu.py MOLECULE [--xc wb97x] [--forces] [--memory GIB]"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from pyscf import gto

from gridk.cuda import cosx

p = argparse.ArgumentParser()
p.add_argument('molecule')
p.add_argument('--xc', default='wb97x')
p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--charge', type=int, default=0)
p.add_argument('--conv', type=float, default=1e-6)
p.add_argument('--forces', action='store_true')
p.add_argument('--memory', type=float, help='GiB to use at most')
p.add_argument('--save', help='file for the gradient')
a = p.parse_args()


def make(mol):
    mf = mol.KS(xc=a.xc)
    mf.grids.level, mf.conv_tol = 1, a.conv
    return cosx(mf, gpu_memory=a.memory)


water = make(gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59', basis=a.basis, verbose=0))  # compiles, and starts CUDA
t = time.time()
water.kernel()
water.nuc_grad_method().kernel()
print(f'start {time.time()-t:.1f} s', flush=True)
mol = gto.M(atom=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'molecules', a.molecule+'.xyz'), basis=a.basis, charge=a.charge, verbose=0)
print(f'gridk.cuda, {a.molecule}: {mol.natm} atoms, {mol.nao} functions, {torch.cuda.get_device_name()}', flush=True)
mf = make(mol)
mf.verbose, mf.stdout = 4, sys.stdout


def memory():
    """Of torch, and of the whole card at this moment."""
    free, total = torch.cuda.mem_get_info()
    return f'{torch.cuda.max_memory_allocated()/2**30:.1f} GiB at most in torch, {(total-free)/2**30:.1f} of {total/2**30:.1f} GiB in use'


t = time.time()
mf.kernel()
print(f'SCF converged {mf.converged}, E {mf.e_tot:.8f}, {time.time()-t:.1f} s; {memory()}', flush=True)
if a.forces:
    t, g = time.time(), mf.nuc_grad_method()
    g.verbose, g.stdout = 4, sys.stdout
    from unittest import mock
    with mock.patch.object(type(g), '_finalize', lambda s: None):  # which prints the forces
        de = g.kernel()
    print(f'forces {time.time()-t:.1f} s; {memory()}', flush=True)
    if a.save:
        np.save(a.save, de)
    print('gradient', ' '.join(f'{x:.7f}' for x in de[:20].ravel()), flush=True)
