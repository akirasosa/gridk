"""The integrals of src/cuda, compiled when they are first needed."""
import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from ..engine import _cart_shells, _ptr

_p, _i, _d = ct.c_void_p, ct.c_int, ct.c_double
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
_loaded = {}


def build(operator, dev='cuda'):
    """Compile the library for operator 0, 1/r; 1, erf(w r)/r; or 2, a/r + b erf(w r)/r. Returns its path.

    It is kept in $GRIDK_CACHE, by default ~/.cache/gridk. $NVCC can name the compiler."""
    if not os.path.isdir(_SRC):
        raise RuntimeError('the sources of the CUDA kernels are written when gridk is built; install it first')
    if dev == 'cpu':  # to check values without a GPU; optimization would take a minute
        cmd = [os.environ.get('CXX', 'c++'), '-std=c++20', '-O0', '-fopenmp', '-fPIC', '-shared', '-w', *os.environ.get('CXXFLAGS', '').split(), '-x', 'c++']
    else:
        nvcc = os.environ.get('NVCC') or shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        if not shutil.which(nvcc):
            raise RuntimeError('gridk.cuda compiles its kernels on first use and needs nvcc from the CUDA toolkit; set NVCC to its path')
        cmd = [nvcc, '-std=c++17', '-O3', '-arch=sm_%d%d' % torch.cuda.get_device_capability(), '-Xcompiler', '-fPIC', '-shared', '-w']
    cmd.append(f'-DOPERATOR={operator}')
    h = hashlib.sha256(' '.join(cmd).encode())
    for f in sorted(os.listdir(_SRC)):
        with open(os.path.join(_SRC, f), 'rb') as s:
            h.update(s.read())
    folder = os.environ.get('GRIDK_CACHE') or os.path.join(os.path.expanduser('~'), '.cache', 'gridk')
    path = os.path.join(folder, f'{dev}{operator}-{h.hexdigest()[:16]}.so')
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:  # complete before it gets its name
            out = os.path.join(tmp, 'lib.so')
            r = subprocess.run([*cmd, os.path.join(_SRC, 'seminumerical.cu'), '-o', out], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError('compilation of the CUDA kernels failed:\n'+(r.stderr or r.stdout)[-3000:])
            os.replace(out, path)
    return path


class Library:
    """K, J and their forces for arrays on the device. split: bound on what a shell pair adds, below which it is in
    single precision."""

    def __init__(self, path):
        self.so = so = ct.CDLL(path)
        so.gpu_create.restype, so.gpu_create.argtypes = _p, [_p, _i, _p, _p, _i]
        so.gpu_destroy.restype, so.gpu_destroy.argtypes = None, [_p]
        so.gpu_run.restype, so.gpu_run.argtypes = None, [_p, _i]+[_p]*7+[_d, _d]
        so.gpu_j_create.restype, so.gpu_j_create.argtypes = _p, [_i]+([_i]+[_p]*6)*2+[_d]
        so.gpu_j_density.restype = so.gpu_j_potential.restype = so.gpu_j_force.restype = so.gpu_j_destroy.restype = None
        so.gpu_j_density.argtypes = so.gpu_j_potential.argtypes = [_p, _p, _p, _d, _d]
        so.gpu_j_force.argtypes = [_p, _p, _p, _i, _i, _p, _p, _d, _d]
        so.gpu_j_destroy.argtypes, so.gpu_j_bytes.argtypes, so.gpu_j_bytes.restype = [_p], [_p], ct.c_longlong
        self._reclaim = ct.CFUNCTYPE(None)(torch.cuda.empty_cache)  # kept, as the library calls it when it runs out of memory
        so.gpu_init.restype, so.gpu_init.argtypes = None, [ct.CFUNCTYPE(None)]
        so.gpu_init(self._reclaim)
        self.check()

    def check(self):
        if self.so.gpu_failed():
            raise RuntimeError('the CUDA library failed, see the message above')


def load(operator, dev='cuda'):
    if dev != 'cpu':
        if dev != 'cuda' or torch.cuda.current_device():  # the tables of the library are on one device
            raise NotImplementedError('a GPU other than the first; choose it with CUDA_VISIBLE_DEVICES')
    if (operator, dev) not in _loaded:
        _loaded[operator, dev] = Library(build(operator, dev))
    return _loaded[operator, dev]


class ExchangePairs:
    """The shell pairs of a gridk.Engine on the device."""

    def __init__(self, lib, eng):
        self.lib, self.eng = lib, eng
        s = _cart_shells(eng.mol)[0]
        self.nsh, self.nc = len(s[0]), eng.c2s.shape[0]
        self._h = lib.so.gpu_create(eng._h, self.nsh, _ptr(s[0]), _ptr(s[1]), self.nc)
        lib.check()

    def __call__(self, b0, b1, F, G, wmax, split, gR=None, fsh=None, screen=1.):
        """G = A F for the blocks of points b0 to b1, and the derivatives of gridk_grad_k if gR and fsh are given.
        screen: a factor for the bound below which pairs are left out."""
        e = self.eng
        out = (_ptr(gR), _ptr(fsh)) if fsh is not None else (None, None)
        self.lib.so.gpu_run(self._h, b1-b0, _ptr(e.R[b0:b1]), _ptr(e.w[b0:b1]), F.data_ptr(), G.data_ptr(), *out, _ptr(wmax), e.thr*screen, split)
        self.lib.check()

    def __del__(self):
        if getattr(self, '_h', None):
            self.lib.so.gpu_destroy(self._h)


class Charges:
    """Pairs of orbital shells with s to h functions that carry charge: (P|ab)."""

    def __init__(self, lib, shells, nc, charges, thr=1e-11):
        self.lib, self.nsh, self.ncharge, self.thr = lib, len(shells[0]), len(charges[0]), thr
        self.size = int(charges[1][-1]+(charges[0][-1]+1)*(charges[0][-1]+2)//2)
        self._h = lib.so.gpu_j_create(nc, self.nsh, *map(_ptr, shells), self.ncharge, *map(_ptr, charges), 1e-13)
        lib.check()
        self.bytes = lib.so.gpu_j_bytes(self._h)

    def density(self, d, split):
        """sum_ab (P|ab) d_ab, in host memory."""
        out = np.empty(self.size)
        self.lib.so.gpu_j_density(self._h, d.data_ptr(), _ptr(out), self.thr, split)
        self.lib.check()
        return out

    def potential(self, c, j, split):
        """j_ab = sum_P (ab|P) c_P."""
        c = np.ascontiguousarray(c, float)
        self.lib.so.gpu_j_potential(self._h, _ptr(c), j.data_ptr(), self.thr, split)
        self.lib.check()
        return j

    def force(self, d, c, split):
        """Derivatives of sum_P c_P sum_ab (P|ab) d_ab by the centres of the orbital shells and of the charges."""
        fo, fx, c = np.empty((self.nsh, 3)), np.empty((self.ncharge, 3)), np.ascontiguousarray(c, float)
        self.lib.so.gpu_j_force(self._h, d.data_ptr(), _ptr(c), self.nsh, self.ncharge, _ptr(fo), _ptr(fx), self.thr, split)
        self.lib.check()
        return fo, fx

    def __del__(self):
        if getattr(self, '_h', None):
            self.lib.so.gpu_j_destroy(self._h)
