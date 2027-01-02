"""Seminumerical exchange.

F = X P D,  G_n(g) = sum_l A_nl(g) F_l(g),  K = sym(P^T X^T w G)

X holds the basis functions on the grid and A the analytic potential integrals. The overlap fit P
corrects for the finite grid. It acts on both sides, so K is the derivative of the exchange energy
sum_g w F^T A F with respect to D, which exact analytic forces need.
"""
import ctypes as ct
import glob
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import scipy.linalg
from pyscf import lib
from threadpoolctl import threadpool_limits

_found = glob.glob(os.path.join(os.path.dirname(__file__), '_gridk*.so'))
if not _found:
    raise ImportError('the compiled part of gridk is missing: run "pip install ." in the source folder, '
                      'and start Python outside of it')
_so = ct.CDLL(_found[0])
_p, _i, _d = ct.c_void_p, ct.c_int, ct.c_double
_so.gridk_isa.restype, _so.gridk_isa.argtypes = ct.c_char_p, [ct.c_char_p]
_so.gridk_pairs.restype, _so.gridk_pairs.argtypes = _p, [_i] + [_p]*6 + [_d]*4
_so.gridk_free.argtypes = [_p]
_so.gridk_apply.restype, _so.gridk_apply.argtypes = ct.c_long, [_p, _i, _i] + [_p]*4 + [_d, _d, _i]
BLK, LMAX = _so.gridk_blk(), _so.gridk_lmax()
_GROUP = 8    # blocks that share one list of non-negligible basis functions
_CHUNK = 128  # blocks held in memory at once
# Contributions to K up to this multiple of the threshold are computed in single precision. This doubles the error of
# the elements of K, 1e-8 for ibuprofen with def2-TZVPD and the default threshold. The exchange energy of a chain of
# 42 atoms changed by 5e-8 Hartree, five times as much as by the threshold.
SINGLE = 1e7
# The smallest norm of an orthonormal combination of basis functions on a coarse grid that its fit makes up for.
SMALLEST = .01


_threads = int(os.environ.get('GRIDK_NUM_THREADS', 0))


def num_threads(n=None):
    """Threads in use; pass n to change it. The default is PySCF's number, or all cores if PySCF has no OpenMP."""
    global _threads
    if n is not None:
        _threads = int(n)
    if _threads > 0:
        return _threads
    return lib.num_threads() if _pyscf_has_openmp() else os.cpu_count()


def _pyscf_has_openmp():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # PySCF warns when it has none
        with lib.with_omp_threads(2):
            return lib.num_threads() == 2


@contextmanager
def _workers(n):
    """n Python threads, in each of which PySCF and BLAS use one thread."""
    # OpenMP keeps its number of threads per calling thread, so every worker has to set it
    serial = dict(initializer=lib.num_threads, initargs=(1,)) if _pyscf_has_openmp() else {}
    with threadpool_limits(1, 'blas'), ThreadPoolExecutor(n, **serial) as pool:
        yield pool


def isa(name=None):
    """Instruction set in use. Pass 'avx512', 'avx2' or 'generic' to change it for engines built afterwards."""
    r = _so.gridk_isa(name.encode() if name else None)
    if r is None:
        raise ValueError(f'{name} is not available on this machine')
    return r.decode()


def _ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data


def _cart_shells(mol):
    """Split general contractions; return shell arrays and the matrix from Cartesian to mol's functions."""
    l, loc, start, ex, co, xyz, mats, n = [], [], [0], [], [], [], [], 0
    for i in range(mol.nbas):
        li, nc = mol.bas_angular(i), (mol.bas_angular(i)+1)*(mol.bas_angular(i)+2)//2
        norm = np.sqrt((2*li+1)/(4*np.pi)) if li < 2 else 1.
        c = mol._libcint_ctr_coeff(i)*norm
        for k in range(c.shape[1]):
            keep = c[:, k] != 0
            l.append(li), loc.append(n), ex.append(mol.bas_exp(i)[keep]), co.append(c[keep, k]), xyz.append(mol.bas_coord(i))
            start.append(start[-1]+int(keep.sum()))
            n += nc
    t = np.eye(n) if mol.cart else mol.cart2sph_coeff()
    return (np.array(l, np.int32), np.array(loc, np.int32), np.array(start, np.int32), np.concatenate(ex),
            np.concatenate(co), np.array(xyz)), t


def _shell_atoms(mol):
    """Atom of each shell of _cart_shells."""
    return np.array([mol.bas_atom(i) for i in range(mol.nbas) for _ in range(mol.bas_nctr(i))])


def _blocks(xyz):
    """Split points into compact groups of at most BLK."""
    out, todo = [], [np.arange(len(xyz))]
    while todo:
        ix = todo.pop()
        if len(ix) <= BLK:
            out.append(ix)
            continue
        s = xyz[ix]
        o = ix[np.argsort(s[:, np.argmax(np.ptp(s, axis=0))], kind='stable')]
        h = max(1, len(o)//BLK//2)*BLK
        todo += [o[h:], o[:h]]
    return out


class Engine:
    """Exchange matrices for one molecule, grid and operator a/r + b erf(omega r)/r."""

    def __init__(self, mol, coords, weights, a=1., b=0., omega=0., thr=1e-9, fit_overlap=True, proj=None, atoms=None):
        if mol.nbas and max(mol.bas_angular(i) for i in range(mol.nbas)) > LMAX:
            raise NotImplementedError(f'angular momentum above {LMAX}')
        if b and omega <= 0:
            raise ValueError('omega must be positive')
        self.mol, self.thr, self.npair = mol, thr, 0
        self.single = None  # contributions below this are computed in single precision; None: SINGLE*thr
        shells, self.c2s = _cart_shells(mol)
        self._h = _so.gridk_pairs(len(shells[0]), *map(_ptr, shells), a, b, omega, 1e-12)
        keep = weights != 0
        coords, weights, atoms = coords[keep], weights[keep], np.full(keep.sum(), -1) if atoms is None else atoms[keep]
        bl = _blocks(coords)
        self.nblk = len(bl)
        self.R, self.w = np.empty((len(bl), 3, BLK)), np.zeros((len(bl), BLK))
        self.owner = np.full((len(bl), BLK), -1)  # atom that each point moves with
        for i, ix in enumerate(bl):
            k = len(ix)
            self.R[i, :, :k], self.R[i, :, k:], self.w[i, :k] = coords[ix].T, coords[ix[:1]].T, weights[ix]
            self.owner[i, :k] = atoms[ix]
        self._s = None  # numerical overlap, once computed
        self.proj = self._overlap_fit(fit_overlap == 'root') if fit_overlap and proj is None else proj

    def __reduce__(self):  # a copy would free the same C++ object twice
        raise TypeError(f'{type(self).__name__} cannot be copied or pickled')

    def __del__(self):
        if getattr(self, '_h', None):
            _so.gridk_free(self._h)

    def _ao(self, b0, b1, deriv=0):
        name = 'GTOval' if not deriv else 'GTOval_cart_deriv1' if self.mol.cart else 'GTOval_sph_deriv1'
        x = self.mol.eval_gto(name, self.R[b0:b1].transpose(0, 2, 1).reshape(-1, 3))
        w, x = self.w[b0:b1].ravel(), x.swapaxes(-1, -2)  # PySCF stores the points of each function together
        big = np.abs(x)
        big *= np.sqrt(np.abs(w))
        ix = np.flatnonzero(big.max(axis=-1).reshape(-1, self.mol.nao).max(axis=0) > 1e-9)
        return x[..., ix, :].swapaxes(-1, -2), w, ix

    def _grid_overlap(self):
        if self._s is not None:
            return self._s
        n, nth = self.mol.nao, num_threads()

        def part(k):
            s = np.zeros((n, n))
            for b in range(k*_GROUP, self.nblk, nth*_GROUP):
                x, w, ix = self._ao(b, min(b+_GROUP, self.nblk))
                s[np.ix_(ix, ix)] += x.T @ (x*w[:, None])
            return s
        with _workers(nth) as ex:
            self._s = sum(ex.map(part, range(nth)))
        return self._s

    def _overlap_fit(self, root):
        """P = (1 + S_grid^-1 S)/2. Used on both sides, it equals the overlap fit of Izsak and
        Neese (2011) to first order. With root, P = (S_grid^-1 S)^(1/2), for grids so coarse that nearly dependent
        functions would become much too large otherwise. The forces do not know this one."""
        s = self.mol.intor_symmetric('int1e_ovlp')
        if root:
            e, v = scipy.linalg.eigh(self._grid_overlap(), s)  # v^T s v = 1
            return (v/np.sqrt(e.clip(SMALLEST)) @ v.T) @ s
        p = scipy.linalg.solve(self._grid_overlap(), s, assume_a='sym')
        return (p+np.eye(len(p)))*.5

    def _factor(self, dm):
        """F = X left right^T in Cartesian functions; right is None if left is the product already."""
        n = self.mol.nao
        c, occ = getattr(dm, 'mo_coeff', None), getattr(dm, 'mo_occ', None)
        low_rank = c is not None and np.ndim(c) == 2 and np.count_nonzero(occ)*2 < n
        if low_rank:  # F = (X C) (C occ)^T
            c = c[:, occ != 0]
            left, right = c, self.c2s @ (c*occ[occ != 0])
        else:
            left, right = np.asarray(dm), self.c2s
        left = np.ascontiguousarray(left if self.proj is None else lib.dot(self.proj, np.asarray(left)))
        right = np.ascontiguousarray(right)
        if not low_rank:
            left, right = lib.dot(left, right.T), None
        return left, right

    def single_limit(self):
        return SINGLE*self.thr if self.single is None else self.single

    def get_k(self, dm):
        """K for one real symmetric density matrix."""
        nth, nc, n = num_threads(), self.c2s.shape[0], self.mol.nao
        left, right = self._factor(dm)
        acc = [np.zeros((n, nc)) for _ in range(nth)]
        self.npair, m = 0, min(_CHUNK, self.nblk)
        buf_f, buf_g, buf_w = np.empty((m, nc, BLK)), np.empty((m, nc, BLK)), np.empty(m)
        with _workers(nth) as ex:
            for b0 in range(0, self.nblk, _CHUNK):
                b1 = min(b0+_CHUNK, self.nblk)
                F, G, wmax = buf_f[:b1-b0], buf_g[:b1-b0], buf_w[:b1-b0]

                def before(b):
                    e = min(b+_GROUP, b1)
                    x, w, ix = self._ao(b, e)
                    f = x @ left[ix]
                    big = np.abs(x).max(axis=1, initial=0)*np.abs(w)
                    for j in range(e-b):
                        s = slice(j*BLK, (j+1)*BLK)
                        if right is not None:
                            np.dot(right, f[s].T, out=F[b-b0+j])
                        else:
                            F[b-b0+j] = f[s].T
                        wmax[b-b0+j] = big[s].max()
                    return b, e, (x*w[:, None]).T, ix
                parts = list(ex.map(before, range(b0, b1, _GROUP)))
                self.npair += _so.gridk_apply(self._h, b1-b0, nc, _ptr(self.R[b0:b1]), _ptr(F), _ptr(G), _ptr(wmax), self.thr,
                                               self.single_limit(), nth)

                def after(k):
                    for b, e, wx, ix in parts[k::nth]:
                        acc[k][ix] += wx @ G[b-b0:e-b0].transpose(0, 2, 1).reshape(-1, nc)
                list(ex.map(after, range(nth)))
        k = lib.dot(sum(acc), np.ascontiguousarray(self.c2s))
        if self.proj is not None:
            k = lib.dot(np.ascontiguousarray(self.proj.T), k)
        return (k+k.T)*.5
