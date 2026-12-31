"""Density-fitted Coulomb matrix, with every three-centre integral recomputed on the fly."""
import ctypes as ct

import numpy as np
import scipy.linalg
from pyscf import lib

from .engine import LMAX, _cart_shells, _d, _i, _p, _ptr, _so, num_threads

_so.gridk_j_new.restype, _so.gridk_j_new.argtypes = _p, ([_i]+[_p]*6)*2 + [_d]
_so.gridk_j_free.argtypes = [_p]
_so.gridk_j_density.argtypes = _so.gridk_j_potential.argtypes = [_p, _i, _p, _p, _d, _i]
_so.gridk_j_density.restype = _so.gridk_j_potential.restype = None
LAUX = _so.gridk_laux()


class Coulomb:
    """J_mn = sum_PQ (mn|P) (P|Q)^-1 sum_kl (Q|kl) D_kl."""

    def __init__(self, mol, auxmol, thr=1e-11):
        for m, top in ((mol, LMAX), (auxmol, LAUX)):
            if max(m.bas_angular(i) for i in range(m.nbas)) > top:
                raise NotImplementedError(f'angular momentum above {top}')
        if auxmol.cart:  # the kernels rely on solid harmonics
            raise NotImplementedError('Cartesian fitting functions')
        self.thr, self.mol, self.auxmol = thr, mol, auxmol
        shells, self.c2s = _cart_shells(mol)
        aux, self.aux_c2s = _cart_shells(auxmol)
        self._h = _so.gridk_j_new(len(shells[0]), *map(_ptr, shells), len(aux[0]), *map(_ptr, aux), 1e-13)
        j2c = auxmol.intor('int2c2e', hermi=1)
        self.exact = True  # False if part of a nearly dependent fitting basis is left out
        try:
            self._solve = lambda b, f=scipy.linalg.cho_factor(j2c, lower=True): scipy.linalg.cho_solve(f, b)
        except scipy.linalg.LinAlgError:
            self.exact = False
            self._solve = lambda b, f=np.linalg.pinv(j2c, rcond=1e-12, hermitian=True): f @ b

    def __reduce__(self):  # a copy would free the same C++ object twice
        raise TypeError(f'{type(self).__name__} cannot be copied or pickled')

    def __del__(self):
        if getattr(self, '_h', None):
            _so.gridk_j_free(self._h)

    def _density(self, dm):
        """The Cartesian density matrix, and its coefficients in the fitting basis."""
        nc, nth = self.c2s.shape[0], num_threads()
        dm = np.asarray(dm)
        d = np.ascontiguousarray(lib.dot(lib.dot(self.c2s, np.ascontiguousarray(dm+dm.T)*.5), self.c2s.T))
        rho = np.empty(self.aux_c2s.shape[0])
        _so.gridk_j_density(self._h, nc, _ptr(d), _ptr(rho), self.thr, nth)
        return d, self._solve(self.aux_c2s.T @ rho)

    def get_j(self, dm):
        """J for one real density matrix. Only its symmetric part matters."""
        nc, nth = self.c2s.shape[0], num_threads()
        c, j = np.ascontiguousarray(self.aux_c2s @ self._density(dm)[1]), np.empty((nc, nc))
        _so.gridk_j_potential(self._h, nc, _ptr(c), _ptr(j), self.thr, nth)
        return lib.dot(lib.dot(np.ascontiguousarray(self.c2s.T), j), self.c2s)
