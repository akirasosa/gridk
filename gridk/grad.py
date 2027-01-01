"""Exact derivatives of the exchange and Coulomb energies of gridk, and PySCF gradient objects that use them.

The exchange energy is a sum over grid points that move with their atoms. Its derivative at a fixed density matrix D is
    dE = sum_g dw e + 2 w (dF . G) + w F.(dA).F,    F = X P D,  G = A F,  e = F . G,
with the terms from dw (Becke weights), from the basis functions and from the integrals, each including the motion of the
grid points. The derivative of the overlap fit P = (1 + s^-1 S)/2, s = sum_g w X^T X, is included.
"""
import ctypes as ct

import numpy as np
import scipy.linalg
from pyscf import lib, scf
from pyscf.dft.gen_grid import becke_lko, original_becke
from pyscf.grad import rhf as rhf_grad, rks as rks_grad, rohf as rohf_grad, roks as roks_grad, uhf as uhf_grad, uks as uks_grad

from . import xc
from .engine import _GROUP, BLK, _d, _i, _p, _ptr, _shell_atoms, _so, _workers, num_threads

_so.gridk_grad_k.restype, _so.gridk_grad_k.argtypes = ct.c_long, [_p, _i, _i, _i] + [_p]*7 + [_d, _d, _i]
_so.gridk_grad_j.restype, _so.gridk_grad_j.argtypes = None, [_p, _i, _i, _i] + [_p]*4 + [_d, _i]
_so.gridk_weight_grad.restype, _so.gridk_weight_grad.argtypes = None, [_i, _p, _p, ct.c_long] + [_p]*5 + [_i, _i]
_CHUNK = 64  # blocks held in memory at once; four arrays per basis function instead of one


def _by_atom(atoms, x, natm):
    out = np.zeros((natm, 3))
    np.add.at(out, atoms, x)
    return out


def _function_atoms(mol):
    """Atom of each basis function."""
    s = mol.aoslice_by_atom()
    return np.repeat(np.arange(mol.natm), s[:, 3]-s[:, 2])


def weight_response(grids, coords, weights, atoms, e):
    """sum_g (dw_g/dR_A) e_g for the molecular weights; atoms[g] is the owner of point g.

    PySCF's own derivative of the weights for K is not exact for atoms about 5 bohr apart (seen with PySCF 2.15.1).
    """
    if grids.becke_scheme not in (becke_lko, original_becke):
        raise NotImplementedError('forces with another partition of the grid')
    mol, n = grids.mol, grids.mol.natm
    if not len(coords) == len(weights) == len(atoms) == len(e) or len(atoms) and not 0 <= np.min(atoms) <= np.max(atoms) < n:
        raise ValueError('grid points without a valid atom')
    adj = np.zeros((n, n))
    if callable(grids.radii_adjust) and grids.atomic_radii is not None:
        f = grids.radii_adjust(mol, grids.atomic_radii)
        adj = np.array([[f(i, j, 0) if i > j else 0. for j in range(n)] for i in range(n)], float)
    xyz, coords, atoms, out = mol.atom_coords(), np.ascontiguousarray(coords), np.asarray(atoms, np.int32), np.empty((n, 3))
    _so.gridk_weight_grad(n, _ptr(xyz), _ptr(adj), len(weights), _ptr(coords), _ptr(weights), _ptr(atoms), _ptr(e), _ptr(out),
                          grids.becke_scheme is becke_lko, num_threads())
    return out


def exchange(eng, dm, grids):
    """Derivative of Tr(K[dm] dm) for each atom, at fixed dm. The engine needs the atom of each grid point."""
    use = eng.w.ravel() != 0
    atoms = eng.owner.ravel()[use]
    if atoms.min(initial=0) < 0:
        raise ValueError('the engine was built without the atom of each grid point')
    mol, nth, n, nc = eng.mol, num_threads(), eng.mol.nao, eng.c2s.shape[0]
    ao_atom = _function_atoms(mol)
    left, right = eng._factor(dm)
    sh_atom = _shell_atoms(mol)
    fsh = np.zeros((len(sh_atom), 3))
    e, gp = np.zeros((eng.nblk, BLK)), np.zeros((eng.nblk, 3, BLK))      # energy per weight, derivative for each point
    fao = [np.zeros((n, 3)) for _ in range(nth)]
    acc = [np.zeros((n, nc)) for _ in range(nth)] if eng.proj is not None else None
    m = min(_CHUNK, eng.nblk)
    buf_f, buf_g, buf_r, buf_w = np.empty((m, nc, BLK)), np.empty((m, nc, BLK)), np.empty((m, 3, BLK)), np.empty(m)
    f1 = np.empty_like(fsh)
    with _workers(nth) as ex:
        for b0 in range(0, eng.nblk, _CHUNK):
            b1 = min(b0+_CHUNK, eng.nblk)
            F, G, gR, wmax = buf_f[:b1-b0], buf_g[:b1-b0], buf_r[:b1-b0], buf_w[:b1-b0]

            def before(b):
                x, w, ix = eng._ao(b, min(b+_GROUP, b1), deriv=1)
                f = x[0] @ left[ix]
                f = f if right is None else f @ right.T
                big = np.abs(x.swapaxes(1, 2)).max(axis=(0, 1), initial=0)*np.abs(w)
                for j in range(len(f)//BLK):
                    s = slice(j*BLK, (j+1)*BLK)
                    F[b-b0+j], wmax[b-b0+j] = f[s].T, big[s].max()
                return b, x, w, ix
            parts = list(ex.map(before, range(b0, b1, _GROUP)))
            _so.gridk_grad_k(eng._h, b1-b0, nc, len(fsh), _ptr(eng.R[b0:b1]), _ptr(eng.w[b0:b1]), _ptr(F), _ptr(G), _ptr(gR),
                             _ptr(f1), _ptr(wmax), eng.thr, eng.single_limit(), nth)
            fsh += f1

            def after(k):
                for b, x, w, ix in parts[k::nth]:
                    s = slice(b-b0, b-b0+len(w)//BLK)
                    g = G[s].transpose(0, 2, 1).reshape(-1, nc)
                    if acc:
                        acc[k][ix] += (x[0]*w[:, None]).T @ g
                    h = (left[ix] @ (g if right is None else g @ right).T).T  # points of a function together, as in x
                    d = (x[1:]*(2*w[:, None]*h)).swapaxes(1, 2)  # component, function, point
                    fao[k][ix] -= d.sum(axis=2).T
                    e[b:b+len(w)//BLK] = np.einsum('bcg,bcg->bg', F[s], G[s])
                    gp[b:b+len(w)//BLK] = d.sum(axis=1).reshape(3, -1, BLK).transpose(1, 0, 2) - gR[s]*eng.w[b:b+len(w)//BLK, None]
            list(ex.map(after, range(nth)))
    out = np.zeros((mol.natm, 3))
    if eng.proj is not None:
        y = lib.dot(sum(acc), np.ascontiguousarray(eng.c2s))
        c = scipy.linalg.solve(eng._grid_overlap(), lib.dot(y, np.ascontiguousarray(dm)), assume_a='sym')
        ds = np.einsum('xij,ij->ix', mol.intor('int1e_ipovlp', comp=3), c+c.T)
        np.subtract.at(out, ao_atom, ds)
        c = lib.dot(c, np.ascontiguousarray((2*eng.proj-np.eye(n)).T))
        c = (c+c.T)*.5

        def fit(k):
            for b in range(k*_GROUP, eng.nblk, nth*_GROUP):
                x, w, ix = eng._ao(b, min(b+_GROUP, eng.nblk), deriv=1)
                h, s = (c[np.ix_(ix, ix)] @ x[0].T).T, slice(b, b+len(w)//BLK)
                e[s] -= np.einsum('gi,gi->g', h, x[0]).reshape(-1, BLK)
                d = (x[1:]*(2*w[:, None]*h)).swapaxes(1, 2)
                fao[k][ix] += d.sum(axis=2).T
                gp[s] -= d.sum(axis=1).reshape(3, -1, BLK).transpose(1, 0, 2)
        with _workers(nth) as ex:
            list(ex.map(fit, range(nth)))
    np.add.at(out, sh_atom, fsh)
    np.add.at(out, ao_atom, sum(fao))
    xyz = eng.R.transpose(0, 2, 1).reshape(-1, 3)[use]
    np.add.at(out, atoms, gp.transpose(0, 2, 1).reshape(-1, 3)[use])
    return out + weight_response(grids, xyz, eng.w.ravel()[use], atoms, e.ravel()[use])


def coulomb(cou, dm):
    """Derivative of Tr(J[dm] dm)/2 for each atom, at fixed dm."""
    if not cou.exact:
        raise NotImplementedError('forces with a nearly linearly dependent fitting basis')
    mol, aux, nc = cou.mol, cou.auxmol, cou.c2s.shape[0]
    d, c = cou._density(dm)
    c_cart, ao, ax = np.ascontiguousarray(cou.aux_c2s @ c), _shell_atoms(mol), _shell_atoms(aux)
    fo, fx = np.empty((len(ao), 3)), np.empty((len(ax), 3))
    _so.gridk_grad_j(cou._h, nc, len(ao), len(ax), _ptr(d), _ptr(c_cart), _ptr(fo), _ptr(fx), cou.thr, num_threads())
    out = _by_atom(ao, fo, mol.natm)+_by_atom(ax, fx, mol.natm)
    for a, (s0, s1, p, q) in enumerate(aux.aoslice_by_atom()):
        if s1 > s0:
            v = aux.intor('int2c2e_ip1', comp=3, shls_slice=(s0, s1, 0, aux.nbas))
            out[a] += np.einsum('xpq,p,q->x', v, c[p:q], c, optimize=True)
    return out


def functional(ni, mol, grids, code, dm, response):
    """Derivative of the exchange-correlation energy for each atom, at fixed dm. Without response, the grid stays."""
    shift, point, e = ni.forces(mol, grids, code, dm)
    out = _by_atom(_function_atoms(mol), shift, mol.natm)
    if response:
        use = grids.weights != 0
        xyz, w, atoms = grids.coords[use], grids.weights[use], grids.atm_idx[use]
        out += _by_atom(atoms, point[use]*w[:, None], mol.natm) + weight_response(grids, xyz, w, atoms, e[use])
    return out


class _GridKGradients:
    """The J and K terms and that of the functional are added per atom, without derivative matrices."""

    __name_mixin__ = 'GridK'

    def get_jk(self, mol=None, dm=None, hermi=0, omega=None):
        if not getattr(self, '_in_veff', False):
            raise NotImplementedError('gridk has forces only, no derivative matrices of J and K')
        dm = np.asarray(dm)
        zero = np.zeros(dm.shape[:-2]+(3,)+dm.shape[-2:])
        return zero, zero.copy()

    def get_j(self, mol=None, dm=None, hermi=0, omega=None):
        return self.get_jk(mol, dm)[0]

    get_k = get_j

    def get_veff(self, mol=None, dm=None):
        if dm is None:
            dm = self.base.make_rdm1()
        self._force = self.base.with_df.jk_force(self.base, dm)
        if isinstance(self.base, scf.hf.KohnShamDFT):
            veff = self._functional(mol or self.mol, dm)
            if veff is not None:
                return veff
        with lib.temporary_env(self, _in_veff=True):
            return super().get_veff(mol, dm)

    def _functional(self, mol, dm):
        """Add the forces of the functional. Returns the rest, which is nonlocal correlation from PySCF, as get_veff
        does, or None if PySCF has to do all of it."""
        mf, ni = self.base, self.base._numint
        grids, nlcgrids = rks_grad._initialize_grids(self)
        if not isinstance(ni, xc.NumInt) or not ni.can_force(mol, grids, mf.xc, dm, self.grid_response):
            return None
        self._force += functional(ni, mol, grids, mf.xc, dm, self.grid_response)
        veff, exc = np.zeros(np.shape(dm)[:-2]+(3, mol.nao, mol.nao)), np.zeros((mol.natm, 3))
        if mf.do_nlc():
            f = rks_grad.get_nlc_vxc_full_response if self.grid_response else rks_grad.get_nlc_vxc
            total = dm if np.ndim(dm) == 2 else dm[0]+dm[1]
            e, v = f(ni, mol, nlcgrids, mf.xc if ni.is_nlc(mf.xc) else mf.nlc, total, verbose=self.verbose,
                     max_memory=max(2000, self.max_memory*.9-lib.current_memory()[0]))
            veff += v
            exc = exc if e is None else e
        return lib.tag_array(veff, exc1_grid=exc)

    def extra_force(self, atom_id, envs):
        return super().extra_force(atom_id, envs) + self._force[atom_id]


def make(mf):
    if any(c.__name__ == 'HF1e' for c in type(mf).__mro__):  # one class for each kind of symmetry
        raise NotImplementedError('forces of one-electron methods, whose energy has no J and K')
    ks = isinstance(mf, scf.hf.KohnShamDFT)
    if isinstance(mf, scf.rohf.ROHF):  # before RHF, its base class
        mod = roks_grad if ks else rohf_grad
    elif isinstance(mf, scf.uhf.UHF):
        mod = uks_grad if ks else uhf_grad
    else:
        mod = rks_grad if ks else rhf_grad
    return lib.set_class(mod.Gradients(mf), (_GridKGradients, mod.Gradients))
