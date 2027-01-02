"""SCF on one GPU in mixed precision.

Products over grid points run in single precision. The action of K on the occupied orbitals, which is all that the energy
and the orbital gradient see, is summed on its own with smaller errors. Products that nearly dependent functions make
sensitive to rounding run in double precision, and so does everything at the end if the tolerance is below 1e-6 Hartree.
An iteration adds only the changes of J and of the functional's matrix, and close to convergence that of K.
Most iterations take K from a coarse grid, corrected with the one asked for as in pyscf_plugin.py.

Every density matrix is factor*sum_s c_s c_s^T with the occupied orbitals c_s of each spin; closed shells are one spin
with the factor 2. With device 'cpu' the same code runs without a GPU, to check values.
"""
import copy
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from pyscf import gto, lib as pyscf_lib
from pyscf.df.addons import make_auxmol
from pyscf.scf import uhf
from scipy.sparse import csr_matrix

from ..engine import _blocks, _cart_shells, BLK, SMALLEST, Engine
from ..grids import exchange_grids
from ..pyscf_plugin import Steps, exact_exchange
from .basis import F32, F64, Basis, Tables, free_memory, make_room
from .functional import Functional
from .library import Charges, ExchangePairs, load
from .prepare import partition_on

NUCLEUS = 1e15   # exponent of the s function that stands for a nucleus
K_SPLIT, J_SPLIT = .1, 1e-2  # bounds below which pairs are in single precision, for a tolerance of 1e-6 Hartree
K_BYTES = 1.2*2**30          # for F and G of the blocks that the K kernels work on at a time


class Clock:
    def __init__(self, dev):
        self.cuda, self.t, self.spent = dev == 'cuda', time.time(), {}

    def __call__(self, name):
        if self.cuda:
            torch.cuda.synchronize()
        t = time.time()
        self.spent[name] = self.spent.get(name, 0)+t-self.t
        self.t = t

    def __str__(self):
        return f'{sum(self.spent.values()):.1f} s: '+', '.join(f'{a} {b:.2f}' for a, b in self.spent.items())


def sparse(a, dev):
    """A sparse matrix and its transpose, for products with dense ones."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Sparse CSR')
        return [torch.as_tensor(np.ascontiguousarray(x), device=dev).to_sparse_csr() for x in (a, a.T)]


def symmetric_action(m, mc, c, s):
    """The symmetric matrix m, changed in place so that m c = mc for orbitals c that are orthonormal with the overlap s."""
    d, sc = mc-m @ c, s @ c
    t = d @ sc.T
    o = c.T @ d
    return m.add_(t).add_(t.T).sub_(sc @ ((o+o.T)/2) @ sc.T)


def relative_size(change, whole):
    """At most 1. The bounds for a change are smaller by this: with those for the whole, all of a small change would be in
    single precision or left out, and the errors would add up."""
    return min(1., float(change.norm()/whole.norm()))


class Exchange:
    """K on a grid, as gridk.Engine.get_k, from occupied orbitals."""

    def __init__(self, eng, basis, lib, s, spare, group=8, root=False):
        self.eng, self.dev, self.group = eng, basis.dev, group
        self.pairs = ExchangePairs(lib, eng)
        self.nc, self.c2s = self.pairs.nc, sparse(eng.c2s, self.dev)
        self.chunk = min(eng.nblk, max(1, int(K_BYTES/(20*BLK*self.nc))//group)*group)  # blocks at a time
        batches = [(eng.R[b:b+group].transpose(0, 2, 1).reshape(-1, 3).copy(), [len(eng.R[b:b+group])*BLK]) for b in range(0, eng.nblk, group)]
        self.w = torch.as_tensor(eng.w, device=self.dev)
        w = [self.w[b:b+group].ravel() for b in range(0, eng.nblk, group)]
        self.tables = Tables(basis, batches, 0, F64, 1e-9, spare+self.chunk*20*BLK*self.nc, [x.abs().sqrt() for x in w])
        self.wmax, sg = np.empty(eng.nblk), torch.zeros((basis.nao,)*2, dtype=F64, device=self.dev)
        for i, b in enumerate(range(0, eng.nblk, group)):
            (x, ix), = self.tables[i]
            x = x[0]
            self.wmax[b:b+group] = (x.abs().amax(1)*w[i].abs()).reshape(-1, BLK).amax(1).cpu().numpy() if len(ix) else 0
            sg[ix[:, None], ix] += x.T @ (x*w[i][:, None])
        if root:  # as with fit_overlap='root' of Engine
            low = torch.linalg.cholesky(s)
            half = torch.linalg.solve_triangular(low, sg, upper=False)
            e, v = torch.linalg.eigh(torch.linalg.solve_triangular(low, half.T, upper=False))
            v = torch.linalg.solve_triangular(low.T, v, upper=True)
            self.proj = (v/e.clamp(min=SMALLEST).sqrt()) @ (v.T @ s)
        else:
            self.chol = torch.linalg.cholesky(sg).cpu()  # for the forces
            self.proj = (torch.cholesky_solve(s, self.chol.to(self.dev))+torch.eye(len(s), dtype=F64, device=self.dev))/2
        self.last = {}  # for each spin: stage, orbitals and K of the last call

    def drop(self):
        """Free what only the SCF needs."""
        self.last = {}
        self.tables.drop()

    def buffers(self):
        make_room(self.dev, self.chunk*20*BLK*self.nc)
        return [torch.empty((self.chunk, self.nc, BLK), dtype=F64, device=self.dev) for _ in range(2)]

    def __call__(self, c, s, split, clock, stage=0, spin=0):
        """K for the density matrix 2 c c^T. s is the overlap if c is orthonormal, otherwise None.
        stage: 0, far from convergence; 1, close to it; 2, all products in double precision. From stage 1 on, only the
        change since the last call is added, to the same relative accuracy, so that its errors fade with it."""
        T, last = F64 if stage == 2 else F32, self.last.get(spin)
        if stage and last and last[0] == stage:
            _, old, k = last
            u, _, v = torch.linalg.svd(old.T @ (s @ c), full_matrices=False)
            old = old @ (u @ v)  # the same density matrix from orbitals that are closest to c
            d, m = c-old, (c+old)/2
            size = relative_size(d, c)
            k.add_(self.matrix(torch.cat([m, d], 1), torch.cat([d, m], 1), split*size, clock, T, screen=size)[0])
        else:
            last = None
            self.last.pop(spin, None)  # frees the old K before the new one is made
            k, kc = self.matrix(c, c, split, clock, T, action=s is not None)
            if s is not None:
                k = symmetric_action(k, kc, c, s)
        if stage:
            self.last[spin] = stage, c, k
        clock('K products')
        return k

    def matrix(self, left, right, split, clock, T, action=False, screen=1.):
        """K for the symmetric density matrix 2 left right^T, and with action its product with right, summed on its own."""
        nblk, n = self.eng.nblk, len(left)
        left, right = self.proj @ left, self.c2s[0] @ right
        r = right.to(T)
        a = torch.zeros((n, self.nc), dtype=F64, device=self.dev)
        if action:
            a1, a2 = torch.zeros_like(left), torch.zeros_like(right)
        F, G = self.buffers()
        for b0 in range(0, nblk, self.chunk):
            b1, psi = min(b0+self.chunk, nblk), []
            batches = range(b0//self.group, (b1+self.group-1)//self.group)
            for i in batches:
                b = i*self.group
                (x, ix), = self.tables[i]
                psi.append(x[0] @ left[ix])
                F[b-b0:b-b0+self.group][:b1-b] = 2*(r @ psi[-1].to(T).T).reshape(self.nc, -1, BLK).transpose(0, 1)
            make_room(self.dev, self.chunk*6*BLK*self.nc)
            clock('K products')
            self.pairs(b0, b1, F, G, self.wmax[b0:b1], split, screen=screen)
            clock('K integrals')
            for i, f in zip(batches, psi):
                b = i*self.group
                (x, ix), = self.tables[i]
                x, w = x[0], self.w[b:b+self.group].reshape(-1, 1)
                g = G[b-b0:b-b0+self.group][:b1-b].transpose(0, 1).reshape(self.nc, -1).to(T)
                a[ix] += ((x*w).to(T).T @ g.T).to(F64)
                if action:
                    a1[ix] += x.T @ ((g.T @ r).to(F64)*w)
                    a2 += (g @ (f*w).to(T)).to(F64)
        k = (self.c2s[1] @ a.T).T
        k = self.proj.T @ k  # in double precision: nearly dependent functions make its errors large
        return (k+k.T)/2, (self.proj.T @ a1+self.c2s[1] @ a2)/2 if action else None


class TwoGrids:
    """K_coarse[D]+K[D0]-K_coarse[D0] for each spin, with the density matrix D0 of the last iteration on the fine grid."""

    def __init__(self, fine, coarse):
        self.fine, self.coarse = fine, coarse
        self.correction = {}  # for each spin: the difference at D0, and the orbitals of D0

    def __call__(self, c, s, split, clock, stage, spin, fine):
        """K, what to add to Tr(K c c^T) for an energy whose derivative is K, and the change of the correction."""
        k = self.coarse(c, s, split, clock, stage, spin)
        if not fine:
            if spin not in self.correction:
                return k, 0., None
            x, c0 = self.correction[spin]
            return k+x, float(((x @ c)*c).sum()-((x @ c0)*c0).sum()), None
        new = self.fine(c, s, split, clock, stage, spin)
        x = new-k
        change = x-self.correction[spin][0] if spin in self.correction else x
        self.correction[spin] = x, c
        return new, 0., change

    def drop(self):
        """Free what only the SCF needs."""
        self.correction = {}
        self.fine.drop()
        self.coarse.drop()


class Integration:
    """Energy and matrices of the functional on its grid."""

    def __init__(self, grids, basis, functional, spare, group=4):
        self.dev, self.functional = basis.dev, functional
        use = np.flatnonzero(grids.weights)
        groups = _blocks(grids.coords[use])
        groups = [use[np.concatenate(groups[i:i+group])] for i in range(0, len(groups), group)]
        groups = [groups[i:i+4] for i in range(0, len(groups), 4)]
        self.sizes = [len(g) for b in groups for g in b]
        batches = [(grids.coords[np.concatenate(b)], [len(g) for g in b]) for b in groups]
        self.tables = Tables(basis, batches, int(functional.components > 1), F32, 1e-10, spare+2**28)
        self.index = np.concatenate([g for b in groups for g in b])  # the points of grids in the order of the batches
        self.w = torch.as_tensor(grids.weights[self.index], device=self.dev)
        self.last = None  # precise, wv and the matrices of the last call

    def drop(self):
        """Free what only the SCF needs."""
        self.last = None
        self.tables.drop()

    def __call__(self, cs, factor, clock, precise=0):
        """precise: 0, all products in single precision; 1, those for the density in double; 2, all,
        and the basis functions from then on."""
        if precise == 2 and self.tables.dtype != F64:
            self.tables.restart(F64)
        nc, T, n = self.functional.components, F64 if precise == 2 else F32, len(cs[0])
        rho = torch.empty((len(cs), nc, len(self.w)), dtype=F64, device=self.dev)
        at = 0
        for i in range(len(self.tables)):
            for x, ix in self.tables[i]:
                for c, out in zip(cs, rho):
                    f = (x.to(T) @ c[ix].to(T)).to(F64)
                    if precise == 1:  # the energy depends most on the density itself
                        f[0] = x[0].to(F64) @ c[ix]
                    r = factor*torch.einsum('xgi,gi->xg', f, f[0])
                    r[1:] *= 2
                    if nc == 5:
                        r = torch.cat([r, factor/2*(f[1:]**2).sum((0, 2))[None]])
                    out[:, at:at+r.shape[1]] = r
                at += x.shape[1]
        clock('XC products')
        e, wv = self.functional(rho)
        exc, electrons = float(e @ self.w), float(rho[:, 0].sum(0) @ self.w)
        wv = wv*self.w
        wv[:, 0] /= 2
        if nc == 5:
            wv[:, 4] /= 4
        clock('functional')
        # The matrices are linear in wv, so only its change is added. The rounding errors of the first sum stay, but they
        # no longer differ from one iteration to the next, which would keep the SCF from converging.
        add = self.last is not None and self.last[0] == precise
        if not add:
            self.last = None  # frees the matrices before new ones are made
        ms = self.last[2] if add else [torch.zeros((n, n), dtype=F64, device=self.dev) for _ in cs]
        change = wv-self.last[1] if add else wv
        self.last, at = (precise, wv, ms), 0
        for i in range(len(self.tables)):
            for x, ix in self.tables[i]:
                x = x.to(T)
                for v, m in zip(change[:, :, at:at+x.shape[1]].to(T), ms):
                    y = torch.einsum('xgi,xg->gi', x, v[:len(x)]).T @ x[0]
                    if nc == 5:
                        for d in x[1:]:
                            y += (d*v[4, :, None]).T @ d
                    m[ix[:, None], ix] += y.to(F64)
                at += x.shape[1]
        clock('XC products')
        return exc, electrons, [m+m.T for m in ms]


class Coulomb:
    """J by density fitting, as gridk.coulomb.Coulomb. The fitting functions are followed by the nuclei, whose
    charges are left out of J."""

    def __init__(self, mol, aux, lib, dev):
        self.mol, self.aux, self.dev = mol, aux, dev
        self.shells, c2s = _cart_shells(mol)
        (l, loc, ptr, ex, co, xyz), a = _cart_shells(aux)
        self.aux_c2s = csr_matrix(a)
        if l.max() > 5:
            raise NotImplementedError('fitting functions above h')
        self.nc, self.naux, n, e = len(c2s), len(a), mol.natm, np.full(mol.natm, NUCLEUS)
        i32 = np.int32
        nuclei = np.zeros(n, i32), np.arange(n, dtype=i32), np.arange(n+1, dtype=i32), e, (e/np.pi)**1.5, mol.atom_coords()
        self.fit = Charges(lib, self.shells, self.nc, (l, loc, ptr, ex, co, xyz))
        self.nuclei = Charges(lib, self.shells, self.nc, nuclei)
        self.both = np.append(l, nuclei[0]), np.append(loc, self.naux+nuclei[1]), np.append(ptr, ptr[-1]+nuclei[2][1:]), np.append(ex, e), np.append(co, nuclei[4]), np.vstack([xyz.reshape(-1, 3), nuclei[5]])
        self.lib, self.c2s = lib, sparse(c2s, dev)
        v = torch.as_tensor(aux.intor('int2c2e', hermi=1), device=dev)
        self.chol = torch.linalg.cholesky(v).cpu()

    def cartesian(self, d):
        return (self.c2s[0] @ (self.c2s[0] @ d).T).contiguous()

    def spherical(self, j):
        return self.c2s[1] @ (self.c2s[1] @ j).T

    def attraction(self):
        """Matrix of the potential of the nuclei."""
        j = torch.empty((self.nc,)*2, dtype=F64, device=self.dev)
        return self.spherical(self.nuclei.potential(-self.mol.atom_charges(), j, 0.))

    def coefficients(self, d, split):
        """Of the fitting functions, for a Cartesian density matrix."""
        rho = torch.as_tensor(self.aux_c2s.T @ self.fit.density(d, split))
        return torch.cholesky_solve(rho[:, None], self.chol)[:, 0].numpy()

    def __call__(self, d, split, clock):
        make_room(self.dev, self.fit.bytes)
        d = self.cartesian(d)
        c = self.coefficients(d, split)
        clock('J density')
        j = self.spherical(self.fit.potential(self.aux_c2s @ c, d, split))
        clock('J potential')
        return j


class Orbitals:
    """The lowest orbitals of a Fock matrix: in single precision first, then corrected in double."""

    small = 500  # below this size double precision alone is as fast

    def __init__(self, s):
        self.s = s
        e, u = torch.linalg.eigh(s)
        self.x = (u/e.sqrt())[:, e > 1e-6]  # as PySCF
        self.x32 = self.x.to(F32)

    def all(self, f):
        e, u = torch.linalg.eigh(self.x.T @ f @ self.x)
        return e, self.x @ u

    def orthonormal(self, c):
        for _ in range(2):
            c = c-c @ (c.T @ (self.s @ c)-torch.eye(c.shape[1], dtype=F64, device=c.device))/2
        return c

    def lowest(self, f, n, steps=2):
        if self.x.shape[1] < self.small or n == 0:
            return self.all(f)[1][:, :n].contiguous()
        e, u = torch.linalg.eigh((self.x.T @ f @ self.x).to(F32))  # x is large for nearly dependent functions
        v = self.x32 @ u
        c = self.orthonormal(v[:, :n].to(F64))
        gap = (e[n:, None]-e[None, :n]).clamp(min=.05)
        for _ in range(steps):  # remove what is left between occupied and empty orbitals
            fc = f @ c
            r = fc-self.s @ (c @ (c.T @ fc))
            scale = r.abs().max()
            c = self.orthonormal(c-(v[:, n:] @ ((v[:, n:].T @ (r/scale).to(F32))/gap)).to(F64)*scale)
        return c


class DIIS:
    """Pulay's extrapolation. An error F D S-S D F is kept as the two thin factors a b^T-b a^T."""

    def __init__(self, store, space=8):
        self.store, self.space, self.hist = store, space, []

    def shift(self, changes, x, s):
        """Add a matrix for each spin to the Fock matrices of earlier iterations, as if they had been built with it."""
        for fs, residuals, _, cs in self.hist:
            for i, (d, c) in enumerate(zip(changes, cs)):
                fs[i] = fs[i]+d.to(fs[i].device)
                dc = d @ c
                residuals[i] = residuals[i]+x.T @ (dc-(s @ c) @ (c.T @ dc))

    def __call__(self, fs, residuals, overlaps, cs):
        """fs: a matrix for each spin; residuals, overlaps: a and b for each spin; cs: the orbitals of fs."""
        self.hist = (self.hist+[([f.to(self.store) for f in fs], residuals, overlaps, cs)])[-self.space:]
        m, h = len(self.hist), self.hist
        if m == 1:
            return fs
        b = np.zeros((m+1, m+1))
        b[:m, m] = b[m, :m] = 1
        for p in range(m):
            for q in range(p+1):
                b[p, q] = b[q, p] = 2*sum(float(((ap.T @ aq)*(bp.T @ bq)).sum()-((ap.T @ bq)*(aq.T @ bp).T).sum())
                                          for ap, bp, aq, bq in zip(*h[p][1:3], *h[q][1:3]))
        w = np.linalg.lstsq(b, np.append(np.zeros(m), 1.), rcond=1e-15)[0][:m]
        out = []
        for i, f in enumerate(fs):
            t = float(w[-1])*f
            for a, v in zip(w, h[:-1]):
                t.add_(v[0][i].to(f.device), alpha=float(a))
            out.append(t)
        return out


class Device:
    """One molecule with its grids and settings on the GPU. mf comes from gridk.cosx."""

    def __init__(self, mf, dev='cuda', memory=None):
        self.mol, self.dev, self.clock = mf.mol, dev, Clock(dev)
        mol, df, ks = mf.mol, mf.with_df, hasattr(mf, 'xc')
        if max(mol.bas_angular(i) for i in range(mol.nbas)) > 3 or mol.cart:
            raise NotImplementedError('basis functions above f, or Cartesian ones')
        if mol.omega or ks and mf.do_nlc():
            raise NotImplementedError('a range-separated Coulomb term or a non-local correlation functional')
        if mol._pseudo or not np.isin(mol._atm[:, gto.NUC_MOD_OF], (gto.NUC_POINT, gto.NUC_ECP)).all():
            raise NotImplementedError('GTH pseudopotentials, and nuclei that are not points')
        unrestricted = isinstance(mf, uhf.UHF)
        self.nocc, self.factor = (mf.nelec, 1) if unrestricted else ([mol.nelectron//2], 2)
        self.scale, op = exact_exchange(mf)
        lib = load(0 if op[1] == 0 else 1 if op[0] == 0 else 2, dev)
        # the overlap is fitted on the device, so the engine is not one for the methods on the CPU
        with pyscf_lib.temporary_env(df, fit_ovlp=False, _engines={}), partition_on(dev), ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(mf.grids.build)] if ks and mf.grids.coords is None else []
            eng = pool.submit(df._get_engine, op) if self.scale else None
            coarse = pool.submit(self.coarse_engine, mol, op, df.tol) if self.scale and mf.two_grids else None
            coulomb = pool.submit(lambda: Coulomb(mol, make_auxmol(mol, df.auxbasis), lib, dev))
            s, t = (torch.as_tensor(mol.intor(i, hermi=1), device=dev) for i in ('int1e_ovlp', 'int1e_kin'))
            [j.result() for j in jobs]
            eng, coarse, self.coulomb = eng and eng.result(), coarse and coarse.result(), coulomb.result()
        self.grids, self.k_grids = copy.copy(mf.grids) if ks else None, df.grids  # the forces are for these points, also if mf.grids changes
        self.s, self.h = s, t+self.coulomb.attraction()
        if mol.has_ecp():
            self.h += torch.as_tensor(mol.intor('ECPscalar', hermi=1), device=dev)
        self.clock('integrals and grids on the CPU')
        self.orbitals = Orbitals(s)
        self.clock('eigen')
        n = mol.nao
        # the matrices of an iteration, the work space of eigh, and the integrals of J
        spare = (16+(5 if coarse else 2)*len(self.nocc))*8*n*n+2*self.coulomb.fit.bytes+2**29
        if memory is not None and dev == 'cuda':
            spare += max(0, torch.cuda.mem_get_info()[1]-int(memory*2**30))
        self.basis = Basis(mol, dev)
        functional = Functional(mf._numint, mf.xc, unrestricted) if ks else None
        # The first take the memory for their tables, so what runs in few iterations comes last.
        k_coarse = Exchange(coarse, self.basis, lib, s, spare, root=True) if coarse else None
        self.exchange = Exchange(eng, self.basis, lib, s, spare) if self.scale and not coarse else None
        self.clock('set up K')
        self.integration = Integration(mf.grids, self.basis, functional, spare) if ks and functional.components else None
        self.clock('set up XC')
        if coarse:
            if self.integration:
                for i in range(len(self.integration.tables)):
                    self.integration.tables[i]
            self.exchange = Exchange(eng, self.basis, lib, s, spare)
            self.clock('set up K')
        self.two = TwoGrids(self.exchange, k_coarse) if coarse else None
        self.store = 'cpu' if 8*8*n*n*len(self.nocc) > free_memory(dev)/8 else dev  # where DIIS keeps its matrices

    @staticmethod
    def coarse_engine(mol, op, tol):
        g = exchange_grids(mol, -1)
        return Engine(mol, g.coords, g.weights, *op, thr=tol, fit_overlap=False, atoms=g.atm_idx)

    def fock(self, cs, orthonormal, j, k_split, clock, precise, stage, fine=True):
        """Energy without the repulsion of the nuclei, electrons on the grid, and for each spin the Fock matrix. Then what
        a new correction of the coarse grid for K adds to the Fock matrices of earlier iterations, or an empty list."""
        out, energy, exc, electrons, changes = [], 0., 0., None, []
        for i, c in enumerate(cs):
            f = self.h+j
            hc = self.h @ c+(j @ c)/2
            if self.scale:
                overlap = self.s if orthonormal else None
                if self.two:
                    k, e, change = self.two(c, overlap, k_split, clock, stage, i, fine)
                    energy -= e*self.factor*self.scale/4
                    if change is not None:
                        changes.append(change*(-self.scale/2))
                else:
                    k = self.exchange(c, overlap, k_split, clock, stage, i)
                f -= k*(self.scale/2)
                hc -= (k @ c)*(self.scale/4)
            energy += self.factor*float((hc*c).sum())
            out.append(f)
        if self.integration:
            exc, electrons, v = self.integration(cs, self.factor, clock, precise)
            for f, x in zip(out, v):
                f += x
        return energy+exc, electrons, out, changes

    def scf(self, dm0, conv=1e-9, conv_grad=None, cycles=50, log=print):
        """Energy, whether it converged, occupied orbitals and the Fock matrices of these. The steps and the test are PySCF's."""
        clock, dev, s, x = self.clock, self.dev, self.s, self.orbitals.x
        conv_grad = conv**.5 if conv_grad is None else conv_grad
        self.tight = min(1., conv/1e-6)**.5  # narrows what runs in single precision, here and for the forces
        k_split, j_split = K_SPLIT*self.tight, J_SPLIT*self.tight
        cs, orthonormal = [], False
        if self.factor == 2 and np.ndim(getattr(dm0, 'mo_coeff', None)) == 2:
            keep = dm0.mo_occ > 0
            cs.append(torch.as_tensor(dm0.mo_coeff[:, keep]*(dm0.mo_occ[keep]/2)**.5, device=dev))
        dm0 = np.asarray(dm0)
        if dm0.ndim == 2 and self.factor == 1:
            dm0 = np.stack([dm0/2]*2)
        for d in dm0.reshape(len(self.nocc), *dm0.shape[-2:]) if not cs else ():  # d = factor c c^T
            e, u = torch.linalg.eigh(torch.as_tensor(d/self.factor, device=dev))
            cs.append((u*e.clamp(min=0).sqrt())[:, e > 1e-9])
        enuc, diis = self.mol.energy_nuc(), DIIS(self.store)
        j, last_d, last, ready, g, start = 0, 0, None, False, None, time.time()
        exact, steps = False, Steps(self.mol.natm)
        for it in range(1, cycles+2):
            if conv < 1e-6 and g is not None and g < 1e-3 or exact:  # a tolerance below the errors of single precision, and of adding up changes of J
                steps.fine_next = steps.fine_next or not exact  # the correction has errors of single precision too
                exact, j, last_d = True, 0, 0
            d = self.factor*sum(c @ c.T for c in cs)
            change = d-last_d
            j = j+self.coulomb(change, j_split*relative_size(change, d), clock)
            last_d = d
            del d, change
            near = g is not None and g < .05
            steps.fine_next = steps.fine_next or it > cycles
            fine = steps.begin()
            energy, electrons, fs, changes = self.fock(
                cs, orthonormal, j, k_split if near or exact or fine and self.two else max(k_split, 1.), clock,
                2 if exact else int(g is not None and g < .01), 2 if exact else int(near), fine)
            if changes:
                diis.shift(changes, x, s)
            energy += enuc
            a, b, g = [], [], None
            for f, c in zip(fs, cs):
                fc, sc = f @ c, s @ c
                a.append(x.T @ (fc-sc @ (c.T @ fc) if orthonormal else fc)), b.append(x.T @ sc)
            if orthonormal:
                g = self.factor*sum(float((y*y).sum()) for y in a)**.5
            log(f'cycle {it} E = {energy:.10f}'+('' if g is None else f'  |g| = {g:.2e}')
                + ('' if electrons is None else f'  electrons {electrons:.5f}')+f'  {time.time()-start:.1f} s')
            if ready or it > cycles:
                de = abs(energy-last)
                # with two grids, the energy before is from the coarse one, and its change a weak test
                ready = ready and (de < 10*conv and g < conv_grad if self.two else de < 10*conv or g < 3*conv_grad)
                if ready or it > cycles:
                    break
            ready = last is not None and g is not None and abs(energy-last) < conv and g < conv_grad
            if g is not None:
                steps.plan(g, conv_grad, ready)
            last = energy
            new = fs if ready else diis(fs, a, b, cs)
            clock('DIIS')
            cs, orthonormal = [self.orbitals.lowest(f, n) for f, n in zip(new, self.nocc)], True
            clock('eigen')
        for part in (self.two or self.exchange, self.integration):  # the forces need other tables, and another molecule the memory
            if part:
                part.drop()
        return energy, ready, cs, fs

