"""SCF on one GPU in mixed precision.

Products with the occupied orbitals run in double precision. Products of whole matrices run in single precision, and
their action on the occupied orbitals, which is all that the energy and the orbital gradient see, is then replaced by
the one in double precision. What stays in single precision touches pairs of empty orbitals only.

Every density matrix is factor*sum_s c_s c_s^T with the occupied orbitals c_s of each spin; closed shells are one spin
with the factor 2. With device 'cpu' the same code runs without a GPU, to check values.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import torch
from pyscf.df.addons import make_auxmol
from pyscf.dft import gen_grid, radi
from pyscf.scf import uhf
from scipy.sparse import csr_matrix

from ..engine import _blocks, _cart_shells, BLK
from .basis import F32, F64, Basis, Tables, free_memory, make_room
from .functional import Functional
from .library import Charges, ExchangePairs, load

NUCLEUS = 1e15   # exponent of the s function that stands for a nucleus
K_SPLIT, J_SPLIT = .1, 1e-2  # bounds below which pairs are in single precision, for a tolerance of 1e-6 Hartree
K_BYTES = 1.2*2**30          # for F and G of the blocks that the K kernels work on at a time


@contextmanager
def partition_on(dev):
    """Within this, PySCF's grids get the weights of Becke's partition from the device."""
    def weights(self, mol, tab=None, radii_adjust=None, atomic_radii=None, scheme=None, concat=True):
        if radii_adjust is not radi.treutler_atomic_radii_adjust or scheme is not gen_grid.original_becke or not concat:
            return before(self, mol, tab, radii_adjust, atomic_radii, scheme, concat)
        at, n = mol.atom_coords(), mol.natm
        f = radii_adjust(mol, atomic_radii)
        shift = torch.as_tensor(np.array([[f(i, j, 0.) for j in range(n)] for i in range(n)], dtype=float), device=dev)
        r, own = torch.as_tensor(at, device=dev), torch.eye(n, dtype=torch.bool, device=dev)
        over = 1/(torch.cdist(r, r)+own)
        coords, out, step = [], [], max(64, 2**28//(16*n*n))
        for i in range(n):
            x, v = tab[mol.atom_symbol(i)]
            coords.append(x+at[i])
            for a in range(0, len(x), step):
                d = torch.linalg.norm(torch.as_tensor(coords[-1][a:a+step], device=dev)[:, None]-r, dim=-1)
                g = (d[:, :, None]-d[:, None])*over
                g = g+shift*(1-g*g)
                for _ in range(3):
                    g = (3-g*g)*g/2
                p = torch.where(own, 1., (1-g)/2).prod(-1)
                out.append(torch.as_tensor(v[a:a+step], device=dev)*p[:, i]/p.sum(-1))
        return np.vstack(coords), torch.cat(out).cpu().numpy()
    before, gen_grid.Grids.get_partition = gen_grid.Grids.get_partition, weights
    try:
        yield
    finally:
        gen_grid.Grids.get_partition = before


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
    return [torch.as_tensor(np.ascontiguousarray(x), device=dev).to_sparse_csr() for x in (a, a.T)]


def symmetric_action(m, mc, c, s):
    """The symmetric matrix m, changed in place so that m c = mc for orbitals c that are orthonormal with the overlap s."""
    d, sc = mc-m @ c, s @ c
    t = d @ sc.T
    o = c.T @ d
    return m.add_(t).add_(t.T).sub_(sc @ ((o+o.T)/2) @ sc.T)


class Exchange:
    """K on a grid, as gridk.Engine.get_k, from occupied orbitals."""

    def __init__(self, eng, basis, lib, s, spare, group=8):
        self.eng, self.dev, self.group = eng, basis.dev, group
        self.pairs = ExchangePairs(lib, eng)
        self.nc, self.c2s = self.pairs.nc, sparse(eng.c2s, self.dev)
        self.chunk = min(eng.nblk, max(4, int(K_BYTES/(20*BLK*self.nc))//group)*group)  # blocks at a time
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
        self.chol = torch.linalg.cholesky(sg).cpu()  # for the forces
        self.proj = (torch.cholesky_solve(s, self.chol.to(self.dev))+torch.eye(len(s), dtype=F64, device=self.dev))/2
        self.proj32 = self.proj.to(F32)

    def buffers(self):
        make_room(self.dev, self.chunk*20*BLK*self.nc)
        return [torch.empty((self.chunk, self.nc, BLK), dtype=F64, device=self.dev) for _ in range(2)]

    def __call__(self, c, s, split, clock, exact=False):
        """K for the density matrix 2 c c^T. s is the overlap if c is orthonormal, otherwise None.
        exact: no single precision in the products."""
        T, nblk = F64 if exact else F32, self.eng.nblk
        left, right, n = self.proj @ c, self.c2s[0] @ c, len(c)
        r = right.to(T)
        a, a1, a2 = torch.zeros((n, self.nc), dtype=F64, device=self.dev), torch.zeros_like(c), torch.zeros_like(right)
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
            self.pairs(b0, b1, F, G, self.wmax[b0:b1], split)
            clock('K integrals')
            for i, f in zip(batches, psi):
                b = i*self.group
                (x, ix), = self.tables[i]
                x, w = x[0], self.w[b:b+self.group].reshape(-1, 1)
                g = G[b-b0:b-b0+self.group][:b1-b].transpose(0, 1).reshape(self.nc, -1).to(T)
                a[ix] += ((x*w).to(T).T @ g.T).to(F64)
                a1[ix] += x.T @ ((g.T @ r).to(F64)*w)
                a2 += (g @ (f*w).to(T)).to(F64)
        k = (self.c2s[1] @ a.T).T
        k = ((self.proj32 if T == F32 else self.proj).T @ k.to(T)).to(F64)
        k = (k+k.T)/2
        if s is not None:
            k = symmetric_action(k, (self.proj.T @ a1+self.c2s[1] @ a2)/2, c, s)
        clock('K products')
        return k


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
        self.w = torch.as_tensor(grids.weights[np.concatenate([g for b in groups for g in b])], device=self.dev)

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
        ms, at = [torch.zeros((n, n), dtype=F64, device=self.dev) for _ in cs], 0
        for i in range(len(self.tables)):
            for x, ix in self.tables[i]:
                x = x.to(T)
                for v, m in zip(wv[:, :, at:at+x.shape[1]].to(T), ms):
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
        e, u = torch.linalg.eigh(self.x32.T @ f.to(F32) @ self.x32)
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

    def __call__(self, fs, residuals, overlaps):
        """fs: a matrix for each spin; residuals, overlaps: a and b for each spin."""
        self.hist = (self.hist+[([f.to(self.store) for f in fs], residuals, overlaps)])[-self.space:]
        m, h = len(self.hist), self.hist
        if m == 1:
            return fs
        b = np.zeros((m+1, m+1))
        b[:m, m] = b[m, :m] = 1
        for p in range(m):
            for q in range(p+1):
                b[p, q] = b[q, p] = 2*sum(float(((ap.T @ aq)*(bp.T @ bq)).sum()-((ap.T @ bq)*(aq.T @ bp).T).sum())
                                          for ap, bp, aq, bq in zip(*h[p][1:], *h[q][1:]))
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
        unrestricted = isinstance(mf, uhf.UHF)
        self.nocc, self.factor = (mf.nelec, 1) if unrestricted else ([mol.nelectron//2], 2)
        omega, long, short = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin) if ks else (0, 1, 1)
        if omega == 0:
            self.scale, op = short, (1., 0., 0.)
        elif short == 0:
            self.scale, op = long, (0., 1., omega)
        else:
            self.scale, op = short, (1., (long-short)/short, omega)
        lib = load(0 if op[1] == 0 else 1 if op[0] == 0 else 2, dev)
        df.fit_ovlp, fit = False, df.fit_ovlp  # it is done on the device
        try:
            with partition_on(dev), ThreadPoolExecutor(3) as pool:
                jobs = [pool.submit(mf.grids.build)] if ks and mf.grids.coords is None else []
                eng = pool.submit(df._get_engine, op) if self.scale else None
                coulomb = pool.submit(lambda: Coulomb(mol, make_auxmol(mol, df.auxbasis), lib, dev))
                s, t = (torch.as_tensor(mol.intor(i, hermi=1), device=dev) for i in ('int1e_ovlp', 'int1e_kin'))
                [j.result() for j in jobs]
                eng, self.coulomb = eng and eng.result(), coulomb.result()
        finally:
            df.fit_ovlp = fit
        self.grids, self.k_grids = mf.grids if ks else None, df.grids
        self.s, self.h = s, t+self.coulomb.attraction()
        if mol.has_ecp():
            self.h += torch.as_tensor(mol.intor('ECPscalar', hermi=1), device=dev)
        self.clock('integrals and grids on the CPU')
        self.orbitals = Orbitals(s)
        self.clock('eigen')
        n = mol.nao
        # the matrices of an iteration, the work space of eigh, and the integrals of J
        spare = 16*8*n*n+2*self.coulomb.fit.bytes+2**29
        if memory is not None and dev == 'cuda':
            spare += max(0, torch.cuda.mem_get_info()[1]-int(memory*2**30))
        self.basis = Basis(mol, dev)
        functional = Functional(mf._numint, mf.xc, unrestricted) if ks else None
        self.exchange = Exchange(eng, self.basis, lib, s, spare) if self.scale else None
        self.clock('set up K')
        self.integration = Integration(mf.grids, self.basis, functional, spare) if ks and functional.components else None
        self.clock('set up XC')
        self.store = 'cpu' if 8*8*n*n*len(self.nocc) > free_memory(dev)/8 else dev  # where DIIS keeps its matrices

    def fock(self, cs, orthonormal, j, k_split, clock, precise, exact):
        """Energy without the repulsion of the nuclei, electrons on the grid, and for each spin the Fock matrix."""
        out, energy, exc, electrons = [], 0., 0., None
        for c in cs:
            f = self.h+j
            hc = self.h @ c+(j @ c)/2
            if self.scale:
                k = self.exchange(c, self.s if orthonormal else None, k_split, clock, exact)
                f -= k*(self.scale/2)
                hc -= (k @ c)*(self.scale/4)
            energy += self.factor*float((hc*c).sum())
            out.append(f)
        if self.integration:
            exc, electrons, v = self.integration(cs, self.factor, clock, precise)
            for f, x in zip(out, v):
                f += x
        return energy+exc, electrons, out

    def scf(self, dm0, conv=1e-9, conv_grad=None, cycles=50, log=print):
        """Energy, whether it converged, occupied orbitals and the Fock matrices of these. The steps and the test are PySCF's."""
        clock, dev, s, x = self.clock, self.dev, self.s, self.orbitals.x
        conv_grad = conv**.5 if conv_grad is None else conv_grad
        tight = min(1., conv/1e-6)**.5
        k_split, j_split = K_SPLIT*tight, J_SPLIT*tight
        dm0 = np.asarray(dm0)
        cs, orthonormal = [], False
        for d in dm0.reshape(-1, *dm0.shape[-2:]):  # d = factor c c^T
            e, u = torch.linalg.eigh(torch.as_tensor(d/self.factor, device=dev))
            cs.append((u*e.clamp(min=0).sqrt())[:, e > 1e-9])
        enuc, diis = self.mol.energy_nuc(), DIIS(self.store)
        j, last_d, last, ready, g, start = 0, 0, None, False, None, time.time()
        for it in range(1, cycles+2):
            d = self.factor*sum(c @ c.T for c in cs)
            j = j+self.coulomb(d-last_d, j_split, clock)
            last_d = d
            del d
            near = g is not None and g < .05
            exact = conv < 1e-7 and g is not None and g < 1e-3
            energy, electrons, fs = self.fock(cs, orthonormal, j, k_split if near or exact else max(k_split, 1.), clock,
                                              2 if exact else int(g is not None and g < .01), exact)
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
                break
            ready = last is not None and g is not None and abs(energy-last) < conv and g < conv_grad
            last = energy
            new = fs if ready else diis(fs, a, b)
            clock('DIIS')
            cs, orthonormal = [self.orbitals.lowest(f, n) for f, n in zip(new, self.nocc)], True
            clock('eigen')
        return energy, ready, cs, fs

