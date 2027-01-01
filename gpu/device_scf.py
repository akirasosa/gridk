"""A whole closed-shell SCF with a range-separated hybrid on one GPU, in mixed precision.

Products with the occupied orbitals run in double precision. Products of whole matrices run in single precision, and
their action on the occupied orbitals, which is all that the energy and the orbital gradient see, is then replaced by
the one in double precision. What stays in single precision touches pairs of empty orbitals only.

Torch does the linear algebra, and seminumerical.cu the integrals. With device 'cpu' and the library compiled as C++,
the same code runs without a GPU, to check values.
"""
import ctypes as ct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch

from pyscf.dft import gen_grid, radi
from pyscf.df.addons import make_auxmol
from pyscf.gto.mole import cart2sph

from functional import wb97x
from gridk.engine import _blocks, _cart_shells, _ptr, BLK
from device import Library

P, I, D = ct.c_void_p, ct.c_int, ct.c_double
F32, F64 = torch.float32, torch.float64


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
        coords, out = [], []
        for i in range(n):
            x, v = tab[mol.atom_symbol(i)]
            coords.append(x+at[i])
            for a in range(0, len(x), 2048):
                d = torch.linalg.norm(torch.as_tensor(coords[-1][a:a+2048], device=dev)[:, None]-r, dim=-1)
                g = (d[:, :, None]-d[:, None])*over
                g = g+shift*(1-g*g)
                for _ in range(3):
                    g = (3-g*g)*g/2
                p = torch.where(own, 1., (1-g)/2).prod(-1)
                out.append(torch.as_tensor(v[a:a+2048], device=dev)*p[:, i]/p.sum(-1))
        return np.vstack(coords), torch.cat(out).cpu().numpy()
    before, gen_grid.Grids.get_partition = gen_grid.Grids.get_partition, weights
    try:
        yield
    finally:
        gen_grid.Grids.get_partition = before


class Basis:
    """Basis functions, and their first and second derivatives, at grid points."""

    def __init__(self, mol, dev):
        self.dev, self.nao, self.parts = dev, mol.nao, []
        loc = mol.ao_loc_nr()
        for l in range(4):
            r, e, c, at = [], [], [], []
            for i in range(mol.nbas):
                if mol.bas_angular(i) == l:
                    co = mol._libcint_ctr_coeff(i)
                    for k in range(co.shape[1]):
                        keep = co[:, k] != 0
                        r.append(mol.bas_coord(i)), e.append(mol.bas_exp(i)[keep]), c.append(co[keep, k]), at.append(loc[i]+k*(2*l+1))
            if not r:
                continue
            n = max(map(len, e))
            pad = lambda v, x: np.array([np.append(a, np.full(n-len(a), x)) for a in v])
            powers = np.array([(x, y, l-x-y) for x in range(l, -1, -1) for y in range(l-x, -1, -1)])
            norm = np.sqrt((2*l+1)/(4*np.pi)) if l < 2 else 1.
            t = np.eye(2*l+1) if l < 2 else cart2sph(l, normalized='sp')
            to = lambda a: torch.as_tensor(np.asarray(a), device=dev)
            # distance beyond which a shell is below 1e-10
            far = np.linspace(0, 40, 801)
            reach = [far[np.flatnonzero((abs(ci)[:, None]*np.exp(-ei[:, None]*far**2)).sum(0)*np.maximum(far, 1)**l > 1e-10)[-1]] for ei, ci in zip(e, c)]
            self.parts.append((l, to(np.array(r)), to(pad(e, 1.)), to(pad(c, 0.)*norm), np.array(at), np.array(reach), np.array(r), to(powers), to(t)))

    def __call__(self, pts, deriv=0):
        """[component][point, function] and the functions that reach these points. The components are the value,
        x, y, z, xx, xy, xz, yy, yz and zz, as far as deriv goes."""
        box, out, ix = (pts.min(0).values.cpu().numpy(), pts.max(0).values.cpu().numpy()), [], []
        for l, r, e, c, at, reach, rh, powers, t in self.parts:
            s = np.flatnonzero(np.linalg.norm(np.maximum(0, np.maximum(box[0]-rh, rh-box[1])), axis=1) < reach)
            if not len(s):
                continue
            k = torch.as_tensor(s, device=self.dev)
            d = pts[:, None]-r[k]
            g = torch.exp(-e[k]*(d*d).sum(-1)[..., None])*c[k]
            rad = [(g*(-2*e[k])**i).sum(-1)[..., None] for i in range(deriv+1)]
            pw = [torch.zeros_like(d), torch.zeros_like(d), torch.ones_like(d)]  # from the power -2, whose factor is zero
            for _ in range(l):
                pw.append(pw[-1]*d)
            pw = torch.stack(pw, 2)                         # point, shell, power, direction
            f = [pw[..., powers[:, i]+2, i] for i in range(3)]
            f1 = [pw[..., powers[:, i]+1, i]*powers[:, i] for i in range(3)] if deriv else None
            mono = f[0]*f[1]*f[2]
            x = [mono*rad[0]]
            low = [f1[i]*f[(i+1) % 3]*f[(i+2) % 3] for i in range(3)] if deriv else ()
            for i in range(len(low)):
                x.append(mono*(d[..., i:i+1]*rad[1])+low[i]*rad[0])
            for i in range(3) if deriv > 1 else ():
                for j in range(i, 3):
                    di, dj, o = d[..., i:i+1], d[..., j:j+1], f[3-i-j] if i != j else None
                    m = f1[i]*f1[j]*o if i != j else pw[..., powers[:, i], i]*(powers[:, i]*(powers[:, i]-1))*f[(i+1) % 3]*f[(i+2) % 3]
                    x.append(m*rad[0]+(low[i]*dj+low[j]*di+(mono if i == j else 0))*rad[1]+mono*(di*dj*rad[2]))
            x = torch.stack(x)                              # component, point, shell, Cartesian
            out.append((x @ t).reshape(len(x), len(pts), -1)), ix.append((at[s][:, None]+np.arange(2*l+1)).ravel())
        return torch.cat(out, -1), np.concatenate(ix)


class Exchange:
    """K on a grid, as gridk.Engine.get_k, for one set of occupied orbitals."""

    products = F32  # for those whose both sides are as long as the basis

    def __init__(self, eng, basis, lib, s, group=8):
        self.eng, self.lib, self.dev, self.h = eng, lib, basis.dev, lib.handle(eng)
        self.c2s, self.nc = torch.as_tensor(eng.c2s, device=self.dev), eng.c2s.shape[0]
        self.parts, self.wmax = [], np.empty(eng.nblk)
        sg = torch.zeros((basis.nao,)*2, dtype=F64, device=self.dev)
        for b in range(0, eng.nblk, group):
            e = min(b+group, eng.nblk)
            w = torch.as_tensor(eng.w[b:e].ravel(), device=self.dev)
            x, ix = basis(torch.as_tensor(eng.R[b:e].transpose(0, 2, 1).reshape(-1, 3).copy(), device=self.dev))
            x = x[0]
            big = x.abs()
            keep = ((big*w.abs().sqrt()[:, None]).max(0).values > 1e-9).nonzero()[:, 0]
            x, ix = x[:, keep].contiguous(), torch.as_tensor(ix, device=self.dev)[keep]
            self.wmax[b:e] = (x.abs().max(1).values*w.abs()).reshape(e-b, BLK).max(1).values.cpu().numpy()
            sg[ix[:, None], ix] += x.T @ (x*w[:, None])
            self.parts.append((b, e, x, w, ix, (x*w[:, None]).to(F32)))
        self.overlap = sg.cpu()  # for the forces
        self.proj = (torch.linalg.solve(sg, s)+torch.eye(len(s), dtype=F64, device=self.dev))/2
        chunk = 256 if eng.nblk > 1024 else eng.nblk  # blocks that are in memory at once
        self.chunks = [[p for p in self.parts if b <= p[0] < b+chunk] for b in range(0, eng.nblk, chunk)]
        self.F, self.G = (torch.zeros((chunk, self.nc, BLK), dtype=F64, device=self.dev) for _ in range(2))

    def __call__(self, c, s, split, clock):
        """K for the density matrix 2 c c^T. s is the overlap if c is orthonormal, otherwise None."""
        T = self.products
        left, right, n = self.proj @ c, self.c2s @ c, len(c)
        r, self.lib.split = right.to(T), split
        a, a1, a2 = torch.zeros((n, self.nc), dtype=F64, device=self.dev), torch.zeros_like(c), torch.zeros_like(right)
        for parts in self.chunks:
            b0, b1, psi = parts[0][0], parts[-1][1], []
            for b, e, x, w, ix, _ in parts:
                f = x @ left[ix]
                psi.append(f)
                self.F[b-b0:e-b0] = 2*(r @ f.to(T).T).reshape(self.nc, e-b, BLK).transpose(0, 1)
            self.G.zero_()
            if self.dev == 'cuda' and len(self.chunks) > 1:
                torch.cuda.empty_cache()
            clock('K products')
            self.lib.run(self.h, b1-b0, _ptr(self.eng.R[b0:b1]), None, self.F.data_ptr(), self.G.data_ptr(), None, None, _ptr(self.wmax[b0:b1]), self.eng.thr, 1)
            clock('K integrals')
            for (b, e, x, w, ix, xw), f in zip(parts, psi):
                g = self.G[b-b0:e-b0].transpose(0, 1).reshape(self.nc, -1)
                a[ix] += (xw.T @ g.to(F32).T).to(F64)
                a1[ix] += x.T @ ((g.to(T).T @ r).to(F64)*w[:, None])
                a2 += (g.to(T) @ (f*w[:, None]).to(T)).to(F64)
        k = self.proj.T @ (a @ self.c2s)
        k = (k+k.T)/2
        if s is not None:
            k = corrected(k, (self.proj.T @ a1+self.c2s.T @ a2)/2, c, s)
        clock('K products')
        return k


def corrected(m, mc, c, s):
    """The symmetric matrix m, changed so that m c = mc for orthonormal orbitals c."""
    d, sc = mc-m @ c, s @ c
    t = d @ sc.T
    o = c.T @ d
    return m+t+t.T-sc @ ((o+o.T)/2) @ sc.T


class Functional:
    """Exchange-correlation energy and matrix of wB97X."""

    def __init__(self, grids, basis, group=4):
        self.dev, self.parts, order = basis.dev, [], []
        use = np.flatnonzero(grids.weights)
        b = _blocks(grids.coords[use])
        for i in range(0, len(b), 4*group):
            g = [use[np.concatenate(b[j:j+group])] for j in range(i, min(i+4*group, len(b)), group)]
            order += g
            x, ix = basis(torch.as_tensor(grids.coords[np.concatenate(g)], device=self.dev), 1)
            ix, at = torch.as_tensor(ix, device=self.dev), 0
            for k in map(len, g):
                keep = (x[:, at:at+k].abs().amax((0, 1)) > 1e-10).nonzero()[:, 0]
                self.parts.append((x[:, at:at+k, keep].to(F32), ix[keep], k))
                at += k
        self.w = torch.as_tensor(grids.weights[np.concatenate(order)], device=self.dev)

    def __call__(self, c, n, clock, exact=F32, rough=False):
        rho = []
        for x, ix, _ in self.parts:
            f = x.to(exact) @ c[ix].to(exact)
            f = f.to(F64)
            if not rough:  # the energy depends most on the density itself
                f[0] = x[0].to(F64) @ c[ix]
            r = 2*(f*f[0]).sum(-1)
            r[1:] *= 2
            rho.append(r)
        rho = torch.cat(rho, 1)
        clock('XC products')
        e, v = wb97x(rho)
        exc, electrons, wv = (e*self.w).sum(), rho[0] @ self.w, v*self.w
        wv[0] /= 2
        clock('functional')
        m, at = torch.zeros((n, n), dtype=F64, device=self.dev), 0
        for x, ix, k in self.parts:
            y = torch.einsum('xgi,xg->gi', x.to(exact), wv[:, at:at+k].to(exact))
            m[ix[:, None], ix] += (y.T @ x[0].to(exact)).to(F64)
            at += k
        clock('XC products')
        return float(exc), float(electrons), m+m.T


class Coulomb:
    """J by density fitting, as gridk.coulomb.Coulomb."""

    def __init__(self, mol, aux, lib, dev):
        so, self.dev = lib.so, dev
        so.gpu_j_create.restype, so.gpu_j_create.argtypes = P, [I]+([I]+[P]*6)*2+[D]
        so.gpu_j_density.argtypes = so.gpu_j_potential.argtypes = [P, P, P, D, D, P]
        s, c2s = _cart_shells(mol)
        a, self.aux_c2s = _cart_shells(aux)
        self.so, self.nc, self.c2s = so, len(c2s), torch.as_tensor(c2s, device=dev)
        self.h = so.gpu_j_create(self.nc, len(s[0]), *map(_ptr, s), len(a[0]), *map(_ptr, a), 1e-13)
        self.mol, self.aux, self.shells = mol, aux, s
        self.chol = torch.linalg.cholesky(torch.as_tensor(aux.intor('int2c2e', hermi=1), device=dev))
        self.count = np.zeros((2, 2), np.int64)

    def __call__(self, d, split, clock, thr=1e-11):
        d = (self.c2s @ d @ self.c2s.T).contiguous()
        rho, j = np.empty(len(self.aux_c2s)), torch.empty_like(d)
        self.so.gpu_j_density(self.h, d.data_ptr(), _ptr(rho), thr, split, _ptr(self.count))
        b = torch.as_tensor(self.aux_c2s.T @ rho, device=self.dev)[:, None]
        c = np.ascontiguousarray(self.aux_c2s @ torch.cholesky_solve(b, self.chol)[:, 0].cpu().numpy())
        clock('J density')
        self.so.gpu_j_potential(self.h, _ptr(c), j.data_ptr(), thr, split, _ptr(self.count[1:]))
        j = self.c2s.T @ j @ self.c2s
        clock('J potential')
        return j


class Clock:
    def __init__(self, dev):
        self.cuda, self.t, self.spent, self.start = dev == 'cuda', time.time(), {}, time.time()

    def __call__(self, name):
        if self.cuda:
            torch.cuda.synchronize()
        t = time.time()
        self.spent[name] = self.spent.get(name, 0)+t-self.t
        self.t = t


def lowest(f, x, clock):
    """Orbital energies and orbitals of f in the orthonormal basis x."""
    e, u = torch.linalg.eigh(x.T @ f @ x)
    clock('eigen')
    return e, x @ u


def scf(mol, library, dev='cuda', conv=1e-6, k_split=.1, j_split=1e-2, level=1, cycles=30, polish=0., say=print):
    """Energy, orbitals and times of wB97X. The steps and the test of convergence are those of PySCF.

    Until the orbital gradient is below .05, a wider share of K is in single precision. Below polish, the products
    of the functional are in double precision."""
    import gridk
    clock = Clock(dev)
    lib = Library(library)
    to = lambda a: torch.as_tensor(np.asarray(a), device=dev)
    mf = mol.KS(xc='wb97x')
    mf.grids.level = level
    df = gridk.cosx(mf).with_df
    df.fit_ovlp = False
    omega, long, short = mf._numint.rsh_and_hybrid_coeff('wb97x')

    def pairs():
        eng = df._get_engine((1., (long-short)/short, omega))
        lib.handle(eng)
        return eng
    nocc, enuc = mol.nelectron//2, mol.energy_nuc()
    with partition_on(dev), ThreadPoolExecutor(3) as pool:  # on the CPU
        grids, eng = pool.submit(mf.grids.build), pool.submit(pairs)
        coulomb = pool.submit(lambda: Coulomb(mol, make_auxmol(mol, df.auxbasis), lib, dev))
        s, h, d0 = to(mf.get_ovlp()), to(mf.get_hcore()), to(mf.get_init_guess(key='minao'))
        grids.result()
        eng, coulomb = eng.result(), coulomb.result()
    clock('set up on the CPU')
    basis = Basis(mol, dev)
    exchange = Exchange(eng, basis, lib, s)
    clock('set up K')
    functional = Functional(mf.grids, basis)
    clock('set up XC')
    e, u = torch.linalg.eigh(s)
    x = (u/e.sqrt())[:, e > 1e-6]  # as PySCF
    # orbitals of the guess: d0 = 2 c c^T
    e, u = torch.linalg.eigh(d0)
    c, orthonormal = (u*(e.clamp(min=0)/2).sqrt())[:, e > 1e-9], False
    clock('eigen')
    d, j, dj, hist, last, ready, g = 2*c @ c.T, 0, 0, [], None, False, None
    store = 'cpu' if mol.natm > 100 else dev  # the history of DIIS
    for it in range(1, cycles+1):
        if dev == 'cuda' and mol.natm > 100:
            torch.cuda.empty_cache()  # the library allocates from the same memory
        j = j+coulomb(d-dj, j_split, clock)
        dj = d
        k = exchange(c, s if orthonormal else None, k_split if k_split == 0 or g is not None and g < .05 else max(k_split, 1.), clock)
        exc, n, vxc = functional(c, len(s), clock, F64 if g is not None and g < polish else F32, g is None or g > .01)
        f = h+j-k*(short/2)+vxc
        energy = float((h*d).sum()+(j*d).sum()/2-(k*d).sum()*short/4)+exc+enuc
        g = None
        if orthonormal:
            fc, sc = f @ c, s @ c
            r = fc-sc @ (c.T @ fc)
            g = 2*float(torch.linalg.norm(x.T @ r))  # as PySCF: twice the block between occupied and empty orbitals
            t = fc @ sc.T
            hist = (hist+[(f.to(store), (x.T @ (t-t.T) @ x).to(store))])[-8:]
        else:
            t = f @ d @ s
            hist = [(f.to(store), (x.T @ (t-t.T)/2 @ x).to(store))]
        done = ready
        say(f'{it:3d} {energy:.8f} gradient {g or 0:.1e} electrons {n:.5f} {time.time()-clock.start:.1f} s', flush=True)
        if done:
            break
        ready = last is not None and g is not None and abs(energy-last) < conv and g < conv**.5
        last = energy
        if len(hist) > 1 and not ready:
            m = len(hist)
            b = np.zeros((m+1, m+1))
            b[:m, m] = b[m, :m] = 1
            for p in range(m):
                for q in range(p+1):
                    b[p, q] = b[q, p] = float((hist[p][1]*hist[q][1]).sum())
            w = np.linalg.lstsq(b, np.append(np.zeros(m), 1.), rcond=1e-15)[0][:m]
            f = sum(float(a)*v[0] for a, v in zip(w, hist)).to(dev)
        clock('DIIS')
        e, c = lowest(f, x, clock)
        c, orthonormal = c[:, :nocc].contiguous(), True
        d = 2*c @ c.T
    total = time.time()-clock.start
    say(f'converged {done}, E {energy:.8f}, {total:.1f} s: '+', '.join(f'{a} {b:.2f}' for a, b in clock.spent.items()))
    say(f'K primitives in double {lib.prims[0].sum()/lib.prims.sum():.1%}, J {coulomb.count[0, 0]/coulomb.count[0].sum():.1%} and {coulomb.count[1, 0]/coulomb.count[1].sum():.1%}', flush=True)
    return SimpleNamespace(energy=energy, c=c, e=c.T @ f @ c, mol=mol, mf=mf, df=df, eng=eng, lib=lib, basis=basis, exchange=exchange,
                           coulomb=coulomb, scale=short, converged=done)


if __name__ == '__main__':  # LIBRARY MOLECULE K_SPLIT J_SPLIT [POLISH]
    import os
    import sys
    from pyscf import gto
    path, name, ks, js = sys.argv[1:5]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    water = gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59', basis='def2-tzvpd', verbose=0)
    scf(water, path, dev, say=lambda *a, **k: None)  # starts CUDA
    mol = gto.M(atom=f'{os.path.dirname(os.path.abspath(__file__))}/../bench/molecules/{name}.xyz', basis='def2-tzvpd', verbose=0)
    print(f'{name}: {mol.natm} atoms, {mol.nao} functions, splits {ks} {js}', flush=True)
    scf(mol, path, dev, 1e-6, float(ks), float(js), polish=float(sys.argv[5]) if len(sys.argv) > 5 else 0.)
    if dev == 'cuda':
        print(f'most memory of torch {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, free on the card {torch.cuda.mem_get_info()[0]/2**30:.1f}', flush=True)
