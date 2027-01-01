"""Forces of the SCF of device_scf.py on the same device. The terms are those of gridk/grad.py.

The occupied orbitals give every density matrix here as a product of two thin ones, so all products are in double
precision. Basis functions and their derivatives are computed for a few blocks of points at a time and not kept.
"""
import ctypes as ct

import numpy as np
import torch

from pyscf.grad.rhf import grad_nuc
from gridk import grad
from gridk.engine import BLK, _cart_shells, _ptr, _shell_atoms
from device_scf import Clock, F64, P, I, D, _blocks
from functional import wb97x

NUCLEUS = 1e15  # exponent of the s function that stands for a point charge


def by_atom(atoms, x, natm):
    out = torch.zeros((natm, x.shape[-1]), dtype=F64, device=x.device)
    return out.index_add_(0, torch.as_tensor(atoms, device=x.device), x)


def electrostatic(cou, dm, clock, split=1e-2, thr=1e-11):
    """Derivative of the Coulomb energy and of the attraction by the nuclei, at fixed dm."""
    so, mol, aux, dev = cou.so, cou.mol, cou.aux, dm.device
    so.gpu_j_force.argtypes, so.gpu_j_destroy.argtypes, so.gpu_j_destroy.restype = [P, P, P, I, I, P, P, D, D, P], [P], None
    d, natm = (cou.c2s @ dm @ cou.c2s.T).contiguous(), mol.natm
    rho, count = np.empty(len(cou.aux_c2s)), np.zeros(2, np.int64)
    so.gpu_j_density(cou.h, d.data_ptr(), _ptr(rho), thr, split, _ptr(count))
    c = torch.cholesky_solve(torch.as_tensor(cou.aux_c2s.T @ rho, device=dev)[:, None], cou.chol)[:, 0].cpu().numpy()
    # the nuclei join the fitting functions
    l, loc, ptr, ex, co, xyz = _cart_shells(aux)[0]
    nc, e = len(cou.aux_c2s), np.full(natm, NUCLEUS)
    a = (np.append(l, np.zeros(natm, np.int32)), np.append(loc, np.arange(nc, nc+natm, dtype=np.int32)),
         np.append(ptr, ptr[-1]+np.arange(1, natm+1, dtype=np.int32)), np.append(ex, e), np.append(co, (e/np.pi)**1.5),
         np.vstack([xyz.reshape(-1, 3), mol.atom_coords()]))
    h = so.gpu_j_create(cou.nc, len(cou.shells[0]), *map(_ptr, cou.shells), len(a[0]), *map(_ptr, a), 1e-13)
    cart = np.append(cou.aux_c2s @ c, -mol.atom_charges().astype(float))
    fo, fx = np.empty((len(cou.shells[0]), 3)), np.empty((len(a[0]), 3))
    so.gpu_j_force(h, d.data_ptr(), _ptr(cart), len(fo), len(fx), _ptr(fo), _ptr(fx), thr, split, _ptr(count))
    so.gpu_j_destroy(h)
    out = np.zeros((natm, 3))
    np.add.at(out, _shell_atoms(mol), fo)
    np.add.at(out, np.append(_shell_atoms(aux), np.arange(natm)), fx)
    clock('J')
    for i, (s0, s1, p, q) in enumerate(aux.aoslice_by_atom()):
        if s1 > s0:
            out[i] += np.einsum('xpq,p,q->x', aux.intor('int2c2e_ip1', comp=3, shls_slice=(s0, s1, 0, aux.nbas)), c[p:q], c, optimize=True)
    clock('fitting metric on the CPU')
    return out


def exchange(ex, basis, c, grids, ao_atom, split, clock, group=8, chunk=64):
    """Derivative of Tr(K D) for D = 2 c c^T at fixed D, without the part from the analytic overlap S: that part is
    minus the sum of <dS, W>, and W = u v^T+v u^T comes back as (u, v)."""
    eng, dev, lib = ex.eng, ex.dev, ex.lib
    natm, nc, n, nsh = eng.mol.natm, ex.nc, len(c), len(_shell_atoms(eng.mol))
    left, right, lib.split = 2*ex.proj @ c, ex.c2s @ c, split
    fao, acc = torch.zeros((n, 3), dtype=F64, device=dev), torch.zeros_like(c)
    fsh, f1 = np.zeros((nsh, 3)), np.empty((nsh, 3))
    e, gp = torch.zeros(eng.nblk*BLK, dtype=F64, device=dev), torch.zeros((eng.nblk*BLK, 3), dtype=F64, device=dev)
    w_all = torch.as_tensor(eng.w.ravel(), device=dev)

    def points(b, last):
        last = min(b+group, last)
        x, ix = basis(torch.as_tensor(eng.R[b:last].transpose(0, 2, 1).reshape(-1, 3).copy(), device=dev), 1)
        return slice(b*BLK, last*BLK), x, w_all[b*BLK:last*BLK], torch.as_tensor(ix, device=dev)

    def move(s, x, w, ix, h, sign):
        """Both ends of 2 w h_gi phi_i: the function and the point."""
        d = x[1:]*(2*sign*w[:, None]*h)
        fao.index_add_(0, ix, -d.sum(1).T)
        gp[s] += d.sum(2).T
    F, G = (torch.empty((min(chunk, eng.nblk), nc, BLK), dtype=F64, device=dev) for _ in range(2))
    gR, wmax = np.empty((chunk, 3, BLK)), np.empty(chunk)
    for b0 in range(0, eng.nblk, chunk):
        b1, parts = min(b0+chunk, eng.nblk), []
        for b in range(b0, b1, group):
            s, x, w, ix = points(b, b1)
            k = slice(b-b0, min(b+group, b1)-b0)
            F[k] = (right @ (x[0] @ left[ix]).T).reshape(nc, -1, BLK).transpose(0, 1)
            wmax[k] = (x.abs().amax((0, 2))*w.abs()).reshape(-1, BLK).amax(1).cpu().numpy()
            parts.append((k, s, x, w, ix))
        clock('K products')
        lib.run(ex.h, b1-b0, _ptr(eng.R[b0:b1]), _ptr(eng.w[b0:b1]), F.data_ptr(), G.data_ptr(), _ptr(gR), _ptr(f1), _ptr(wmax), eng.thr, 1)
        clock('K integrals')
        fsh += f1
        gr = torch.as_tensor(gR[:b1-b0], device=dev).transpose(1, 2).reshape(-1, 3)
        gp[b0*BLK:b1*BLK] -= gr*w_all[b0*BLK:b1*BLK, None]
        e[b0*BLK:b1*BLK] = (F[:b1-b0]*G[:b1-b0]).sum(1).ravel()
        for k, s, x, w, ix in parts:
            g = G[k].transpose(0, 1).reshape(nc, -1).T @ right
            acc[ix] += (x[0]*w[:, None]).T @ g
            move(s, x, w, ix, g @ left[ix].T, 1)
        clock('K products')
    u = torch.linalg.solve(ex.overlap.to(dev), acc)
    v = 2*ex.proj @ c-c
    for b in range(0, eng.nblk, group):
        s, x, w, ix = points(b, eng.nblk)
        a, b = u[ix], v[ix]
        h = (x[0] @ a) @ b.T+(x[0] @ b) @ a.T
        e[s] -= (h*x[0]).sum(1)
        move(s, x, w, ix, h, -1)
    clock('K fit')
    use = np.flatnonzero(eng.w.ravel())
    at, own = torch.as_tensor(use, device=dev), eng.owner.ravel()[use]
    out = by_atom(own, gp[at], natm)+by_atom(ao_atom, fao, natm)
    out = out.cpu().numpy()
    np.add.at(out, _shell_atoms(eng.mol), fsh)
    out += grad.weight_response(grids, eng.R.transpose(0, 2, 1).reshape(-1, 3)[use], eng.w.ravel()[use], own, e[at].cpu().numpy())
    clock('weights on the CPU')
    return out, (u, 2*c)


def functional(grids, basis, c, ao_atom, natm, clock, group=4):
    """Derivative of the exchange-correlation energy at fixed grid points and weights, as PySCF's default."""
    dev, use = basis.dev, np.flatnonzero(grids.weights)
    fao, b = torch.zeros((basis.nao, 3), dtype=F64, device=dev), _blocks(grids.coords[use])
    of = ((4, 5, 6), (5, 7, 8), (6, 8, 9))  # component of each second derivative
    for i in range(0, len(b), group):
        g = use[np.concatenate(b[i:i+group])]
        x, ix = basis(torch.as_tensor(grids.coords[g], device=dev), 2)
        ix = torch.as_tensor(ix, device=dev)
        o = c[ix]
        f = x[:4] @ o
        rho = 2*(f*f[0]).sum(-1)
        rho[1:] *= 2
        v = wb97x(rho)[1]*torch.as_tensor(grids.weights[g], device=dev)
        d = 2*f[0] @ o.T                                                 # sum_j D_ij phi_j
        q = 2*torch.einsum('xg,xgk->gk', v, f) @ o.T
        for k in range(3):
            second = sum(v[1+j, :, None]*x[of[k][j]] for j in range(3))
            fao[:, k].index_add_(0, ix, -2*((x[1+k]*q).sum(0)+(second*d).sum(0)))
    clock('XC')
    return by_atom(ao_atom, fao, natm).cpu().numpy()


def gradient(r, split=.1, j_split=1e-2, say=print):
    """Derivative of the energy of a result of device_scf.scf for each atom."""
    mol, c, clock = r.mol, r.c, Clock(r.basis.dev)
    dev = c.device
    ao_atom = np.empty(mol.nao, int)
    for a, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
        ao_atom[p:q] = a
    dm = 2*c @ c.T
    out = grad_nuc(mol)+electrostatic(r.coulomb, dm, clock, j_split)
    k, (u, v) = exchange(r.exchange, r.basis, c, r.df.grids, ao_atom, split, clock)
    out -= k*(r.scale/4)
    out += functional(r.mf.grids, r.basis, c, ao_atom, mol.natm, clock)
    w = 2*c @ r.e @ c.T+(u @ v.T+v @ u.T)*(r.scale/8)
    one = torch.stack([(torch.as_tensor(s, device=dev)*w).sum(1)-(torch.as_tensor(t, device=dev)*dm).sum(1)
                       for s, t in zip(mol.intor('int1e_ipovlp', comp=3), mol.intor('int1e_ipkin', comp=3))], 1)
    out += 2*by_atom(ao_atom, one, mol.natm).cpu().numpy()
    clock('one-electron on the CPU')
    say(f'forces {sum(clock.spent.values()):.1f} s: '+', '.join(f'{a} {b:.2f}' for a, b in clock.spent.items()), flush=True)
    return out
