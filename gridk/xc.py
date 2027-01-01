"""Exchange-correlation energy, matrix and forces of PySCF's functionals, with dense BLAS on compact groups of grid points.

Few basis functions reach a group of neighbouring points, so their density and matrix elements are small dense products.
PySCF takes the points atom by atom and skips pairs of negligible shells one by one.
"""
import numpy as np
from pyscf import gto, lib
from pyscf.dft import gen_grid, numint, radi

from .engine import _blocks, _workers, num_threads

_GROUP = 4      # blocks of points for which one list of basis functions is made
_CUT = 1e-10    # basis functions below this on all points of a group are left out
_COMPONENTS = {'LDA': 1, 'GGA': 4, 'MGGA': 5}


def _groups(grids):
    """Indices of the points of each group, kept with the grid that they belong to."""
    known = getattr(grids, '_gridk_groups', None)
    if known is None or known[0] is not grids.coords or known[1] is not grids.weights:
        use = np.flatnonzero(grids.weights)
        b = _blocks(grids.coords[use])
        known = grids._gridk_groups = grids.coords, grids.weights, [use[np.concatenate(b[i:i+_GROUP])] for i in range(0, len(b), _GROUP)]
    return known[2]


def _local_functions(mol, loc, r, deriv):
    """Values of the basis functions that reach the points r, [component][point, function], and their indices."""
    mask = gen_grid.make_mask(mol, r, cutoff=_CUT)
    shells = np.flatnonzero(mask.any(axis=0))
    if not len(shells):
        return None, shells
    part = mol.copy(deep=False)
    part._bas = mol._bas[shells]
    name = f"GTOval_{'cart' if mol.cart else 'sph'}" + (f'_deriv{deriv}' if deriv else '')
    x = gto.eval_gto(part, name, r, non0tab=np.ascontiguousarray(mask[:, shells]))
    return x if deriv else x[None], np.concatenate([np.arange(loc[s], loc[s+1]) for s in shells])


def _orbitals(dm):
    """Occupied orbitals and occupations if dm carries them, otherwise dm itself and None."""
    c, occ = getattr(dm, 'mo_coeff', None), getattr(dm, 'mo_occ', None)
    if c is None or np.ndim(c) != 2 or np.ndim(occ) != 1:
        return np.asarray(dm), None
    return c[:, occ != 0], occ[occ != 0]


def _spins(dms):
    """The two density matrices, with their orbitals if dms has them."""
    c, occ = getattr(dms, 'mo_coeff', None), getattr(dms, 'mo_occ', None)
    if np.ndim(c) == 3 and np.ndim(occ) == 2:
        return [lib.tag_array(d, mo_coeff=c[i], mo_occ=occ[i]) for i, d in enumerate(dms)]
    return list(dms)


def _times_density(x, ix, c, occ):
    """Product of the density matrix with functions on the grid, [function, point]."""
    if occ is None:
        return [c[np.ix_(ix, ix)] @ y.T for y in x]
    c = c[ix]
    return [(c*occ) @ (c.T @ y.T) for y in x]


def _density(x, d, n):
    """Density, its gradient and the kinetic energy density, as many of them as n says, from d = D x."""
    rho = np.empty((n, x.shape[1]))
    for i in range(min(n, 4)):
        rho[i] = np.einsum('ig,ig->g', x[i].T, d[0])*(2 if i else 1)
    if n == 5:
        rho[4] = sum(np.einsum('ig,ig->g', x[i].T, d[i]) for i in (1, 2, 3))*.5
    return rho


def _matrix(x, wv):
    """Half of the matrix elements; the other half is the transpose."""
    y = x[0].T*(wv[0]*.5)
    for i in range(1, min(len(wv), 4)):
        y += x[i].T*wv[i]
    v = y @ x[0]
    if len(wv) == 5:
        for i in (1, 2, 3):
            v += (x[i].T*(wv[4]*.25)) @ x[i]
    return v


def _integrate(ni, mol, grids, xc, dms, kind):
    """Electrons of each spin, energy and matrices. One density matrix is the total of a closed shell."""
    nc, n, ns, nth, loc = _COMPONENTS[kind], mol.nao, len(dms), num_threads(), mol.ao_loc_nr()
    groups, orbitals = _groups(grids), [_orbitals(d) for d in dms]

    def part(k):
        electrons, energy, v = np.zeros(ns), 0., np.zeros((ns, n, n))
        for g in groups[k::nth]:
            x, ix = _local_functions(mol, loc, grids.coords[g], int(nc > 1))
            if x is None:
                continue
            w = grids.weights[g]
            rho = np.array([_density(x, _times_density(x[:1 if nc < 5 else 4], ix, *o), nc) for o in orbitals])
            arg = rho[:, 0] if nc == 1 else rho
            exc, vxc = ni.eval_xc_eff(xc, arg if ns == 2 else arg[0], deriv=1, xctype=kind, spin=ns-1)[:2]
            electrons += rho[:, 0] @ w
            energy += (rho[:, 0].sum(axis=0)*w) @ np.ravel(exc)
            for s, wv in enumerate((w*vxc).reshape(ns, nc, -1)):
                v[s][np.ix_(ix, ix)] += _matrix(x, wv)
        return electrons, energy, v
    with _workers(nth) as ex:
        out = list(ex.map(part, range(nth)))
    v = sum(o[2] for o in out)
    return sum(o[0] for o in out), sum(o[1] for o in out), v+v.transpose(0, 2, 1)


def _force(ni, mol, grids, xc, dms, kind):
    """Derivative of the energy for a shift of each basis function, [function, 3], and for each point of the grid
    (without its weight, [point, 3]) and its energy per weight. The density matrices are fixed, as in _integrate."""
    nc, ns, nth, loc = _COMPONENTS[kind], len(dms), num_threads(), mol.ao_loc_nr()
    groups, orbitals = _groups(grids), [_orbitals(d) for d in dms]
    point, energy = np.zeros((len(grids.weights), 3)), np.zeros(len(grids.weights))
    second = np.array([[4, 5, 6], [5, 7, 8], [6, 8, 9]])

    def part(k):
        out = np.zeros((mol.nao, 3))
        for g in groups[k::nth]:
            x, ix = _local_functions(mol, loc, grids.coords[g], 1 if nc == 1 else 2)
            if x is None:
                continue
            d = [_times_density(x[:1 if nc < 5 else 4], ix, *o) for o in orbitals]
            rho = np.array([_density(x, y, nc) for y in d])
            arg = rho[:, 0] if nc == 1 else rho
            exc, vxc = ni.eval_xc_eff(xc, arg if ns == 2 else arg[0], deriv=1, xctype=kind, spin=ns-1)[:2]
            energy[g] = rho[:, 0].sum(axis=0)*np.ravel(exc)
            w = grids.weights[g]
            for y, o, v in zip(d, orbitals, np.reshape(vxc, (ns, nc, -1))):
                # the change of rho is 2 dx y[0], that of its gradient 2 (d(grad x) y[0] + dx y[1:]) and so on
                first = 2*v[0]*y[0]
                if nc == 4:
                    first += _times_density([sum(x[i]*v[i, :, None] for i in (1, 2, 3))], ix, *o)[0]*2
                elif nc == 5:
                    first += sum(y[i]*(2*v[i]) for i in (1, 2, 3))
                grad = [2*v[i]*y[0]+(v[4]*y[i] if nc == 5 else 0) for i in (1, 2, 3)] if nc > 1 else ()
                for a in range(3):
                    q = x[a+1].T*first
                    for i, h in enumerate(grad):
                        q += x[second[a, i]].T*h
                    out[ix, a] -= q @ w
                    point[g, a] += q.sum(axis=0)
        return out
    with _workers(nth) as ex:
        out = sum(ex.map(part, range(nth)))
    return out, point, energy


def weights_known(grids):
    """Whether gridk has the derivatives of the weights, for two partitions of space."""
    return (grids.becke_scheme in (gen_grid.original_becke, gen_grid.becke_lko) and grids.atm_idx is not None
            and grids.radii_adjust in (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust))


class NumInt(numint.NumInt):
    """PySCF's numerical integration with another way to the matrices of an SCF step and to the forces."""

    def _can(self, mol, grids, xc, dm, ndim, relativity, hermi):
        kind = self._xc_type(xc)
        laplacian = kind == 'MGGA' and any(x in xc.upper() for x in ('CC06', 'CS', 'BR89', 'MK00'))  # PySCF refuses these
        return (hermi == 1 and not relativity and np.ndim(dm) == ndim and not np.iscomplexobj(dm)
                and grids.coords is not None and kind in _COMPONENTS and not laplacian)

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        if not self._can(mol, grids, xc_code, dms, 2, relativity, hermi):
            return super().nr_rks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        n, e, v = _integrate(self, mol, grids, xc_code, [dms], self._xc_type(xc_code))
        return n[0], e, v[0]

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        if not self._can(mol, grids, xc_code, dms, 3, relativity, hermi):
            return super().nr_uks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        return _integrate(self, mol, grids, xc_code, _spins(dms), self._xc_type(xc_code))

    def can_force(self, mol, grids, xc, dm, response):
        """Whether forces() covers this case."""
        return (weights_known(grids) or not response) and self._can(mol, grids, xc, dm, np.ndim(dm), 0, 1)

    def forces(self, mol, grids, xc, dm):
        """See _force. One density matrix, or those of the two spins."""
        return _force(self, mol, grids, xc, [dm] if np.ndim(dm) == 2 else _spins(dm), self._xc_type(xc))


def replace(ni, old, new):
    """ni as an object of the class new if it is exactly one of old. Classes that change more are kept."""
    if type(ni) is not old:
        return ni
    out = new()
    out.__dict__.update(ni.__dict__)
    return out
