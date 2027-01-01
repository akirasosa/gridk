"""The error of K when its matrix products run in single precision and only the sum over batches in double,
and, with torch on a GPU, the speed of such products in both precisions.

    python gpu/products.py [LIBRARY MOLECULE LEVEL]
"""
import os
import sys
import time

import numpy as np

BLK = 128


def k_single_products(eng, dm):
    """eng.get_k with the products in float32. The integrals are those of engine._so."""
    from gridk import engine, num_threads
    nc, n, step = eng.c2s.shape[0], eng.mol.nao, 4
    left = (np.asarray(dm) @ eng.c2s.T if eng.proj is None else eng.proj @ dm @ eng.c2s.T).astype('f4')
    acc = np.zeros((n, nc))
    for b0 in range(0, eng.nblk, 512):
        b1 = min(b0+512, eng.nblk)
        F, G, wmax, parts = np.empty((b1-b0, nc, BLK)), np.empty((b1-b0, nc, BLK)), np.empty(b1-b0), []
        for b in range(b0, b1, step):
            e = min(b+step, b1)
            x, w, ix = eng._ao(b, e)
            big = abs(x).max(axis=1, initial=0)*abs(w)
            f = (x.astype('f4') @ left[ix]).reshape(e-b, BLK, nc)
            F[b-b0:e-b0], wmax[b-b0:e-b0] = f.transpose(0, 2, 1), big.reshape(e-b, BLK).max(axis=1)
            parts.append((b, e, (x*w[:, None]).T.astype('f4'), ix))
        engine._so.gridk_apply(eng._h, b1-b0, nc, *map(engine._ptr, (eng.R[b0:b1], F, G, wmax)), eng.thr, num_threads())
        for b, e, wx, ix in parts:
            acc[ix] += wx @ G[b-b0:e-b0].astype('f4').transpose(0, 2, 1).reshape(-1, nc)
    k = acc @ eng.c2s
    k = k if eng.proj is None else eng.proj.T @ k
    return (k+k.T)/2


if len(sys.argv) > 3:
    import gridk
    from pyscf import gto
    from device import Library
    path, name, level = sys.argv[1:4]
    mol = gto.M(atom=f'{os.path.dirname(os.path.abspath(__file__))}/../bench/molecules/{name}.xyz', basis='def2-tzvpd')
    mf = gridk.cosx(mol.KS(xc='wb97x'), level=int(level))
    dm = np.asarray(mf.get_init_guess(key='vsap'))
    omega, long, short = mf._numint.rsh_and_hybrid_coeff('wb97x')
    eng = mf.with_df._get_engine((1., (long-short)/short, omega))
    lib, ref = Library(path), eng.get_k(dm)
    for split in (None, .1, np.inf):
        if split is None:
            k = k_single_products(eng, dm)
        else:
            with lib.replacing(eng, split=split):
                k = k_single_products(eng, dm)
        print(f'{name}, products in single, integrals {"double" if split is None else f"split {split}"}: largest error of K {abs(k-ref).max():.1e}, exchange energy {-short*np.vdot(k-ref, dm)/4:+.1e} Eh', flush=True)
else:
    import torch
    for t in (torch.float64, torch.float32):
        for m, n in ((512, 400), (512, 1000), (4096, 1500)):
            a, b = torch.rand(m, n, dtype=t, device='cuda'), torch.rand(n, 1500, dtype=t, device='cuda')
            r = max(1, int(2e11/(m*n*1500)) // (16 if t == torch.float64 else 1))
            for count in (1, r):
                torch.cuda.synchronize(); s = time.time()
                for _ in range(count):
                    c = a @ b
                torch.cuda.synchronize(); s = time.time()-s
            print(f'{t} ({m}x{n})({n}x1500): {2e-12*m*n*1500*r/s:.3f} Tflop/s', flush=True)
