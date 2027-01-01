"""Run the integrals of a gridk engine in the library built from seminumerical.cu, and the rest in gridk."""
import contextlib
import ctypes as ct

import numpy as np
from gridk import engine, grad
from gridk.engine import _cart_shells, _ptr

NAMES = [f'{a}{b}' for i, a in enumerate('spdf') for b in 'spdf'[:i+1]]
_p, _i, _d = ct.c_void_p, ct.c_int, ct.c_double


class Library:
    def __init__(self, path):
        self.so = so = ct.CDLL(path)
        so.gpu_create.restype, so.gpu_create.argtypes = _p, [_p, _i, _p, _p, _i]
        so.gpu_destroy.restype, so.gpu_destroy.argtypes = None, [_p]
        so.gpu_run.restype, so.gpu_run.argtypes = None, [_p, _i]+[_p]*7+[_d, _d, _i, _p, _p, _i]
        self.made, self.split, self.classes = {}, 0., 2**len(NAMES)-1
        self.clear()

    def clear(self):
        self.seconds, self.prims = np.zeros((2, len(NAMES))), np.zeros((2, len(NAMES)), np.int64)

    def handle(self, eng):
        if eng._h not in self.made:
            s = _cart_shells(eng.mol)[0]
            self.made[eng._h] = self.so.gpu_create(eng._h, len(s[0]), _ptr(s[0]), _ptr(s[1]), eng.c2s.shape[0])
        return self.made[eng._h]

    def run(self, h, nblk, R, W, F, G, gR, fsh, wmax, thr, on_device=0):
        self.so.gpu_run(h, nblk, R, W, F, G, gR, fsh, wmax, thr, self.split, self.classes, _ptr(self.seconds), _ptr(self.prims), on_device)
        if self.so.gpu_failed():
            raise RuntimeError('the GPU library failed')

    @contextlib.contextmanager
    def replacing(self, *engines, split=0.):
        """Within this, K and its forces of these engines come from the library. Pairs whose bound is below split
        run in single precision: 0 is all double, infinity all single."""
        hs = {e._h: self.handle(e) for e in engines}

        class Patched:
            def __getattr__(_, name):
                return getattr(real, name)

            def gridk_apply(_, h, nblk, nc, R, F, G, wmax, thr, nth):
                self.run(hs[h], nblk, R, None, F, G, None, None, wmax, thr)
                return 0

            def gridk_grad_k(_, h, nblk, nc, nsh, R, W, F, G, gR, fsh, wmax, thr, nth):
                self.run(hs[h], nblk, R, W, F, G, gR, fsh, wmax, thr)
                return 0
        real, before = engine._so, self.split
        engine._so = grad._so = Patched()
        self.split = split
        try:
            yield self
        finally:
            engine._so = grad._so = real
            self.split = before
