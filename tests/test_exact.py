"""Run the generated C statements with rational numbers and compare with the textbook recurrence for [a|b]."""
import os
import random
import re
import sys
from fractions import Fraction as Q
from functools import lru_cache

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import gen  # noqa: E402


def run(src, la, lb, single, same, seed=0):
    """True if the statements in src reproduce G += A F for random rational input."""
    rng = random.Random(seed)

    def rq():
        return Q(rng.randint(-999, 999), rng.randint(1, 999))

    def vec(zero=False):
        return [Q(0) if zero else rq() for _ in range(3)]
    ca, cb = gen.comps(la), gen.comps(lb)
    ab, r = vec(same), vec()
    prims = [dict(P=vec(), PA=vec(same), h=rq(), B=[rq() for _ in range(la+lb+1)]) for _ in range(1 if single else 2)]
    v = dict(Fa=[rq() for _ in ca], Fb=[rq() for _ in cb], Ga=[rq() for _ in ca], Gb=[rq() for _ in cb], AB=ab, SET1=Q, Q=Q)
    ga, gb = v['Ga'][:], v['Gb'][:]

    def ev(x):
        x = re.sub(r'LD\(([FG][ab])\+(\d+)\*BLK\+g\)', r'\1[\2]', x)
        x = re.sub(r'\d+\.\d+', r"Q('\g<0>')", x)
        return eval(x, v)
    st = [s.strip() for s in re.split('[;{}]', src)]
    boys = next(i for i, s in enumerate(st) if s.startswith('BOYS'))
    acc = max(i for i, s in enumerate(st) if re.match(r'(const vd )?A\d+\+?=', s))
    assign = re.compile(r'const vd (\w+)=(.*)')
    for s in st[:boys]:
        if s.startswith('const vd M'):
            m = assign.fullmatch(s)
            v[m[1]] = ev(m[2])
    v.update({m: Q(0) for m in re.findall(r'\b(A\d+)=ZERO', src)})
    for p in prims:
        v.update({n: p['P'][i]-r[i] for i, n in enumerate('XYZ')}, h=p['h'], B=p['B'],
                 **{'PA'+n: p['PA'][i] for i, n in enumerate('xyz')})
        for s in st[boys+1:acc+1]:
            m = re.fullmatch(r'(?:const vd )?(\w+)(\+?)=(.*)', s)
            if m:
                v[m[1]] = ev(m[3])+(v[m[1]] if m[2] else 0)
    for s in st[acc+1:]:
        m = assign.fullmatch(s)
        if m:
            v[m[1]] = ev(m[2])
        m = re.fullmatch(r'ST\((G[ab])\+(\d+)\*BLK\+g,(.*)\)', s)
        if m:
            v[m[1]][int(m[2])] = ev(m[3])
    for p in prims:
        pa, pb, pc = p['PA'], [p['PA'][i]+ab[i] for i in range(3)], [p['P'][i]-r[i] for i in range(3)]

        @lru_cache(None)
        def integral(a, b, m):
            for left in (True, False):
                x, y, w = (a, b, pa) if left else (b, a, pb)
                for i in range(3):
                    if x[i]:
                        def f(s, t, m):
                            return integral(s, t, m) if left else integral(t, s, m)
                        x1 = gen.dec(x, i)
                        t = w[i]*f(x1, y, m)-pc[i]*f(x1, y, m+1)
                        for n, c, d in ((x1[i], lambda: gen.dec(x1, i), lambda: y), (y[i], lambda: x1, lambda: gen.dec(y, i))):
                            if n:
                                t += n*p['h']*(f(c(), d(), m)-f(c(), d(), m+1))
                        return t
            return p['B'][m]
        for i, a in enumerate(ca):
            for j, b in enumerate(cb):
                t = integral(a, b, 0)
                ga[i] += t*v['Fb'][j]
                gb[j] += t*v['Fa'][i]
    return ga == v['Ga'] and gb == v['Gb']


@pytest.mark.parametrize('la,lb', [c for c in gen.CLS if sum(c) < 7])
def test_kernel_is_exact(la, lb):
    for same in (False, True):
        axis = gen.search(gen.degrees(la, lb, same), same, iters=40)
        for single in (False, True):
            assert run(gen.kernel(la, lb, axis, single, same), la, lb, single, same)


def test_a_wrong_kernel_is_rejected():
    src = gen.kernel(2, 1, gen.search(gen.degrees(2, 1, False), iters=40))
    assert run(src, 2, 1, False, False)
    assert not run(src.replace('-Z*', '-X*', 1), 2, 1, False, False)
