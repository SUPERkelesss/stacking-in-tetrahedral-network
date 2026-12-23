"""Integer norm checks and small tensor contractions for support 03.

All floating point linear algebra only proposes integer matrices.
Run without -O so that all assertions are checked.
"""
from pathlib import Path
from fractions import Fraction as F
from math import isqrt
from itertools import product
import os
import ctypes as ct
import shutil

import numpy as np

DATA = Path(__file__).resolve().parent
GAMMA = F(5683,100000)

Q = 1 << 44
N = 64
D = (-1, -1024, 1, 1024)
Z = np.int64
I = np.eye(N, dtype=Z)
NN = 1 << 24
SIGNS = (1,1,-1,1,-1,-1)
C = [sum(((w>>j)&1)*s for j,s in enumerate(SIGNS)) % 3 for w in range(N)]
lib = None


def init(path, threads):
    global lib, runtime
    if os.name == 'nt' and shutil.which('g++'):
        # The MinGW OpenMP runtime may live beside the compiler.
        runtime = os.add_dll_directory(str(Path(shutil.which('g++')).resolve().parent))
    lib = ct.CDLL(str(Path(path).resolve()))
    vp, i, z = ct.c_void_p, ct.c_int, ct.c_int64
    lib.qmul.argtypes = (i, i, i, vp, vp, vp)
    lib.qsquare.argtypes = (i, vp, vp)
    lib.qratio.argtypes = (i, vp, z, z, vp)
    for fn in (lib.qmul, lib.qsquare, lib.qratio, lib.qthreads):
        fn.restype = None
    lib.qthreads(threads)


def divup(x, y=Q):
    return -(-x // y)


def sqrtup(n):
    return isqrt(n-1)+1 if n else 0


def sq(a):
    if a is None:
        return 0
    v = (ct.c_uint64 * 2)()
    u = np.ascontiguousarray(a)
    assert u.dtype == Z and 1 <= u.size <= NN
    lib.qsquare(u.size, u.ctypes.data, v)
    return v[0]+(v[1] << 64)


def raw(a, b):
    m, k = a.shape
    h, n = b.shape
    assert k == h and max(m*k, k*n, m*n) <= NN
    assert a.dtype == b.dtype == Z
    x, y = np.ascontiguousarray(a), np.ascontiguousarray(b.T)
    c = np.empty((m, n), dtype=Z)
    # Bounds are also required for intermediate inputs, including Gram factors.
    assert -4*Q < x.min() and x.max() < 4*Q and -4*Q < y.min() and y.max() < 4*Q
    lib.qmul(m, k, n, x.ctypes.data, y.ctypes.data, c.ctypes.data)
    return c


def ratio(a, x, y):
    if a is None:
        return None
    u = np.ascontiguousarray(a)
    assert u.dtype == Z and u.size <= NN
    w = np.empty_like(u)
    lib.qratio(u.size, u.ctypes.data, x, y, w.ctypes.data)
    return w.reshape(a.shape)


class Ball:
    """Midpoint (r+i*j)/Q, Frobenius error at most e/Q."""
    __slots__ = ('r', 'i', 'e')

    def __init__(self, r, i=None, e=0):
        assert r.dtype == Z and (i is None or i.dtype == Z and i.shape == r.shape)
        assert int(e) == e and e >= 0
        self.r, self.i, self.e = r, i, int(e)

    def norm(self):
        return sqrtup(sq(self.r)+sq(self.i))+self.e

    def scaled(self, a, b):
        return Ball(ratio(self.r, a, b), ratio(self.i, a, b),
                    divup(self.e*a, b) + sqrtup(self.r.size*(1+(self.i is not None))))

    def reshape(self, *shape):
        return Ball(self.r.reshape(*shape), None if self.i is None else self.i.reshape(*shape), self.e)

    def perm(self, p):
        return Ball(self.r.transpose(p), None if self.i is None else self.i.transpose(p), self.e)

    def conj(self):
        return Ball(self.r, None if self.i is None else -self.i, self.e)

    def float(self):
        return self.r/Q if self.i is None else self.r/Q + 1j*(self.i/Q)


def mul(a, b, ua=None, ub=None):
    # ua and ub, if supplied, bound the exact operator norms, in units of 1/Q.
    r = raw(a.r, b.r)
    i = None
    if a.i is not None and b.i is not None:
        r -= raw(a.i, b.i)
        i = raw(a.r, b.i) + raw(a.i, b.r)
    elif a.i is not None:
        i = raw(a.i, b.r)
    elif b.i is not None:
        i = raw(a.r, b.i)
    ua = a.norm() if ua is None else ua
    ub = b.norm() if ub is None else ub
    err = divup(a.e*ub + b.e*ua + a.e*b.e) + sqrtup(r.size*(1 if i is None else 2))
    return Ball(r, i, err)


def candidate(m):
    # Neither this nor the numerical solver which found the metric is trusted.
    r = np.rint(m.real*Q).astype(Z)
    i = np.rint(m.imag*Q).astype(Z) if np.iscomplexobj(m) else None
    return Ball(r, i)


def op(a, bound, label=''):
    """Prove the spectral norm <= bound/Q."""
    if min(a.r.shape) == 1:
        assert a.norm() <= bound, (label, a.norm()/Q, bound/Q)
        return
    A = Ball(a.r, a.i)
    if A.r.shape[0] > A.r.shape[1]:
        A = A.perm((1, 0))
    n = A.r.shape[0]
    G = mul(A, A.perm((1, 0)).conj(), 0, 0)
    assert G.e <= 2*n and a.e < bound
    d = (bound-a.e)**2//Q
    pad = 32*n
    h = np.eye(n, dtype=Z)*(d-pad)-G.r
    B = Ball(h, None if G.i is None else -G.i)
    try:
        L = candidate(np.linalg.cholesky(B.float()))
    except np.linalg.LinAlgError as err:
        print('failed', label, a.e/Q, bound/Q, np.linalg.eigvalsh(G.float())[-1]**.5, flush=True)
        raise err
    Y = mul(L, L.perm((1, 0)).conj(), 0, 0)
    res = sqrtup(sq(B.r-Y.r)+(sq(B.i-Y.i) if B.i is not None else 0))
    assert res + G.e + Y.e <= pad, (label, res, pad)


def gate():
    # Physical tensor, before division by its contraction with the messages.
    trans = {}
    for sign, s in product((0, 1), repeat=2):
        trans[sign, s] = []
        for t in product((0, 1), repeat=4):
            l, o, z, i = t
            if sign:
                l, i, z, o = z, o, l, i
            a = (-s-l-i) % 3
            v = (-a-z-o) % 3
            if a < 2 and v < 2:
                trans[sign, s].append((t, v))
    def visit(j, v, s, a):
        if j == 6:
            if s == v:
                yield a
            return
        for t, w in trans[int(SIGNS[j]<0), s]:
            yield from visit(j+1, v, w, tuple(x+(y << j) for x, y in zip(a, t)))
    for v in range(2):
        yield from visit(0, v, v, (0, 0, 0, 0))


def metric():
    lines = (DATA/'gauge.txt').read_text(encoding='ascii').splitlines()
    w = list(map(int, lines[0].split()))
    c = list(map(int, lines[1].split()))
    assert len(w) == len(c) == N and min(w+c) > 0
    m = np.array([[Q*int(x)//10**12 for x in line.split()] for line in lines[2:]], dtype=Z)
    assert m.shape == (N, N) and (m == m.T).all()
    labels = np.array(C)
    mix = labels[:, None] != labels
    assert not m[mix].any()
    X = Ball(m)
    op(X, 3*Q//2, 'X')
    y = candidate(np.linalg.inv(X.float())).r
    y[mix] = 0
    y = (y+y.T)//2
    Y = Ball(y)
    op(Y, 149*Q//100, 'Y0')
    err = sqrtup(sq(Q*I-raw(m, y)))+N
    assert err < Q//10000
    Y.e = divup(3*err*Q, 2*(Q-err))
    assert Y.norm() < 16*Q and Y.e < Q//1000
    return w, c, X, Y


def residual(w, cw):
    d = sum(w[l]*cw[l] for l in range(N))
    one = [[0]*N for j in range(4)]
    m = np.zeros((N,)*4, dtype=Z)
    z = 0
    for t in gate():
        l, o, r, i = t
        assert (C[l]-C[o]-C[r]+C[i]) % 3 == 0
        m[t] += 1
        b = w[l]*cw[o]*cw[r]*w[i]
        z += b
        for j, x in enumerate(t):
            one[j][x] += b//(w if j in (0, 3) else cw)[x]
    assert 1 <= m.max() <= 2
    assert max(w+cw)**2 * 4 < d
    zeta = F(z, d*d)
    # Leaf sum after pairing the physical tensor with three exterior vectors.
    for j in range(4):
        e = sum((d*one[j][i] - z*(cw if j in (0, 3) else w)[i])**2 for i in range(N))
        assert 10**24 * e <= 9*z*z*d
    assert max(sum(x*x for x in r) for r in (w,cw)) < 4*d
    j0 = sum(w[l]*cw[l] for l in range(N) if C[l] == 0)
    assert sum(w[l]*cw[l] for l in range(N) if C[l]==1)*2==d-j0
    gamma = F(3*j0-d, 2*d)
    assert 0 < gamma <= GAMMA
    print('zeta', zeta, 'gamma', float(gamma), flush=True)
    # R = physical/zeta - sum of the three coherent terms.
    u = np.array([Q*x*y//d for x in cw for y in cw], dtype=Z)
    v = np.array([Q*x*y//d for x in w for y in w], dtype=Z)
    f = raw(u[:, None], v[None, :]).reshape((N,)*4).transpose(0, 2, 3, 1)
    m *= Q*d*d//z
    m -= 3*f
    a = np.array(C, dtype=np.int8)
    bad = (a[:,None,None,None]-a[None,:,None,None]-a[None,None,:,None]+a[None,None,None,:]) % 3 != 0
    m[bad] = 0
    # The two pair products have errors below one quantum, values <=1/4.
    E = 6*sqrtup(int(m.size-np.count_nonzero(bad)))
    return Ball(m, e=E), d, zeta, gamma


def phase(w, d, q):
    def coord(x, c):
        if c % 3 == 0:
            return isqrt(x*x*Q*Q//d), 0
        r = -isqrt(x*x*Q*Q//(4*d))
        h = isqrt(3*x*x*Q*Q//(4*d))
        return r, h if c%3 == 1 else -h
    p = [coord(x, j*q) for x, j in zip(w, C)]
    return Ball(np.array([v[0] for v in p], dtype=Z),
                np.array([v[1] for v in p], dtype=Z) if q % 3 else None, sqrtup(2*N))

def axis(a, idx, b, ub):
    # Multiply one index by b. A one-column b deletes the index.
    r = a.r.ndim
    t = list(range(r))
    t.append(t.pop(idx))
    v = a.perm(t).reshape(-1, N)
    x = mul(v, b.reshape(N, -1), ub=ub)
    if b.r.ndim == 1:
        return x.reshape((N,)*(r-1))
    return x.reshape((N,)*r).perm([t.index(j) for j in range(r)])
