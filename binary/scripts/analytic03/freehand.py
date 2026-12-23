#!/usr/bin/env python3
"""Optional rational check of the two-ring estimates for a free layer of 03."""
from fractions import Fraction as F
from itertools import product
import numpy as np

digits = (0, 1)
pairs = np.indices((2, 2, 2)).sum(axis=0)
beta = F('1.00001')
A, B = F('.115767'), F('.62647')
U = np.array([F(1), F(0), A, B])[pairs]
G = (F('.65'), F('.12'), F('.64'))


def verify_prices():
    x, y, z = G
    rows = (np.array([1, x]), np.array([y / x, z / x]),
            np.array([0, A / y]), np.array([A / z, B / z]))
    assert max(a @ U[1] @ b for a, b in product(rows[:2], repeat=2)) < x
    for i, price in enumerate([y, z]):
        assert max(U[1, i] @ a for a in rows) < price
    K = F(1)
    for n, x, c0, c1, rho in (
            (33, '.65', '1.0007', '.365', '1.012'),
            (27, '.365', '1.00022', '.245', '1.003'),
            (21, '.245', '1.0001', '.20', '1.0012')):
        x, c0, c1, rho = map(F, (x, c0, c1, rho))
        C = U[0] + x * U[1]
        for M, p, low, high in [(C, rho, 0, F('.9')), (C @ U[0], c0, 0, F('.10')),
                                (C @ U[1], c1, -F('.10'), 0)]:
            trace = M.trace()
            det = M[0, 0]*M[1, 1] - M[1, 0]*M[0, 1]

            def poly(t):
                return t*t - trace*t + det

            assert poly(p) > 0 > poly(p * F('.94'))
            assert poly(low * p) >= 0 >= poly(high * p)
        K *= c0**n * rho**6 * (1 + F('.11')**18)
    assert K < F('1.15')


def power(M, k):
    return np.linalg.matrix_power(M, k)


def lift(V, D):
    return np.kron(V[0], D[0]) + np.kron(V[1], D[1])


def ring(V, x, n):
    M = N = np.array([F(1), F(x)])[:, None, None]
    for _ in range(n):
        R, S = lift(V, M), lift(V, N)
        L = np.array([np.kron(g, np.eye(len(M[0]), dtype=object)) for g in V])
        M, N = L @ R @ S, L @ S
    return M, N


def core(A, V, M, N, star):
    if not star:
        return power(lift(V, M) @ lift(A, M), 3).trace()
    W = power(lift(A, M), 2) @ lift(A, N)
    blocks = [np.kron(v, np.eye(len(M[0]), dtype=object)) @ W for v in V]
    return sum(A[i, j, k] * (blocks[i] @ blocks[j] @ blocks[k]).trace()
               for i, j, k in product(digits, repeat=3))


def signed(A, V, star):
    return core(A, V, *ring(A, 0, 1), star)


def remainder(A, V, star):
    L, S = ring(U, F('.20'), 1)
    m = (L[0] @ S[0]) if not star else (power(L[0] @ S[0], 2) @ S[0])
    outer = power(m, 3 if star else 6).trace()
    total = core(A, V, *ring(U, F('.20'), 2), star)
    empty = core(A, V, *ring(U, 0, 1), star)
    return total - outer * empty


def verify_core():
    lo = F('1.5320888862379560704')
    hi = lo + F(1, 10**19)
    assert lo**3 - 3*lo + 1 < 0 < hi**3 - 3*hi + 1
    a, aa = [(t*t - 2)/3 for t in (lo, hi)]
    b, bb = (1 - 3*aa*aa)/hi, (1 - 3*a*a)/lo
    assert aa*beta < A and bb*beta < B
    assert a**6 / (2 - 1/beta)**5 > F('2.406e-6')
    W = F('1.15')
    M, N = ring(U, F('.20'), 2)
    R = U.copy()
    R[1] = 0
    R[0, 0, 0] = 0
    d = (lift(R, M) @ power(lift(U, M), 5)).trace()
    print('ring bound at a missing edge, millionths', float(d*10**6))
    assert d < F('2.500e-6') and W*d < 1-1/beta
    assert F('2.406e-6')/2 - W*(d-A**6) - F('1e-10') > F('1.09e-6')
    y = 10**18
    down = [F(1), F(0)] + [F(int(v*y), y) for v in (a, b, 3*a*a)]
    up = [F(1), F(0)] + [F(int(v*y)+1, y) for v in (aa, bb, 3*aa*aa)]
    small, big = np.array(down), np.array(up)
    sign = np.array([1, 1, -1, -1, -1])
    for star in [False, True]:
        for shifted in [0, 1]:
            def values(t):
                return signed(t[pairs], t[pairs + shifted], star)

            x, z = values(small*sign), values(big*sign)
            e = values(big) - values(small)
            assert abs(z-x) <= e
            w = remainder(big[pairs], big[pairs+shifted], star)
            print('D' if star else '-D', 'test' if shifted else 'ordinary',
                  'in millionths',float(x*10**6), float(w*10**6))
            if shifted:
                if star:
                    assert x-e > F('829.27e-6') and w < F('2.12e-6')
                    assert (x-e-W*w)/F('1.00021') > F('826e-6')
                else:
                    assert x+e < F('40.47e-6') and w < F('4.59e-6')
                    assert (x+e+W*w)/F('.99979') < F('46e-6')
            else:
                assert 1 < x-e < x+e < F('1.00003') and w < F('.00015')
                assert abs(x-1) + e + W*w < F('.00021')


if __name__ == '__main__':
    verify_prices()
    verify_core()
    print('PASS 03 free layer')
