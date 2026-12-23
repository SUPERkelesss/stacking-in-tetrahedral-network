"""Original-bit checks for the six-point test in surface03.tex. No numerical libraries."""
from functools import lru_cache
from itertools import product
from random import Random

if not __debug__:
    raise RuntimeError("run with assertions")

# Base for four Taylor coefficients. In our 4 x 4 test a single row
# of a cell matrix at e=0 sums to 4 or 16 before a pin average.
# The absolute coefficients of one cell are bounded coefficientwise
# in row sum by [4(1+5u)]^layers * 4 per inserted site, in addition
# to the pin weight. Even with six sites, the external factors,
# 16 cells and ten terms, every coefficient used is below 2^240.
E = 1 << 256
MASK = E**4 - 1
D = ((0, 0), (0, 1), (1, 0))
C = frozenset((2*i+1, 2*j+1) for i, j in D)
I = frozenset(((1, 2), (2, 1), (2, 2)))


def coeff(z, j):
    for _ in range(j):
        z = (z + E//2)//E
    return (z + E//2) % E - E//2


@lru_cache(None)
def link(forward, y, tagged=False):
    # Physical occupancy, incoming left and up, outgoing down and right.
    # For the second layer the arrows along both horizontal axes
    # reverse relative to U,V. Use the same global sweep in both.
    rows = []
    for l, b, d, r, v, x in product(range(2), repeat=6):
        a = v+x+(l+d if forward else b+r)
        t = v+y+(b+r if forward else l+d)
        if a not in (0, 3) or t not in (0, 3):
            continue
        exponent = x-y+d+r-l-b-(a == 3)-(t == 3)
        assert not exponent % 2 and exponent >= -4
        w = 1+(5 if a else -4)*E
        if forward and x:
            w = 1-E
        if tagged:
            assert forward
            w = -2*(1+2*E) if x else 4*w
        rows.append((x, l, b, d, r, w << (2+exponent//2)))
    return rows


@lru_cache(None)
def gate(layers, pin, tagged):
    dim = 1 << layers
    rows = [[] for _ in range(dim*dim)]
    for y, price in enumerate(pin):
        if price == 0:
            continue
        for u, a, b, d, r, w in link(True, y, tagged) if layers == 1 else (
            (u, a+2*f, b+2*g, d+2*h, r+2*k, w*z)
            for x, f, g, h, k, z in link(False, y)
            for u, a, b, d, r, w in link(True, x, tagged)):
            rows[dim*a+b].append((d, r, price*w))
    if not tagged:
        assert all(sum(v % E for _, _, v in row) % E ==
                   sum(pin)*4**layers for row in rows)
    return rows


def tensor(Y, S, layers):
    dim = 1 << layers
    n = len(Y)
    states = [1 << j.bit_count() for j in range(dim**n)]
    for i in reversed(range(n)):
        state = [x << j.bit_count() for x in states for j in range(dim)]
        stride = dim
        for j, pin in enumerate(Y[i]):
            scale_here = gate(layers, pin, (j, i) in S)
            nxt = [0]*len(state)
            offsets = [[(stride*(d-b)+r-a, w) for d, r, w in row]
                       for (a, b), row in zip(product(range(dim), repeat=2), scale_here)]
            for pos, v in enumerate(state):
                if not v:
                    continue
                off = dim*(pos % dim)+(pos//stride) % dim
                for inc, w in offsets[off]:
                    nxt[pos+inc] += v*w
            state = [x & MASK for x in nxt]
            stride *= dim
        states = [sum(state[j:j+dim]) & MASK for j in range(0, len(state), dim)]
    return sum(states) & MASK


def diff(Y, layers):
    def flip(S):
        m = len(Y)-1
        return frozenset((m-i, m-j) for i, j in S)

    def delta(S):
        return tensor(Y, S, layers)-tensor(Y, flip(S), layers)

    return (delta(C|I) - 32*(1+9*E+78*E**2)*delta(C)
            -304*E**2*sum(delta(C|{m}) for m in I)) & MASK


def check(Y, free=False):
    n = len(Y)
    for layers in (1, 2):
        x = diff(Y, layers)
        for j in range(layers+1):
            assert not coeff(x, j), (j, coeff(x,j), layers)
        if free:
            base = 3**(2*n*layers)*(3*4**layers)**(n*n)
            assert coeff(x, 3) == -512*base, (coeff(x, 3), -512*base)
            assert coeff(x, 2) == 0
    return 1


def test_ring():
    def mul(a, b):
        return [[sum(x*y for x, y in zip(u, v)) for v in zip(*b)] for u in a]

    def trace(a):
        return a[0][0]+a[1][1]

    L = [[0, -2*E], [-2*E, 2]]
    Y = mul(mul(L, [[0, -4*E], [-4*E, 1]]), L)
    for D0, D1, a, b in [
        ([[0, -4*E], [-4*E, 1]], [[-4*E, 1], [1, -3*E]],
         64+3072*E**2, 9600*E**2),
        ([[1, -E], [-E, 0]], [[-4*E, 0], [0, 1-3*E]],
         2-18*E+102*E**2, 72*E**2)
    ]:
        A, B = mul(Y, D0), mul(Y, D1)
        s = 1 if D0[0][0] == 0 else 4
        AA, BB = mul(A, A), mul(B, B)
        assert (trace(mul(A, AA))*s**3+2*trace(mul(B, BB))-a*s**3) % E**3 == 0
        assert (6*trace(mul(A, BB))-b*s**2) % E**3 == 0


def check_totals():
    from math import comb
    moments = [2]
    for i in range(1, 7):
        moments.append(sum(comb(i, j)*moments[j] for j in range(i)))
    assert moments == [2, 2, 6, 26, 150, 1082, 9366]
    # Column bound in the paper, counting the extensions at both ends.
    from math import factorial
    from fractions import Fraction
    m = [v//2 for v in moments]
    total = 0
    for n, a in enumerate((192, 9, 3), 1):
        # P(x)=(l+1)(l+3)^n-l(l+2)^n at l=n+x.
        p = [0]*(n+2)
        for r in range(n+1):
            p[r] += comb(n, r)*((n+1)*(n+3)**(n-r)-n*(n+2)**(n-r))
            p[r+1] += comb(n, r)*((n+3)**(n-r)-(n+2)**(n-r))
        assert p.pop() == 0
        h = sum(a0*b0*m[i+j] for i, a0 in enumerate(p)
                for j, b0 in enumerate(p))
        assert h == (57, 8657, 2272161)[n-1]
        total += 5*a*h*(Fraction(4**n, factorial(n))
                         + Fraction(12*4**(n-1), factorial(n-1)))
    assert total == 3658148760 < 2**32


if __name__ == "__main__":
    check_totals()
    test_ring()
    rng = Random(81703)
    checks = check([[(1, 2)]*4]*4, True)
    for p in [(0,1),(1,0),(1,1)]:
        checks += check([[p]*4]*4)
    for _ in range(8):
        checks += check([[rng.choice(((0,1),(1,0))) for x in range(4)] for y in range(4)])
    print("OK  geometric sums, ring traces and original-bit coefficients on", checks, "squares")
