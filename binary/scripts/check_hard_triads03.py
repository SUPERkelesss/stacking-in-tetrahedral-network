"""Exact arithmetic companion to notes/hard-triads-03.md (no third-party modules)."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product


def exp_lo(x, n=8):
    value = F(1)
    for k in range(n, 0, -1):
        value = 1 + x * value / k
    return value


def exp_hi(x, n=8):
    assert 0 <= x < 1
    # The geometric majorant for the tail begins at the last included term.
    value = 1 / (1 - x / (n + 1))
    for k in range(n, 0, -1):
        value = 1 + x * value / k
    return value


def fs(row):
    return tuple(map(F, row.split()))


V = fs("1 .0744 .397 .594")
U = fs("1 .078 .43 .667")
h, M, e = fs(".0007 .00069 .77")
D = ((0, 0), (1, 0), (0, 1))
steps = {(x-a, y-b) for x, y in D for a, b in D} - {(0, 0)}
table = {(3, 0, 0): 1, (4, 1, 0): 3, (5, 2, 0): 9, (6, 0, 1): 1,
         (3, 3, 0): 1, (6, 3, 0): 29, (7, 1, 1): 6, (4, 4, 0): 6,
         (5, 2, 1): 3}


def local_checks():
    u, x, r = fs("19/32 3/16 1.5321")
    assert r**3 - 3*r + 1 > 0 and r**3 < u/(1-u)**2
    assert x**3 < 27*u*V[1]**3 and F(1, 16) < V[2]**3 and u < V[3]
    assert F("1.18")**3*u < 1 and F("1.26")**3 > 2
    assert F("1.18")*F("1.5")/2 > F(".23")*3*F("1.25")
    assert F("1.26")*(u+1)*(2*u*u-2*u+1) < 4*V[1]*3*(1+u*(1-u))
    assert 1+V[2] < 4*V[2] and 1+V[3] < 4*V[3]
    assert x*((3-x)**2+4) < e*(3-x)*(1+x*x) and 4*x*(3*u-u*u-1) < e
    z = (0, 1, -e)
    C = (fs("0 -1/12 -1/6"), fs("-1/12 1/6 -.15"), fs("-1/6 -.15 .18"))
    for i, j, k in combinations_with_replacement(range(3), 3):
        assert 6*abs(z[i]*z[j]*z[k] - C[i][j]-C[j][k]-C[k][i]) <= i+j+k


def diagrams():
    shapes = {((0, 0),)}
    count = Counter()
    for n in range(1, 5):
        more = set()
        for S in shapes:
            k = Counter((x-i, y-j) for x, y in S for i, j in D)
            key = tuple(list(k.values()).count(i) for i in (1, 2, 3))
            count[key] += 1
            assert key[0] >= 3
            T = Counter()
            for x, y in k:
                for side in (-1, 1):
                    tri = sorted((k[x, y], k[x+side, y], k[x, y+side]))
                    if tri[0]:
                        T[tuple(tri)] -= side
            T = {k: v for k, v in T.items() if v}
            one, two, three = (1, 1, 2), (1, 2, 2), (2, 2, 2)
            if n == 1:
                assert T == {(1, 1, 1): 1}
            elif n == 2:
                assert T == {one: 1}
            elif key == (5, 2, 0):
                straight = any((2*x-i, 2*y-j) in S for x, y in S
                               for i, j in S if (i, j) != (x, y))
                assert T == {(two if straight else one): 1}
            elif key == (3, 3, 0):
                assert T == {two: 3, three: -1}
            elif key == (4, 4, 0):
                assert T == {one: 1, two: 1}
            if n < 4:
                for i, j in S:
                    for a, b in steps:
                        v = (i+a, j+b)
                        if v in S:
                            continue
                        tmp = sorted((*S, v))
                        ox, oy = tmp[0]
                        more.add(tuple((x-ox, y-oy) for x, y in tmp))
        shapes = more
    assert count == table


def pressure_and_tail():
    def small(v, tilt=False):
        mass = wsum = cost = F(0)
        for (a, b, c), num in table.items():
            n = (a+2*b+3*c)//3
            w = num*v[1]**a*v[2]**b*v[3]**c
            B = n+a+b+3
            mass += w*n*(exp_hi(n*F(".08")) if tilt else 1)
            wsum += w*(exp_lo(n*F(".08")) if tilt else 1)
            cost += w*B*(exp_hi(n*F(".08")) if tilt else 1)
        return wsum-mass*cost/2, mass
    for k in (1, 2, 3):
        assert U[k] > V[k]*exp_hi(F(".115")*k/3)
    assert small(V, True)[0] > F(".0005321")
    assert small(U)[0] > F(".00057255") and small(U)[1] < F(".000735")
    d = F(".00173")
    assert (F(".0005925")-F(".0005321")) < d*F(".035")
    assert V[3]*V[1]**3 < V[2]**3
    for k in (2, 3):
        assert V[k] < V[1]**k*exp_lo(F("2.43")*k, 20)
    assert F("2.43")*d < F(".00422")
    assert F(".08")-F(".000593")*F("3.8")-F(".00422")*F("3.4") > F(".063")
    assert d + F(".000735") < F(".00247")
    s, t = fs(".053 .052")
    assert F(".063")-3*(F(".00247")+h) > s
    assert 11*s*(1+11*t) < 1 < 12*s*(1+12*t)
    for n in (11, 12):
        assert 4*exp_lo(s*n)*(1+t*n) > n*exp_hi(F(".01268"))
    tail = F(".000080")
    assert 4*(F(".0005925")-F(".00057255")) < tail
    assert 3*tail/V[1]**3 < F(".583")
    small_mass = small_error = F(0)
    for (a, b, c), num in table.items():
        n = (a+2*b+3*c)//3
        B = n+a+b+3
        w = num*V[1]**a*V[2]**b*V[3]**c*exp_hi(h*B)
        small_mass += n*w
        T = {(3, 0, 0): 0, (4, 1, 0): e, (5, 2, 0): e,
             (3, 3, 0): 3*e**2+e**3, (4, 4, 0): F(1, 4)}.get((a, b, c), 3*n)
        small_error += w*T/V[1]**3
    assert small_mass < F(".000598") < M-tail
    assert small_error < F(".250") and (1-M)*exp_lo(h) > 1
    m = 3*M
    assert 12*m+48*(m+m*m)+64*(m+3*m*m+m**3) < F(".26")
    assert 2*(3*m*m+m**3) < F(".063")*V[1]**3
    assert 1-h*7+h*h*49/2-(h*7)**3/6 > F(".9951")
    assert F(".9951")-F(".583")-F(".250")-F(".063") > F(".099")
    assert F(".099")*F(".23")**3 > F("1.26")*F(".00095")


def folded_transfer():
    X = (
        ((1000000, 7227, 7116, 3168), (7227, 108, 103, 66),
         (7116, 103, 1225, 563), (3168, 66, 563, 396)),
        ((2261, 1059, 44, 481), (1059, 815, 100, 461),
         (44, 100, 247, 736), (481, 461, 736, 2526)),
        ((24729, 404, 10908, 4847), (404, 35, 193, 129),
         (10908, 193, 4987, 2254), (4847, 129, 2254, 1155)),
        ((74, 88, 84, 765), (88, 223, 213, 880),
         (84, 213, 246, 970), (765, 880, 970, 9150)),
    )
    bounds = fs("1.003561 1.003549 1.003533 1.003557")
    G = (10, 3, 11)
    for s, t in product(range(2), repeat=2):
        def block(S, i, j):
            a, b = divmod(i, 2)
            A, B = divmod(j, 2)
            return U[s+S+a]*U[a+A+b]*U[b+B+t]
        for i, j in product(range(4), repeat=2):
            actual = sum(block(S, i, a)*block(S, j, b)*G[t+T]*X[2*S+T][a][b]/G[s+S]
                         for S, T in product(range(2), repeat=2)
                         for a, b in product(range(4), repeat=2))
            assert actual < bounds[2*s+t]*X[2*s+t][i][j]
    assert max(bounds) < exp_lo(F(".0005925")*6)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    local_checks()
    diagrams()
    pressure_and_tail()
    folded_transfer()
    print("Hard triads: 59 shapes, 10 triples, 4 folded blocks and all rational bounds passed.")
