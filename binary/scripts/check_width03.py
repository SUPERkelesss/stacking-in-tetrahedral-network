"""Integer checks for the width-two proof and the four by four example."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product


def bits(n):
    return list(product((0, 1), repeat=n))


@lru_cache(None)
def transfer(w, x, y):
    """Rows of X,Y use the left column as the least significant bit."""
    states = bits(w)
    T = [[0] * len(states) for _ in states]
    for a, b in enumerate(states):
        for side in bits(w+1):
            out = 0
            for i in range(w):
                same = (-(x >> i & 1) - b[i] - side[i]) % 3
                o = (-(y >> i & 1) - same - side[i+1]) % 3
                if 2 in (same, o):
                    break
                out = 2*out+o
            else:
                T[a][out] += 1
    return T


def linear(A, B, factor=1):
    return [[x+factor*y for x, y in zip(a, b)] for a, b in zip(A, B)]


def mm(A, B):
    return [[sum(x*y for x, y in zip(a, b)) for b in zip(*B)] for a in A]


def matrices():
    # In Z[t]/(t^2-t-1), check each identity for both golden roots.
    I = [[1, 0], [0, 1]]
    L = [([[1, 0], [1, 0]], [[0, 1], [0, 2]]),
         ([[0, 1], [0, 2]], [[1, 1], [2, 1]])]
    N = [([[-1, 1], [1, 1]], [[-1, 1], [0, -1]]),
         ([[1, 1], [1, 1]], [[1, -2], [-1, 0]])]
    def times_t(A, power):
        a, b = A
        return (b, linear(a, b)) if power else (a, b)
    sel = lambda A, u, v: [[A[2*i+u][2*j+v] for j in range(2)] for i in range(2)]
    for y in range(4):
        i, j = y % 2, y // 2
        x0, x1, x2, x3 = [transfer(2, x, y) for x in range(4)]
        M, H = linear(linear(x0, x1), linear(x2, x3)), linear(x1, x2, -1)
        for k in range(2):
            assert (sel(M, k, 0), sel(M, k, 1)) == times_t(times_t(L[i], j), k)
        d = sel(H, 1, 1)
        assert (linear(sel(H, 0, 0), d),
                linear(linear(sel(H, 1, 0), sel(H, 0, 1)), d)) == times_t(N[i], j)
    # Bounds on the ratios and the middle insertion with rational enclosures.
    lo, hi = Q("1.61803398"), Q("1.61803400")
    assert lo*lo < 1+lo and hi*hi > 1+hi and 1/lo**2 < Q(".39")
    left = [(Q("1.118"), Q("3.237")), (Q("1.18"), Q("2.86")), (Q(7,6), Q(17,6))]
    right = [(1, 2), (Q("1.52"), Q("1.77")), (Q(3,2), Q(7,4))]
    def entries(pair, sign):
        return [[a+(hi if sign*b > 0 else lo)*b for a, b in zip(r, s)]
                for r, s in zip(*pair)]
    for trans, intervals in enumerate([left, right]):
        start = [I[0], I[1]]
        for lower, upper in intervals + [intervals[-1]]:
            for v, m in product(start, L):
                def calc(M):
                    return mm([v], list(zip(*M)) if trans else M)[0]
                a, b = calc(entries(m, -1))
                A, B = calc(entries(m, 1))
                # For the first step use t^2=t+1 for shared factors.
                if trans and start == [I[0], I[1]]:
                    assert m[0][1][0] >= m[0][0][0] and m[1][1][0] >= m[1][0][0]
                    for k in range(2):
                        for z in (lo, hi):
                            col = [m[0][i][k]+z*m[1][i][k] for i in range(2)]
                            assert col[0] <= col[1] <= 2*col[0]
                else:
                    assert lower*A <= b and B <= upper*a
            start = [[1, lower], [1, upper]]
    goals = ((3700, 4400, 2000, 2100), (500, 40, 1600, 1500))
    for k in range(2):
        for (r, s), goal in zip(product(left[-1], right[-1]), goals[k]):
            def val(T):
                return mm(mm([[1, r]], T), [[1], [s]])[0][0]
            assert 100000*val(entries(N[k], -1)) > goal*(2+hi)*val(entries(L[k], 1))
    assert 3*Q(".7")**32 < Q(".00004")
    assert (1+Q(".00004"))**2 < 1+Q(".000081")
    assert Q(".0004")-Q(".000081") > Q(".0003")*(1+Q(".000081"))
    eps = Q(1, 2**(20*143+10))
    assert 8*4**129*eps <= Q(".0003") and 3*eps*2**(20*143) < 1


def support():
    def code(values):
        return ''.join(str(i) for i in sorted(values))
    t = [transfer(2, 3, y) for y in range(4)]
    rows = [[code(i for i, a in enumerate(row) if a) for row in mat] for mat in t]
    assert rows == [s.split() for s in ("3 2 3 12", "1 03 13 023", "23 3 23 013",
                                             "01 123 0123 123")]
    reach = {frozenset([i]) for i in range(4)}
    for expected in ("1 2 3", "2 3", "3 12", "013 23 12", "013 23", "123"):
        full = {frozenset(j for j in range(4) if any(mat[i][j] for i in pre))
                for mat in t for pre in reach}
        reach = {s for s in full if not any(a < s for a in full)}
        assert set(map(code, reach)) == set(expected.split())
    ends = []
    for y, o in product(range(4), repeat=2):
        ends.append([{x for x in range(4) if any(transfer(2, x, y)[b][o]
                       for b in range(first, 4))} for first in (0, 1)])
    assert [code(b) for a, b in ends] == (
        "1 23 23 0123 23 0123 0123 0123 23 123 0123 0123 0123 0123 0123 0123".split())
    for (a, b), (c, d) in product(ends, repeat=2):
        assert bool(a & c) == bool(b & d)


def boundary_example():
    # K K^T uses two positive layers with the same exit.
    def all_exits(X):
        tree = [[1]*16]
        for x in X:
            matrices = [transfer(4, x, y) for y in range(16)]
            sparse = [[(i, j, row[j]) for i, row in enumerate(M)
                       for j in range(16) if row[j]] for M in matrices]
            more = []
            for v in tree:
                for matrix in sparse:
                    nxt = [0]*16
                    for i, j, w in matrix:
                        nxt[j] += v[i]*w
                    more.append(nxt)
            tree = more
        return [sum(v) for v in tree]
    col = [all_exits([15, 9, 13, 15]), all_exits([15, 11, 9, 15])]
    for t, target in [(0, (16014450, 20945779)), (15, (23447673682, 23304070918))]:
        b = all_exits([t]*4)
        assert tuple(sum(x*y for x, y in zip(a, b)) for a in col) == target


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    matrices()
    support()
    boundary_example()
    print("Width two: golden-ratio matrices, cone bounds, support and two-layer counts passed.")
