"""Check the paper's balanced-weight calculation on open squares and cubes.

In the layer checks, the entries are conjugated by diag((-sqrt(2))**|S|).
For nonempty entrance S, store the source as -d_S/(-sqrt(2))**|S|.
Only the tiny examples are enumerated. No limit argument uses this file.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product


def half_power(exponent):
    assert exponent % 2 == 0
    return F(2)**(exponent//2)


def block(mask):
    x, y = zip(*mask)
    z = [-a-b for a, b in mask]
    return ((min(x), min(y)), tuple(max(h)-min(h) for h in (x, y, z)),
            -sum(min(h) for h in (x, y, z)))


def inv(mask):
    (i, j), (a, b, _), _ = block(mask)
    return frozenset((2*i+a-x, 2*j+b-y) for x, y in mask)


def contract(n):
    """Scan horizontal marked edges at U, keeping only degrees 0, 2 and 3."""
    cell = list(product(range(n), repeat=2))
    options = []
    for i, j in cell:
        adj = [cell.index(p) for p in ((i, j), (i-1, j), (i, j-1)) if p in cell]
        options.append([tuple(x for l, x in enumerate(adj) if a >> l & 1)
                        for a in range(1 << len(adj))])
    M, d = Counter(), Counter()
    vals = [0]*len(cell)
    left = []

    def grow(pos, pairs, threes):
        if pairs > 3:
            return
        if pos == len(cell):
            if 1 in vals or not left:
                return
            r, c = pairs+vals.count(2), threes+vals.count(3)
            if r == 3:
                d[frozenset(left)] += half_power(-c-len(left))
            if pairs == 0:
                T = frozenset(y for y, h in zip(cell, vals) if h == 2)
                M[frozenset(left), T] += half_power(len(T)-len(left)-c-r)
            return
        for h in options[pos]:
            for i in h:
                vals[i] += 1
            for v in (0, 1):
                q = len(h)+v
                if q in (1, 4):
                    continue
                if v:
                    left.append(cell[pos])
                grow(pos+1, pairs+(q == 2), threes+(q == 3))
                if v:
                    left.pop()
            for i in h:
                vals[i] -= 1

    grow(0, 0, 0)
    return M, d


def histories(k):
    rows = [((1,), F(1), {(0, 0)})]
    for j in range(1, k):
        new = []
        for prev, p, active in rows:
            u = (0, *prev, 0)
            q = [i+t for i, t in zip(u, u[1:])]
            for r in product(*((0, 1) if b == 2 else (b,) for b in q)):
                sites = active | {(i, j-i) for i, x in enumerate(r) if x}
                new.append((r, p / 2**q.count(2), sites))
        rows = new
    for last, p, active in rows:
        if all(last):
            yield p, active


def sources(n):
    out = {}
    for k in range(1, n+1):
        for p, sites in histories(k):
            h = Counter((i+x, j+y) for i, j in sites
                        for x, y in ((0, 0), (1, 0), (0, 1)))
            ends = [(0, 0), (k, 0), (0, k)]
            assert set(s for s, c in h.items() if c == 1) == set(ends)
            for marks in product((0, 1), repeat=3):
                if k == 1 and sum(marks) < 2:
                    continue
                S = {s for s, c in h.items() if c == 2}
                S.update(s for s, a in zip(ends, marks) if a)
                for dx in range(n-max(i for i, j in S)):
                    for dy in range(n-max(j for i, j in S)):
                        mask = frozenset((i+dx, j+dy) for i, j in S)
                        assert mask not in out
                        out[mask] = p * F(2)**(2-k-len(S))
    return out


def check(n):
    M, d = contract(n)
    assert d == sources(n)
    sums = Counter()
    for (s, t), h in M.items():
        i, j = block(s), block(t)
        assert i[:2] == j[:2] and i[2] == j[2]+1
        assert h*F(2)**(len(s)-len(t)) == M[inv(t), inv(s)]
        sums[s] += h
    assert max(sums.values()) == F(1, 8)
    print('open square', n, 'sources', len(d), 'nonzero transfer entries', len(M))
    if n == 2:
        return

    def step(matrix, x):
        y = Counter()
        for (i, j), value in matrix.items():
            y[i] += value*x[j]
        return y

    f = Counter({inv(i): h for i, h in d.items()})
    MT = Counter({(inv(i), inv(j)): h for (i, j), h in M.items()})
    responses = d + step(M, f + step(MT, f))
    for s, v in d.items():
        w, level = block(s)[1:]
        if level == 2 and sorted(w) in ([1, 2, 2], [2, 2, 2]):
            h = responses[inv(s)] / v
            assert responses[s] == v
            assert h == (F(1, 1024) if len(s) == 5 else F(17, 4096))
            for r in (s, inv(s)):
                row = Counter({r: F(1)})
                assert not any(step(M, step(M, step(MT, row))).values())


def spacing():
    A, B, t, v = F(9, 196), F(3, 64), F(1, 8), F(1, 32)
    mass = F(19, 8192)+F(27, 65536)*F(32, 31)
    q = F(1, 52)
    chord_error = F(17, 1024)*q/(1-q)**2+mass*t/(1-t)**2
    assert chord_error < F(781, 10**6)
    assert A*t*(1-t)+B*v*(1-v)-chord_error > F(56, 10000)
    assert A*t+B*v+chord_error < F(8, 1000)
    raw, charge = F(625, 100000), F(83, 10000)
    assert chord_error/t < raw
    assert raw/(1-t)**2 < F(82, 10000) < charge
    assert max(1+t+t*(1+t), F(1, 4)+1+t)*charge < F(12, 1000)
    assert A*(1-t)**2 > F(35, 1000)
    assert A/2-2*charge > F(6, 1000)
    # Test the interval identity on indicator functions and all subsets.
    # Each key indexes the only configuration at which the function is one.
    for n in range(1, 9):
        for w in range(1 << n):
            terms = Counter({0: 1})
            for j in range(n):
                end = 1 << j
                if w & end:
                    terms[end] += 1
                    terms[0] -= 1
                    for i in range(j):
                        start = 1 << i
                        if w & start:
                            a = w & (2*end-start)
                            terms[a] += 1
                            terms[a ^ start] -= 1
                            terms[a ^ end] -= 1
                            terms[a ^ start ^ end] += 1
            assert {k: v for k, v in terms.items() if v} == {w: 1}
    print('PASS balanced chord, spacing and supporting slopes', chord_error)


def energy():
    b = F(1, 64)
    z = F(1, 32)/(1-3*b*b/2)
    y = (F(1, 8)-b*z)**2+(b*z)**2/2
    lo, hi = F(51, 53)*y/2, F(53, 51)*y/2
    rest = F(9, 7)*F(32, 49)*(F(19, 8192)+F(27, 65536)*F(32, 31))
    assert 3*b*b/2 < F(1, 52)**2
    assert F(745, 100000) < lo <= hi < F(806, 100000)
    assert rest < F(2305, 1000000)
    assert hi+rest < F(1037, 100000)
    assert F(9, 224)+F(93, 2048)+F(745, 100000) > F(93, 1000)
    assert F(9, 196)+F(3, 64)+F(1037, 100000) < F(104, 1000)
    more = F(19, 8192)+F(27, 65536)*F(32, 31)
    error = F(17, 2048)*(F(52, 51)**2-1)+more/2*(F(8, 7)**2-1)
    lower = F(9, 196)*F(7, 8)**2+F(3, 64)*F(31, 32)**2+F(1, 128)-error
    upper = F(9, 196)+F(3, 64)+F(1, 128)+more/2+error
    assert error < F(749, 1000000)
    assert F(862, 10000) < lower < upper < F(1028, 10000)
    print('PASS sixth coefficient per added repeat', lower, upper)
    print('PASS balanced sources, responses and sixth-order bounds')


def cube(word):
    """Eight cells. Count the four singular directions via the support
    of the balanced map using integer weights, with no rank tolerance."""
    lines = list(product(range(2), repeat=2))
    bits = [1 << i for i in range(12)]
    x = {p: bits[i] for i, p in enumerate(lines)}
    y = {p: bits[i+4] for i, p in enumerate(lines)}
    z = {p: bits[i+8] for i, p in enumerate(lines)}

    def sector():
        h = {z[p]: 1 for p in lines}
        for i, k in lines:
            h[x[i, k]] = word[k]
            h[y[i, k]] = -word[k]
        assert len(h) == 12
        return [sum(v for key, v in h.items() if key & p) % 3
                for p in range(4096)]

    inputs = sector()
    gates = []
    for k in range(2):
        for i, j in lines:
            a, b, c = x[j, k], y[i, k], z[i, j]
            gates.extend([(a, c), (b, c)] if word[k] == 1 else
                         [(b, c), (a, c)])
            x[j, k], y[i, k] = b, a
    outputs = sector()
    columns = [0]*4096
    first = [-1]*4096
    parents = list(range(4096))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for mask in range(4096):
        row = {mask: 1}
        for a, b in gates:
            new = Counter()
            for p, v in row.items():
                if p & a and p & b:
                    new[p ^ a] += v
                    new[p ^ b] += v
                elif p & (a | b):
                    new[p | a | b] += 2*v
                else:
                    new[p] += 2*v
            row = new
        assert sum(row.values()) == 2**16
        for out, v in row.items():
            assert inputs[mask] == outputs[out]
            assert (mask == 0) == (out == 0)
            columns[out] += v << mask.bit_count()
            if first[out] < 0:
                first[out] = mask
            parents[root(first[out])] = root(mask)
    assert all(c == 2**(16+i.bit_count()) for i, c in enumerate(columns))
    sizes = sorted(Counter(root(i) for i in range(4096)).values())
    assert sizes == [1, 1364, 1365, 1366]
    print('balanced cube', word, 'support components', sizes)


def last_row(width):
    """Direct degree checks with no through bit above the row.
    x is the normal to the slice and y is the within-row carry.
    We sum the two normal outputs, keeping all incoming rows fixed."""
    entries = Counter()
    for sign in (1, -1):
        for x, y, z, out, carry, mid in product(range(2), repeat=6):
            a, b, c, d = (x, y, out, carry) if sign == 1 else (y, x, carry, out)
            u, v = z+a+d+mid, mid+b+c
            if u in (0, 3) and v in (0, 3):
                exponent = 4+out+carry-x-y-z-(u == 3)-(v == 3)
                assert exponent in (0, 2, 4)
                entries[sign, x, z, y, carry] += 1 << (exponent//2)
    for sign, base in ((1, 8), (-1, 4)):
        rows = [(1, 0, False, False)]
        for n in range(1, width+1):
            nxt = []
            best = 0
            for i, j, any_x, any_z in rows:
                for x, z in product(range(2), repeat=2):
                    r, s = [i*entries[sign, x, z, 0, a]+j*entries[sign, x, z, 1, a]
                            for a in (0, 1)]
                    if any_x or x:
                        assert (r == 0 or any_z or z) and r*base <= 4**n
                        best = max(best, r)
                    else:
                        assert r == (0 if any_z or z else 4**n)
                    if r or s:
                        nxt.append((r, s, any_x or x, any_z or z))
            rows = nxt
            if n >= 2:
                assert best*base == 4**n
        print('transverse row', sign, 'through width', n, 'max', F(best, 4**n))


if __name__ == '__main__':
    last_row(9)
    check(2)
    check(3)
    energy()
    spacing()
    for signs in product((1, -1), repeat=2):
        cube(signs)
