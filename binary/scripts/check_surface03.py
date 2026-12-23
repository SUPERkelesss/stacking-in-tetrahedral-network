"""Optional checks of the local constructions in surface03.tex.

Use the original incidences for the two-row corners and the compact fillings.
The proof of the arbitrary-size assertion is geometric in the text.
"""
from collections import Counter
from itertools import product

D = ((0, 0), (1, 0), (0, 1))
bits = (0, 1)
pairs = tuple(product(bits, repeat=2))
outputs = tuple(tuple(e for e in product(bits, repeat=3) if sum(e) % 3 == p)
                for p in bits)
classes = ({(0, 0)}, set(pairs[1:]))


def corners():
    # Slots on the four V's point along the two axes and into the same cell.
    table = (
        ("00000000", "00000000"),
        ("00010000", "00000100"),
        ("00000200", "00010000"),
        ("000102-0", "--000001"))
    for g, h in [(0, 0), (1, 0), (0, 1)]:
        for s, t, p, q, r, z in product(bits, repeat=6):
            out = set()
            for a, b, c, d in product(*(outputs[j] for j in (p, q, r, z))):
                if 2 in (g+h+a[2], s+a[0]+b[2], t+a[1]+c[2], b[1]+c[0]+d[2]):
                    continue
                out.add(((b[0], d[0]), (c[1], d[1])))
            ok = [str(i) for i, (A, B) in enumerate(product(classes, repeat=2))
                  if set(product(A, B)) <= out]
            if g+h:
                assert (ok or ["-"])[0] == table[2*s+t][p][4*q+2*r+z]
            else:
                assert ok
    # Inward collar, negative coordinates. Boundary inputs enter the origin
    # and the two axial sites, crossed holes go only to the next corner site.
    for group1, group2 in product(classes, repeat=2):
        for p, q, r, z in product(bits, repeat=4):
            x, y = group1, group2
            if x == classes[1] and y == classes[0]:
                x, y, q, r = y, x, r, q
            a = b = c = d = 0
            u, v, w = p, 0, 0  # first V sends to own, right, down
            if x == classes[1]:
                a = c = 1
                if p == 0:
                    u = v = w = 1
                    b, d = q, r
            elif y == classes[1]:
                if p == 0:
                    c = 1
                elif r == 0:
                    d = 1
                else:
                    c = d = w = 1
                    u = 0
            assert (a, b) in x and (c, d) in y
            assert (u, v, w) in outputs[p]
            assert 2 not in (a+c+u, b+v+q, d+w+r, z)
    print("PASS surface corners, 192 outward and 64 inward cases")


def add(v, w):
    return v[0]+w[0], v[1]+w[1]


def neg(v):
    return -v[0], -v[1]


def invert(S):
    return set(map(neg, S))


def translate(S, v):
    return {add(w, v) for w in S}


def normal(S):
    return translate(S, neg(min(S)))


def seven_sites():
    # The six neighbours of an E centre, the six A's and six B's.
    steps = {(1, 0), (-1, 1), (0, -1)}
    E = steps | invert(steps) | {(0, 0)}
    A = {add(v, v) for v in E if v != (0, 0)}
    B = {add(v, neg(w)) for v in steps for w in steps if v != w}
    assert len(E | A | B) == 19
    types = Counter()
    for centre in {add(v, w) for v in E for w in D}:
        triangle = translate(invert(D), centre)
        n = len(triangle & E)
        m = len(triangle & B)
        assert n+m+len(triangle & A) == 3
        types[n, m] += 1
        for holes in range(n, n+m+1):
            if holes in (1, 3):
                assert holes-n in (0, 1)
    assert types == {(3, 0): 3, (2, 1): 3, (1, 1): 6}
    print("PASS seven-site change,", sum(types.values()), "touched vertices")


def read(edges):
    # Occupied horizontal bonds, indexed by their V and U endpoints.
    for v, u in edges:
        assert add(u, neg(v)) in D
    masks = []
    for j in [1, 0]:
        degree = Counter(e[j] for e in edges)
        assert set(degree.values()) <= {2, 3}
        masks.append({v for v, k in degree.items() if k == 2})
    return tuple(masks)


def triangle(n):
    return {(x, y) for x in range(n+1) for y in range(n+1-x)}


def masks():
    S = {v for v in triangle(4) if min(*v, 4-sum(v)) == 0
         and max(*v, 4-sum(v)) < 4}
    H = {add(add(a, a), b) for a in D for b in D}
    for code, X, Y in [("0635/6005/5060/3300", invert(S), S),
                       ("6335/5060/5600/3000", S, H)]:
        edges = {((i, j), add((i, j), d)) for j, row in enumerate(code.split("/"))
                 for i, k in enumerate(row) for h, d in enumerate(D) if int(k) >> h & 1}
        x, y = read(edges)
        assert normal(x) == normal(X) and normal(y) == normal(Y)
    holes = Counter(add(v, d) for v in invert(triangle(2)) for d in D)
    assert set(holes.values()) == {1, 3}
    assert {v for v in holes if holes[v] == 1} == translate(invert(S), (1, 1))
    h = translate(set(D), (-1, -1))
    hexagon = {(v, add(v, d)) for v in h for d in D if add(v, d) in invert(D)}
    assert read(hexagon) == (invert(D), h)
    for ell in range(5, 65):
        n = ell+2
        corners = {(0, 0), (0, n), (n, 0)}
        edges = {(v, add(v, d)) for v in triangle(n)-corners for d in D}
        deg = Counter(u for v, u in edges)
        edges = {(v, u) for v, u in edges if deg[u] > 1}
        for v, d in [((1, 1), D[0]), ((ell, 1), D[1]), ((1, ell), D[2])]:
            edges.remove((v, add(v, d)))
        _, y = read(edges)
        origins = {(0, 0), (ell, 0), (0, ell)}
        mask = {add(v, neg(d)) for v in origins for d in D}
        assert translate(mask, (1, 1)) == y
        copies = {(add(v, a), add(u, a)) for v, u in hexagon for a in origins}
        assert read(copies) == (mask, {add(v, a) for v in h for a in origins})
    print("PASS compact fillings and triangular construction, legs 5 through 64")


if __name__ == "__main__":
    corners()
    seven_sites()
    masks()
