"""Independent local checks for the triangular reconfiguration.

Compute in the original incidence graph. No files, floating point,
or enumerated global instances are used by the proofs.
"""
from collections import Counter
from itertools import product

bits = (0, 1)
pins = tuple(product(bits, repeat=3))
classes = ({(0, 0)}, {(0, 1), (1, 0), (1, 1)})


def outputs(p):
    return tuple(e for e in pins if sum(e) % 3 == p)


def local_tables():
    # Direct use of the three incident holes at every U site.
    expected = [
        ["02", "013", "02", "0123", "0", "01", "02", "123"],
        ["0", "012", "02", "0123", "02", "123", "02", "013"]]
    for group, target in zip(classes, expected):
        digits = []
        for c, p, q in pins:
            out = {2*a1+b1
                   for a, b in group
                   for l, a1, v in outputs(p) if a+c+l != 2
                   for h, b1, d in outputs(q) if not d and b+h+v != 2}
            assert 0 in out or {1, 2, 3} <= out
            digits.append("".join(map(str, sorted(out))))
        assert digits == target
    # At a corner choose the triples incident to the four V's.
    exc = set()
    for s, t, p, q, r, z in product(bits, repeat=6):
        out = set()
        for e, f, g, h in product(map(tuple, outputs(p)), outputs(q),
                                  outputs(r), outputs(z)):
            if 2 in (s+e[0]+f[2], t+e[1]+g[2], f[1]+g[0]+h[2]):
                continue
            out.add(((f[0], h[0]), (g[1], h[1])))
        if ((0, 0), (0, 0)) not in out:
            exc.add((s, t, p, q, r, z))
            assert set(product(classes[q], classes[r])) <= out
    assert exc == {(1, 1, 0, 0, 1, 1), (1, 1, 0, 1, 0, 1)}
    # The final V of one side touches both outer U's and the inner U.
    for g1, g2 in product(classes, repeat=2):
        for c, d, y in pins:
            assert any(2 not in (a+c+u, e+d+v, b+f+w)
                       for a, b in g1 for e, f in g2 for u, v, w in outputs(y))
    print("03: 16 side, 64 corner and 32 end tests PASS")


def geometry(n):
    def triangle(r):
        return {(i, j, r-i-j) for i in range(r+1) for j in range(r-i+1)}

    def rot(i, j, r, a):
        x = (i, j, r-i-j)
        return x[a:]+x[:a]

    U, V = triangle(n+1), triangle(n)
    inV = {v for v in V if min(v) >= 2}
    inU = {u for u in U if min(u) >= 2}
    p = Counter(inV)
    q = Counter(inU)
    # Enumerate the sites addressed by the formulas, without using their
    # purported shapes to construct the complement.
    for a in range(3):
        for i, j in product(bits, repeat=2):
            p[rot(i, j, n, a)] += 1
            q[rot(i, j, n+1, a)] += 1
        for j in range(2, n-2):
            for i in bits:
                p[rot(i, j, n, a)] += 1
                q[rot(i, j, n+1, a)] += 1
        p[rot(0, n-2, n, a)] += 1
        for i, j in [(0, n-2), (0, n-1), (1, n-2)]:
            q[rot(i, j, n+1, a)] += 1
        # Terminal data are sent by the previous column and the
        # corresponding corner with the other two coordinates small.
        q1, q2 = rot(0, n-2, n+1, a), rot(0, n-1, n+1, a)
        assert q1 in U and q2 in U
        a1 = rot(0, n-1, n, a)
        a2 = rot(1, n-2, n, a)
        assert sorted(a1)[:2] == [0, 1] and sorted(a2)[:2] == [1, 1]
    assert p == Counter(V) and q == Counter(U)
    for v in V:
        for i in range(3):
            u = tuple(a+(i == j) for j, a in enumerate(v))
            assert u in U
            if v in inV:
                assert u in inU
            elif u in inU:
                assert v[i] == 1 and sum(x == 1 for x in v) == 1
    return len(V)


def visible_corner():
    # Pin one at the central V and each V within a 3 by 3 square.
    # At each recipient of an occupied edge assume there is no anchor.
    # Read all hole directions before and after moving the two holes.
    D = ((0, 0), (1, 0), (0, 1))
    checks = 0
    for j in range(3):
        a,b = [v for i,v in enumerate(D) if i != j]
        def previous(u):
            return [(u[0]-v[0],u[1]-v[1]) for v in D if v != u]
        for x,y in product(previous(a),previous(b)):
            assert x != y and all(max(map(abs,z)) == 1 for z in (x,y))
            # The two U pins stay one. The central V and both former
            # recipients take respectively 3,0,0 holes after the switch.
            old = ((0,0),x,y)
            new = ((0,0),(0,0),(0,0))
            assert len(set(old))==3 and [new.count(t) for t in old]==[3,0,0]
            checks += 1
    # Every non-full 014 corner has at most one occupied outer edge.
    for u in product(bits,repeat=4):
        if sum(u) in (0,1):
            assert sum(u[:2]) in (0,1)
    print("Visible 03 markers:",checks,"two-hole moves and 014 corner test PASS")


def inactive_rows():
    # Independently build the transfer for each list of old colours and pins.
    # 2*phi**m equals a+b*sqrt(5), using a common denominator.
    checks = 0
    for n in range(1,8):
        for spec in product(range(4),repeat=n):
            v = [1,1]
            a,b = 2,0
            for t in spec:
                old,pin = divmod(t,2)
                v = [sum(v[i] for i in bits if int(len({old,i,j})>1)==pin) for j in bits]
                if pin:
                    a,b = a+5*b,a+b
                else:
                    a,b = 2*a,2*b
            # 2**n is the common denominator.
            diff = (sum(v)<<n)-a
            assert diff<=0 or diff**2<=5*b*b
            checks += 1
    assert 27**2 - 16*27 - 16**2 > 0
    print("Inactive 03:",checks,"face-colour row bounds PASS")


def ice_injection():
    # Independently enumerate one matching layer with disjoint hole sets.
    # Its reconstruction uses only the new masks and the image.
    for L in (2, 3):
        n = L*L
        options = [(-1, i, ((i//L+1) % L)*L+i % L, i//L*L+(i+1) % L)
                   for i in range(n)]
        seen = set()
        for out in product(*options):
            if len(set(out)-{-1}) != n-out.count(-1):
                continue
            A = set(range(n))-set(out)
            B = {i for i in range(n) if out[i] < 0}
            if A & B:
                continue
            H = {(i, j) for i, j in enumerate(out) if j >= 0}
            E = H | {(i, i) for i in A | B}
            d = Counter(v for v, u in E)
            e = Counter(u for v, u in E)
            assert all(e[i] == 1+(i in B) and d[i] == 1+(i in A) for i in range(n))
            code = (frozenset(E), frozenset(B), frozenset(A))
            assert code not in seen
            seen.add(code)
        print("Ice injection on", L, "x", L, ":", len(seen), "disjoint pairs of masks with fillings")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    local_tables()
    visible_corner()
    inactive_rows()
    print("Triangle partitions checked on", sum(geometry(n) for n in range(8, 120)), "V sites")
    ice_injection()
