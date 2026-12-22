"""Audit the fixed-colour slice lemma on small matroids. No third-party modules.

The two searches generate all labelled matroids through n=5 and standard-form
representations for rank 3 through n=7 over F2, n=6 over F3. A nonrepresentable
example and two disconnected matroids test the hypotheses.
"""
from itertools import combinations, product


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask -= bit


def valid(family):
    return all(any((a ^ x ^ y) in family for y in bits(b & ~a))
               for a in family for b in family for x in bits(a & ~b))


def connected(graph):
    seen, stack = set(), [next(iter(graph))]
    while stack:
        v = stack.pop()
        if v not in seen:
            seen.add(v)
            stack.extend(graph[v] - seen)
    return len(seen) == len(graph)


def check(n, family, negative=False):
    b = min(family)
    fg = {1 << i: set() for i in range(n)}
    adj = {a: set() for a in family}
    for a in family:
        for c in family:
            if (a ^ c).bit_count() != 2:
                continue
            adj[a].add(c)
            if a == b:
                i, j = bits(a ^ c)
                fg[i].add(j)
                fg[j].add(i)
    if not connected(fg) and not negative:
        return 0
    assert connected(fg) == (not negative)
    slices = 0
    for red in range(1 << (n-1)):  # colour complements give the same fibres
        levels = {}
        for a in family:
            levels.setdefault((red & a).bit_count(), set()).add(a)
        for nodes in levels.values():
            slices += 1
            if not connected({a: adj[a] & nodes for a in nodes}):
                assert negative, (family, red, nodes)
                return -1
    assert not negative
    return slices


def all_small(n):
    for rank in range(n+1):
        ground = [sum(c) for c in combinations((1 << i for i in range(n)), rank)]
        for used in range(1, 1 << len(ground)):
            family = frozenset(ground[i.bit_length()-1] for i in bits(used))
            if valid(family):
                yield family


def represented(n, p):
    columns = list(product(range(p), repeat=3))
    lines = [v for v in columns if next((i for i in v if i), 0) == 1]
    def det(a,b,c):
        return (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
                + a[2]*(b[0]*c[1]-b[1]*c[0])) % p
    unit = ((1,0,0), (0,1,0), (0,0,1))
    seen = set()
    for extra in product(lines, repeat=n-3):
        m = unit + extra
        family = frozenset((1<<i)|(1<<j)|(1<<k)
                           for i,j,k in combinations(range(n),3)
                           if det(m[i],m[j],m[k]))
        if family not in seen:
            yield family
            seen.add(family)


def main():
    total = small = models = 0
    for n in range(1,6):
        for f in all_small(n):
            small += 1
            total += check(n, f)
    assert small == 2+5+16+68+406
    for n, p in ((6,2), (7,2), (6,3)):
        for f in represented(n,p):
            models += 1
            total += check(n, f)
    # Vamos matroid, the four pairs are consecutive.
    v8 = frozenset(x for x in range(256) if x.bit_count() == 4
                   and x not in {15,51,195,60,204})
    assert valid(v8)
    total += check(8, v8)
    for n, f in [(4,{5,6,9,10}), (5,{5,6,9,10,17,18})]:
        assert valid(f) and check(n,f,negative=True) == -1
    print(f"PASS basis slices: {small} small, {models} represented, Vamos;"
          f" {total} connected slices, two negative controls")


if __name__ == "__main__":
    main()
