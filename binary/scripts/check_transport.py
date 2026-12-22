"""Finite identities for the exchange of entrance masks and the component test.

The horizontal quotient e1 -> 1, e2 -> -1 modulo 3 is K(3,3).
Weights are unnormalized integers. No infinite-volume claim is tested here.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from math import prod

V = range(6)
E = [(i, 3+j) for i in range(3) for j in range(3)] + [(i,) for i in V]
# For exchange split one edge into two free stubs to break permutation symmetry.
OPEN = E.copy()
OPEN[0] = (0,)
OPEN.append((3,))
INC = [tuple(j for j, e in enumerate(OPEN) if i in e) for i in V]


def masks(k, cut=False):
    fillings = {}
    for bits in range(1 << (9+int(cut))):
        h = (bits & 511) | ((bits >> 9 if cut else bits & 1) << 15)
        pin = [k-sum(h >> j & 1 for j in links) for links in INC]
        if min(pin) < 0 or max(pin) > 1:
            continue
        s = h + sum(x << (9+i) for i, x in enumerate(pin))
        x, y = (s >> 9) & 7, (s >> 12) & 7
        if cut:
            y += 8*(s & 1) + 16*(s >> 15)
        else:
            assert x.bit_count() == y.bit_count()
        fillings[s] = x, y
    return fillings


def law(fills, wall):
    # The conditional law given the entrance weights each filling by wall[y].
    amp = Counter()
    for x, y in fills.values():
        amp[x] += wall[y]
    mass = {s: amp[x]*wall[y] for s,(x,y) in fills.items()}
    p = Counter()
    for s,(x,y) in fills.items():
        p[x] += mass[s]
    assert p == {x: a*a for x,a in amp.items()}
    return mass, p


def pairings(s, t):
    def choices(links):
        a = [j for j in links if s & ~t & (1<<j)]
        b = [j for j in links if t & ~s & (1<<j)]
        assert len(a) == len(b)
        return [tuple(sorted((min(i, j), max(i, j)) for i,j in zip(a, perm)))
                for perm in permutations(b)]
    return [choices(links) for links in INC]


def switch(s, t, pairs):
    g = defaultdict(list)
    for match in pairs:
        for i, j in match:
            g[i].append(j)
            g[j].append(i)
    change = seen = 0
    for j in range(9,12):
        if not g[j] or seen & (1<<j):
            continue
        path = [j]
        while True:
            opts = [i for i in g[path[-1]] if len(path)<2 or i != path[-2]]
            if not opts:
                break
            assert len(opts)==1 and opts[0] not in path
            path.append(opts[0])
        union = sum(1<<i for i in path)
        seen |= union
        assert path[-1]==0 or path[-1] >= 9
        if 9 <= path[-1] < 12:
            change |= union
    return s ^ change, t ^ change


def exchange(k):
    fills = masks(k,cut=True)
    a,p = law(fills,[1+(j//8)%3 for j in range(32)])
    b,r = law(fills,[1+(2*j//8)%3 for j in range(32)])
    before, after = Counter(), Counter()
    n = changed = 0
    for s,t in product(fills, repeat=2):
        x,y = fills[s]
        u,v = fills[t]
        opts = pairings(s,t)
        size = prod(map(len,opts))
        assert 64%size == 0
        for paired in product(*opts):
            ss,tt = switch(s,t,paired)
            assert switch(ss,tt,paired)==(s,t)
            inv = pairings(ss,tt)
            assert all(j in L for j,L in zip(paired,inv))
            assert prod(map(len,inv))==size
            xx,yy = fills[ss]
            uu,vv = fills[tt]
            assert (yy,vv)==(y,v)
            assert (xx ^ uu)==(x ^ u)
            assert xx.bit_count()==x.bit_count() and uu.bit_count()==u.bit_count()
            mass = a[s]*b[t]*(64//size)
            other = a[ss]*b[tt]*(64//size)
            # The coefficient of the log density change is exactly one half.
            assert mass**2*p[xx]*r[uu]==other**2*p[x]*r[u]
            before[x,u] += mass
            after[xx,uu] += mass
            n += 1
            changed += xx != x
    assert before == {(x,u): 64*p[x]*r[u] for x,u in product(p,r)}
    assert before.total()==after.total() and before != after and changed>0
    return n,changed


def codes(k):
    # At fixed cardinality the masks have equal multiplicity on both sides.
    # Verify this and the finite exponential moment, including equality with
    # the true conditional codes and leading vectors of this sector.
    sectors = defaultdict(list)
    for x,y in masks(k).values():
        sectors[x.bit_count()].append((x,y))
    checks = 0
    for edges in sectors.values():
        left,right = (Counter(z) for z in zip(*edges))
        assert left == right and len(set(left.values()))==1
        d = max(left.values())
        # Connectivity of the mask graph.
        A = {min(left)}
        while True:
            B = {y for x,y in edges if x in A}
            C = {x for x,y in edges if y in B}
            if C==A:
                break
            A = C
        assert A==set(left) and B==set(right)
        for i,j in product(range(3), repeat=2):
            f = {x:1+i*x for x in A}
            g = {y:1+j*(7-y) for y in B}
            a = [1+i*(h%5) for h in range(len(edges))]
            b = [1+j*(h%7) for h in range(len(edges))]
            # Conditional probabilities a[h]^2/(d*max(a)^2), and similarly b.
            Z = sum(f[x]*g[y] for x,y in edges)
            R = F(sum(t*u for t,u in zip(a,b)), len(edges)*d*max(a)*max(b))
            test = (R*Z)**2 / (sum(t*t for t in f.values())*sum(t*t for t in g.values()))
            assert 0 < test <= 1 and (test == 1)==(i==j==0 or len(edges)==1)
            checks += 1
    return checks


def norm_bound(rows, cols, transfer, r):
    """Check KK^T <= r I by all principal minors, with integer entries."""
    A = [[int(i == j)*r.numerator-r.denominator*sum(
        transfer[i,y]*transfer[j,y] for y in cols) for j in rows] for i in rows]
    assert 1 <= len(A) <= 3
    for i in range(len(A)):
        assert A[i][i] >= 0
        for j in range(i):
            assert A[i][i]*A[j][j] >= A[i][j]**2
    if len(A) == 3:
        (a,b,c),(_,d,e),(_,_,f) = A
        assert a*d*f+2*b*c*e-a*e*e-d*c*c-f*b*b >= 0


def windows(k):
    # Symmetry makes the law uniform at each cardinality a leading-vector
    # law in that sector. Mix the four sectors with two choices of weights.
    # Check every window with at least one site of each sublattice. An
    # interior pin count is fixed within each component even after the cut.
    fills = masks(k)
    count = components = 0
    for U,W in product(range(1,8), repeat=2):
        site = U | (W<<3)
        inside, stubs = 0, 0
        for j,(a,b) in enumerate(E[:9]):
            m = (site>>a & 1)+(site>>b & 1)
            if m==2:
                inside |= 1<<j
            if m==1:
                stubs |= 1<<j
        for weights in [(1,1,1,1),(1,7,11,3)]:
            table = defaultdict(Counter)
            px,py = Counter(),Counter()
            for s,(x,y) in fills.items():
                a,b = x & U, y & W
                mass = weights[x.bit_count()]
                table[s & stubs][a,b,s & inside] += mass
                px[a] += mass
                py[b] += mass
            for dist in table.values():
                K = Counter((x,y) for x,y,_ in dist)
                left = {x for x,_ in K}
                while left:
                    rows = {min(left)}
                    while True:
                        cols = {b for a,b in K if a in rows}
                        larger = {a for a,b in K if b in cols}
                        if larger==rows:
                            break
                        rows = larger
                    left -= rows
                    assert len({x.bit_count() for x in rows})==1
                    assert len({y.bit_count() for y in cols})==1
                    ratios = [F(px[x]*py[y], d*d)
                              for (x,y,h),d in dist.items() if x in rows]
                    norm_bound(sorted(rows),cols,K,min(ratios))
                    count += len(ratios)
                    components += 1
    return count,components


def affinity():
    # The 7-cell horizontal quotient with D=(0,1,3) has distinct triangles
    # in the two directions. Contract both signs directly in integer arithmetic.
    import numpy as np
    from string import ascii_letters as labels
    q = 7
    masks = range(2**q)
    slots = np.indices((2,)*4).sum(0)
    def transfer(w,sign):
        a = []
        for j in range(q):
            a.append(labels[j]+''.join(labels[2*q+3*((j-sign*d)%q)+b]
                                        for b,d in enumerate((0,1,3))))
            a.append(labels[q+j]+labels[2*q+3*j:2*q+3*j+3])
        t = np.array(w,dtype='int64')[slots]
        # Each intermediate counts choices of at most 3q horizontal edges.
        return np.einsum(','.join(a)+'->'+labels[:2*q],
                         *([t]*(2*q)), optimize=True).reshape((2**q,)*2)
    J = [sum((x>>i & 1)<<((-i)%q) for i in range(q)) for x in masks]
    count = different = 0
    for r in range(1,32):
        w = [(r>>i)&1 for i in range(5)]
        K = transfer(w,1)
        assert np.array_equal(K.T, transfer(w,-1))
        assert np.array_equal(K.T,K[J,:][:,J])
        # Use python integers for the scalar contractions.
        K = K.astype(object)
        H = (K@K)[:,J]
        assert np.array_equal(H,H.T)
        for f in [np.ones(2**q,dtype=object),
                  np.array([1+(x+3*x*x)%13 for x in masks],dtype=object)]:
            y = K.T @ f
            assert 0 < f@H@f == y@y[J] <= y@y
            different += int(y@y[J] < y@y)
            count += 1
    assert different>0
    print('Inversion affinities',count,'strict on this base and input',different)


if __name__=='__main__':
    affinity()
    for k in (1,2,3):
        n,m = exchange(k)
        print('Degree',k,'paired overlays',n,'entrance switches',m,'conditional codes',codes(k))
        a,b = windows(k)
        print('Pointwise bound, window fillings',a,'components',b)
