"""Small exact, independent tests of the fixed-degree proof.

None of these finite tests substitutes for the limit, entropy or
continuum arguments. No floating point arithmetic and no stored data.
"""
from functools import lru_cache
from itertools import combinations, product


@lru_cache(None)
def layer(sign, k, u, v, a, b):
    """2 x 2 layer, defects u,v (-1 if absent), activity a/b.
    Put the whole price at the emitting V and multiply by b^4.
    Enumerate all subsets of the twelve horizontal edges.
    """
    d = ((0, 0), (1, 0), (0, 1))
    def site(i, x, y):
        return 2*((i//2 + sign*x) % 2) + (i + sign*y) % 2
    mat = [[0]*16 for _ in range(16)]
    if sign == -1:
        # On a 2 x 2 torus +1 and -1 coincide. A separate 3 x 3
        # calculation below tests nontrivial changes of sign.
        return layer(1, k, u, v, a, b)
    choices = []
    for i in range(4):
        options = []
        for z in (0, 1):
            m = k - (i == v) - z
            if m < 0:
                continue
            for steps in combinations(d, m):
                options.append((z << i, tuple(site(i, *p) for p in steps)))
        choices.append(options)
    for row in product(*choices):
        out = sum(z for z, _ in row)
        r = [k - (j == u) for j in range(4)]
        for _, dest in row:
            for j in dest:
                r[j] -= 1
        if min(r) >= 0 and max(r) <= 1:
            x = sum(c << i for i, c in enumerate(r))
            w = out.bit_count()
            mat[x][out] += a**w*b**(4-w)
    return mat


def multiply(A, B):
    C = [[0]*len(B[0]) for _ in A]
    for i, row in enumerate(A):
        for j, x in enumerate(row):
            if x:
                for h, y in enumerate(B[j]):
                    C[i][h] += x*y
    return C


def trace(A):
    return sum(t[i] for i, t in enumerate(A))


def defects():
    word = (1, 1, -1, -1)
    @lru_cache(None)
    def torus(k, a, b, u=-1, v=-1):
        T = None
        for j, s in enumerate(word):
            K = layer(s, k, u % 4 if j == u//4 else -1,
                      v % 4 if j == v//4 else -1, a, b)
            T = K if T is None else multiply(T, K)
        return trace(T), sum(x.bit_count()*row[x] for x, row in enumerate(T))
    n = 0
    for a, b in ((1, 3), (1, 1), (3, 1), (5, 2), (2, 5)):
        assert torus(3, a, b)[0] == torus(1, b, a)[0]
        for k in (1, 2):
            Z, numerator = torus(k, a, b)
            assert 0 < numerator < 4*Z
            # By translation the first defect may be fixed at zero.
            M = [torus(k, a, b, 0, j)[0] for j in range(16)]
            assert max(M[:4]) <= 3*Z
            for j in range(4, 16):
                cand = [j-4, (j-4) ^ 1, (j-4) ^ 2]
                assert M[j]*numerator*b <= 12*a*Z*max(M[i] for i in cand)
            n += len(M)
    print("Fixed degrees: weighted defect inequalities,", n, "instances")


def signed_layers(rows=3, L=3):
    """A sector on a rectangular torus. Enumerate outgoing edges at V."""
    r = 3
    sites = range(rows*L)
    masks = list(combinations(sites, r))
    index = {m: i for i, m in enumerate(masks)}
    def make(k, sign):
        neighbors = [[i, ((i//L + sign) % rows)*L + i % L,
                       i//L*L + (i + sign) % L] for i in sites]
        K = [[0]*len(masks) for _ in masks]
        for j, top in enumerate(masks):
            h = [0]*len(sites)
            def extend(i):
                if i == len(sites):
                    low = tuple(u for u in sites if h[u] == k-1)
                    if len(low) == r:
                        K[index[low]][j] += 1
                    return
                for target in combinations(neighbors[i], k - (i in top)):
                    if all(h[u] < k for u in target):
                        for u in target:
                            h[u] += 1
                        extend(i+1)
                        for u in target:
                            h[u] -= 1
            extend(0)
        return K
    if (rows, L) == (2, 3):
        # Fixed-degree paper, Section 1. Strict finite gap but equal
        # exponential rates along this one fixed cross-section.
        K, J = make(2, 1), make(2, -1)
        assert len(K) == 20 and min(map(min, K)) > 0
        assert J == [list(row) for row in zip(*K)] and K != J
        A, B = multiply(K, K), multiply(K, J)
        assert B == multiply(J, K)
        assert (trace(A), trace(B)) == (32824, 34900)
        assert (trace(multiply(A, A)), trace(multiply(B, B))) == (1032547600, 1035471148)
        print("2 x 3 ice: normal sector, height 2", trace(A), trace(B))
        return
    assert rows == L == 3
    for k in (1, 2):
        K, J = make(k, 1), make(k, -1)
        assert K == [list(row) for row in zip(*J)]
        A, B, C = multiply(K, K), multiply(K, J), multiply(J, J)
        cubic = trace(multiply(A, A))
        tau = trace(multiply(A, C))
        alt = trace(multiply(B, B))
        assert 0 < cubic < tau < alt
        if k == 1:
            assert max(map(sum, K)) < 3**(L*L-r)
        print("3 x 3 x 4, k =", k, "m =", r, "(c, tau, h)", cubic, tau, alt)


def collars():
    """All balanced phases, row boundaries and simultaneous swap types."""
    count = 0
    for N in range(2, 50):
        for m in range(1, N):
            def mask(b):
                return tuple(((i+1)*m+b)//N - (i*m+b)//N for i in range(N))
            X = mask(0)
            assert [sum(x) for x in zip(*(mask(b) for b in range(N)))] == [m]*N
            for b in range(N):
                w = mask(b)
                for e in (0, 1):
                    src = [i for i in range(N) if X[i] == e]
                    dst = [i for i in range(N) if w[i] == e]
                    assert len(src) == len(dst)
                    assert all(abs(y-x) <= (N+len(src)-1)//len(src) for x, y in zip(src, dst))
                count += 1
    rounds = 0
    for L in range(3, 9):
        for direction in (-1, 1):
            step = lambda x: (x + direction) % L
            for S in product((0, 1), repeat=L):
                starts = {i for i, z in enumerate(S) if z}
                if starts.intersection(map(step, starts)):
                    continue
                for bits in product((0, 1), repeat=L):
                    particles = {i for i, z in enumerate(bits) if not z}
                    desired = particles.copy()
                    for i in starts:
                        if bits[i] != bits[step(i)]:
                            desired.symmetric_difference_update((i, step(i)))
                    fwd = {x for x in starts if x in particles and step(x) not in particles}
                    bwd = {step(x) for x in starts if x not in particles and step(x) in particles}
                    mid = (particles - fwd) | set(map(step, fwd))
                    end = set(map(step, mid - bwd)) | bwd
                    assert len(end) == len(mid) == len(particles)
                    assert end == set(map(step, desired))
                    rounds += 1
    print("Exact collars:", count, "balanced masks and", rounds, "swap rounds")


def local_checks():
    # Residual barriers, including both sides of the inserted segment,
    # scaled by 48. With rho=1 the top slack is minimized at
    # x=-1 for dimers and x=0 for ice, and equals 3 in both cases.
    for k, a, v in ((1, 48, 20), (2, 24, 44)):
        for x in range(-4, 5):
            top = min(48*x, -48) if k == 1 else min(24*x, 0)-48
            plane = a*x//2 - 1 - v
            assert plane - top >= 3
            assert (plane - top == 3) == (x == (-1 if k == 1 else 0))
            if abs(x) == 4:
                assert plane >= min(a*x, 0)
        assert (v-16 if k == 1 else v-48+8) == 4
    # The phase lives in Z[omega] with 1+omega+omega^2=0.
    powers = [(1, 0), (0, 1), (-1, -1)]
    for h in range(3):
        for s in (-1, 1):
            assert tuple(map(sum, zip(*(powers[(h+j*s) % 3] for j in (0, 1, -1))))) == (0, 0)
    print("Fixed degrees: corner and honeycomb identities PASS")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    collars()
    defects()
    signed_layers(2, 3)
    signed_layers()
    local_checks()
