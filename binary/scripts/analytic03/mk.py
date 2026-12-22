"""Scalar data for the folded six-layer proof. No floating-point comparisons."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product, permutations
from math import log2
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parent
M = 65536
GAMMA = F(5683, 100000)

CORNER = (
    (1000,  581,  695,  263,  403,  133,  295,   79,  250),
    ( 513,  245,  342,  123,  230,   66,  185,   45,  163),
    ( 657,  361,  445,  169,  266,   86,  199,   52,  170),
    ( 229,  120,  154,   74,   92,   35,   56,   18,   42),
    ( 376,  235,  258,   96,  132,   48,   89,   27,   72),
    ( 115,   64,   78,   34,   45,   17,   29,    9,   23),
    ( 276,  188,  192,   57,   88,   31,   63,   18,   53),
    (  69,   43,   47,   18,   25,    9,   17,    6,   14),
    ( 233,  165,  163,   43,   70,   25,   53,   15,   44),
)

H=tuple(map(int,(DATA/'sites.txt').read_text().split()))
assert len(H)==256 and all(0<h<=10**8 for h in H)
def price(s):
    return H[sum((v+1)*4**i for i,v in enumerate(s))]
def word(x):
    return tuple(x // (4 ** i) % 4 - 1 for i in range(4))


def canonical(j, k):
    d = {-1: 0}
    v = sum(d.setdefault(x, len(d)) * 4**i for i, x in enumerate(word(j) + word(k)))
    return v % 256, v // 256


for code in range(256):
    assert price(word(code))==price(word(canonical(code,0)[0]))
    assert price(word(code))==price(word(code)[::-1])

def pairs():
    d = {}
    for s in (DATA / 'pair.txt').read_text(encoding='ascii').splitlines():
        j, k, h = map(int, s.split())
        assert 0 < j < 256 and 0 < k < 256 and 0 < h < 1000
        assert word(j)[2] == word(k)[0] == -1
        assert canonical(j, k) == (j, k) and (j, k) not in d
        d[j, k] = h
    return d


@lru_cache(None)
def up(x):
    # ceil(M log_2 x). The initial guess is not trusted.
    assert 0 < x <= 1
    if x == 1:
        return 0
    a = round(log2(x) * M) + 1
    # Compare x**M with 2**a, using repeated squaring with outward rounding.
    e = 0
    while x < 1:
        x *= 2
        e -= 1
    scale = 1 << 120
    v = -(-x.numerator * scale // x.denominator)
    for i in range(16):
        v = -(-v*v // scale)
        e *= 2
        if v >= 2*scale:
            v = -(-v // 2)
            e += 1
    assert scale <= v <= 2*scale
    if v > scale:
        e += 1
    assert -2000000 < e <= 0 and abs(e - a) <= 1
    return e


def powers():
    for j in range(4096):
        y = int(2.0**(32 + j/4096)) + 1
        assert (1 << 32) <= y <= 1 << 33
        assert y**4096 >= 1 << (32*4096+j)
        yield y


def make(path):
    q = [list(map(int, s.split())) for s in (DATA / 'pcheck.txt').read_text(encoding='ascii').splitlines()]
    assert len(q) == 6 and all(len(a) == 625 for a in q)
    assert all(abs(t) <= 400000 for a in q for t in a)
    for u in product(range(5), repeat=4):
        j = sum(v * 5**i for i, v in enumerate(u))
        if 0 not in u:
            q[1][j] = up(F(price(tuple(x-2 for x in u)), 10**8))
        if 1 not in u and len(set(u) - {0}) <= 1:
            assert q[0][j] == q[5][j] == 0
        if 0 not in u:
            assert q[5][j] == 0
        for t in (2, 3, 4):
            if not any(r and r != t and (u[i-1] == 0 or u[(i+1)%4] == 0)
                       for i, r in enumerate(u)):
                assert q[t][j] == 0
    for perm in permutations((2,3,4)):
        rename = (0,1)+perm
        for u in product(range(5),repeat=4):
            j = sum(x*5**i for i,x in enumerate(u))
            k = sum(rename[x]*5**i for i,x in enumerate(u))
            assert all(q[t][j] == q[rename[t]][k] for t in range(5)) and q[5][j] == q[5][k]
    d = pairs()
    with Path(path).open('w', encoding='ascii') as f:
        print(up(GAMMA), file=f)
        print(*powers(), file=f)
        for a in q:
            print(*a, file=f)
        for j in range(256):
            print(*(up(F(d.get(canonical(j, k), 1000), 1000)) for k in range(256)), file=f)
        assert len(CORNER) == 9
        for row in CORNER:
            assert len(row) == 9
            print(*(up(F(v,1000)) for v in row), file=f)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("assertions required")
    make(sys.argv[1])
