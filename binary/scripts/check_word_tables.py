"""Integer checks for prescribed D-word tables in paper/fixed/statistics.tex.

These check the construction only. No finite test certifies the large-period
gap, and no estimate of the threshold m0 is used.
"""
from collections import Counter, defaultdict
from itertools import product
from random import Random


def words(n):
    return map(''.join, product('+-', repeat=n))


def counts(w, d):
    assert len(w) >= d
    v = w + w[:d-1]
    return Counter(v[i:i+d] for i in range(len(w)))


def euler(table, d):
    outgoing = defaultdict(list)
    for word, multiplicity in sorted(table.items()):
        outgoing[word[:-1]].extend([word]*multiplicity)
    start = '+'*(d-1)
    stack = [(start, '')]
    tour = []
    while stack:
        here, _ = stack[-1]
        if outgoing[here]:
            w = outgoing[here].pop()
            stack.append((w[1:],w[0]))
        else:
            tour.append(stack.pop()[1])
    r = ''.join(reversed(tour))
    assert r.startswith(start) and counts(r,d) == table
    return r


def test(d, table, m):
    x, y = '+'*m+'-'*d, '+'*d+'-'*m
    n = 2*len(x)
    block = counts(x+y,d)
    assert counts(x,d)+counts(y,d) == block
    # For integer table with smallest entry h, a = h/(2*sum(table)).
    h = min(table.values())
    residual = Counter({s: 2*n*v-h*block[s] for s,v in table.items()})
    assert min(residual.values()) > 0
    r = euler(residual,d)
    a, b = x*h+y*h+r, (x+y)*h+r
    assert len(a) == len(b) == 2*n*sum(table.values())
    assert counts(a,d) == counts(b,d) == Counter({s:2*n*v for s,v in table.items()})
    for l in range(1,d+1):
        assert counts(a,l) == counts(b,l)
    assert counts(a+b,d) == counts(a,d)+counts(b,d)
    return len(a)


def main():
    rng = Random(314159)
    cases = []
    for d in range(1,8):
        for switch in (1,2):
            t = Counter({w:switch**sum(i!=j for i,j in zip(w,w[1:])) for w in words(d)})
            cases.append(test(d,t,2*d+1))
        for _ in range(4):
            t = Counter(words(d))
            for _ in range(3):
                w = ''.join(rng.choices('+-', k=rng.randrange(d,d+25)))
                t.update(counts(w,d))
            cases.append(test(d,t,rng.randrange(d+1,4*d+3)))
    print(f"PASS prescribed word tables: {len(cases)} pairs through D=7,"
          f" longest period {max(cases)}")


if __name__ == "__main__":
    main()
