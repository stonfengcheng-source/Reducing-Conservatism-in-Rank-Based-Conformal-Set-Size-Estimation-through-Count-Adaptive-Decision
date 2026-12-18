"""An independent exact-integer enclosure of each finite minimax value.

No packed products, Bernstein coefficients, Decimal, or imported study code.
See DECISION_PROOF.md for the derivative bound and tail arguments.
"""
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
from math import comb
import argparse
import json

ROOT = Path(__file__).resolve().parent.parent
S = 10**16
P = 10**30
C = 10**18
GAP = 10**5  # 1e-13


def ceildiv(x, y):
    return (x+y-1)//y


@lru_cache(maxsize=10000)
def choose(n, j):
    return comb(n, j)


def lower_masses(n, q):
    """Subprobabilities in units of 1/P. Direct integer anchor at the mode."""
    h, d = q.numerator, q.denominator
    assert 0 < h < d
    mode = (n+1)*h//d
    top = P*choose(n, mode)*h**mode*(d-h)**(n-mode)//(d**n)
    row = {mode: top}
    v = top
    for j in range(mode, 0, -1):
        v = v*j*(d-h)//((n-j+1)*h)
        if v == 0:
            break
        row[j-1] = v
    v = top
    for j in range(mode, n):
        v = v*(n-j)*h//((j+1)*(d-h))
        if v == 0:
            break
        row[j+1] = v
    assert 0 <= P-sum(row.values()) <= (n+1)**2
    return row


def target(n, k, q):
    r = lower_masses(n, q)
    return sum(w for j, w in r.items() if j<k), P-sum(w for j, w in r.items() if j>=k)


def bayes(N, n, k, loc, mass):
    """Dropping missing nonnegative terms only decreases the Bayes risk."""
    qs = [Fraction(t, S) for t in loc]
    r = [lower_masses(N, q) for q in qs]
    b = [target(n, k, q) for q in qs]
    ans = 0
    for j in range(N+1):
        w = [m*x.get(j,0) for m, x in zip(mass, r)]
        if sum(w):
            second = sum(u*l*l for u, (l, h) in zip(w, b))
            first = sum(u*h for u, (l, h) in zip(w, b))
            ans += max(0, second-ceildiv(first**2, sum(w)))
    return C*ans//(sum(mass)*P**3)


def audit(case):
    N, n, k = (case[key] for key in ('N','n','k'))
    a = case['action']
    assert N == 2*n and k == (9*(n+1)+9)//10
    assert len(a)==N+1 and min(a)>=0 and max(a)<=S
    assert all(type(x) is int for x in a+case['loc']+case['mass']+[N,n,k])
    assert min(case['mass'])>0 and len(case['loc'])==len(case['mass'])
    lower = bayes(N, n, k, case['loc'], case['mass'])
    goal = lower+GAP
    left, right = Fraction(3,4), Fraction(63,64)
    def tail(q, below):
        b0, b1 = target(n,k,q)
        r = lower_masses(N, q)
        envelope = 0
        est = (P-sum(r.values()))*S*S
        for j in (range(N+1) if below else range(N,-1,-1)):
            envelope = max(envelope, S-a[j] if below else a[j])
            est += r.get(j,0)*envelope**2
        return ceildiv(C*est, P*S*S) + ceildiv(C*((P-b0) if below else b1)**2,P**2)
    tails = (tail(left, True), tail(right, False))
    assert max(tails) <= goal
    @lru_cache(maxsize=5000)
    def endpoint(q):
        b0, b1 = target(n,k,q)
        r = lower_masses(N,q)
        v = (P-sum(r.values()))*(P*S)**2
        for j, weight in r.items():
            u = a[j]*P
            v += weight*max(u-b0*S, b1*S-u)**2
        return ceildiv(C*v, P**3*S**2)
    def recurse(l, r, depth):
        edge = max(endpoint(l), endpoint(r))
        assert edge<=goal and depth<55
        # Here q(1-q) is decreasing, because l > 1/2.
        pad = C*3*N*(r-l)**2/(8*r*(1-r))
        upper = edge+ceildiv(pad.numerator,pad.denominator)
        if upper <= goal:
            return upper, 1, depth
        mid = (l+r)/2
        a0, a1, a2 = recurse(l,mid,depth+1)
        b0, b1, b2 = recurse(mid,r,depth+1)
        return max(a0,b0), a1+b1, max(a2,b2)
    upper, leaves, depth = recurse(left,right,0)
    upper = max(upper,*tails)
    assert 0 <= upper-lower<=GAP
    return dict(N=N, n=n, k=k, lower=lower, upper=upper, denominator=C,
                tails=tails, max_depth=depth, leaves=leaves)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('This audit requires assertions enabled.')
    here = Path(__file__).resolve().parent
    default = here/'decision_design.json'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, default=default if default.exists()
                        else ROOT/'study'/'decision_design.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--reference', type=Path, help='Optional original Bernstein bounds JSON')
    args = parser.parse_args()
    cases=json.loads(args.design.read_text('ascii'))
    assert [r['N'] for r in cases] == [200,1000,5000]
    results=[]
    for case in cases:
        row = audit(case)
        results.append(row)
        print(row,flush=True)
    if args.reference:
        refs=json.loads(args.reference.read_text('ascii'))
        assert len(refs) == len(results)
        for row, ref in zip(results,refs):
            assert all(row[t] == ref[t] for t in ('N','n','k','denominator'))
            assert ref['lower'] <= row['lower'] <= row['upper'] <= ref['upper']
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2)+'\n', encoding='ascii')
