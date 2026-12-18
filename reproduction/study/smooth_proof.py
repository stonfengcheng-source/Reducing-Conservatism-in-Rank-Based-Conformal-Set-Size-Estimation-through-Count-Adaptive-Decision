"""Integer certificate for the restricted Bayes rule, independent of Newton.

For a uniform reference measure on q, certify integrated MSE subject to the
pointwise ceiling 101/100 times a certified lower bound on minimax MSE.
Recompute that lower bound here. The stored actions and multiplier proposal
are exact integer fractions. No test data or numerical optimizer are needed.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path
import json
from independent_finite import bayes, lower_masses, target, ceildiv, P, S, C

# P scales enclosed probabilities, S scales the proposals and C scales risks.


def uniform(N,n,k):
    """Reverse cumulative count for uniform-prior posterior means U_j/d."""
    d = comb(N+n+1,n)
    t = comb(k+N,k-1)
    s = 0
    U = [0]*(N+1)
    for j in range(N,-1,-1):
        s += t
        U[j] = s
        t, rem = divmod(t*(j+1)*(N+n+1-k-j), (k+j)*(N+1-j))
        assert rem == 0
    assert s+t == d and t == comb(N+n+1-k,n-k)
    return U,d


def primal(N,n,k,a,cap):
    """Check all q by the curvature bound and tail envelopes of independent_finite."""
    assert all(S>=x>=y>=0 for x,y in zip(a,a[1:]))
    l, r = F(3,4), F(63,64)

    def tail(q,left):
        b0,b1 = target(n,k,q)
        row = lower_masses(N,q)
        v = (P-sum(row.values()))*S**2
        v += sum(w*((S-a[j]) if left else a[j])**2 for j,w in row.items())
        t = (P-b0) if left else b1
        return ceildiv(C*(v*P+t*t*S*S),P*P*S*S)

    @lru_cache(maxsize=10000)
    def risk(q):
        b0,b1 = target(n,k,q)
        row = lower_masses(N,q)
        v = (P-sum(row.values()))*P**2*S**2
        for j,w in row.items():
            v += w*max(abs(a[j]*P-b0*S),abs(a[j]*P-b1*S))**2
        return ceildiv(C*v, P**3*S**2)

    def visit(x,y,depth):
        edge = max(risk(x),risk(y))
        assert edge <= cap and depth<55
        extra = 3*N*C*(y-x)**2/(8*y*(1-y))
        bound = edge+ceildiv(extra.numerator,extra.denominator)
        if bound <= cap:
            return bound, 1, depth
        mid = (x+y)/2
        v0,n0,h0 = visit(x,mid,depth+1)
        v1,n1,h1 = visit(mid,y,depth+1)
        return max(v0,v1), n0+n1, max(h0,h1)

    v,leaves,depth = visit(l,r,0)
    up = max(v,tail(l,True),tail(r,False))
    assert up<=cap
    return up, leaves, depth


def certificate(row,base):
    N,n,k = (row[t] for t in ("N","n","k"))
    assert [N,n,k] == [base[t] for t in ("N","n","k")]
    assert N==2*n and k==(9*(n+1)+9)//10 and 1<=k<=n
    assert row["denominator"]==S and C==10**18
    a, loc, mass = (row[t] for t in ("action","loc","multiplier"))
    assert len(loc)==len(mass)>0 and min(mass)>0 and 0<min(loc)<=max(loc)<S
    assert len(a)==len(base["action"])==N+1
    assert 0<=min(a)<=max(a)<=S and 0<=min(base["action"])<=max(base["action"])<=S
    assert all(type(z) is int for z in [N,n,k]+a+loc+mass+
               base["action"]+base["loc"]+base["mass"])
    assert len(base["loc"])==len(base["mass"])>0 and min(base["mass"])>0
    v0 = bayes(N,n,k,base["loc"],base["mass"])
    cap = F(101*v0,100*C)
    U,d = uniform(N,n,k)
    W,e = uniform(n,n,k)
    second = F(sum(W[:k]),(n+1)*e)
    def J(x):
        return second + F(sum(z*(z*d-2*S*u) for z,u in zip(x,U)),(N+1)*S*S*d)
    integrated = J(a)
    uniform_bayes = second - F(sum(u*u for u in U),(N+1)*d*d)
    assert 0 < uniform_bayes <= integrated
    # The Lagrangian is a sum of scalar quadratics with curvature >= 2/(N+1).
    # At the proposed action, subtract at most (N+1)*||r||_1^2 to bound the
    # infimum from below, with r the half-gradient. For the atoms use lower
    # binomial masses and lower costs. The mass and cost defects upper-bound
    # the resulting error in ||r||_1.
    residual = [0]*(N+1)
    penalty = F(0)
    slack = 0
    for x,v in zip(loc,mass):
        q = F(x,S)
        probs = lower_masses(N,q)
        b0,b1 = target(n,k,q)
        value = 0
        for j,w in probs.items():
            top = a[j]*P-b0*S
            bottom = a[j]*P-b1*S
            value += w*max(0,-top,bottom)**2
            residual[j] += v*w*top
        lower = F(value,S**2*P**3)
        penalty += F(v,S)*(cap-lower)
        slack += v*(P-sum(probs.values())+b1-b0)
    l1 = F(sum(abs((x*d-S*u)*S*P**2 + z*d*(N+1))
               for x,u,z in zip(a,U,residual)), (N+1)*d*S**2*P**2) + F(slack,S*P)
    gap = penalty+(N+1)*l1**2
    lo = integrated-gap
    def floor(x):
        return (C*x.numerator)//x.denominator
    def ceil(x):
        return ceildiv(C*x.numerator,x.denominator)
    assert gap>=0 and ceil(integrated)-floor(lo)<=10**4
    z = dict(N=N,n=n,k=k,denominator=C,baseline_lower=v0,
             cap_floor=floor(cap),integrated_lower=floor(lo),
             integrated_upper=ceil(integrated),gap_upper=ceil(gap),
             nominal_integrated_lower=floor(J(base["action"])),
             nominal_integrated_upper=ceil(J(base["action"])),
             uniform_bayes_lower=floor(uniform_bayes),
             uniform_bayes_upper=ceil(uniform_bayes))
    up,leaves,depth = primal(N,n,k,a,floor(cap))
    z.update(worst_upper=up,leaves=leaves,max_depth=depth)
    return z


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("The proof requires Python assertions enabled")
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--design",type=Path,default=here/"smooth_design.json")
    ap.add_argument("--baseline",type=Path,default=here/"decision_design.json")
    ap.add_argument("--out",type=Path,default=Path("results/correction/smooth_bounds.json"))
    args = ap.parse_args()
    cases,base = [json.loads(f.read_text(encoding="ascii")) for f in (args.design,args.baseline)]
    assert [r["N"] for r in cases]==[r["N"] for r in base]==[200,1000,5000]
    result = []
    for a,b in zip(cases,base):
        row = certificate(a,b)
        result.append(row)
        print(row,flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="ascii",newline="\n")
