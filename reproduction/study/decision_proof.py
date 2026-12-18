"""Dual Bayes and primal Bernstein certificates for the finite binomial problem.

The proposals are integer fractions in decision_design.json. No optimizer or
floating-point probability is called by this checker. NumPy is used only for
bounded signed int64 arrays in upper-rounded de Casteljau subdivision.
"""
from __future__ import annotations
import argparse
from decimal import Decimal, localcontext, Inexact, Rounded
from pathlib import Path
from math import comb
import json
import numpy as np

S = 10**16      # actions, prior masses and parameters
P = 10**35      # likelihood ratio enclosures
C = 10**18      # coefficient scale for subdivision
TOL = 10**8     # allowed gap, measured in units 1/C


def ceildiv(x,y):
    return -((-x)//y)


def probs(N,u):
    """Enclose the binomial pmf at u/S in integer units of 1/P."""
    assert 0 < u < S
    m=(N+1)*u//S
    lo,hi=[0]*(N+1),[0]*(N+1)
    lo[m]=hi[m]=P
    for j in range(m+1,N+1):
        num,den=(N+1-j)*u,j*(S-u)
        lo[j]=lo[j-1]*num//den
        hi[j]=ceildiv(hi[j-1]*num,den)
    for j in range(m-1,-1,-1):
        num,den=(j+1)*(S-u),(N-j)*u
        lo[j]=lo[j+1]*num//den
        hi[j]=ceildiv(hi[j+1]*num,den)
    sl,sh=sum(lo),sum(hi)
    return [P*a//sh for a in lo],[ceildiv(P*b,sl) for b in hi]


def bayes_lower(N,n,k,support,mass):
    """Expected posterior variance via the sum over unordered pairs."""
    low=[]; high=[]; cost=[]
    for u in support:
        a,b=probs(n,u)
        cost.append((sum(a[:k]),sum(b[:k])))
        l,h=probs(N,u)
        low.append(l); high.append(h)
    agg=0
    for i in range(len(support)):
        for j in range(i):
            gap=max(0,cost[j][0]-cost[i][1],cost[i][0]-cost[j][1])
            w=mass[i]*mass[j]*gap*gap
            for t in range(N+1):
                den=sum(mass[h]*high[h][t] for h in range(len(mass)))
                if den:
                    agg+=(w*low[i][t]*low[j][t])//den
    return C*agg//(P**3*sum(mass))


def choose_row(m):
    c=[1]
    for k in range(m):
        c.append(c[-1]*(m-k)//(k+1))
    return c


def packed_convolution(a,b,width):
    """Kronecker substitution with carry-free base 10^width. Exact Decimal."""
    na,nb=len(a),len(b)
    def pack(x):
        assert min(x)>=0
        return Decimal("".join(str(y).zfill(width) for y in reversed(x)))
    assert sum(a)*sum(b)<10**width
    length=(na+nb-1)*width
    with localcontext() as ctx:
        ctx.prec=ctx.Emax=length+10
        ctx.traps[Inexact]=ctx.traps[Rounded]=True
        text=format(pack(a)*pack(b),"f").zfill(length)
        assert len(text)==length
    return [int(text[z-width:z]) for z in range(length,0,-width)]


def coefficients(N,n,k,actions):
    """Upper dyadic-like decimal enclosure of every degree N+n coefficient."""
    D=N+n
    assert len(actions)==N+1 and 0<=min(actions)<=max(actions)<=S
    width=len(str(S*S*(1<<D)))+1
    def cp(a,b):
        return packed_convolution(a,b,width)
    c,d=choose_row(N),choose_row(n)
    e=d[:k]+[0]*(n-k+1)
    s1=cp([m*x*x for m,x in zip(c,actions)],d)
    s2=cp([m*x for m,x in zip(c,actions)],e)
    s3=cp(choose_row(N-n),cp(e,e))
    ck=choose_row(D)
    out=[ceildiv(C*(a-2*S*b+S*S*g),v*S*S) for a,b,g,v in zip(s1,s2,s3,ck)]
    # Each of the three unsigned Bernstein factors lies in [0,1].
    assert len(out)==D+1 and min(out)>=-2*C and max(out)<=2*C
    return np.array(out,dtype=np.int64)


def upper(coeff,cutoff,depth=0):
    """Prove sup<=cutoff by convex hulls and subdivision, rounding each mean up."""
    bound=int(coeff.max())
    if bound<=cutoff:
        return bound,depth,1
    if depth>55 or max(int(coeff[0]),int(coeff[-1]))>cutoff:
        raise ArithmeticError((depth,bound,cutoff))
    m=len(coeff)
    left=np.empty_like(coeff)
    right=np.empty_like(coeff)
    left[0],right[-1]=coeff[0],coeff[-1]
    # Every intermediate coefficient stays within [-2C,2C], so the sum
    # plus one is strictly inside signed 64-bit range.
    assert 4*C+1<2**63
    z=coeff.copy()
    for i in range(1,m):
        z=z[:-1]+z[1:]
        z+=1
        z>>=1
        left[i],right[-i-1]=z[0],z[-1]
    a,b,c=upper(left,cutoff,depth+1)
    d,e,f=upper(right,cutoff,depth+1)
    return max(a,d),max(b,e),c+f


def certify(entry):
    N,n,k=(entry[w] for w in ("N","n","k"))
    loc,mass,acts=(entry[w] for w in ("loc","mass","action"))
    assert 1<=k<=n<=N and len(loc)==len(mass)>1 and min(mass)>0
    assert all(type(x) is int for x in loc+mass+acts+[N,n,k])
    low=bayes_lower(N,n,k,loc,mass)
    up,depth,leaves=upper(coefficients(N,n,k,acts),low+TOL)
    assert 0<=low<=up<=low+TOL
    return dict(N=N,n=n,k=k,denominator=C,lower=low,upper=up,
                max_depth=depth,leaves=leaves)


def main():
    if not __debug__:
        raise RuntimeError("This checker needs Python assertions enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--design",type=Path,default=Path(__file__).with_name("decision_design.json"))
    ap.add_argument("--out",type=Path,default=Path("results/correction/finite_bounds.json"))
    ap.add_argument("--max-N",type=int,default=5000)
    args=ap.parse_args()
    rows=[]
    for x in json.loads(args.design.read_text(encoding="ascii")):
        if x["N"]<=args.max_N:
            result=certify(x)
            print(json.dumps(result),flush=True)
            rows.append(result)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
