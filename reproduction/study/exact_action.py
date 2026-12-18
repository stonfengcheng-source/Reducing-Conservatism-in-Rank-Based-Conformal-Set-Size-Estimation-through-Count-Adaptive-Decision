"""Lower bounds for the integrated risk of every EXACT binomial minimax rule.

This adds a likelihood-ratio transfer and support check to the earlier
certificates. Put this file next to independent_finite.py and smooth_proof.py.
Run from the reproduction root with assertions enabled. The quick path uses
the previously checked pointwise minimax and restricted-Bayes certificates.
Pass --recheck to verify those certificates here too. Only integers and
rationals enter the bounds. No root solver or floating-point arithmetic.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt
from pathlib import Path
import json

from independent_finite import C, P, S, ceildiv, lower_masses, target, bayes, audit
from smooth_proof import uniform, certificate


def root_up(x):
    """Upper square root of nonnegative rational x in integer units 1/P."""
    assert x >= 0
    return isqrt((P*P*x.numerator)//x.denominator)+1


def power_up(x,k):
    """Upper bound on x**k in integer units 1/P."""
    assert x >= 1 and k >= 0
    z = ceildiv(P*x.numerator,x.denominator)
    v = P
    while k:
        if k%2:
            v = ceildiv(v*z,P)
        z = ceildiv(z*z,P)
        k //= 2
    return v


def verify(case, nominal, smooth):
    N,n,k = [case[t] for t in ("N","n","k")]
    a = case["action"]
    assert all(N==b["N"] and n==b["n"] and k==b["k"] for b in (nominal,smooth))
    assert all(C==b["denominator"] for b in (nominal,smooth))
    assert N==2*n and k==(9*(n+1)+9)//10
    assert len(a)==N+1 and 0<=min(a)<=max(a)<=S
    assert nominal["lower"]==smooth["baseline_lower"]==bayes(N,n,k,case["loc"],case["mass"])
    low = nominal["lower"]
    gap = F(nominal["upper"]-low,C)
    assert 0<=gap<=F(1,10**13)

    @lru_cache(maxsize=4096)
    def risk(q,endpoint=None):
        b0,b1 = target(n,k,q) if endpoint is None else (endpoint*P,endpoint*P)
        v = lower_masses(N,q)
        lo,hi = 0, (P-sum(v.values()))*(P*S)**2
        for i,m in v.items():
            x = a[i]*P
            lo += m*max(0,b0*S-x,x-b1*S)**2
            hi += m*max(x-b0*S,b1*S-x)**2
        d = P**3*S**2
        return C*lo//d, ceildiv(C*hi,d), b0,b1

    dt = F(3,10*isqrt(N))
    def side(which):
        idx,sign,c = (0,-1,1) if which==0 else (-1,1,0)
        u = F(case["loc"][idx],S)
        w = F(case["mass"][idx],sum(case["mass"]))
        base,_,b0,b1 = risk(u)
        scale = root_up(16*gap/w)
        near,far = u+sign*dt/50,u+sign*dt*(3 if which==0 else F(5,2))
        assert F(1,2) < min(near,far) <= max(near,far) < 1

        def transfer(q,constant=False):
            x = power_up(1+(q-u)**2/(u*(1-u)),N)
            if constant:
                r = root_up(F(x,P))
            else:
                _,_,c0,c1 = risk(q)
                r = root_up(F(x-P,P))+max(c1-b0,b1-c0)
            return ceildiv(C*scale*r,P*P)

        def outer(inner,edge,depth):
            # max R_a(q) - R_a(u) + transfer on the whole [inner,edge].
            assert depth<45
            v = max(risk(inner)[1],risk(edge)[1])
            upper = max(inner,edge)
            pad = 3*N*C*(inner-edge)**2/(8*upper*(1-upper))
            extra = ceildiv(pad.numerator,pad.denominator)
            margin = base-v-extra-transfer(edge)
            if margin>0:
                return margin,1
            mid=(inner+edge)/2
            h1,m1=outer(inner,mid,depth+1)
            h2,m2=outer(mid,edge,depth+1)
            return min(h1,h2),m1+m2

        # For true minimax a*, either a* or 1-a* is monotone in the right
        # direction.  Drop the nonpositive cross term in the endpoint error.
        _,_,z0,z1=risk(far)
        tail = risk(far,c)[1]+ceildiv(C*max(c*P-z0,z1-c*P)**2,P**2)+transfer(far,True)
        assert tail < low,(N,which,tail,low)
        margin,leaves=outer(near,far,0)
        assert margin>0
        return near, dict(side=which,leaves=leaves,margin=margin,tail_margin=low-tail)

    left,check0 = side(0)
    right,check1 = side(1)
    # All exact least favorable priors put their mass strictly between the
    # two checked cutoffs. Every posterior mean is in [lo/P, hi/P].
    lo,hi=target(n,k,right)[0],target(n,k,left)[1]
    U,d=uniform(N,n,k)
    W,e=uniform(n,n,k)
    second=F(sum(W[:k]),(n+1)*e)
    avg = second-F(sum(v*v for v in U),(N+1)*d*d)
    assert C*avg>=smooth["uniform_bayes_lower"] and C*avg<=smooth["uniform_bayes_upper"]
    penalty = sum(max(lo*d-z*P,z*P-hi*d,0)**2 for z in U)
    lower = avg+F(penalty,(N+1)*(P*d)**2)
    ratio = 1000*C*lower/smooth["integrated_upper"]
    return dict(N=N,n=n,k=k,checks=[check0,check1],denominator=C,
                action_floor=C*lo//P,action_ceil=ceildiv(C*hi,P),
                integrated_floor=C*lower.numerator//lower.denominator,
                ratio_floor_thousandths=ratio.numerator//ratio.denominator)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=Path("study"))
    parser.add_argument("--correction",type=Path,default=Path("results/correction"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--recheck",action="store_true")
    args=parser.parse_args()
    def load(path):
        return json.loads(path.read_text(encoding="ascii"))
    cases=load(args.study/"decision_design.json")
    alt=load(args.study/"smooth_design.json")
    nominal=load(args.correction/"independent_finite.json")
    smooth=load(args.correction/"smooth_bounds.json")
    assert all([r["N"] for r in group]==[200,1000,5000] for group in (cases,alt,nominal,smooth))
    out=[]
    for case,s,a,b in zip(cases,alt,nominal,smooth):
        if args.recheck:
            assert json.loads(json.dumps(audit(case)))==a
            assert certificate(s,case)==b
        result=verify(case,a,b)
        out.append(result)
        print(result,flush=True)
    if args.out:
        args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    main()
