"""Integer verification of the adaptive Rank rule for p=.9 and half splits.

No population table or floating-point input is used. Place the script beside
independent_finite.py and exact_action.py. The proof only needs scalar envelopes, a single window
for each sample size, and the covariance inequality of the accompanying text.
Both the integer action and the mathematical exact optimum are covered.
Use --recheck to rederive the scalar and exact-action certificates as well.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from math import isqrt
import argparse
import json

from independent_finite import P, S, C, audit, lower_masses, bayes, target, ceildiv
from exact_action import root_up, power_up, verify as verify_exact

# N : (lo, hi, central left, central right, cap on unconditional extra loss,
#      lower bound on the truncated derivative factor).
# The two count endpoints are inclusive. Decimal strings are exact rationals.
SETTINGS = {
    200:  (150, 199, ".862",  ".937",   ".000000055",  ".013"),
    1000: (837, 952, ".88315",".9166",  ".000000047",  ".00833"),
    5000: (4359,4628,".893015",".90698",".0000000189", ".00428"),
}
MAX_L = 999  # Number of nontrivial cuts, i.e. K-1.


def check(case, reference, exact):
    N,n,k=(case[t] for t in ("N","n","k"))
    a=case["action"]
    assert [N,n,k]==[reference[t] for t in ("N","n","k")]
    assert len(a)==N+1 and 0<=min(a)<=max(a)<=S
    assert N==2*n and k==(9*(n+1)+9)//10
    assert all(type(x) is int for x in [N,n,k]+a+case["loc"]+case["mass"])
    assert min(case["mass"])>0 and len(case["loc"])==len(case["mass"])>1
    assert all(0<q<S for q in case["loc"])
    low=bayes(N,n,k,case["loc"],case["mass"])
    assert low==reference["lower"] and reference["denominator"]==C
    assert 0<=reference["upper"]-low<=C//10**13

    assert [N,n,k,C]==[exact[t] for t in ("N","n","k","denominator")]
    floor=exact["action_floor"]*S//C
    ceiling=ceildiv(exact["action_ceil"]*S,C)
    assert 0<=floor<=min(a)<=max(a)<=ceiling<=S
    atoms=[F(q,S) for q in case["loc"]]
    weights=[F(m,sum(case["mass"])) for m in case["mass"]]
    g=F(reference["upper"]-low,C)

    lo,hi,s0,s1,c0,d0=SETTINGS[N]
    l,u,eps,d=map(F,(s0,s1,c0,d0))
    assert 0<lo<hi<N and F(3,4)<l<u<F(63,64)
    A=[S]*lo+a[lo:hi+1]+[0]*(N-hi)
    assert len(A)==N+1
    # The rounded input can fluctuate slightly on flat pieces. Charge the
    # largest possible negative difference on all missing/negative terms.
    diff=[A[j]-A[j+1] for j in range(N)]
    neg=max(0,-min(diff))
    # A pair of saturated actions is closer than the original pair.
    # For q>1/2 the binomial derivative score divided by N is bounded
    # in absolute value by 1/(1-q). Use the nearest atom per interval.
    def H(q,v):
        return F(power_up(1+(q-v)**2/(v*(1-v)),N),P)

    points=[l]+[(x+y)/2 for x,y in zip(atoms,atoms[1:])]+[u]
    slope_pad=0
    for x,y,v,w in zip(points,points[1:],atoms,weights):
        assert x<v<y
        h=max(H(x,v),H(y,v))
        slope_pad=max(slope_pad,root_up(4*g*h/(w*(1-y)**2)))
    slope_goal=ceildiv(S*P*d.numerator,d.denominator)+slope_pad*S
    cost_goal=eps.numerator*P//eps.denominator
    gap=(1+l-u)*d*d*(MAX_L-1)/(MAX_L*MAX_L)
    conditional_goal=gap.numerator*P//gap.denominator
    cut=F(low,C)-MAX_L*eps
    risk_goal=C*cut.numerator//cut.denominator

    def tree(x,y,f,depth=0):
        assert x<y and depth<45, (N, x, y, f.__name__)
        ans=f(x,y)
        if ans is not None:
            return ans,1,depth
        z=(x+y)/2
        a0,b0,h0=tree(x,z,f,depth+1)
        a1,b1,h1=tree(z,y,f,depth+1)
        return max(a0,a1),b0+b1,max(h0,h1)

    @lru_cache(maxsize=2048)
    def costs(q):
        if q==0 or q==1:
            t=P if q==0 else 0
            return t,t
        return target(n,k,q)

    def tail(q,below):
        # Stochastic monotonicity after replacing endpoint error by a
        # nondecreasing (or nonincreasing) envelope.
        b0,b1=costs(q)
        pm=lower_masses(N,q)
        env=0
        acc=(P-sum(pm.values()))*S*S
        for j in (range(N+1) if below else range(N,-1,-1)):
            env=max(env,S-a[j] if below else a[j])
            acc+=pm.get(j,0)*env**2
        v=P-b0 if below else b1
        return ceildiv(C*acc,P*S*S)+ceildiv(C*v*v,P**2)

    @lru_cache(maxsize=4096)
    def risk(q):
        b0,b1=costs(q)
        pm=lower_masses(N,q)
        left=0
        right=(P-sum(pm.values()))*(P*S)**2
        for j,t in pm.items():
            y=a[j]*P
            left+=t*max(0,y-b1*S,b0*S-y)**2
            right+=t*max(y-b0*S,b1*S-y)**2
        return C*left//(P**3*S**2),ceildiv(C*right,P**3*S**2)

    def side(below):
        # The exact rule has risk at most U at the extreme prior atom.
        # Transfer its risk difference from that of the stored integer rule.
        v,w=(atoms[0],weights[0]) if below else (atoms[-1],weights[-1])
        b0,b1=costs(v)
        scale=root_up(16*g/w)
        base=reference["upper"]-risk(v)[0]
        assert base>=0

        def outside(x,y):
            edge=x if below else y
            t0,t1=costs(edge)
            change=root_up(H(edge,v)-1)+max(t1-b0,b1-t0)
            transfer=ceildiv(C*scale*change,P*P)
            pad=3*N*C*(y-x)**2/(8*y*(1-y))
            upper=max(risk(x)[1],risk(y)[1])+ceildiv(pad.numerator,pad.denominator)
            bound=upper+base+transfer
            return bound if bound<=risk_goal else None

        dt=F(3,10*isqrt(N))
        far=v-3*dt if below else v+5*dt/2
        x,y=(far,l) if below else (u,far)
        assert F(1,2)<x<y<1 and (y<v if below else x>v)
        bound,leaves,_=tree(x,y,outside)
        # At the distant endpoint use the monotonicity of the exact optimum
        # and the endpoint-distance envelope for the stored action.
        tail_pad=ceildiv(C*scale*root_up(H(far,v)),P*P)
        return max(bound,tail(far,below)+tail_pad),leaves

    outer_left=side(True)
    outer_right=side(False)
    outer=max(outer_left[0],outer_right[0])
    assert outer<=risk_goal

    # Every binomial point mass is unimodal as a function of q.
    @lru_cache(maxsize=12)
    def base(q):
        return lower_masses(N-1,q)

    def slope(x,y):
        p0,p1=base(x),base(y)
        z=sum(min(t,p1.get(j,0))*max(0,diff[j]) for j,t in p0.items())-neg*P
        # Use a negative quantity since tree() returns an upper enclosure.
        return -z if z>=slope_goal else None

    slope_check=tree(l,u,slope)
    assert -slope_check[0]>=slope_goal

    def cost_bound(shift):
        assert shift in (0,1)
        m=N-shift
        cap=(cost_goal,conditional_goal)[shift]

        @lru_cache(maxsize=2048)
        def event(q):
            if q==0:
                return P,0
            if q==1:
                return 0,P
            pm=lower_masses(m,q)
            return (P-sum(t for j,t in pm.items() if j>=lo),
                    P-sum(t for j,t in pm.items() if j<=hi-shift))

        # At a lower or upper saturation, d is the distance of the original
        # action from one or zero, respectively. t upper-bounds the distance
        # of b_n(q) to that same endpoint. The positive loss change is bounded
        # by max_{d in [r,s]} (2 t d - d^2)_+, in units of 1/P.
        low_pair=(S-ceiling,S-floor)
        high_pair=(floor,ceiling)

        def delta(t,interval):
            r,s=interval
            z=max(r*P,min(t*S,s*P))
            return ceildiv(max(0,z*(2*t*S-z)),S*S*P)

        def envelope(x,y):
            # Lower event more probable at x, cost larger at y; reverse for upper.
            low_cost=delta(P-costs(y)[0],low_pair)
            high_cost=delta(costs(x)[1],high_pair)
            v=ceildiv(low_cost*event(x)[0]+high_cost*event(y)[1],P)
            return v if v<=cap else None

        return tree(l,u,envelope) if shift else tree(F(0),F(1),envelope)

    cost=cost_bound(0)
    conditional=cost_bound(1)
    assert cost[0]*MAX_L*C <= P*(low-outer)
    assert conditional[0]<=conditional_goal

    # All quantities other than counts are recorded in units of 1/C.
    return dict(N=N,n=n,k=k,max_K=MAX_L+1,lo=lo,hi=hi,
                central=[s0,s1],denominator=C,lower=low,upper=reference["upper"],
                outer_risk_upper=outer,
                derivative_lower=(-slope_check[0]-slope_pad*S)*C//(S*P),
                derivative_transfer_upper=ceildiv(slope_pad*C,P),
                conditional_budget_lower=conditional_goal*C//P,
                conditional_cost_upper=ceildiv(conditional[0]*C,P),
                cost_upper=ceildiv(cost[0]*C,P),
                leaves=dict(outside=outer_left[1]+outer_right[1],derivative=slope_check[1],
                            conditional=conditional[1],cost=cost[1]))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to run this certificate")
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    default=here/"decision_design.json"
    p.add_argument("--design",type=Path,default=default if default.is_file()
                   else Path("study/decision_design.json"))
    p.add_argument("--reference",type=Path,default=Path("results/correction/independent_finite.json"))
    p.add_argument("--exact",type=Path,default=Path("results/correction/exact_action.json"))
    p.add_argument("--smooth",type=Path,default=Path("results/correction/smooth_bounds.json"))
    p.add_argument("--out",type=Path)
    p.add_argument("--recheck",action="store_true",help="Regenerate the earlier scalar risk bounds")
    args=p.parse_args()
    cases=json.loads(args.design.read_text(encoding="ascii"))
    refs=json.loads(args.reference.read_text(encoding="ascii"))
    exact=json.loads(args.exact.read_text(encoding="ascii"))
    if args.recheck:
        smooth=json.loads(args.smooth.read_text(encoding="ascii"))
        assert [v["N"] for v in smooth]==sorted(SETTINGS)
    for a in (cases,refs,exact):
        assert [v["N"] for v in a]==sorted(SETTINGS)
    out=[]
    for i,(c,r,e) in enumerate(zip(cases,refs,exact)):
        if args.recheck:
            assert json.loads(json.dumps(audit(c)))==r
            assert verify_exact(c,r,smooth[i])==e
        row=check(c,r,e)
        print(row,flush=True)
        out.append(row)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    main()
