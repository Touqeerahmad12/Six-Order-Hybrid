"""Certified stability intervals via Sturm sequences in exact rational arithmetic."""
from fractions import Fraction as Fr
import json, math

def load(fn): return [Fr(n,d) for n,d in json.load(open(fn))]
R_dc  = load('../data/R_dc6.json')
R_rk4 = load('../data/R_rk4.json')
R_rk6 = load('../data/R_rk6.json')

def trim(a):
    a=a[:]
    while len(a)>1 and a[-1]==0: a.pop()
    return a
def pmul(a,b):
    r=[Fr(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x==0: continue
        for j,y in enumerate(b): r[i+j]+=x*y
    return r
def padd(a,b):
    n=max(len(a),len(b)); return [(a[i] if i<len(a) else Fr(0))+(b[i] if i<len(b) else Fr(0)) for i in range(n)]
def pneg(a): return [-x for x in a]
def pder(a): return [i*a[i] for i in range(1,len(a))] or [Fr(0)]
def pdivmod(a,b):
    a=trim(a); b=trim(b)
    q=[Fr(0)]*max(1,len(a)-len(b)+1); r=a[:]
    while len(r)>=len(b) and not (len(r)==1 and r[0]==0):
        d=len(r)-len(b); c=r[-1]/b[-1]; q[d]=c
        for i,y in enumerate(b): r[i+d]-=c*y
        r.pop()
        r=trim(r if r else [Fr(0)])
    return q,r
def peval(a,x):
    v=Fr(0)
    for c in reversed(a): v=v*x+c
    return v
def sturm_chain(p):
    chain=[trim(p), trim(pder(p))]
    while True:
        _,r=pdivmod(chain[-2],chain[-1])
        if len(r)==1 and r[0]==0: break
        chain.append(pneg(r))
        if len(chain[-1])==1: break
    return chain
def variations(chain,x):
    s=[peval(c,x) for c in chain]; s=[v for v in s if v!=0]
    return sum(1 for i in range(len(s)-1) if (s[i]>0)!=(s[i+1]>0))
def count_roots(chain,a,b): return variations(chain,a)-variations(chain,b)   # roots in (a,b]

def substitute_neg(p):   # p(-u)
    return [c*(-1)**i for i,c in enumerate(p)]

def first_root(P, hi=Fr(12), tol=Fr(1,10**9)):
    """smallest positive root of P (P(0)!=0), certified by Sturm chain."""
    ch=sturm_chain(P)
    lo=Fr(0)
    n=count_roots(ch,lo,hi)
    if n==0: return None
    a,b=lo,hi
    while b-a>tol:
        m=(a+b)/2
        if count_roots(ch,a,m)>=1: b=m
        else: a=m
    return a,b,count_roots(ch,a,b),n

def real_axis(R):
    P=pmul(R,R); P=padd(P,[Fr(-1)])          # R^2-1 as polynomial in x
    P=substitute_neg(P)                       # in u=-x
    Q=trim(P[1:])                              # divide by u (root at 0)
    assert peval(Q,Fr(0))<0, "not stable near origin?"
    return first_root(Q)

def imag_axis(R):
    # R(iy) = Re + i Im ; N(u)=Re^2+Im^2-1 with u=y^2
    re=[Fr(0)]*(len(R)//2+1); im=[Fr(0)]*(len(R)//2+1)
    for j,c in enumerate(R):
        if j%2==0: re[j//2]+= c*(-1)**(j//2)
        else:      im[(j-1)//2]+= c*(-1)**((j-1)//2)    # Im = y * sum ...
    # Im^2 = y^2 * (sum)^2 = u * (sum)^2
    N=padd(padd(pmul(re,re),[Fr(0)]+pmul(im,im)),[Fr(-1)])
    N=trim(N)
    # strip the factor u^m (|R(iy)|^2-1 = c*y^(2m)+...), m>=1
    m=0
    while N[m]==0: m+=1
    Q=trim(N[m:])
    lead=Q[0]
    return Q, m, first_root(Q, hi=Fr(120))

out={}
for name,R in (('RK4',R_rk4),('RK6 (Butcher)',R_rk6),('DC6RK2/4',R_dc)):
    ra=real_axis(R)
    print(name,'real axis: beta in [%.9f, %.9f], roots-in-bracket=%d (of %d in (0,12])'%(float(ra[0]),float(ra[1]),ra[2],ra[3]))
    Q,m,ia=imag_axis(R)
    s0=Q[0]
    print('   imag axis: |R(iy)|^2-1 = (%s) y^%d + ... -> '%(str(s0)[:22],2*m), 'dissipative (stable near 0)' if s0<0 else 'UNSTABLE near 0')
    if ia is None: print('   imag axis: no root up to u=120'); out[name]=dict(beta=float(ra[0]),ystar=None)
    else:
        print('   imag axis: y*=sqrt(u*) in [%.9f, %.9f]'%(math.sqrt(float(ia[0])),math.sqrt(float(ia[1]))), ' count=',ia[2])
        out[name]=dict(beta=float(ra[0]),beta_hi=float(ra[1]),ystar=math.sqrt(float(ia[0])),ystar_hi=math.sqrt(float(ia[1])))
json.dump(out,open('../data/stability_certified.json','w'),indent=1)
