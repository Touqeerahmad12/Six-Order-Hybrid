import numpy as np
from numpy.polynomial import chebyshev as Ch
from numpy.polynomial import polynomial as P
cA=np.array([-3,-1,18,-18,1,3])*125/384; cB=np.array([145,-387,402,-238,93,-15])*25/768
def dc_poly(qp):   # qp: coefficient array (ascending) of corrector stability polynomial q(w); step z -> q(z/5)
    qz=P.polyfromroots([]) if False else None
    base=np.array([c/5**j for j,c in enumerate(qp)])      # q(z/5)
    pw=[np.array([1.0])]
    for j in range(5): pw.append(P.polymul(pw[-1],base))
    r=np.zeros(1); s=np.zeros(1)
    for j in range(6):
        r=P.polyadd(r,cA[j]*pw[j]); s=P.polyadd(s,cB[j]*pw[j])
    R=P.polyadd(P.polyadd(np.array([1,1,.5]),r),P.polymul([0,1],s))
    return R
def real_limit(R,zmax=400):
    xs=-np.linspace(1e-6,zmax,400001); v=np.abs(P.polyval(xs,R)); bad=np.where(v>1+1e-12)[0]
    return -xs[bad[0]] if len(bad) else np.inf
def rkc2_poly(s,eps=2/13):
    w0=1+eps/s**2
    Ts=Ch.Chebyshev.basis(s); d1=Ts.deriv(1)(w0); d2=Ts.deriv(2)(w0)
    bs=d2/d1**2; a=1-bs*Ts(w0); w1=d1/d2
    # R(z)=a+bs*T_s(w0+w1 z): build polynomial in z
    cheb=Ch.Chebyshev.basis(s).convert(kind=P.Polynomial).coef      # T_s as poly in x
    lin=np.array([w0,w1]); out=np.zeros(1); powr=np.array([1.0])
    for c in cheb:
        out=P.polyadd(out,c*powr); powr=P.polymul(powr,lin)
    out=bs*out; out[0]+=a; return out
print('s  cost(DC)  RKC2:beta  DC(RKC2): beta  beta/cost   order-check(DC R-e^z first mismatch)')
from math import factorial
for s in range(2,13):
    q=rkc2_poly(s); R=dc_poly(q); 
    mis=[j for j in range(0,12) if abs((R[j] if j<len(R) else 0)-1/factorial(j))>1e-9*max(1,abs(1/factorial(j)))]
    print('%2d  %3d   %8.3f   %10.3f   %8.4f   first mismatch coeff z^%s'%(s,5*s+1,real_limit(q),real_limit(R),real_limit(R)/(5*s+1),mis[:1]))
q4=np.array([1,1,.5,1/6,1/24]); print('RK4:',real_limit(q4),'per eval',real_limit(q4)/4,'| DC6RK2/4',real_limit(dc_poly(q4)),'per eval',real_limit(dc_poly(q4))/21)
