import numpy as np
from numpy.polynomial import chebyshev as C
al=np.array([-3,-1,18,-18,1,3])*125/384; ga=np.array([145,-387,402,-238,93,-15])*25/768
def R_of(Q,z):
    q=Q(z/5.0); A=sum(al[j]*q**j for j in range(6)); B=sum(ga[j]*q**j for j in range(6))
    return 1+A+z*(1+z/2+B)
def beta(Q,zmax=400,n=400001):
    z=-np.linspace(0,zmax,n)[1:]; r=np.abs(R_of(Q,z)); bad=np.where(r>1+1e-12)[0]
    return -z[bad[0]] if len(bad) else np.inf
Q={2:lambda z:1+z+z**2/2,3:lambda z:1+z+z**2/2+z**3/6,4:lambda z:1+z+z**2/2+z**3/6+z**4/24}
if __name__=='__main__':
  for q in (2,3,4): print('q=',q,'beta=%.6f'%beta(Q[q]),'cost',5*q+1,'beta/s=%.3f'%(beta(Q[q])/(5*q+1)))
# RKC2 stability polynomial with damping eps
def rkc2(s,eps=2/13):
    w0=1+eps/s**2
    T=C.Chebyshev.basis(s); T1=T.deriv(1); T2=T.deriv(2)
    w1=T1(w0)/T2(w0); b=T2(w0)/T1(w0)**2; a=1-b*T(w0)
    return lambda z: a+b*T(w0+w1*z)
if __name__=='__main__':
 for s in (2,3,4,5,6,8,10,15,20,30):
    f=rkc2(s)
    # check second order
    zz=np.array([-1e-2]); err=abs(f(zz)-np.exp(zz))[0]
    print('RKC2 s=%2d corrector beta alone %.2f composite beta %.3f  (err at 1e-2 %.1e)'%(s,beta(f,2000,200001),beta(f),err))
