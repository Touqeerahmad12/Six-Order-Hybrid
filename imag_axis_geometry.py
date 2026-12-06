import json, math, numpy as np
from fractions import Fraction as Fr
exec(open('sturm_stability.py').read().split("out={}")[0])   # reuse helpers & polynomials

def positive_roots_total(Q):
    ch=sturm_chain(Q)
    V0=variations(ch,Fr(0))
    # variations at +infinity from signs of leading coefficients
    s=[c[-1] for c in ch]; s=[v for v in s if v!=0]
    Vinf=sum(1 for i in range(len(s)-1) if (s[i]>0)!=(s[i+1]>0))
    return V0-Vinf, V0, Vinf
for name,R in (('RK6 (Butcher)',R_rk6),('DC6RK2/4',R_dc)):
    Q,m,_=imag_axis(R)
    n,V0,Vi=positive_roots_total(Q)
    print(name,': N(u)=|R(iy)|^2-1 = u^%d * Q(u), Q(0)=%s>0 ; number of positive roots of Q in (0,inf) = %d  (V(0)=%d,V(inf)=%d)'%(m,float(Q[0]),n,V0,Vi))

# numerical geometry of the DC6RK2/4 region
Rf=np.array([float(c) for c in R_dc]); 
def Rz(z): return np.polyval(Rf[::-1],z)
ys=np.linspace(0,5.2,521)
sig=[]
for y in ys:
    # smallest sigma>=0 with |R(-sigma+iy)|<=1 ; scan then bisect
    ss=np.linspace(0,6,6001); v=np.abs(Rz(-ss+1j*y))<=1.0
    sig.append(ss[np.argmax(v)] if v.any() else np.nan)
sig=np.array(sig)
for y in (0.5,1,2,3,3.5,4,4.5,4.7):
    i=np.argmin(abs(ys-y)); print('y=%.2f  minimal damping sigma(y)=%.3e  |R(iy)|=%.8f'%(ys[i],sig[i],abs(Rz(1j*ys[i]))))
# max imaginary extent of the region (any x)
X,Y=np.meshgrid(np.linspace(-6,0,1201),np.linspace(0,6,1201)); M=np.abs(Rz(X+1j*Y))<=1
iy=np.where(M.any(axis=1))[0].max(); print('max Im extent of stability region ~',Y[iy,0], ' at Re z ~', X[iy][M[iy]].mean())
for name,R in (('RK4',R_rk4),):
    Rr=np.array([float(c) for c in R]); 
    Mm=np.abs(np.polyval(Rr[::-1],X+1j*Y))<=1; iy=np.where(Mm.any(axis=1))[0].max(); print('RK4 max Im extent ~',Y[iy,0])
# per-step amplification on imaginary axis
for y in (0.1,0.2,0.3,0.5,1.0,2.0):
    print('y=%.1f |R(iy)|-1 = %.3e   (leading term 0.5*c*y^8 = %.3e)'%(y,abs(Rz(1j*y))-1,0.5*547/14400000*y**8))
