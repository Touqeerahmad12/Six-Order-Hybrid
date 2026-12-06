import numpy as np
from numpy.polynomial import Polynomial as P
def Rgbs(K):
    z=P([0,1]); one=P([1]); T={}
    for j in range(K):
        n=2*(j+1); hz=z/n
        ym=one; yc=one+hz   # y0, y1 (with f0 = z*y0 -> h*f0 = hz)
        for m in range(1,n):
            yp=ym+2*hz*yc; ym=yc; yc=yp
        T[(j,0)]=0.5*(yc+ym+hz*yc)
        for l in range(1,j+1):
            r=n/(2*(j-l+1)); T[(j,l)]=T[(j,l-1)]+(T[(j,l-1)]-T[(j-1,l-1)])/(r*r-1)
    return T[(K-1,K-1)]
def beta(R):
    xs=np.linspace(0,30,300001); v=np.abs(R(-xs)); bad=np.where(v>1)[0]; 
    return xs[bad[0]-1] if len(bad) else None
if __name__=='__main__':
    for K in (2,3,4):
        R=Rgbs(K); c=R.coef; ex=1.0
        import math
        dev=[(i,c[i]-1/math.factorial(i)) for i in range(len(c)) if abs(c[i]-1/math.factorial(i))>1e-12][:1]
        b=beta(R)
        ys=np.linspace(0,12,12001); v=np.abs(R(1j*ys))
        # imaginary axis: where |R|<=1 contiguous from 0
        bad=np.where(v>1+1e-14)[0]
        print('K',K,'order',2*K,'deg',len(c)-1,'first dev',dev,'beta %.4f'%b,'evals',1+sum(2*(j+1) for j in range(K)),'beta/s %.3f'%(b/(1+sum(2*(j+1) for j in range(K)))),'imag axis |R|<=1 up to',ys[bad[0]-1] if len(bad) else None)
        # max imaginary extent of connected region: scan polar-ish grid
        X=np.linspace(-12,1,1301); Y=np.linspace(0,12,1201); XX,YY=np.meshgrid(X,Y); Z=XX+1j*YY; S=np.abs(R(Z))<=1
        from scipy import ndimage
        lab,nl=ndimage.label(S); l0=lab[0,np.argmin(abs(X+0.5))] if nl else 0
        comp=(lab==lab[np.argmin(abs(Y-0.0)),np.argmin(abs(X+0.5))]); print('   max Im of connected region %.2f'%Y[np.where(comp.any(axis=1))[0].max()])
