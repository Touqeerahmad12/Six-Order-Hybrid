import numpy as np
from pde import W6
def fisher3d(M,a):
    """u_t = lap u + 6u(1-u) on [-a,a]^3, exact plane wave u=(1+exp((x+y+z)/sqrt3-5t))^-2, ghost/boundary values from exact solution."""
    h=2*a/M; xs=-a+h*np.arange(-2,M+3); X,Y,Z=np.meshgrid(xs,xs,xs,indexing='ij'); xi=(X+Y+Z)/np.sqrt(3)
    n=M-1; mask=np.ones(xi.shape,bool); mask[3:M+2,3:M+2,3:M+2]=False
    ring=np.where(mask); xi_ring=xi[ring]
    E=np.zeros(xi.shape); sl=slice(3,M+2)
    def f(t,u):
        E[ring]=(1+np.exp(xi_ring-5*t))**-2.0
        U=u.reshape(n,n,n); E[sl,sl,sl]=U; L=np.zeros((n,n,n))
        for o in range(-3,4):
            wt=W6[o+3]; s=slice(3+o,3+o+n)
            L+=wt*E[s,sl,sl]; L+=wt*E[sl,s,sl]; L+=wt*E[sl,sl,s]
        return (L/h**2+6*U*(1-U)).ravel()
    ex=lambda t: ((1+np.exp(xi-5*t))**-2.0)[sl,sl,sl].ravel()
    return f,ex(0.0),ex,h
if __name__=='__main__':
    for M in (12,24):
        f,u0,ex,h=fisher3d(M,5.0); t=0.3;dt=1e-5
        print(M,np.max(np.abs(f(t,ex(t))-(ex(t+dt)-ex(t-dt))/(2*dt))))
