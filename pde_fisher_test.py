import numpy as np, time, sys
from pde import *
def fisher(M,xa,xb):
    h=(xb-xa)/M; x=xa+h*np.arange(-2,M+3)       # nodes -2..M+2
    ex=lambda t: (1+np.exp(x-5*t))**-2.0
    def f(t,u):
        e=ex(t); L=e[:3]; R=e[-3:]
        return d2_ghost(u,L,R,h)+6*u*(1-u)
    xi=x[3:-3]; return f,xi,ex,h
# spatial convergence at tiny time step with DC (stability-limited k)
print('spatial convergence (DC6, T=1):')
prev=None
for M in (50,100,200,400,800):
    f,xi,ex,h=fisher(M,-8.0,12.0)
    lam=6.04/h**2; N=int(np.ceil(1.0/(0.5*5.6/lam)))
    u0=ex(0.0)[3:-3]; t0=time.time()
    u,nfe,_=fixed(f,u0,0.0,1.0,N,'DC')
    err=np.max(np.abs(u-ex(1.0)[3:-3])); 
    print(' M=%4d h=%.4f N=%5d err=%.3e %s  (%.1fs)'%(M,h,N,err,'' if prev is None else 'order %.2f'%np.log2(prev/err),time.time()-t0)); prev=err
