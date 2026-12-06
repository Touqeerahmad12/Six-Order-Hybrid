import numpy as np
from rkc import *
from stab_explore import rkc2
# 1) linear scalar: recurrence vs polynomial; stability length
for s in (2,5,10,25):
    c=coeffs(s)
    for lam in (-0.3,-1.0,-0.5*c['beta']):
        h=1.0; f=lambda t,y: lam*y
        y1=rkc_step(f,0,np.array([1.0]),h,s,f(0,np.array([1.0])))[0]
        print('s=%2d z=%8.3f  step=%.12f poly=%.12f'%(s,lam,y1,rkc2(s)(np.array([lam]))[0]))
    zz=-np.linspace(0,c['beta']*1.0,5001)[1:]; print('   max|Q| on [-beta,0] = %.6f (beta=%.3f)'%(np.abs(rkc2(s)(zz)).max(),c['beta']))
# 2) order: y'=-y^2 + sin t, scalar nonlinear, and system
def f(t,y): return np.array([-y[0]**2+np.sin(t), y[0]*y[1]*(-0.5)])
def solve(N,s,T=2.0):
    y=np.array([1.0,1.0]); h=T/N
    for n in range(N):
        y=rkc_step(f,n*h,y,h,s,f(n*h,y))
    return y
ref=solve(4096,4)
for s in (3,6):
    e=[np.max(np.abs(solve(N,s)-ref)) for N in (16,32,64,128)]
    print('s=',s,'errors',['%.2e'%x for x in e],'orders',[round(np.log2(e[i]/e[i+1]),2) for i in range(3)])
