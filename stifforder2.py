from stifforder import *
import numpy as np
def Rpoly(meth,q):
    f=lambda s,y: y.z()
    y0=const(1)
    y1=rk(q,f,Fr(0),y0,Fr(1)) if meth=='RK' else dc(q,f,y0)
    return y1
def ev(p,z): return float(sum(x*Fr(z)**j for j,x in enumerate(p.c)))
def evf(p,z):
    return sum(float(x)*z**j for j,x in enumerate(p.c))
for meth,q,beta in (('RK',4,2.785293563),('RK',6,2.856108978),('DC',2,3.708),('DC',3,5.234),('DC',4,5.626756053)):
    E2=local_err(meth,q,2); R=Rpoly(meth,q)
    zs=-np.linspace(1e-3,beta,2000)
    Ev=np.array([evf(E2,z) for z in zs]); Rv=np.array([evf(R,z) for z in zs])
    C=np.abs(Ev)/(2*np.abs(1-Rv))
    print(meth,q,'deg E2',len(E2.trim())-1,'max|E2| on [-beta,0]: %.3e'%np.abs(Ev).max(),' max C(z)=|E2|/(2|1-R|): %.3e at z=%.2f'%(C.max(),zs[C.argmax()]),' C(-beta/2)=%.3e'%(np.abs(evf(E2,-beta/2))/(2*abs(1-evf(R,-beta/2)))))
    if meth=='DC' and q==4: print('E2 coeffs (first 8):',[str(x) for x in E2.trim()[:9]])
