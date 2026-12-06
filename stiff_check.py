import numpy as np, dcpy
from stifforder import *
from stifforder2 import Rpoly, evf
T=2.0
for meth,q,mm,beta in (('DC',4,1,5.626756053),('RK',4,0,2.785293563),('RK',6,0,2.856108978)):
    E2=local_err(meth,q,2); R=Rpoly(meth,q); z=-beta/2
    pred=abs(evf(E2,z))/(2*abs(1-evf(R,z)))*abs(np.sin(T))
    print(meth,q,'z=%.3f predicted error/k^2 = %.4e'%(z,pred))
    for N in (100,200,400,800,1600):
        k=T/N; lam=z/k
        r=dcpy.fixed(0,mm,q,0.0,T,N,[lam])
        print('   N=%5d k=%.2e lambda=%9.1f  final error %.3e  error/k^2 %.4e'%(N,k,lam,r['errfinal'],r['errfinal']/k**2))
