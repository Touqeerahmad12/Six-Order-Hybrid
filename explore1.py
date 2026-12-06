import numpy as np, time, dcpy
from scipy.integrate import solve_ivp
def ref(prob,T,p,rtol=1e-13,method='DOP853',y0=None):
    y0=dcpy.y0_of(prob,p) if y0 is None else y0
    f=lambda t,y: dcpy.rhs(prob,t,y,p)
    t=time.time(); s=solve_ivp(f,[0,T],y0,method=method,rtol=rtol,atol=rtol,dense_output=False); return s.y[:,-1],s.nfev,time.time()-t
# vdP mu=100
for (prob,p,T,name) in ((4,[100.0],200.0,'vdP mu=100'),(5,[],100.0,'Robertson T=100'),(6,[],360.0,'Oregonator T=360')):
    for m,tol in (('Radau',1e-12),('DOP853',1e-13)):
        try:
            y,nfev,tt=ref(prob,T,p,tol,m); print(name,m,'y(T)=',y,'nfev',nfev,'%.1fs'%tt)
        except Exception as e: print(name,m,'failed',e)
    for rtol in (1e-6,1e-9,1e-12):
        t=time.time(); r=dcpy.adaptive(prob,4,0.0,T,p,rtol); print('   DC adapt rtol=%g: yend='%rtol,r['yend'],'nfe',r['nfe'],'acc',r['nacc'],'rej',r['nrej'],'status',r['status'],'%.2fs'%(time.time()-t))
