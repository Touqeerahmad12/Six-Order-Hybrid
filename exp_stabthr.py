"""Empirical critical step size vs. certified beta/rho for the two PDE semi-discretisations."""
import numpy as np, json
from pde import *
import exp_fisher_defs as FD
BETA={'RK4':2.785293563,'RK6':2.856108978,'DC6':5.626756053}
def stable(f,u0,T,N,meth,q):
    u,nfe,_=fixed(f,u0,0.0,T,N,meth,q=q)
    return u is not None and np.max(np.abs(u))<10
def crit(f,u0,T,meth,q,Nlo,Nhi):
    # smallest N that is stable (monotone assumed; verify by scanning down from Nhi)
    assert stable(f,u0,T,Nhi,meth,q)
    lo,hi=Nlo,Nhi
    while hi-lo>1:
        mid=(lo+hi)//2
        if stable(f,u0,T,mid,meth,q): hi=mid
        else: lo=mid
    return hi
res={}
# Fisher M=200
f,jac,xi,ex,h=FD.fisher(200,-8.0,12.0); u0=ex(0.0)[3:-3]; T=1.0
rho=max(np.max(np.abs(np.linalg.eigvals(jac(t,ex(t)[3:-3])))) for t in np.linspace(0,T,11))
res['Fisher']=dict(rho=float(rho),T=T)
for lab,meth,q in (('RK4','RK',4),('RK6','RK',6),('DC6','DC',4)):
    Nc=crit(f,u0,T,meth,q,20,8000); kc=T/Nc
    res['Fisher'][lab]=dict(Ncrit=Nc,kcrit=kc,pred=BETA[lab]/rho,ratio=kc*rho/BETA[lab]); print('Fisher',lab,Nc,kc*rho,BETA[lab],flush=True)
# bistable RD
d,kap,a,M,T=4e-3,100.0,0.3,256,3.0; hh=1.0/M; x=hh*np.arange(M); u0=0.5+0.45*np.cos(4*np.pi*x)*np.cos(2*np.pi*x)
fr=lambda t,u: d*d2_periodic(u,hh)+kap*u*(1-u)*(u-a)
D=np.zeros((M,M))
for o,wt in zip(range(-3,4),W6):
    for i in range(M): D[i,(i+o)%M]+=wt*d/hh**2
tr=np.load('../data/rd_traj.npz'); ts=tr['t']; ys=tr['y']
idx=np.unique(np.concatenate([np.arange(0,len(ts),max(1,len(ts)//60)),[len(ts)-1]]))
rho=max(np.max(np.abs(np.linalg.eigvalsh(D+np.diag(kap*(-3*ys[i]**2+2*(1+a)*ys[i]-a))))) for i in idx)
res['RD']=dict(rho=float(rho),T=T)
for lab,meth,q in (('RK4','RK',4),('RK6','RK',6),('DC6','DC',4)):
    Nc=crit(fr,u0,T,meth,q,200,8000); kc=T/Nc
    res['RD'][lab]=dict(Ncrit=Nc,kcrit=kc,pred=BETA[lab]/rho,ratio=kc*rho/BETA[lab]); print('RD',lab,Nc,kc*rho,BETA[lab],flush=True)
json.dump(res,open('../data/stabthr.json','w'),indent=1)
