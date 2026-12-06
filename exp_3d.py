import numpy as np, json, time, sys
from scipy.integrate import solve_ivp
from pde import adaptive
from rkc import rkc_adaptive
from rkc_est import RhoEst
from pde3d import fisher3d
M=48; f,u0,ex,h=fisher3d(M,5.0); T=1.0; n=len(u0)
t0=time.time(); r=adaptive(f,u0,0.0,T,1e-12,1e-12,q=4,est_mode=1,save=False); uref=r['yend']
r5=adaptive(f,u0,0.0,T,1e-11,1e-11,q=3,est_mode=1,save=False)
out=dict(n=n,h=h,spatial=float(np.max(np.abs(uref-ex(T)))),ref_nfe=r['nfe'],ref_check=float(np.max(np.abs(r5['yend']-uref))))
print(out,time.time()-t0,flush=True)
nrm=lambda u: float(np.max(np.abs(u-uref)))
TOLS=(1e-4,1e-5,1e-6,1e-7,1e-8,1e-9)
wp={}
for lab,q in (('DC4 (q=2)',2),('DC5 (q=3)',3),('DC6 (q=4)',4)):
    L=[]
    for tol in TOLS:
        r=adaptive(f,u0,0.0,T,tol,tol,q=q,est_mode=1,save=False)
        if r: L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej']))
    wp[lab]=L; print(lab,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
L=[]
for tol in TOLS:
    est=RhoEst(f,n); r=rkc_adaptive(f,u0,0.0,T,tol,tol,est,maxnfe=300000)
    if r: L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe']+est.nfe,nacc=r['nacc'],nrej=r['nrej']))
wp['RKC']=L; print('RKC',[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
for meth in ('DOP853','RK45'):
    L=[]
    for tol in TOLS:
        s=solve_ivp(f,[0,T],u0,method=meth,rtol=tol,atol=tol)
        L.append(dict(tol=tol,err=nrm(s.y[:,-1]),nfe=int(s.nfev)))
    wp[meth]=L; print(meth,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
out['wp']=wp; json.dump(out,open('../data/fisher3d.json','w'))
