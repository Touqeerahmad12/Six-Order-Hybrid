import numpy as np, json, time, sys
from pde import *
from rkc import rkc_adaptive
sys.path.insert(0,'../src')
from exp_fisher_defs import fisher
TOLS=(1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11)
out={}
def wp(f,u0,T,nrm,rho,tag):
    res={}
    for lab,q in (('DC4 (q=2)',2),('DC5 (q=3)',3),('DC6 (q=4)',4)):
        L=[]
        for tol in TOLS:
            r=adaptive(f,u0,0.0,T,tol,tol,q=q,est_mode=1,save=False)
            if r is None: continue
            L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej']))
        res[lab]=L; print(tag,lab,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
    L=[]
    for tol in TOLS:
        t0=time.time(); r=rkc_adaptive(f,u0,0.0,T,tol,tol,rho,save=False)
        if r is None: print(tag,'RKC aborted at',tol); continue
        L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej'],smean=float(np.mean(r['s'])),time=time.time()-t0))
    res['RKC']=L; print(tag,'RKC',[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe'],round(x['smean'],1)) for x in L],flush=True)
    return res
# Fisher
M=200; f,jac,xi,ex,h=fisher(M,-8.0,12.0); u0=ex(0.0)[3:-3]; T=1.0
uref,_,_=fixed(f,u0,0.0,T,20000,'DC'); nrm=lambda u: float(np.max(np.abs(u-uref)))
out['fisher']=wp(f,u0,T,nrm,6.04/h**2+6.0,'fisher')
json.dump(out,open('../data/newpde.json','w'))
# bistable
exec(open('../src/exp_rd.py').read().split("out={'params'")[0])   # defines d,kap,a,M,T,h,x,u0,f,jac...
d_=np.load('../data/rd_traj.npz'); uref=d_['uref']; nrm=lambda u: float(np.max(np.abs(u-uref)))
out['bistable']=wp(f,u0,T,nrm,d*6.04/h**2+kap*0.3,'bistable')
json.dump(out,open('../data/newpde.json','w'))
