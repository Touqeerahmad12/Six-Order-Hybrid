import numpy as np, json, sys
sys.path.insert(0,'../src')
from gbs_py import gbs_adaptive
from pde import fixed
from exp_fisher_defs import fisher
from pde2d import *
from pde3d import fisher3d
TOLS=(1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10)
def run(f,u0,T,uref,tag,tols=TOLS):
    out={}
    for K in (2,3):
        L=[]
        for tol in tols:
            r=gbs_adaptive(f,u0,0.0,T,tol,tol,K=K)
            if r is None: continue
            L.append(dict(tol=tol,err=float(np.max(np.abs(r['yend']-uref))),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej']))
        out['GBS%d'%(2*K)]=L; print(tag,K,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
    return out
res={}
M=200; f,jac,xi,ex,h=fisher(M,-8.0,12.0); u0=ex(0.0)[3:-3]; uref,_,_=fixed(f,u0,0.0,1.0,20000,'DC'); res['F1']=run(f,u0,1.0,uref,'F1')
exec(open('../src/exp_rd.py').read().split("out={'params'")[0]); uref=np.load('../data/rd_traj.npz')['uref']; res['B1']=run(f,u0,T,uref,'B1')
f,jac,u0,exact,h=fisher2d(64,6.0); res['F2']=run(f,u0,1.0,np.load('../data/fisher2d_traj.npz')['uref'],'F2')
f,jac,u0,h=bistable2d(64,0.01,50.0,0.3); res['B2']=run(f,u0,0.5,np.load('../data/bistable2d_traj.npz')['uref'],'B2')
json.dump(res,open('../data/gbs_pde.json','w'))
