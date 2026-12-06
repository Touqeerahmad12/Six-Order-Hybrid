import numpy as np, json, sys, time
from rkc import rkc_adaptive
from rkc_est import RhoEst
sys.path.insert(0,'../src')
from pde import *
from exp_fisher_defs import fisher
from pde2d import *
TOLS=(1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10)
def run(f,u0,T,nrm,tag):
    L=[]
    for tol in TOLS:
        est=RhoEst(f,len(u0))
        r=rkc_adaptive(f,u0,0.0,T,tol,tol,est,maxnfe=1500000)
        if r is None: print(tag,'aborted',tol,flush=True); continue
        L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe']+est.nfe,nfe_f=r['nfe'],nfe_rho=est.nfe,nacc=r['nacc'],nrej=r['nrej']))
    print(tag,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe'],x['nfe_rho']) for x in L],flush=True); return L
out={}
M=200; f,jac,xi,ex,h=fisher(M,-8.0,12.0); u0=ex(0.0)[3:-3]; uref,_,_=fixed(f,u0,0.0,1.0,20000,'DC')
out['F1']=run(f,u0,1.0,lambda u: float(np.max(np.abs(u-uref))),'F1')
exec(open('../src/exp_rd.py').read().split("out={'params'")[0])
d_=np.load('../data/rd_traj.npz'); uref=d_['uref']
out['B1']=run(f,u0,T,lambda u: float(np.max(np.abs(u-uref))),'B1')
f,jac,u0,exact,h=fisher2d(64,6.0); u=np.load('../data/fisher2d_traj.npz')['uref']
out['F2']=run(f,u0,1.0,lambda x: float(np.max(np.abs(x-u))),'F2')
f,jac,u0,h=bistable2d(64,0.01,50.0,0.3); u=np.load('../data/bistable2d_traj.npz')['uref']
out['B2']=run(f,u0,0.5,lambda x: float(np.max(np.abs(x-u))),'B2')
json.dump(out,open('../data/rkc_est.json','w'))
