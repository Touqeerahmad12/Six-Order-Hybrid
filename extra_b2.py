import numpy as np, json, time
from scipy.integrate import solve_ivp
from pde2d import *
M=64; f,jac,u0,h=bistable2d(M,0.01,50.0,0.3); T=0.5
ref=solve_ivp(f,[0,T],u0,method='DOP853',rtol=1e-13,atol=1e-13); uref=ref.y[:,-1]; nrm=lambda u: float(np.max(np.abs(u-uref)))
d=json.load(open('../data/bistable2d.json'))
TOLS=(1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10)
for meth in ('Radau','BDF'):
    L=[]
    for tol in TOLS:
        t0=time.time(); s=solve_ivp(f,[0,T],u0,method=meth,rtol=tol,atol=tol,jac=jac)
        L.append(dict(tol=tol,err=nrm(s.y[:,-1]),nfe=int(s.nfev),nsteps=len(s.t)-1,njev=int(s.njev),nlu=int(s.nlu),time=time.time()-t0))
        print(meth,tol,L[-1]['err'],L[-1]['nfe'],'%.1fs'%L[-1]['time'],flush=True)
    d['wp'][meth]=L
json.dump(d,open('../data/bistable2d.json','w'))
