import numpy as np, json, sys
from gbs_py import gbs_adaptive
from pde import adaptive
from pde3d import fisher3d
f,u0,ex,h=fisher3d(48,5.0); uref=adaptive(f,u0,0.0,1.0,1e-12,1e-12,q=4,est_mode=1,save=False)['yend']
L=[]
for tol in (1e-4,1e-5,1e-6,1e-7,1e-8,1e-9):
    r=gbs_adaptive(f,u0,0.0,1.0,tol,tol,K=3)
    L.append(dict(tol=tol,err=float(np.max(np.abs(r['yend']-uref))),nfe=r['nfe'])); print(L[-1],flush=True)
d=json.load(open('../data/fisher3d.json')); d['wp']['GBS6']=L; json.dump(d,open('../data/fisher3d.json','w'))
