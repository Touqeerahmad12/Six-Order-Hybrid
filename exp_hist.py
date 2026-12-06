import numpy as np, json, dcpy
from probdefs import CASES
out={}
for name,tol in [('vdP',1e-8),('Oregonator',1e-8),('Robertson',1e-8)]:
    C=CASES[name]; prob,p,T=C['prob'],C['p'],C['T']
    r0=dcpy.adaptive(prob,4,0.0,T,p,tol,est_mode=1,maxsteps=10**9)
    n=r0['nacc']+r0['nrej']; stride=max(1,n//30000)
    r=dcpy.adaptive(prob,4,0.0,T,p,tol,est_mode=1,maxsteps=10**9,hist=40000,stride=stride)
    print(name,'steps',r0['nacc'],'rej',r0['nrej'],'nfe',r0['nfe'],'stride',stride,'recorded',len(r['t']),flush=True)
    np.savez(f'../data/hist_{name}.npz',t=r['t'],k=r['k'],err=r['err'],y=r['y'],nacc=r['nacc'],nrej=r['nrej'],nfe=r['nfe'])
