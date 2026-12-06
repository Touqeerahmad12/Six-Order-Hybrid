import numpy as np, json, time, dcpy
from wp_harness import PROBS
from probdefs import CASES
ref=json.load(open('../data/refs_nonexact.json'))
tols=[1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12,1e-13]
res={}
for name,P in PROBS.items():
    res[name]={}
    for K in (2,3,4):
        L=[]
        for tol in tols:
            r=dcpy.gbs_adaptive(P['prob'],K,0.0,P['T'],P['p'],tol,maxsteps=10**8)
            if r['status']!=0: continue
            L.append(dict(tol=tol,err=r['emax'],nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc']))
        res[name]['GBS%d'%(2*K)]=L; print(name,K,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L][::3],flush=True)
for name,C in CASES.items():
    prob,p,T=C['prob'],C['p'],C['T']; yr=np.array(ref[name]['Radau1e-13']); res[name]={}
    relerr=lambda y: float(np.max(np.abs(y-yr)/(1+np.abs(yr))))
    for K in (2,3,4):
        L=[]
        for tol in (tols if name!='Oregonator' else [1e-4,1e-6,1e-8,1e-10]):
            t0=time.time(); r=dcpy.gbs_adaptive(prob,K,0.0,T,p,tol,maxsteps=2*10**8)
            if r['status']!=0: print(name,K,tol,'status',r['status']); continue
            L.append(dict(tol=tol,err=relerr(r['yend']),nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc'],time=time.time()-t0))
        res[name]['GBS%d'%(2*K)]=L; print(name,K,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L][::2],flush=True)
json.dump(res,open('../data/gbs_wp.json','w'))
