import numpy as np, json, sys
sys.path.insert(0,'/home/claude/work/src')
import dcpy
from wp_harness import PROBS, exact
from probdefs import CASES
ref=json.load(open('../data/refs_nonexact.json'))
TOLS=[1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12,1e-13]
out={}
for name,P in PROBS.items():
    out[name]={}
    for q in (2,3,4):
        L=[]
        for tol in TOLS:
            r=dcpy.adaptive(P['prob'],q,0.0,P['T'],P['p'],tol,est_mode=1,maxsteps=10**8)
            if r['status']!=0: continue
            L.append(dict(tol=tol,err=r['emax'],nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc']))
        out[name]['DC%d'%(q+2 if q<4 else 6)]=L; print(name,q,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L][::2],flush=True)
for name in ('vdP','Robertson'):
    C=CASES[name]; prob,p,T=C['prob'],C['p'],C['T']; yr=np.array(ref[name]['Radau1e-13']); out[name]={}
    for q in (2,3,4):
        L=[]
        for tol in TOLS[:10]:
            r=dcpy.adaptive(prob,q,0.0,T,p,tol,est_mode=1,maxsteps=10**9)
            if r['status']!=0: continue
            L.append(dict(tol=tol,err=float(np.max(np.abs(r['yend']-yr)/(1+np.abs(yr)))),nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc']))
        out[name]['DC%d'%(q+2 if q<4 else 6)]=L; print(name,q,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L][::2],flush=True)
json.dump(out,open('../data/qfam.json','w'))
