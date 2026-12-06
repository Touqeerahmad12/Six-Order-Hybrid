import numpy as np, json, time, dcpy
from scipy.integrate import solve_ivp
from probdefs import jac, CASES
ref=json.load(open('../data/refs_nonexact.json'))
res={}
TOLS={'vdP':[1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12],
      'Robertson':[1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12],
      'Oregonator':[1e-4,1e-6,1e-8,1e-10]}
for name,C in CASES.items():
    prob,p,T=C['prob'],C['p'],C['T']; y0=dcpy.y0_of(prob,p); yr=np.array(ref[name]['Radau1e-13'])
    f=lambda t,y: dcpy.rhs(prob,t,y,p)
    relerr=lambda y: float(np.max(np.abs(y-yr)/(1+np.abs(yr))))
    res[name]={}
    for meth in ('DC6 (est: Richardson)','DC6 (est: RK4-sub)','DOP853','RK45','Radau','BDF','LSODA'):
        L=[]
        for tol in TOLS[name]:
            if name=='Oregonator' and meth in ('DOP853','RK45') and tol<1e-8: continue
            try:
                if meth.startswith('DC6'):
                    r=dcpy.adaptive(prob,4,0.0,T,p,tol,est_mode=1 if 'Rich' in meth else 0,maxsteps=10**9)
                    if r['status']!=0: continue
                    L.append(dict(tol=tol,err=relerr(r['yend']),nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc']))
                else:
                    kw=dict(jac=jac(prob,p)) if meth in ('Radau','BDF','LSODA') else {}
                    s=solve_ivp(f,[0,T],y0,method=meth,rtol=tol,atol=tol,**kw)
                    if not s.success: continue
                    L.append(dict(tol=tol,err=relerr(s.y[:,-1]),nfe=int(s.nfev),njev=int(getattr(s,'njev',0) or 0),nsteps=len(s.t)-1))
            except Exception as e: print('fail',name,meth,tol,e)
        res[name][meth]=L; print(name,meth,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L][::2],flush=True)
    json.dump(res,open('../data/wp_nonexact.json','w'))
