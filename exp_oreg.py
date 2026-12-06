import numpy as np, json, time, sys, dcpy
from scipy.integrate import solve_ivp
from probdefs import jac, CASES
ref=json.load(open('../data/refs_nonexact.json')); name='Oregonator'
C=CASES[name]; prob,p,T=C['prob'],C['p'],C['T']; y0=dcpy.y0_of(prob,p); yr=np.array(ref[name]['Radau1e-13'])
f=lambda t,y: dcpy.rhs(prob,t,y,p); relerr=lambda y: float(np.max(np.abs(y-yr)/(1+np.abs(yr))))
which=sys.argv[1]
res={}
if which=='main':
    for meth in ('DC6 (est: Richardson)','DC6 (est: RK4-sub)','Radau','BDF','LSODA'):
        L=[]
        for tol in (1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10):
            try:
                if meth.startswith('DC6'):
                    r=dcpy.adaptive(prob,4,0.0,T,p,tol,est_mode=1 if 'Rich' in meth else 0,maxsteps=10**9)
                    if r['status']!=0: continue
                    L.append(dict(tol=tol,err=relerr(r['yend']),nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc']))
                else:
                    s=solve_ivp(f,[0,T],y0,method=meth,rtol=tol,atol=tol,jac=jac(prob,p))
                    if not s.success: continue
                    L.append(dict(tol=tol,err=relerr(s.y[:,-1]),nfe=int(s.nfev),njev=int(getattr(s,'njev',0) or 0),nsteps=len(s.t)-1))
            except Exception as e: print('fail',meth,tol,e)
        res[meth]=L; print(meth,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
    json.dump(res,open('../data/wp_oreg_main.json','w'))
else:
    meth,tol=which.split(':'); tol=float(tol); t0=time.time()
    s=solve_ivp(f,[0,T],y0,method=meth,rtol=tol,atol=tol)
    r=dict(meth=meth,tol=tol,err=relerr(s.y[:,-1]),nfe=int(s.nfev),nsteps=len(s.t)-1,time=time.time()-t0)
    print(r,flush=True); json.dump(r,open('../data/wp_oreg_%s_%g.json'%(meth,tol),'w'))
