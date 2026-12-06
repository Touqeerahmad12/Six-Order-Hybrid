import numpy as np, json, time, sys
from scipy.integrate import solve_ivp
from pde import adaptive, fixed
from rkc import rkc_adaptive
from pde2d import *
which=sys.argv[1]
TOLS=(1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10)
if which=='fisher':
    M=64; f,jac,u0,exact,h=fisher2d(M,6.0); T=1.0; rho=12.08/h**2+6.0
else:
    M=64; f,jac,u0,h=bistable2d(M,0.01,50.0,0.3); T=0.5; rho=12.08*0.01/h**2+50*0.3
print(which,'dim',len(u0),'rho',rho,flush=True)
t0=time.time(); rm='Radau' if which=='fisher' else 'DOP853'
ref=solve_ivp(f,[0,T],u0,method=rm,rtol=1e-12 if which=='fisher' else 1e-13,atol=1e-12 if which=='fisher' else 1e-13,**(dict(jac=jac) if rm=='Radau' else {})); uref=ref.y[:,-1]
print(rm,'ref %.1fs nfev %d steps %d'%(time.time()-t0,ref.nfev,len(ref.t)-1),flush=True)
r=adaptive(f,u0,0.0,T,1e-12,1e-12,q=4,est_mode=1,save=False); chk=float(np.max(np.abs(r['yend']-uref))); print('DC6 1e-12 vs Radau ref',chk,'nfe',r['nfe'],flush=True)
out=dict(dim=len(u0),rho=rho,T=T,ref_check=chk)
if which=='fisher': out['spatial_floor']=float(np.max(np.abs(uref-exact(T))))
nrm=lambda u: float(np.max(np.abs(u-uref)))
wp={}
for lab,q in (('DC4 (q=2)',2),('DC5 (q=3)',3),('DC6 (q=4)',4)):
    L=[]
    for tol in TOLS:
        r=adaptive(f,u0,0.0,T,tol,tol,q=q,est_mode=1,save=False)
        if r is None: continue
        L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej']))
    wp[lab]=L; print(lab,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
L=[]
for tol in TOLS:
    r=rkc_adaptive(f,u0,0.0,T,tol,tol,rho,maxnfe=1500000)
    if r is None: print('RKC aborted',tol); continue
    L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej'],smean=float(np.mean(r['s']))))
wp['RKC']=L; print('RKC',[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
for meth in ('DOP853','RK45','Radau','BDF'):
    L=[]
    for tol in (TOLS if (which=='fisher' or meth in ('DOP853','RK45')) else (1e-4,1e-6,1e-8)):
        kw=dict(jac=jac) if meth in ('Radau','BDF') else {}
        t0=time.time(); s=solve_ivp(f,[0,T],u0,method=meth,rtol=tol,atol=tol,**kw)
        L.append(dict(tol=tol,err=nrm(s.y[:,-1]),nfe=int(s.nfev),nsteps=len(s.t)-1,njev=int(getattr(s,'njev',0) or 0),nlu=int(getattr(s,'nlu',0) or 0),time=time.time()-t0))
    wp[meth]=L; print(meth,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
out['wp']=wp
# trajectory snapshot for 3D figure (DC6 est1 tol 1e-8)
r=adaptive(f,u0,0.0,T,1e-8,1e-8,q=4,est_mode=1,save=True)
np.savez('../data/%s2d_traj.npz'%which,t=r['t'],k=r['k'],nacc=r['nacc'],nrej=r['nrej'],nfe=r['nfe'],uT=r['yend'],u0=u0,uref=uref,M=M)
json.dump(out,open('../data/%s2d.json'%which,'w'))
print('done')
