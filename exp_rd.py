"""Stiff bistable reaction-diffusion u_t = d u_xx + kap u(1-u)(u-a) on [0,1], periodic, even data (== Neumann on [0,1/2])."""
import numpy as np, json, time
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix, diags
from pde import *
d,kap,a,M,T=4e-3,100.0,0.3,256,3.0
h=1.0/M; x=h*np.arange(M)
u0=0.5+0.45*np.cos(4*np.pi*x)*np.cos(2*np.pi*x)   # even about 0 and 1/2 -> Neumann equivalence
def f(t,u): return d*d2_periodic(u,h)+kap*u*(1-u)*(u-a)
# dense periodic Jacobian of diffusion
D=np.zeros((M,M))
for o,wt in zip(range(-3,4),W6):
    for i in range(M): D[i,(i+o)%M]+=wt*d/h**2
Dsp=csr_matrix(D)
jac=lambda t,u: Dsp+diags(kap*(-3*u**2+2*(1+a)*u-a))
jacd=lambda t,u: D+np.diag(kap*(-3*u**2+2*(1+a)*u-a))
out={'params':dict(d=d,kap=kap,a=a,M=M,T=T)}
print('lambda_diff ~',d*6.04/h**2,'reaction max |f\'|',kap*max(abs(-3*u**2+2*(1+a)*u-a) for u in np.linspace(0,1,201)),flush=True)
t0=time.time()
sref=solve_ivp(f,[0,T],u0,method='Radau',jac=jac,rtol=1e-13,atol=1e-13)
uref=sref.y[:,-1]; print('Radau ref steps',len(sref.t)-1,'nfev',sref.nfev,'%.1fs'%(time.time()-t0),flush=True)
r=adaptive(f,u0,0.0,T,1e-13,1e-13,est_mode=1,save=False)
print('DC6 1e-13 vs Radau ref',np.max(np.abs(r['yend']-uref)),'nfe',r['nfe'],flush=True)
out['ref_check']=float(np.max(np.abs(r['yend']-uref)))
nrm=lambda u: float(np.max(np.abs(u-uref)))
# fixed-step
lam=d*6.04/h**2+kap*0.3
fx=[]
for N in (200,250,300,400,500,640,800,1000,1250,1600,2000,3000,4000):
    row=dict(N=N,k=T/N)
    for lab,meth,q in (('RK4','RK',4),('RK6','RK',6),('DC6','DC',4)):
        u,nfe,_=fixed(f,u0,0.0,T,N,meth,q=q); row[lab]=None if u is None else nrm(u); row[lab+'_nfe']=nfe
    fx.append(row); print('fixed',{k:(('%.2e'%v) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
out['fixed']=fx
wp={}
for lab,est in (('DC6 (est: Richardson)',1),('DC6 (est: RK4-sub)',0)):
    L=[]
    for tol in (1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11):
        r=adaptive(f,u0,0.0,T,tol,tol,est_mode=est,save=False)
        L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej']))
    wp[lab]=L; print(lab,[('%.0e'%x_['tol'],'%.1e'%x_['err'],x_['nfe']) for x_ in L],flush=True)
for meth in ('DOP853','RK45','Radau','BDF','LSODA'):
    L=[]
    for tol in (1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11):
        kw=(dict(jac=jacd) if meth=='LSODA' else dict(jac=jac)) if meth in ('Radau','BDF','LSODA') else {}
        s=solve_ivp(f,[0,T],u0,method=meth,rtol=tol,atol=tol,**kw)
        L.append(dict(tol=tol,err=nrm(s.y[:,-1]),nfe=int(s.nfev),nsteps=len(s.t)-1,njev=int(getattr(s,'njev',0) or 0)))
    wp[meth]=L; print(meth,[('%.0e'%x_['tol'],'%.1e'%x_['err'],x_['nfe']) for x_ in L],flush=True)
out['wp']=wp
r=adaptive(f,u0,0.0,T,1e-8,1e-8,est_mode=1,save=True)
np.savez('../data/rd_traj.npz',x=x,t=r['t'],y=r['y'],k=r['k'],nacc=r['nacc'],nrej=r['nrej'],nfe=r['nfe'],uref=uref)
print('traj steps',r['nacc'],'rej',r['nrej'],flush=True)
json.dump(out,open('../data/rd.json','w'))
