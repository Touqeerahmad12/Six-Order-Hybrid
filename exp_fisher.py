import numpy as np, json, time, sys
from scipy.integrate import solve_ivp
from pde import *
def fisher(M,xa,xb):
    h=(xb-xa)/M; x=xa+h*np.arange(-2,M+3)
    ex=lambda t: (1+np.exp(x-5*t))**-2.0
    def f(t,u):
        e=ex(t); return d2_ghost(u,e[:3],e[-3:],h)+6*u*(1-u)
    xi=x[3:-3]; n=len(xi)
    D=np.zeros((n,n))
    for o,wt in zip(range(-3,4),W6):
        D+=wt/h**2*np.eye(n,k=o)
    jac=lambda t,u: D+np.diag(6*(1-2*u))
    return f,jac,xi,ex,h
out={}
# (a) spatial convergence (DC6 at fraction of stability limit, T=1, error vs exact)
sp=[]; prev=None
for M in (25,50,100,200,400,800):
    f,jac,xi,ex,h=fisher(M,-8.0,12.0); lam=6.04/h**2; N=int(np.ceil(1.0/(0.5*5.627/lam)))
    u,nfe,_=fixed(f,ex(0.0)[3:-3],0.0,1.0,N,'DC'); err=float(np.max(np.abs(u-ex(1.0)[3:-3])))
    sp.append(dict(M=M,h=h,N=N,err=err)); print('spatial',M,N,'%.3e'%err,flush=True)
out['spatial']=sp
# (b) fixed-step time convergence at M=200, T=1
M=200; f,jac,xi,ex,h=fisher(M,-8.0,12.0); u0=ex(0.0)[3:-3]; uex=ex(1.0)[3:-3]; T=1.0
lam=6.04/h**2; print('lambda',lam,'k_stab RK4 %.2e DC6 %.2e RK6 %.2e'%(2.7853/lam,5.6268/lam,2.8561/lam),flush=True)
t0=time.time(); uref,_,_=fixed(f,u0,0.0,T,20000,'DC'); uref2,_,_=fixed(f,u0,0.0,T,20000,'RK',q=6)
print('ref check DC vs RK6 at N=20000:',np.max(np.abs(uref-uref2)),'  semi-discrete vs exact',np.max(np.abs(uref-uex)),time.time()-t0,flush=True)
out['ref_check']=float(np.max(np.abs(uref-uref2))); out['spatial_floor']=float(np.max(np.abs(uref-uex)))
fx=[]
for N in (100,110,125,150,200,250,300,400,500,640,800,1000,1250,1600,2000,2500,3200,4000):
    row=dict(N=N,k=T/N)
    for lab,meth,q in (('RK4','RK',4),('RK6','RK',6),('DC6','DC',4)):
        u,nfe,_=fixed(f,u0,0.0,T,N,meth,q=q)
        row[lab]=None if u is None else float(np.max(np.abs(u-uref))); row[lab+'_nfe']=nfe
    fx.append(row); print('fixed',{k:(('%.2e'%v) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
out['fixed']=fx
# (c) adaptive work-precision vs semi-discrete reference
wp={}
def nrm(u): return float(np.max(np.abs(u-uref)))
for lab,est in (('DC6 (est: Richardson)',1),('DC6 (est: RK4-sub)',0)):
    L=[]
    for tol in (1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11):
        r=adaptive(f,u0,0.0,T,tol,tol,est_mode=est,save=False)
        L.append(dict(tol=tol,err=nrm(r['yend']),nfe=r['nfe'],nacc=r['nacc'],nrej=r['nrej']))
    wp[lab]=L; print(lab,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
for meth in ('DOP853','RK45','Radau','BDF'):
    L=[]
    for tol in (1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11):
        kw=dict(jac=jac) if meth in ('Radau','BDF') else {}
        s=solve_ivp(f,[0,T],u0,method=meth,rtol=tol,atol=tol,**kw)
        L.append(dict(tol=tol,err=nrm(s.y[:,-1]),nfe=int(s.nfev),nsteps=len(s.t)-1))
    wp[meth]=L; print(meth,[('%.0e'%x['tol'],'%.1e'%x['err'],x['nfe']) for x in L],flush=True)
out['wp']=wp
# (d) trajectory for 3D surfaces (tol 1e-8, est1), error vs exact
r=adaptive(f,u0,0.0,T,1e-8,1e-8,est_mode=1,save=True)
tg=np.linspace(0,T,81); ts=r['t']; ys=r['y']
U=np.array([np.interp(tg,ts,ys[:,j]) for j in range(ys.shape[1])]).T   # (linear interp only for display)
E=np.array([ys[np.searchsorted(ts,t)] if False else 0 for t in tg[:1]])
# exact nodes: evaluate error at accepted step points instead (no interpolation error)
Eacc=np.array([np.abs(ys[i]-ex(ts[i])[3:-3]) for i in range(len(ts))])
np.savez('../data/fisher_traj.npz',x=xi,t=ts,y=ys,k=r['k'],err_exact=Eacc,nacc=r['nacc'],nrej=r['nrej'],nfe=r['nfe'])
print('trajectory steps',r['nacc'],'rej',r['nrej'],'maxerr vs exact',Eacc.max(),flush=True)
json.dump(out,open('../data/fisher.json','w'))
