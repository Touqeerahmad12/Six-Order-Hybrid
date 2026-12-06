import numpy as np, time, json, sys, dcpy
from scipy.integrate import solve_ivp
PROBS={ 'PR':    dict(prob=0,p=[-1000.0],T=2.0),
        'Bern':  dict(prob=1,p=[-0.1,-1000.0],T=10.0),
        'B5':    dict(prob=2,p=[1000.0],T=20.0),
        'Kaps':  dict(prob=3,p=[1e-4],T=1.0) }
def jac_fun(prob,p):
    def J(t,y):
        y=np.atleast_1d(y)
        if prob==0: return np.array([[p[0]]])
        if prob==1: return np.array([[p[0]+20*p[1]*y[0]**19]])
        if prob==2:
            M=np.zeros((6,6)); M[0,0]=-10;M[0,1]=p[0];M[1,0]=-p[0];M[1,1]=-10;M[2,2]=-4;M[3,3]=-1;M[4,4]=-.5;M[5,5]=-.1; return M
        if prob==3:
            e=p[0]; return np.array([[-(1/e+2),2*y[1]/e],[1.0,-1-2*y[1]]])
    return J
def exact(prob,p,t):
    t=np.atleast_1d(t)
    if prob==0: return (np.sin(t)+np.exp(p[0]*t))[None,:]
    if prob==1:
        a,b=p; v=(1+b/a)*np.exp(-19*a*t)-b/a; return (v**(-1/19))[None,:]
    if prob==2:
        al=p[0]; e=np.exp(-10*t); return np.array([e*(np.cos(al*t)+np.sin(al*t)),e*(np.cos(al*t)-np.sin(al*t)),np.exp(-4*t),np.exp(-t),np.exp(-.5*t),np.exp(-.1*t)])
    if prob==3: return np.array([np.exp(-2*t),np.exp(-t)])
def run_scipy(method,name,tol,use_jac=True):
    P=PROBS[name]; prob,p,T=P['prob'],P['p'],P['T']
    cnt=[0]; y0=dcpy.y0_of(prob,p)
    f=lambda t,y: dcpy.rhs(prob,t,y,p)
    kw={}
    if method in ('Radau','BDF','LSODA') and use_jac: kw['jac']=jac_fun(prob,p)
    t0=time.time()
    s=solve_ivp(f,[0,T],y0,method=method,rtol=tol,atol=tol,**kw)
    el=time.time()-t0
    if not s.success: return None
    err=np.max(np.abs(s.y-exact(prob,p,s.t)))
    return dict(err=float(err),nfe=int(s.nfev),njev=int(getattr(s,'njev',0) or 0),nsteps=len(s.t)-1,time=el)
def run_dc(name,tol,est_mode,q=4,**kw):
    P=PROBS[name]; t0=time.time()
    r=dcpy.adaptive(P['prob'],q,0.0,P['T'],P['p'],tol,est_mode=est_mode,maxsteps=10**8,**kw)
    if r['status']!=0: return None
    return dict(err=r['emax'],nfe=r['nfe'],nrej=r['nrej'],nsteps=r['nacc'],time=time.time()-t0)
if __name__=='__main__':
    tols=[1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-11,1e-12,1e-13]
    res={}
    for name in PROBS:
        res[name]={}
        for meth in ('DC6 (est: RK4-sub)','DC6 (est: Richardson)','DOP853','RK45','Radau','BDF','LSODA'):
            L=[]
            for tol in tols:
                try:
                    if meth.startswith('DC6 (est: RK4'): r=run_dc(name,tol,0)
                    elif meth.startswith('DC6 (est: Rich'): r=run_dc(name,tol,1)
                    else: r=run_scipy({'DOP853':'DOP853','RK45':'RK45','Radau':'Radau','BDF':'BDF','LSODA':'LSODA'}[meth],name,tol)
                except Exception as e: r=None
                if r: r['tol']=tol; L.append(r)
            res[name][meth]=L
            print(name,meth,[('%.0e'%r['tol'],'%.1e'%r['err'],r['nfe']) for r in L][::3],flush=True)
        json.dump(res,open('../data/wp_exact.json','w'))
