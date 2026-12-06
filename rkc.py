"""RKC (Sommeijer-Shampine-Verwer 1998), second-order damped Chebyshev method, with step-size control."""
import numpy as np
_cache={}
def coeffs(s,eps=2.0/13.0):
    key=(s,eps)
    if key in _cache: return _cache[key]
    w0=1.0+eps/s**2
    T=np.zeros(s+2); T1=np.zeros(s+2); T2=np.zeros(s+2)
    T[0]=1; T[1]=w0; T1[0]=0; T1[1]=1; T2[0]=0; T2[1]=0
    for j in range(2,s+1):
        T[j]=2*w0*T[j-1]-T[j-2]
        T1[j]=2*T[j-1]+2*w0*T1[j-1]-T1[j-2]
        T2[j]=4*T1[j-1]+2*w0*T2[j-1]-T2[j-2]
    w1=T1[s]/T2[s]
    b=np.zeros(s+1); b[2:]=T2[2:s+1]/T1[2:s+1]**2; b[0]=b[1]=b[2]
    a=1-b*T[:s+1]
    mu=np.zeros(s+1); nu=np.zeros(s+1); mut=np.zeros(s+1); gat=np.zeros(s+1)
    mut[1]=b[1]*w1
    for j in range(2,s+1):
        mu[j]=2*b[j]*w0/b[j-1]; nu[j]=-b[j]/b[j-2]; mut[j]=2*b[j]*w1/b[j-1]; gat[j]=-a[j-1]*mut[j]
    out=dict(mu=mu,nu=nu,mut=mut,gat=gat,w0=w0,w1=w1,b=b,a=a,T=T,beta=2/3*(s*s-1)*(1-2*eps/15))
    _cache[key]=out; return out
def rkc_step(f,t,y,h,s,F0,eps=2.0/13.0):
    c=coeffs(s,eps); mu,nu,mut,gat=c['mu'],c['nu'],c['mut'],c['gat']
    Y0=y; Y1=y+mut[1]*h*F0
    Ym2=Y0; Ym1=Y1
    cj1=0.0; # time nodes: c_j = c_{j-1}*mu + c_{j-2}*nu + mut + gat  (as in the paper)
    cprev2=0.0; cprev1=mut[1]
    for j in range(2,s+1):
        Fj=f(t+cprev1*h,Ym1)
        Y=(1-mu[j]-nu[j])*Y0+mu[j]*Ym1+nu[j]*Ym2+mut[j]*h*Fj+gat[j]*h*F0
        cj=(1-mu[j]-nu[j])*0.0+mu[j]*cprev1+nu[j]*cprev2+mut[j]+gat[j]
        Ym2,Ym1=Ym1,Y; cprev2,cprev1=cprev1,cj
    return Ym1
def rkc_adaptive(f,y0,t0,T,rtol,atol,rho,eps=2.0/13.0,smax=400,theta=0.8,gmin=0.1,gmax=5.0,save=False,maxnfe=4*10**6):
    """rho: float or callable(t,y) spectral-radius estimate (NOT counted)."""
    nfe=[0]
    def F(t,y): nfe[0]+=1; return f(t,y)
    t=t0; y=y0.copy(); acc=rej=0; lastrej=False
    f0=F(t,y); sc=atol+rtol*np.abs(y); d0=np.max(np.abs(y)/sc); d1=np.max(np.abs(f0)/sc)
    h=1e-6 if (d0<1e-5 or d1<1e-5) else 0.01*d0/d1
    ts=[t]; ys=[y.copy()]; hs=[]; ss=[]
    while t<T:
        r=rho(t,y) if callable(rho) else rho
        # step size limited by smax stability
        hmax=(2/3*(smax**2-1)*(1-2*eps/15))/r
        h=min(h,hmax,T-t)
        s=2
        while s<smax and coeffs(s,eps)['beta']<h*r*1.0: s+=1
        yn=rkc_step(F,t,y,h,s,f0,eps)
        fn=F(t+h,yn)
        err_vec=(12*(y-yn)+6*h*(f0+fn))/15.0
        scl=atol+rtol*np.maximum(np.abs(y),np.abs(yn)); err=np.max(np.abs(err_vec)/scl)
        if not np.isfinite(err): err=1e300
        fac=gmax if err<=0 else min(gmax,max(gmin,theta*err**(-1.0/3.0)))
        if err<=1:
            t+=h; y=yn; f0=fn; acc+=1; hs.append(h); ss.append(s)
            if lastrej and fac>1: fac=1.0
            lastrej=False
            if save: ts.append(t); ys.append(y.copy())
        else:
            rej+=1; lastrej=True; fac=min(fac,1.0)
        h*=fac
        if h<1e-14 or nfe[0]>maxnfe: return None
    return dict(yend=y,nfe=nfe[0],nacc=acc,nrej=rej,t=np.array(ts),y=np.array(ys),h=np.array(hs),s=np.array(ss))
