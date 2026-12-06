import numpy as np
def gbs_adaptive(f,y0,t0,T,rtol,atol,K=3,theta=0.9,gmin=0.2,gmax=5.0,maxsteps=10**6,maxnfe=10**7):
    nfe=[0]
    def F(t,y): nfe[0]+=1; return f(t,y)
    t=t0; y=y0.copy(); f0=F(t,y); acc=rej=0; lastrej=False
    sc=atol+rtol*np.abs(y); d0=np.max(np.abs(y)/sc); d1=np.max(np.abs(f0)/sc)
    H=1e-6 if (d0<1e-5 or d1<1e-5) else 0.01*d0/d1; expo=-1.0/(2*K-1)
    while t<T:
        if acc+rej>maxsteps or nfe[0]>maxnfe: return None
        if t+H>T: H=T-t
        if H<1e-14: return None
        Tm={}
        for j in range(K):
            n=2*(j+1); h=H/n; ym=y; yc=y+h*f0
            for m in range(1,n):
                yp=ym+2*h*F(t+m*h,yc); ym=yc; yc=yp
            Tm[(j,0)]=0.5*(yc+ym+h*F(t+H,yc))
            for l in range(1,j+1):
                r=n/(2*(j-l+1)); Tm[(j,l)]=Tm[(j,l-1)]+(Tm[(j,l-1)]-Tm[(j-1,l-1)])/(r*r-1)
        yn=Tm[(K-1,K-1)]; em=Tm[(K-1,K-2)]
        scl=atol+rtol*np.maximum(np.abs(y),np.abs(yn)); err=np.max(np.abs(yn-em)/scl)
        if not np.isfinite(err): err=1e300
        fac=gmax if err<=0 else min(gmax,max(gmin,theta*err**expo))
        if err<=1:
            t+=H; y=yn; f0=F(t,y); acc+=1
            if lastrej and fac>1: fac=1.0
            lastrej=False
        else:
            rej+=1; lastrej=True; fac=min(fac,1.0)
        H*=fac
    return dict(yend=y,nfe=nfe[0],nacc=acc,nrej=rej)
