"""Vectorised integrators (NumPy) for method-of-lines systems + sixth-order finite differences."""
import numpy as np
CA=np.array([-3,-1,18,-18,1,3])*125/384; CB=np.array([145,-387,402,-238,93,-15])*25/768
TAB={2:(np.array([[0,0],[.5,0]]),np.array([0,1.]),np.array([0,.5])),
     3:(np.array([[0,0,0],[.5,0,0],[-1,2,0]]),np.array([1/6,2/3,1/6]),np.array([0,.5,1.])),
     4:(np.array([[0,0,0,0],[.5,0,0,0],[0,.5,0,0],[0,0,1,0]]),np.array([1/6,1/3,1/3,1/6]),np.array([0,.5,.5,1.])),
     6:(np.array([[0]*7,[1/3]+[0]*6,[0,2/3]+[0]*5,[1/12,1/3,-1/12,0,0,0,0],[-1/16,9/8,-3/16,-3/8,0,0,0],
                  [0,9/8,-3/8,-3/4,1/2,0,0],[9/44,-9/11,63/44,18/11,0,-16/11,0]],float),
          np.array([11/120,0,27/40,27/40,-4/15,-4/15,11/120]),np.array([0,1/3,2/3,1/3,1/2,1/2,1.]))}
class Counter:
    def __init__(s,f): s.f=f; s.n=0
    def __call__(s,t,y): s.n+=1; return s.f(t,y)
def rk_step(q,f,t,y,h,k1=None):
    A,b,c=TAB[q]; K=[]
    for s in range(len(b)):
        if s==0 and k1 is not None: K.append(k1); continue
        Y=y+h*sum(A[s,j]*K[j] for j in range(s)) if s>0 else y
        K.append(f(t+c[s]*h,Y))
    return y+h*sum(b[s]*K[s] for s in range(len(b)))
def dc_step(f,t,y,k,q=4,est_mode=None):
    h=k/5; f0=f(t,y); w=[y]
    for i in range(5): w.append(rk_step(q,f,t+i*h,w[i],h,f0 if i==0 else None))
    a=sum(CA[i]*w[i] for i in range(6)); b=sum(CB[i]*w[i] for i in range(6))
    yn=y+a+k*f(t+k/2,y+k/2*f0+b)
    emb=None
    if est_mode==0: emb=w[5]
    elif est_mode==1:
        wb=rk_step(q,f,t,y,k,f0); fac=5.0**q; emb=(fac*w[5]-wb)/(fac-1)
    return yn,emb
def fixed(f,y0,t0,T,N,method,q=4,save=0):
    """method: 'RK' (tableau q) or 'DC'. returns final y, nfe, (optionally saved list of (t,y))"""
    F=Counter(f); y=y0.copy(); k=(T-t0)/N; saved=[]
    every=max(1,N//save) if save else 0
    for n in range(N):
        t=t0+n*k
        y=rk_step(q,F,t,y,k) if method=='RK' else dc_step(F,t,y,k,q)[0]
        if not np.all(np.isfinite(y)) or np.max(np.abs(y))>1e50: return None,F.n,saved
        if save and ((n+1)%every==0 or n+1==N): saved.append((t0+(n+1)*k,y.copy()))
    return y,F.n,saved
def adaptive(f,y0,t0,T,rtol,atol,q=4,est_mode=1,theta=0.9,gmin=0.2,gmax=5.0,kinit=None,kmax=np.inf,save=True,maxsteps=10**7):
    F=Counter(f); y=y0.copy(); t=t0; acc=rej=0; lastrej=False
    expo=-1.0/(q+1+(1 if est_mode==1 else 0))
    if kinit is None:
        f0=F(t,y); sc=atol+rtol*np.abs(y); d0=np.max(np.abs(y)/sc); d1=np.max(np.abs(f0)/sc)
        k=1e-6 if (d0<1e-5 or d1<1e-5) else 0.01*d0/d1
    else: k=kinit
    k=min(k,kmax); ts=[t]; ys=[y.copy()]; ks=[]
    steps=0
    while t<T:
        steps+=1
        if steps>maxsteps: return None
        if t+k>T: k=T-t
        yn,emb=dc_step(F,t,y,k,q,est_mode)
        sc=atol+rtol*np.maximum(np.abs(y),np.abs(yn)); err=np.max(np.abs(yn-emb)/sc)
        if not np.isfinite(err): err=1e300
        fac=gmax if err<=0 else min(gmax,max(gmin,theta*err**expo))
        if err<=1:
            t+=k; y=yn; acc+=1; ks.append(k)
            if lastrej and fac>1: fac=1.0
            lastrej=False
            if save: ts.append(t); ys.append(y.copy())
            k=min(k*fac,kmax)
        else:
            rej+=1; lastrej=True; k*=min(fac,1.0)
        if k<1e-15: return None
    return dict(t=np.array(ts),y=np.array(ys),k=np.array(ks),nfe=F.n,nacc=acc,nrej=rej,yend=y)
# ---------------------------------------------------------------- sixth-order FD
W6=np.array([2,-27,270,-490,270,-27,2])/180.0   # second derivative, offsets -3..3
def d2_periodic(u,h):
    out=W6[3]*u
    for s,wt in zip((-3,-2,-1,1,2,3),(W6[0],W6[1],W6[2],W6[4],W6[5],W6[6])): out=out+wt*np.roll(u,-s)
    return out/h**2
def d2_ghost(uint,left,right,h):
    """uint: interior values u_1..u_{M-1}; left=(u_{-2},u_{-1},u_0), right=(u_M,u_{M+1},u_{M+2})"""
    ext=np.concatenate([left,uint,right]); n=len(uint); out=np.zeros(n)
    for o,wt in zip(range(-3,4),W6): out+=wt*ext[3+o:3+o+n]
    return out/h**2
