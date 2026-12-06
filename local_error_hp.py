"""High-precision (60 digits) single-step study: true local error of DC6RK2/4 versus the two embedded estimators."""
from decimal import Decimal as D, getcontext
import json, math
getcontext().prec=70
cA=[D(125)/D(384)*c for c in (-3,-1,18,-18,1,3)]
cB=[D(25)/D(768)*c for c in (145,-387,402,-238,93,-15)]
def rk4(f,t,y,h,k1=None):
    k1=f(t,y) if k1 is None else k1
    k2=f(t+h/2,y+h/2*k1); k3=f(t+h/2,y+h/2*k2); k4=f(t+h,y+h*k3)
    return y+h/6*(k1+2*k2+2*k3+k4)
def dc(f,t,y,k):
    h=k/5; w=[y]; f0=f(t,y)
    w.append(rk4(f,t,w[0],h,f0))
    for i in range(1,5): w.append(rk4(f,t+i*h,w[i],h))
    a=sum(c*x for c,x in zip(cA,w)); b=sum(c*x for c,x in zip(cB,w))
    ynew=y+a+k*f(t+k/2,y+k/2*f0+b)
    wb=rk4(f,t,y,k,f0)
    yhat=(D(625)*w[5]-wb)/D(624)
    return ynew,w[5],yhat
def problems():
    lam=D(-3)
    P={}
    P['linear (lambda=-3)']=dict(f=lambda t,y: lam*y, ex=lambda t0,y0,s: y0*(lam*(s-t0)).exp(), t0=D(0), y0=D(1))
    lamp=D(-10); g=lambda t:(-t).exp()
    P['Prothero-Robinson (lambda=-10)']=dict(f=lambda t,y: lamp*(y-g(t))-g(t), ex=lambda t0,y0,s: g(s)+(y0-g(t0))*(lamp*(s-t0)).exp(), t0=D('0.3'), y0=D('1.2'))
    a=D('-0.1'); b=D(-1000)
    def fb(t,y): return a*y+b*y**20
    def exb(t0,y0,s):
        v0=y0**(-19); v=(v0+b/a)*(-19*a*(s-t0)).exp()-b/a; return v**(D(-1)/D(19))
    P['Bernoulli (stiff)']=dict(f=fb, ex=exb, t0=D(0), y0=D('0.5'))
    return P
out={}
ks=[D(2)**(-j) for j in range(1,14)]
for name,P in problems().items():
    rows=[]
    for k in ks:
        # scale k for Bernoulli (very stiff): use smaller steps
        kk=k if 'Bernoulli' not in name else k/D(1000)
        yn,w5,yh=dc(P['f'],P['t0'],P['y0'],kk)
        z=P['ex'](P['t0'],P['y0'],P['t0']+kk)
        rows.append(dict(k=float(kk),true=float(abs(yn-z)),emb4=float(abs(w5-z)),emb5=float(abs(yh-z)),est0=float(abs(yn-w5)),est1=float(abs(yn-yh))))
    out[name]=rows
    # slopes (last 6 points)
    def slope(key):
        xs=[math.log(r['k']) for r in rows[-7:]]; ys=[math.log(r[key]) for r in rows[-7:]]
        n=len(xs); mx=sum(xs)/n; my=sum(ys)/n; return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
    print(name,{k:round(slope(k),2) for k in ('true','emb4','emb5','est0','est1')})
json.dump(out,open('../data/local_error_hp.json','w'),indent=1)
