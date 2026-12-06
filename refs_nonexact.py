import numpy as np, json, time, dcpy
from scipy.integrate import solve_ivp
def jac(prob,p):
    if prob==4:
        mu=p[0]; return lambda t,y: np.array([[0,1],[-2*mu*y[0]*y[1]-1, mu*(1-y[0]**2)]])
    if prob==5:
        return lambda t,y: np.array([[-0.04,1e4*y[2],1e4*y[1]],[0.04,-1e4*y[2]-6e7*y[1],-1e4*y[1]],[0,6e7*y[1],0]])
    if prob==6:
        return lambda t,y: np.array([[77.27*(1-2*8.375e-6*y[0]-y[1]),77.27*(1-y[0]),0],[-y[1]/77.27,-(1+y[0])/77.27,1/77.27],[0.161,0,-0.161]])
CASES={'vdP':dict(prob=4,p=[100.0],T=200.0),'Robertson':dict(prob=5,p=[],T=100.0),'Oregonator':dict(prob=6,p=[],T=360.0)}
out={}
if __name__!="__main__": raise SystemExit
for name,C in CASES.items():
    prob,p,T=C['prob'],C['p'],C['T']; y0=dcpy.y0_of(prob,p); f=lambda t,y: dcpy.rhs(prob,t,y,p)
    r={}
    t0=time.time(); s=solve_ivp(f,[0,T],y0,method='Radau',rtol=1e-13,atol=1e-13,jac=jac(prob,p)); r['Radau1e-13']=s.y[:,-1].tolist(); print(name,'Radau',s.y[:,-1],s.nfev,'%.0fs'%(time.time()-t0),flush=True)
    a=dcpy.adaptive(prob,4,0.0,T,p,1e-13,est_mode=1,maxsteps=10**9); r['DC1e-13']=a['yend'].tolist(); print(name,'DC   ',a['yend'],a['nfe'],flush=True)
    if name!='Oregonator':
        t0=time.time(); s=solve_ivp(f,[0,T],y0,method='DOP853',rtol=1e-13,atol=1e-13); r['DOP853_1e-13']=s.y[:,-1].tolist(); print(name,'DOP853',s.y[:,-1],s.nfev,'%.0fs'%(time.time()-t0),flush=True)
    out[name]=r
json.dump(out,open('../data/refs_nonexact.json','w'),indent=1)
