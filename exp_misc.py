import numpy as np, json, time, dcpy, wp_harness as W
from scipy.integrate import solve_ivp
out={}
# ---------- D2: stiffness sensitivity (Prothero-Robinson, T=2, tol=1e-8)
lams=[-1e1,-1e2,-1e3,-1e4,-1e5]; S={'lam':lams}
for meth in ('DC6 est-Rich','DC6 est-RK4','DOP853','RK45','Radau','BDF'):
    L=[]
    for lam in lams:
        P=dict(prob=0,p=[lam],T=2.0)
        if meth.startswith('DC6'):
            r=dcpy.adaptive(0,4,0.0,2.0,[lam],1e-8,est_mode=1 if 'Rich' in meth else 0,maxsteps=10**9); L.append(dict(nfe=r['nfe'],err=r['emax'],rej=r['nrej']))
        else:
            W.PROBS['_tmp']=P; r=W.run_scipy(meth,'_tmp',1e-8); L.append(dict(nfe=r['nfe'],err=r['err'],njev=r.get('njev',0)) if r else None)
    S[meth]=L; print('stiffness',meth,[x['nfe'] if x else None for x in L],flush=True)
out['stiffness']=S
# ---------- D3: controller sensitivity (est-Richardson, tol 1e-8)
ref=json.load(open('../data/refs_nonexact.json'))
yref=np.array(ref['vdP']['DC1e-13'])
C={'theta':[0.7,0.8,0.9,0.95],'gmax':[2.0,5.0,10.0]}
for nm,(prob,p,T,yr) in {'PR(-1e3)':(0,[-1e3],2.0,None),'vdP(100)':(4,[100.0],200.0,yref)}.items():
    G={}
    for th in C['theta']:
        for gm in C['gmax']:
            r=dcpy.adaptive(prob,4,0.0,T,p,1e-8,est_mode=1,theta=th,gmax=gm,maxsteps=10**9)
            e=r['emax'] if yr is None else float(np.max(np.abs(r['yend']-yr)/(1+np.abs(yr))))
            G['%.2f|%g'%(th,gm)]=dict(nfe=r['nfe'],rej=r['nrej'],acc=r['nacc'],err=e)
    C[nm]=G
out['controller']=C; print('controller done',flush=True)
# ---------- H: harmonic oscillator (imaginary axis): amplitude growth vs |R(iy)|^N
Rdc=[__import__('fractions').Fraction(n,d) for n,d in json.load(open('../data/R_dc6.json'))]
Rrk4=[__import__('fractions').Fraction(n,d) for n,d in json.load(open('../data/R_rk4.json'))]
Rrk6=[__import__('fractions').Fraction(n,d) for n,d in json.load(open('../data/R_rk6.json'))]
def absR(R,y): z=1j*y; return abs(sum(float(c)*z**j for j,c in enumerate(R)))
Hs=[]
for k in (0.25,0.5,1.0,1.5,2.0):
    N=int(round(4000/k)); row=dict(k=k,N=N)
    for nm,(m,q,R) in {'DC6':(1,4,Rdc),'RK4':(0,4,Rrk4),'RK6':(0,6,Rrk6)}.items():
        r=dcpy.fixed(7,m,q,0.0,N*k,N,[],errevery=10**9)
        amp=float(np.hypot(*r['yend'])) if not r['blown'] else float('inf')
        row[nm]=dict(amp=amp,pred=absR(R,k)**N,absR=absR(R,k))
    Hs.append(row); print('harm k=%.2f'%k,{n:(round(row[n]['amp'],6),round(row[n]['pred'],6)) for n in ('DC6','RK4','RK6')},flush=True)
out['harmonic']=Hs
json.dump(out,open('../data/misc.json','w'))
