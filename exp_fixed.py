import numpy as np, json, time, dcpy
PROBS={'Bernoulli':dict(prob=1,p=[-0.1,-1000.0],T=10.0,Nlo=2e3,Nhi=2e6),
       'B5':dict(prob=2,p=[1000.0],T=20.0,Nlo=2e3,Nhi=2e6),
       'Kaps':dict(prob=3,p=[1e-4],T=1.0,Nlo=4e2,Nhi=2e6),
       'ProtheroRobinson':dict(prob=0,p=[-1000.0],T=2.0,Nlo=1e2,Nhi=1e6)}
res={}
for name,P in PROBS.items():
    Ns=sorted(set(int(round(x)) for x in np.logspace(np.log10(P['Nlo']),np.log10(P['Nhi']),23)))
    res[name]=dict(T=P['T'],N=Ns,k=[P['T']/n for n in Ns])
    for meth,(m,q) in {'RK4':(0,4),'RK6':(0,6),'DC6RK2/4':(1,4)}.items():
        E=[];F=[]
        for N in Ns:
            r=dcpy.fixed(P['prob'],m,q,0.0,P['T'],N,P['p'],errevery=max(1,N//4000))
            E.append(np.inf if r['blown'] or not np.isfinite(r['errmax']) or r['errmax']>1e8 else r['errmax']); F.append(r['nfe'])
        res[name][meth]=E; res[name][meth+'_nfe']=F
    E=[]
    for N in Ns:
        if N>5e5: E.append(None); continue
        r=dcpy.bdf6(P['prob'],0.0,P['T'],N,P['p'],errevery=max(1,N//4000))
        E.append(np.inf if r['blown'] or r['errmax']>1e8 else r['errmax'])
    res[name]['BDF6']=E
    print(name,'done',flush=True)
# ablation + corrector order on PR (lambda=-10, T=2), non-stiff regime
Ns=[20,40,80,160,320,640,1280]; abl={'N':Ns}
cfgs={'DC q=4 (full)':(1,4,1,1),'DC q=3':(1,3,1,1),'DC q=2':(1,2,1,1),'q=4, only a':(1,4,1,0),'q=4, only b':(1,4,0,1),'q=4, none (RK2 midpoint)':(1,4,0,0),'RK4':(0,4,1,1),'RK6':(0,6,1,1)}
for nm,(m,q,ua,ub) in cfgs.items():
    abl[nm]=[dcpy.fixed(0,m,q,0.0,2.0,N,[-10.0],use_a=ua,use_b=ub)['errmax'] for N in Ns]
res['ablation']=abl
json.dump(res,open('../data/fixed.json','w'))
print('saved')
