import numpy as np, time, dcpy, sys
for (prob,p,T,name) in ((4,[100.0],200.0,'vdP mu=100 T=200'),(5,[],100.0,'Robertson T=100'),(6,[],360.0,'Oregonator T=360'),(2,[1000.0],20.0,'B5 alpha=1000 T=20')):
    for rtol in (1e-6,1e-9,1e-12):
        t=time.time(); r=dcpy.adaptive(prob,4,0.0,T,p,rtol,maxsteps=2*10**7)
        print(name,'DC adapt rtol=%g: yend='%rtol,r['yend'],'nfe',r['nfe'],'acc',r['nacc'],'rej',r['nrej'],'status',r['status'],'%.2fs'%(time.time()-t),flush=True)
