import numpy as np, json
from pde import *
from exp_fisher_defs import fisher
M=80; f,jac,xi,ex,h=fisher(M,-8.0,12.0); u0=ex(0.0)[3:-3]; T=1.0
uref,_,_=fixed(f,u0,0.0,T,40000,'DC'); uref2,_,_=fixed(f,u0,0.0,T,40000,'RK',q=6)
print('ref check',np.max(np.abs(uref-uref2)),'lambda',6.04/h**2,flush=True)
rows=[]
for N in (20,28,40,56,80,112,160,224,320,448,640,896,1280):
    row=dict(N=N,k=T/N)
    for lab,meth,q in (('RK4','RK',4),('RK6','RK',6),('DC6 q=4','DC',4),('DC5 q=3','DC',3),('DC4 q=2','DC',2)):
        u,nfe,_=fixed(f,u0,0.0,T,N,meth,q=q); row[lab]=None if u is None else float(np.max(np.abs(u-uref))); row[lab+'_nfe']=nfe
    rows.append(row); print({k:(('%.2e'%v) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
json.dump(dict(M=M,h=h,rows=rows),open('../data/pde_order.json','w'))
