import numpy as np, dcpy
from fractions import Fraction
# 1. NFE per step
for q in (2,3,4):
    yn,w5,nfe=dcpy.dcstep(0,q,0.3,[1.0],0.01,[-10.0]); print('q=%d: f-evaluations per DC step = %d'%(q,nfe))
# 2. independent pure-python DC step (numpy, RK4 corrector)
def rk4(f,t,y,h):
    k1=f(t,y);k2=f(t+h/2,y+h/2*k1);k3=f(t+h/2,y+h/2*k2);k4=f(t+h,y+h*k3);return y+h/6*(k1+2*k2+2*k3+k4)
def dc_py(f,t,y,k):
    h=k/5; w=[y]
    for i in range(5): w.append(rk4(f,t+i*h,w[-1],h))
    a=125/384*(-3*w[0]-w[1]+18*w[2]-18*w[3]+w[4]+3*w[5])
    b=25/768*(145*w[0]-387*w[1]+402*w[2]-238*w[3]+93*w[4]-15*w[5])
    return y+a+k*f(t+k/2,y+k/2*f(t,y)+b), w[5]
for prob,p,y,t,k in ((0,[-10.0],[0.7],0.3,0.05),(1,[-0.1,-1000.0],[0.9],0.0,1e-4),(3,[1e-3],[0.8,0.9],0.2,1e-3),(5,[],[0.9,1e-5,0.1],1.0,1e-4)):
    f=lambda t_,y_: dcpy.rhs(prob,t_,y_,p)
    yc,w5c,_=dcpy.dcstep(prob,4,t,y,k,p); yp,w5p=dc_py(f,t,np.array(y,float),k)
    print('prob',prob,'max |C - python| =',np.max(abs(yc-yp)), np.max(abs(w5c-w5p)))
# 3. observed order on P-R (nonautonomous), lambda=-10, T=2
print('\nObserved orders (Prothero-Robinson, lambda=-10, T=2):')
def orders(meth,q,**kw):
    Ns=[20,40,80,160,320]; E=[]
    for N in Ns: E.append(dcpy.fixed(0,meth,q,0.0,2.0,N,[-10.0],**kw)['errmax'])
    return E,[np.log2(E[i]/E[i+1]) for i in range(len(E)-1)]
for name,(m,q,kw) in {'RK4':(0,4,{}),'RK6(Butcher)':(0,6,{}),'DC q=4':(1,4,{}),'DC q=3':(1,3,{}),'DC q=2':(1,2,{}),
                      'DC q=4 a only':(1,4,dict(use_b=0)),'DC q=4 b only':(1,4,dict(use_a=0)),'DC q=4 no corr':(1,4,dict(use_a=0,use_b=0))}.items():
    E,o=orders(m,q,**kw); print('%-16s'%name,' '.join('%.2e'%e for e in E),' orders:',' '.join('%.2f'%x for x in o))
