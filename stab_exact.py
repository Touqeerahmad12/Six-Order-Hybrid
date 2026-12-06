import numpy as np
from stab_explore import al,ga,beta
def Rex(z):
    q=np.exp(z/5.0); A=sum(al[j]*q**j for j in range(6)); B=sum(ga[j]*q**j for j in range(6))
    return 1+A+z*(1+z/2+B)
class F:  # wrap so beta() works: beta takes Q(z/5)->, so give Q=exp
    pass
print('beta exact sub-steps (Q=exp): %.6f'%beta(np.exp,400,800001))
z=np.array([-1.,-2.,-4.,-4.5,-4.6,-5.]); print(np.abs(Rex(z)))
import numpy as np
zz=-np.linspace(0,30,3001)[1:]; r=np.abs(Rex(zz)); print('max|R|', r.max(),'at',zz[r.argmax()])
# leading coefficient of E(z)-e^z
from mpmath import mp, mpf, exp, taylor
mp.dps=40
f=lambda z: 1+sum(mpf(al[j])*exp(j*z/5) for j in range(6))+z*(1+z/2+sum(mpf(ga[j])*exp(j*z/5) for j in range(6)))-exp(z)
print([mp.nstr(c,6) for c in taylor(f,0,9)])
