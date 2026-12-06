import numpy as np, math, json
from fractions import Fraction as Fr
from stifforder import *
from stifforder2 import Rpoly
def coef(meth,q): return [float(x) for x in Rpoly(meth,q).trim()]
def Rf(c,z): 
    r=np.zeros_like(z,dtype=complex)
    for a in reversed(c): r=r*z+a
    return r
res={}
for meth,q,name in (('RK',4,'RK4'),('RK',6,'RK6'),('DC',2,'DC4'),('DC',3,'DC5'),('DC',4,'DC6')):
    c=coef(meth,q)
    x=np.linspace(-14,0.5,2901); y=np.linspace(0,14,2801); X,Y=np.meshgrid(x,y); Z=X+1j*Y
    stab=np.abs(Rf(c,Z))<=1
    # connected region containing the negative real axis near origin: take flood fill from (-0.5,0)
    from scipy.ndimage import label
    lab,_=label(stab); i0=np.argmin(abs(y)); j0=np.argmin(abs(x+0.5)); reg=lab==lab[i0,j0]
    ymax=Y[reg].max(); xat=X[reg][np.argmax(Y[reg])]
    print(name,'max Im over connected stability region: %.3f at Re=%.2f'%(ymax,xat))
    res[name]=dict(maxim=float(ymax),re_at=float(xat))
    # first mismatches with exp
    diffs=[(j,Fr(Rpoly(meth,q).trim()[j])-Fr(1,math.factorial(j))) for j in range(len(Rpoly(meth,q).trim())) if Rpoly(meth,q).trim()[j]!=Fr(1,math.factorial(j))][:2]
    print('   first deviations from e^z:',[(j,str(d),'%.3e'%float(d)) for j,d in diffs])
json.dump(res,open('/home/claude/work/data/maxim.json','w'))
