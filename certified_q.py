import os, json, sys
os.chdir('/home/claude/work/src'); sys.path.insert(0,'/home/claude/work/src2')
src=open('sturm_stability.py').read().split("out={}")[0]
exec(src)
from stifforder import *
from stifforder2 import Rpoly
res={}
for q in (2,3,4):
    Rp=Rpoly('DC',q); Rc=Rp.trim()
    ra=real_axis(Rc)
    Q,m,ia=imag_axis(Rc)
    print('DC q=%d deg %d: beta in [%.9f, %.9f] (count %d/%d); imag: lead coeff of |R(iy)|^2-1: %s*y^%d, positive root of Q? %s'%(q,len(Rc)-1,float(ra[0]),float(ra[1]),ra[2],ra[3],str(Q[0]),2*m,'none' if ia is None else 'y*=%.6f'%math.sqrt(float(ia[0]))))
    res[q]=dict(beta=float(ra[0]),deg=len(Rc)-1,imag_lead=str(Q[0]),imag_pow=2*m,ystar=None if ia is None else math.sqrt(float(ia[0])))
    if q<4:
        print('   R-e^z first terms:',[str(Rc[j]-Fr(1,math.factorial(j))) for j in range(len(Rc)) if Rc[j]!=Fr(1,math.factorial(j))][:2])
json.dump(res,open('/home/claude/work/data/stability_q.json','w'),indent=1)
