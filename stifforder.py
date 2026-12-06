"""Exact (rational) local-error polynomials of RK_q, DC(q) on the Prothero-Robinson problem y'=z(y-phi)+phi', phi=s^i, step k=1, z=lambda k."""
from fractions import Fraction as Fr
import itertools, sys
class P:
    def __init__(s,c=None): s.c=list(c) if c else [Fr(0)]
    def __add__(s,o):
        n=max(len(s.c),len(o.c)); return P([(s.c[i] if i<len(s.c) else 0)+(o.c[i] if i<len(o.c) else 0) for i in range(n)])
    def __sub__(s,o): return s+o*Fr(-1)
    def __mul__(s,a): return P([x*a for x in s.c])      # scalar
    __rmul__=__mul__
    def z(s): return P([Fr(0)]+s.c)                        # multiply by z
    def trim(s):
        c=s.c[:]
        while len(c)>1 and c[-1]==0: c.pop()
        return c
    def iszero(s): return all(x==0 for x in s.c)
def const(a): return P([Fr(a)])
TAB={2:([[0,0],[Fr(1,2),0]],[0,1],[0,Fr(1,2)]),
     3:([[0,0,0],[Fr(1,2),0,0],[-1,2,0]],[Fr(1,6),Fr(2,3),Fr(1,6)],[0,Fr(1,2),1]),
     4:([[0]*4,[Fr(1,2),0,0,0],[0,Fr(1,2),0,0],[0,0,1,0]],[Fr(1,6),Fr(1,3),Fr(1,3),Fr(1,6)],[0,Fr(1,2),Fr(1,2),1]),
     6:([[0]*7,[Fr(1,3)]+[0]*6,[0,Fr(2,3)]+[0]*5,[Fr(1,12),Fr(1,3),Fr(-1,12),0,0,0,0],[Fr(-1,16),Fr(9,8),Fr(-3,16),Fr(-3,8),0,0,0],
         [0,Fr(9,8),Fr(-3,8),Fr(-3,4),Fr(1,2),0,0],[Fr(9,44),Fr(-9,11),Fr(63,44),Fr(18,11),0,Fr(-16,11),0]],
        [Fr(11,120),0,Fr(27,40),Fr(27,40),Fr(-4,15),Fr(-4,15),Fr(11,120)],[0,Fr(1,3),Fr(2,3),Fr(1,3),Fr(1,2),Fr(1,2),1])}
AL=[Fr(125,384)*x for x in (-3,-1,18,-18,1,3)]; GA=[Fr(25,768)*x for x in (145,-387,402,-238,93,-15)]
def make_f(i):
    def f(s,y):   # s Fraction
        if i==0: return (y-const(1)).z()
        return (y-const(s**i)).z()+const(i*s**(i-1) if i>=1 else 0)
    return f
def rk(q,f,t,y,h,k1=None):
    A,b,c=TAB[q]; K=[]
    for st in range(len(b)):
        if st==0 and k1 is not None: K.append(k1); continue
        Y=y
        for j in range(st):
            if A[st][j]!=0: Y=Y+K[j]*(h*A[st][j])
        K.append(f(t+c[st]*h,Y))
    out=y
    for st in range(len(b)): out=out+K[st]*(h*b[st])
    return out
def dc(q,f,y,k=Fr(1)):
    h=k/5; f0=f(Fr(0),y); w=[y]
    for j in range(5): w.append(rk(q,f,j*h,w[j],h,f0 if j==0 else None))
    a=const(0); b=const(0)
    for j in range(6): a=a+w[j]*AL[j]; b=b+w[j]*GA[j]
    return y+a+f(k/2,y+f0*(k/2)+b)*k
def local_err(method,q,i):
    f=make_f(i); y0=const(1) if i==0 else const(0)
    if method=='RK': y1=rk(q,f,Fr(0),y0,Fr(1))
    else: y1=dc(q,f,y0)
    return y1-const(1)
if __name__=='__main__':
    for meth,q in (('RK',4),('RK',6),('DC',2),('DC',3),('DC',4)):
        print(meth,q)
        for i in range(0,9):
            e=local_err(meth,q,i); c=e.trim()
            if len(c)==1 and c[0]==0: print('  i=%d: E_i(z)=0'%i); continue
            low=next(j for j,x in enumerate(c) if x!=0)
            print('  i=%d: nonzero; lowest power z^%d coeff %s ; value at z=-1: %.3e, z=-5: %.3e'%(i,low,c[low],float(sum(x*Fr(-1)**j for j,x in enumerate(c))),float(sum(x*Fr(-5)**j for j,x in enumerate(c)))))
