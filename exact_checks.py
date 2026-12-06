"""Exact rational verification of the DC6RK2/4 building blocks (no CAS available)."""
from fractions import Fraction as Fr
from math import factorial
import json

cA = [Fr(125,384)*c for c in (-3,-1,18,-18,1,3)]
cB = [Fr(25,768)*c for c in (145,-387,402,-238,93,-15)]

def moment(c, j):           # sum_i c_i * i^j
    return sum(ci*Fr(i)**j for i,ci in enumerate(c))

print("A moments  sum c_i i^j, j=0..7:", [str(moment(cA,j)) for j in range(8)])
print("B moments  sum c_i i^j, j=0..7:", [str(moment(cB,j)) for j in range(8)])

# Functional T1[g] = g(t+k)-g(t)-k g'(t+k/2)-A[g] on monomials g=(s-t)^j, k=5h, h=1 (scaling: k=5)
k = Fr(5)
def T1(j):
    g  = lambda s: s**j
    dg = lambda s: j*s**(j-1) if j>0 else Fr(0)
    return g(k)-g(Fr(0))-k*dg(k/2)-sum(ci*Fr(i)**j for i,ci in enumerate(cA))
def T2(j):
    g  = lambda s: s**j
    dg = lambda s: j*s**(j-1) if j>0 else Fr(0)
    return g(k/2)-g(Fr(0))-(k/2)*dg(Fr(0))-sum(ci*Fr(i)**j for i,ci in enumerate(cB))
print("T1[(s-t)^j], j=0..8:", [str(T1(j)) for j in range(9)])
print("T2[(s-t)^j], j=0..8:", [str(T2(j)) for j in range(9)])

# polynomial helpers over Fractions (coefficient lists, index = power)
def padd(a,b):
    n=max(len(a),len(b)); return [(a[i] if i<len(a) else Fr(0))+(b[i] if i<len(b) else Fr(0)) for i in range(n)]
def pmul(a,b):
    r=[Fr(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): r[i+j]+=x*y
    return r
def pscale(a,c): return [c*x for x in a]
def ppow(a,n):
    r=[Fr(1)]
    for _ in range(n): r=pmul(r,a)
    return r
def trim(a):
    a=a[:]
    while len(a)>1 and a[-1]==0: a.pop()
    return a

# RK4 stability polynomial
q  = [Fr(1,factorial(j)) for j in range(5)]
qz5=[Fr(1,factorial(j))/Fr(5)**j for j in range(5)]   # q(z/5)
qp=[ppow(qz5,j) for j in range(6)]
r = [Fr(0)]
for coef,j in zip((-3,-1,18,-18,1,3),range(6)):
    r = padd(r, pscale(qp[j], Fr(125,384)*coef))
s = [Fr(0)]
for coef,j in zip((145,-387,402,-238,93,-15),range(6)):
    s = padd(s, pscale(qp[j], Fr(25,768)*coef))
R = padd(padd([Fr(1),Fr(1),Fr(1,2)], r), [Fr(0)]+s)
R = trim(R)
print("degree of R:", len(R)-1)
print("R coefficients minus 1/j! for j<=9:", [str(R[j]-Fr(1,factorial(j))) for j in range(10)])
C7 = R[7]-Fr(1,factorial(7)); print("C7 =", C7, float(C7))
json.dump([[x.numerator,x.denominator] for x in R], open('../data/R_dc6.json','w'))
json.dump([[x.numerator,x.denominator] for x in q], open('../data/R_rk4.json','w'))

# Butcher 7-stage order-6 tableau: check linear order conditions b^T A^j e = 1/(j+1)!
A=[[0]*7 for _ in range(7)]
def setrow(i,vals):
    for j,v in enumerate(vals): A[i][j]=Fr(v)
setrow(1,[Fr(1,3)])
setrow(2,[0,Fr(2,3)])
setrow(3,[Fr(1,12),Fr(1,3),Fr(-1,12)])
setrow(4,[Fr(-1,16),Fr(9,8),Fr(-3,16),Fr(-3,8)])
setrow(5,[0,Fr(9,8),Fr(-3,8),Fr(-3,4),Fr(1,2)])
setrow(6,[Fr(9,44),Fr(-9,11),Fr(63,44),Fr(18,11),0,Fr(-16,11)])
b=[Fr(11,120),0,Fr(27,40),Fr(27,40),Fr(-4,15),Fr(-4,15),Fr(11,120)]
b=[Fr(x) for x in b]
c=[sum(row) for row in A]; print("c =",[str(x) for x in c])
e=[Fr(1)]*7; v=e[:]
lin=[]
for j in range(8):
    lin.append(sum(bi*vi for bi,vi in zip(b,v)))
    v=[sum(A[i][l]*v[l] for l in range(7)) for i in range(7)]
print("b^T A^j e, j=0..7:", [str(x) for x in lin], " target 1/(j+1)!:",[str(Fr(1,factorial(j+1))) for j in range(8)])
R6=[Fr(1,factorial(j)) for j in range(7)]+[lin[6]]
json.dump([[x.numerator,x.denominator] for x in R6], open('../data/R_rk6.json','w'))
print("RK6 stability poly coeff7 =",str(lin[6]),float(lin[6]))
