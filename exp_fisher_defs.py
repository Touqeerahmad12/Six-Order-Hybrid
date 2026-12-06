import numpy as np, json, time, sys
from scipy.integrate import solve_ivp
from pde import *
def fisher(M,xa,xb):
    h=(xb-xa)/M; x=xa+h*np.arange(-2,M+3)
    ex=lambda t: (1+np.exp(x-5*t))**-2.0
    def f(t,u):
        e=ex(t); return d2_ghost(u,e[:3],e[-3:],h)+6*u*(1-u)
    xi=x[3:-3]; n=len(xi)
    D=np.zeros((n,n))
    for o,wt in zip(range(-3,4),W6):
        D+=wt/h**2*np.eye(n,k=o)
    jac=lambda t,u: D+np.diag(6*(1-2*u))
    return f,jac,xi,ex,h
