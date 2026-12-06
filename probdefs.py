import numpy as np, json, time, dcpy
from scipy.integrate import solve_ivp
def jac(prob,p):
    if prob==4:
        mu=p[0]; return lambda t,y: np.array([[0,1],[-2*mu*y[0]*y[1]-1, mu*(1-y[0]**2)]])
    if prob==5:
        return lambda t,y: np.array([[-0.04,1e4*y[2],1e4*y[1]],[0.04,-1e4*y[2]-6e7*y[1],-1e4*y[1]],[0,6e7*y[1],0]])
    if prob==6:
        return lambda t,y: np.array([[77.27*(1-2*8.375e-6*y[0]-y[1]),77.27*(1-y[0]),0],[-y[1]/77.27,-(1+y[0])/77.27,1/77.27],[0.161,0,-0.161]])
CASES={'vdP':dict(prob=4,p=[100.0],T=200.0),'Robertson':dict(prob=5,p=[],T=100.0),'Oregonator':dict(prob=6,p=[],T=360.0)}
