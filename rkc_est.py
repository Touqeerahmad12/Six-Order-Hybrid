"""Spectral-radius estimate by a nonlinear power method (as used in RKC codes); its f-evaluations are counted."""
import numpy as np
class RhoEst:
    def __init__(self,f,n,safety=1.2,maxit=20,tol=0.02,seed=1):
        self.f=f; self.nfe=0; self.safety=safety; self.maxit=maxit; self.tol=tol
        self.v=np.random.RandomState(seed).randn(n); self.last=None
    def __call__(self,t,y):
        f=self.f; fy=f(t,y); self.nfe+=1
        v=self.v/np.linalg.norm(self.v); nv=np.linalg.norm(y)+1e-30; sig=1e-7*nv; rho_old=0.0
        for it in range(self.maxit):
            fv=f(t,y+sig*v); self.nfe+=1
            Jv=(fv-fy)/sig; rho=np.linalg.norm(Jv)   # |v|=1
            if rho==0: rho=1e-10; break
            v=Jv/rho
            if it>0 and abs(rho-rho_old)<=self.tol*rho: break
            rho_old=rho
        self.v=v; self.last=rho
        return self.safety*rho
