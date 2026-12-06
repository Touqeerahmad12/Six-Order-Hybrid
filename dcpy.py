import ctypes as C, numpy as np, os
lib = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libdcode.so'))
dp = C.POINTER(C.c_double); lp = C.POINTER(C.c_long)
def _p(a): return a.ctypes.data_as(dp)
lib.integrate_fixed.argtypes=[C.c_int]*5+[C.c_double,C.c_double,C.c_long,dp,dp,dp,dp,dp,C.c_long,lp]
lib.integrate_fixed.restype=C.c_int
lib.integrate_adapt.argtypes=[C.c_int,C.c_int,C.c_double,C.c_double,dp,dp,C.c_double,C.c_double,C.c_double,C.c_double,C.c_double,C.c_double,C.c_double,C.c_long,dp,lp,lp,lp,dp,dp,dp,dp,C.c_long,C.c_long,C.c_int,C.c_int,C.c_int,dp]
lib.integrate_adapt.restype=C.c_int
lib.integrate_bdf6.argtypes=[C.c_int,C.c_double,C.c_double,C.c_long,dp,dp,dp,dp,C.c_long,lp,lp]
lib.integrate_bdf6.restype=C.c_int
lib.dc_step.argtypes=[C.c_int,C.c_int,C.c_double,dp,C.c_double,dp,C.c_int,C.c_int,dp,dp]
lib.rhs_export.argtypes=[C.c_int,C.c_double,dp,dp,dp]
lib.problem_y0.argtypes=[C.c_int,dp,dp]
lib.prob_dim.argtypes=[C.c_int]
lib.get_nfe.restype=C.c_long
lib.reset_nfe.restype=None

def dim(prob): return lib.prob_dim(prob)
def y0_of(prob,p):
    y0=np.zeros(dim(prob)); pp=np.asarray(p,float); lib.problem_y0(prob,_p(y0),_p(pp)); return y0

def fixed(prob,meth,q,t0,T,N,p,use_a=1,use_b=1,errevery=1,y0=None):
    """meth 0: RK_q, 1: DC(q). returns dict"""
    pp=np.asarray(p,float); y0=y0_of(prob,pp) if y0 is None else np.asarray(y0,float)
    yend=np.zeros(dim(prob)); em=C.c_double(); ef=C.c_double(); nfe=C.c_long()
    bl=lib.integrate_fixed(prob,meth,q,use_a,use_b,t0,T,N,_p(y0),_p(pp),_p(yend),C.byref(em),C.byref(ef),errevery,C.byref(nfe))
    return dict(yend=yend,errmax=em.value,errfinal=ef.value,nfe=nfe.value,blown=bool(bl))

def adaptive(prob,q,t0,T,p,rtol,atol=None,kinit=0.0,kmax=1e30,theta=0.9,gmin=0.2,gmax=5.0,maxsteps=10**8,hist=0,stride=1,use_a=1,use_b=1,est_mode=1,y0=None):
    pp=np.asarray(p,float); y0=y0_of(prob,pp) if y0 is None else np.asarray(y0,float)
    atol=rtol if atol is None else atol; d=dim(prob)
    yend=np.zeros(d); nfe=C.c_long(); na=C.c_long(); nr=C.c_long(); em=C.c_double()
    if hist>0:
        ht=np.zeros(hist); hk=np.zeros(hist); he=np.zeros(hist); hy=np.zeros(hist*d); pt,pk,pe,py=_p(ht),_p(hk),_p(he),_p(hy)
    else: pt=pk=pe=py=None
    st=lib.integrate_adapt(prob,q,t0,T,_p(y0),_p(pp),rtol,atol,kinit,kmax,theta,gmin,gmax,maxsteps,_p(yend),C.byref(nfe),C.byref(na),C.byref(nr),pt,pk,pe,py,hist,stride,use_a,use_b,est_mode,C.byref(em))
    out=dict(yend=yend,nfe=nfe.value,nacc=na.value,nrej=nr.value,status=st,emax=em.value)
    if hist>0:
        n=min(hist,(na.value+nr.value+stride-1)//stride); out.update(t=ht[:n],k=hk[:n],err=he[:n],y=hy[:n*d].reshape(n,d))
    return out

def bdf6(prob,t0,T,N,p,errevery=1):
    pp=np.asarray(p,float); yend=np.zeros(dim(prob)); em=C.c_double(); ef=C.c_double(); nfe=C.c_long(); nf=C.c_long(0)
    bl=lib.integrate_bdf6(prob,t0,T,N,_p(pp),_p(yend),C.byref(em),C.byref(ef),errevery,C.byref(nfe),C.byref(nf))
    return dict(yend=yend,errmax=em.value,errfinal=ef.value,nfe=nfe.value,blown=bool(bl),newton_fail=nf.value)

def dcstep(prob,q,t,y,k,p,use_a=1,use_b=1):
    pp=np.asarray(p,float); y=np.asarray(y,float); yn=np.zeros_like(y); w5=np.zeros_like(y)
    lib.reset_nfe(); lib.dc_step(prob,q,t,_p(y),k,_p(pp),use_a,use_b,_p(yn),_p(w5)); return yn,w5,lib.get_nfe()

def rhs(prob,t,y,p):
    pp=np.asarray(p,float); y=np.asarray(y,float); f=np.zeros_like(y); lib.rhs_export(prob,t,_p(y),_p(pp),_p(f)); return f

lib.dc_step_est.argtypes=[C.c_int,C.c_int,C.c_double,dp,C.c_double,dp,C.c_int,dp,dp]
def dcstep_est(prob,q,t,y,k,p,est_mode=1):
    pp=np.asarray(p,float); y=np.asarray(y,float); yn=np.zeros_like(y); em=np.zeros_like(y)
    lib.reset_nfe(); lib.dc_step_est(prob,q,t,_p(y),k,_p(pp),est_mode,_p(yn),_p(em)); return yn,em,lib.get_nfe()
