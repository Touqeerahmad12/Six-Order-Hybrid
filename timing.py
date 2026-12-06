"""CPU-time benchmark: all solvers in Python/NumPy (SciPy for DOP853, RK45, Radau, BDF).
Records error, NFE, Jacobians, LU factorisations and wall-clock time per run."""
import sys, time, json
sys.path.insert(0, sys.argv[1])          # path to the manuscript code directory
import numpy as np
from scipy.integrate import solve_ivp
from pde import adaptive, d2_periodic, W6
from gbs_py import gbs_adaptive
from rkc import rkc_adaptive
from exp_fisher_defs import fisher
from pde2d import fisher2d, bistable2d
from pde3d import fisher3d
import scipy.sparse as sp

OUT = sys.argv[2]
which = sys.argv[3].split(',')
TOLS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11)


def timed(fun, reps):
    best = None; res = None
    for _ in range(reps):
        t0 = time.perf_counter(); res = fun(); el = time.perf_counter() - t0
        best = el if best is None else min(best, el)
        if el > 3.0: break
    return res, best


def mk_F1():
    f, jac, xi, ex, h = fisher(200, -8.0, 12.0)
    return dict(f=f, jac=lambda t, u: sp.csc_matrix(jac(t, u)), u0=ex(0.0)[3:-3], T=1.0, rho=6.04/h**2+6.0)
def mk_B1():
    d, kap, a, M, T = 4e-3, 100.0, 0.3, 256, 3.0
    h = 1.0/M; x = h*np.arange(M)
    u0 = 0.5+0.45*np.cos(4*np.pi*x)*np.cos(2*np.pi*x)
    f = lambda t, u: d*d2_periodic(u, h)+kap*u*(1-u)*(u-a)
    D = np.zeros((M, M))
    for o, wt in zip(range(-3, 4), W6):
        for i in range(M): D[i, (i+o) % M] += wt*d/h**2
    Dsp = sp.csc_matrix(D)
    jac = lambda t, u: (Dsp+sp.diags(kap*(-3*u**2+2*(1+a)*u-a))).tocsc()
    return dict(f=f, jac=jac, u0=u0, T=T, rho=d*6.04/h**2+kap*0.3)
def mk_F2():
    f, jac, u0, exact, h = fisher2d(64, 6.0)
    return dict(f=f, jac=jac, u0=u0, T=1.0, rho=2*6.04/h**2+6.0)
def mk_B2():
    f, jac, u0, h = bistable2d(64, 0.01, 50.0, 0.3)
    return dict(f=f, jac=jac, u0=u0, T=0.5, rho=0.01*2*6.04/h**2+50*0.3)
def mk_F3():
    f, u0, ex, h = fisher3d(48, 5.0)
    return dict(f=f, jac=None, u0=u0, T=1.0, rho=3*6.04/h**2+6.0)
def problems():
    return {n: globals()['mk_'+n]() for n in which}


res = {}
for name, P in problems().items():
    f, u0, T = P['f'], P['u0'], P['T']
    t0 = time.perf_counter()
    ref = solve_ivp(f, [0, T], u0, method='DOP853', rtol=1e-13, atol=1e-13).y[:, -1]
    print(name, 'reference done', round(time.perf_counter()-t0, 1), 's', flush=True)
    err = lambda u: float(np.max(np.abs(u-ref)))
    R = {}
    solvers = ['DC4', 'DC5', 'DC6', 'GBS6', 'RKC', 'DOP853', 'RK45']
    if P['jac'] is not None: solvers += ['Radau', 'BDF']
    for s in solvers:
        L = []
        for tol in TOLS:
            reps = 3
            if s.startswith('DC'):
                q = int(s[2])-2
                fun = lambda: adaptive(f, u0, 0.0, T, tol, tol, q=q, est_mode=1, save=False)
            elif s == 'GBS6':
                fun = lambda: gbs_adaptive(f, u0, 0.0, T, tol, tol, K=3)
            elif s == 'RKC':
                if tol < 1e-9: continue
                fun = lambda: rkc_adaptive(f, u0, 0.0, T, tol, tol, P['rho'], save=False, maxnfe=2*10**5)
            else:
                kw = dict(jac=P['jac']) if s in ('Radau', 'BDF') else {}
                fun = lambda: solve_ivp(f, [0, T], u0, method=s, rtol=tol, atol=tol, **kw)
            r, el = timed(fun, reps)
            if r is None: continue
            if not hasattr(r, 'success'):
                d = dict(err=err(r['yend']), nfe=int(r['nfe']), njev=0, nlu=0)
            else:
                if not r.success: continue
                d = dict(err=err(r.y[:, -1]), nfe=int(r.nfev), njev=int(r.njev), nlu=int(r.nlu))
            d.update(tol=tol, time=el); L.append(d)
        R[s] = L
        print(name, s, [('%.0e' % x['tol'], '%.1e' % x['err'], x['nfe'], x['njev'], x['nlu'], '%.3f' % x['time']) for x in L], flush=True)
        res[name] = R
        json.dump(res, open(OUT, 'w'), indent=1)
