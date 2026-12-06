import numpy as np
from pde import W6
import scipy.sparse as sp
def fisher2d(M,a):
    """u_t = lap u + 6u(1-u) on [-a,a]^2, exact plane wave u=(1+exp((x+y)/sqrt2-5t))^-2, Dirichlet data from exact solution.
    unknowns: interior (M-1)x(M-1) nodes, flattened C-order."""
    h=2*a/M; xs=-a+h*np.arange(-2,M+3); X,Y=np.meshgrid(xs,xs,indexing='ij'); xi=(X+Y)/np.sqrt(2)
    n=M-1
    mask=np.ones((M+5,M+5),bool); mask[3:M+2,3:M+2]=False   # ring that is known
    ring_idx=np.where(mask)
    xi_ring=xi[ring_idx]
    def exact_full(t): return (1+np.exp(xi-5*t))**-2.0
    E=np.zeros((M+5,M+5))
    def f(t,u):
        E[ring_idx]=(1+np.exp(xi_ring-5*t))**-2.0
        U=u.reshape(n,n); E[3:M+2,3:M+2]=U
        L=np.zeros((n,n))
        for o in range(-3,4):
            wt=W6[o+3]
            L+=wt*E[3+o:3+o+n,3:M+2]; L+=wt*E[3:M+2,3+o:3+o+n]
        return (L/h**2+6*U*(1-U)).ravel()
    D1=sp.diags([W6[o+3]/h**2*np.ones(n-abs(o)) for o in range(-3,4)],list(range(-3,4)),format='csr')
    I=sp.identity(n,format='csr'); LAP=(sp.kron(D1,I)+sp.kron(I,D1)).tocsc()
    jac=lambda t,u: (LAP+sp.diags(6*(1-2*u),format='csc')).tocsc()
    u0=exact_full(0.0)[3:M+2,3:M+2].ravel()
    exact=lambda t: exact_full(t)[3:M+2,3:M+2].ravel()
    return f,jac,u0,exact,h
def bistable2d(M,d,kap,a):
    """periodic [0,1]^2, u_t = d lap u + kap u(1-u)(u-a)."""
    h=1.0/M; xs=h*np.arange(M); X,Y=np.meshgrid(xs,xs,indexing='ij')
    u0=(0.5+0.3*np.sin(2*np.pi*X)*np.sin(2*np.pi*Y)+0.2*np.cos(4*np.pi*X+2*np.pi*Y)).ravel()
    offs=(-3,-2,-1,1,2,3)
    def f(t,u):
        U=u.reshape(M,M); L=2*W6[3]*U
        for o in offs:
            wt=W6[o+3]; L=L+wt*np.roll(U,-o,axis=0)+wt*np.roll(U,-o,axis=1)
        return (d*L/h**2+kap*U*(1-U)*(U-a)).ravel()
    # sparse periodic Jacobian
    def circ(M):
        rows=[];cols=[];vals=[]
        for i in range(M):
            for o in range(-3,4): rows.append(i); cols.append((i+o)%M); vals.append(W6[o+3])
        return sp.csr_matrix((vals,(rows,cols)),shape=(M,M))
    C=circ(M); I=sp.identity(M,format='csr'); LAP=((sp.kron(C,I)+sp.kron(I,C))*d/h**2).tocsc()
    jac=lambda t,u: (LAP+sp.diags(kap*(-3*u**2+2*(1+a)*u-a),format='csc')).tocsc()
    return f,jac,u0,h
if __name__=='__main__':
    # sanity: spatial convergence of 2D Fisher RHS: compare f(exact) with exact time derivative
    for M in (16,32,64):
        f,jac,u0,exact,h=fisher2d(M,6.0)
        t=0.3; dt=1e-5; ut=(exact(t+dt)-exact(t-dt))/(2*dt)
        print(M,'rhs residual',np.max(np.abs(f(t,exact(t))-ut)))
    f,jac,u0,exact,h=fisher2d(32,6.0)
    # jacobian check
    u=exact(0.2)+0.01*np.random.rand(len(u0)); v=np.random.rand(len(u0)); eps=1e-7
    print('jac check',np.max(np.abs((f(0.2,u+eps*v)-f(0.2,u-eps*v))/(2*eps)-jac(0.2,u)@v)))
    f,jac,u0,h=bistable2d(32,0.01,50.0,0.3)
    u=u0+0.01*np.random.rand(len(u0)); v=np.random.rand(len(u0))
    print('jac check bist',np.max(np.abs((f(0,u+eps*v)-f(0,u-eps*v))/(2*eps)-jac(0,u)@v)))
    # eigen estimate: power iteration on Jacobian
    A=jac(0,u0); import scipy.sparse.linalg as sl
    print('rho bist',abs(sl.eigs(A,k=1,which='LM',return_eigenvectors=False)[0]))
