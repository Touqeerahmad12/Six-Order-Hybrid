import sys; sys.path.insert(0,'/home/claude/work/src'); sys.path.insert(0,'/home/claude/work/src2')
from figstyle import *
import dcpy
from stab_explore import rkc2, beta, Q
from stifforder import local_err
from stifforder2 import Rpoly, evf
C2=dict(DC6='#2a78d6',DC5='#6250d6',DC4='#1ba39c',RKC='#9a6a00',GBS6='#7a3db8',DOP853='#eb6834',RK45='#e34948',Radau='#008300',BDF='#d55181',RK4='#eb6834',RK6='#e34948')
MK2=dict(DC6='o',DC5='s',DC4='D',RKC='*',GBS6='X',DOP853='^',RK45='v',Radau='D',BDF='P')
LS2=dict(DC6='-',DC5='-',DC4='-',RKC='-',GBS6='-',DOP853='-',RK45='--',Radau='-',BDF='--')
D_='/home/claude/work/data/'
# ============ fig_family: (a) stability vs cost, (b) stiff-limit constant, (c) q-family work-precision on B5
fig,ax=plt.subplots(1,3,figsize=(7.0,2.45),gridspec_kw=dict(wspace=0.40))
a=ax[0]
ss=[2,3,4,5,6,8,10,15,20,30]; bb=[beta(rkc2(s)) for s in ss]; cost=[5*s+1 for s in ss]
a.semilogx(cost,bb,'-s',color=C2['RKC'],ms=2.6,label='Chebyshev (RKC2) sub-steps')
for q,b_,c_ in ((2,3.7075,11),(3,5.2337,16),(4,5.6268,21)): a.plot([c_],[b_],'o',color=C2['DC%d'%(q+2 if q<4 else 6)],ms=4.2,label='DC%d ($q=%d$)'%(q+2 if q<4 else 6,q) if True else None)
a.axhline(6.358,color='#555',ls=':',lw=0.8); a.text(150,6.42,'exact sub-steps: 6.36',fontsize=6,color='#444',ha='right',va='bottom')
a.set_xlabel(r'evaluations per step $s$'); a.set_ylabel(r'real stability limit $\beta$'); a.set_ylim(3.3,6.9); a.legend(fontsize=5.6,loc='lower right',borderaxespad=0.1); lab(a,'(a)',0.0,1.13)
# (b) stiff-limit constant on Prothero-Robinson: error/k^2 at z=-beta/2
a=ax[1]; T=2.0; Ns=np.array([100,200,400,800,1600,3200])
for key,meth,q,mm,beta_ in (('RK4','RK',4,0,2.785293563),('RK6','RK',6,0,2.856108978),('DC6','DC',4,1,5.626756053)):
    z=-beta_/2; ks=T/Ns; er=[dcpy.fixed(0,mm,q,0.0,T,int(N),[z/(T/N)])['errfinal'] for N in Ns]
    a.loglog(ks,er,marker=MK2.get(key,'o'),color=C2[key],ms=2.8,label={'RK4':'RK4','RK6':'RK6 (Butcher)','DC6':'DC6'}[key])
    E2=local_err(meth,q,2); R=Rpoly(meth,q); pred=abs(evf(E2,z))/(2*abs(1-evf(R,z)))*abs(np.sin(T))
    a.loglog(ks,pred*ks**2,':',color=C2[key],lw=0.8)
slope_line(a,1e-3,3e-9,2,6e-3,'slope 2')
a.set_xlabel('step size $k$ (with $\\lambda k=-\\beta/2$ fixed)'); a.set_ylabel('error at $T=2$'); a.legend(fontsize=5.8,loc='lower right'); lab(a,'(b)',0.0,1.13)
# (c) q-family on B5
Q_=json.load(open(D_+'qfam.json')); a=ax[2]
for key,lb in (('DC4','DC4 ($q=2$)'),('DC5','DC5 ($q=3$)'),('DC6','DC6 ($q=4$)')):
    L=Q_['B5'][key]; a.loglog([r['nfe'] for r in L],[r['err'] for r in L],marker=MK2[key],color=C2[key],ms=2.6,label=lb)
a.set_xlabel('function evaluations'); a.set_ylabel('max error'); a.legend(fontsize=5.8,loc='upper right'); lab(a,'(c)',0.0,1.13); a.text(0.04,0.04,'B5-type problem',transform=a.transAxes,fontsize=6,color='#555')
save(fig,'fig_family')
# ============ fig_pde_wp: 4 panels
F1=json.load(open(D_+'fisher.json'))['wp']; R1=json.load(open(D_+'rd.json'))['wp']; N1=json.load(open(D_+'newpde.json'))
F2=json.load(open(D_+'fisher2d.json'))['wp']; B2=json.load(open(D_+'bistable2d.json'))['wp']
def get(d1,d2,key):
    m={'DC6':('DC6 (q=4)',d2),'DC5':('DC5 (q=3)',d2),'DC4':('DC4 (q=2)',d2),'RKC':('RKC',d2),'GBS6':('GBS6',d2),'DOP853':('DOP853',d1),'RK45':('RK45',d1),'Radau':('Radau',d1),'BDF':('BDF',d1)}
    k,src=m[key]; return src.get(k)
fig,axs=plt.subplots(2,2,figsize=(7.0,4.7),gridspec_kw=dict(wspace=0.28,hspace=0.42))
cases=[('Fisher 1-D ($M=200$)',F1,N1['fisher']),('bistable 1-D ($M=256$)',R1,N1['bistable']),('Fisher 2-D ($64\\times64$)',F2,F2),('bistable 2-D ($64\\times64$)',B2,B2)]
order=['DC6','DC5','DC4','GBS6','RKC','DOP853','RK45','Radau','BDF']
for a,(ttl,d1,d2),l in zip(axs.ravel(),cases,'abcd'):
    for key in order:
        L=get(d1,d2,key)
        if not L: continue
        L=[r for r in L if r['err']>0]
        a.loglog([r['nfe'] for r in L],[r['err'] for r in L],marker=MK2[key],ls=LS2[key],color=C2[key],ms=2.6 if key!='RKC' else 4,label=key if key not in('DC6','DC5','DC4') else {'DC6':'DC6 ($q$=4)','DC5':'DC5 ($q$=3)','DC4':'DC4 ($q$=2)'}[key])
    a.set_title(ttl,fontsize=7.4); a.set_xlabel('function evaluations'); a.set_ylabel('max error'); lab(a,'(%s)'%l,0.0,1.17)
    a.set_ylim(1e-13,1e-1)
h,l_=axs[0,0].get_legend_handles_labels()
fig.legend(h,l_,loc='lower center',ncol=9,fontsize=6.4,bbox_to_anchor=(0.5,-0.03),columnspacing=1.0,handlelength=1.8)
save(fig,'fig_pde_wp')
# ============ fig_2d : 3-D surfaces
sys.path.insert(0,'/home/claude/work/src2')
from pde2d import fisher2d
Ft=np.load(D_+'fisher2d_traj.npz'); Bt=np.load(D_+'bistable2d_traj.npz')
M=int(Ft['M']); f,jac,u0,exact,h=fisher2d(M,6.0); n=M-1; x=-6+h*np.arange(1,M)
U=Ft['uT'].reshape(n,n); E=np.abs(Ft['uT']-exact(1.0)).reshape(n,n)
Xg,Yg=np.meshgrid(x,x,indexing='ij')
fig=plt.figure(figsize=(7.0,2.5))
a=fig.add_axes([0.0,0.02,0.31,0.90],projection='3d'); a.plot_surface(Xg,Yg,U,cmap='Blues',rstride=1,cstride=1,linewidth=0,rasterized=True)
a.set_xlabel('$x$',labelpad=-6); a.set_ylabel('$y$',labelpad=-6); a.set_zlabel('$u$',labelpad=-6); a.view_init(28,-58); a.tick_params(labelsize=6,pad=-4); a.set_title('(a) Fisher 2-D, $t=1$',fontsize=7.4,y=0.99)
b=fig.add_axes([0.335,0.02,0.31,0.90],projection='3d'); b.plot_surface(Xg,Yg,E*1e7,cmap='Oranges',rstride=1,cstride=1,linewidth=0,rasterized=True)
b.set_xlabel('$x$',labelpad=-6); b.set_ylabel('$y$',labelpad=-6); b.view_init(28,-58); b.tick_params(labelsize=6,pad=-4); b.set_title(r'(b) error vs exact solution ($\times10^{-7}$)',fontsize=7.4,y=0.99)
Mb=int(Bt['M']); xb=np.arange(Mb)/Mb; Xb,Yb=np.meshgrid(xb,xb,indexing='ij'); Ub=Bt['uT'].reshape(Mb,Mb)
c=fig.add_axes([0.675,0.02,0.31,0.90],projection='3d'); c.plot_surface(Xb,Yb,Ub,cmap='Blues',rstride=1,cstride=1,linewidth=0,rasterized=True)
c.set_xlabel('$x$',labelpad=-6); c.set_ylabel('$y$',labelpad=-6); c.set_zlabel('$u$',labelpad=-6); c.view_init(28,-58); c.tick_params(labelsize=6,pad=-4); c.set_title('(c) bistable 2-D, $t=0.5$',fontsize=7.4,y=0.99)
print('2D Fisher error vs exact max',E.max(),' vs semi-discrete ref',np.max(np.abs(Ft['uT']-Ft['uref'])))
save(fig,'fig_2d')
