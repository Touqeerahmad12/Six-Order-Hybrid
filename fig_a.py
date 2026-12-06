from figstyle import *
from fractions import Fraction
# ---------------- Fig 1: stability
def poly(name): return [float(Fraction(a,b)) for a,b in json.load(open(D+name))]
cdc,c4,c6=poly('R_dc6.json'),poly('R_rk4.json'),poly('R_rk6.json')
def R(c,z):
    out=np.zeros_like(z,dtype=complex)
    for a in reversed(c): out=out*z+a
    return out
cert=json.load(open(D+'stability_certified.json'))
fig,ax=plt.subplots(1,3,figsize=(7.0,2.25),gridspec_kw=dict(width_ratios=[1.25,1.05,0.8],wspace=0.38))
x=np.linspace(-6.6,0.8,900); y=np.linspace(-5.4,5.4,900); X,Y=np.meshgrid(x,y); Z=X+1j*Y
a=ax[0]; a.set_aspect('equal'); a.grid(False)
a.contourf(X,Y,np.abs(R(cdc,Z)),levels=[0,1],colors=[C['DC']],alpha=0.18)
for c,key,ls in ((cdc,'DC','-'),(c6,'RK6','-'),(c4,'RK4','-')):
    a.contour(X,Y,np.abs(R(c,Z)),levels=[1],colors=[C[key]],linewidths=1.0,linestyles=ls)
a.axhline(0,color='k',lw=0.4); a.axvline(0,color='k',lw=0.4)
a.plot([],[],color=C['DC'],label=r'DC6RK2/4 ($s=21$)'); a.plot([],[],color=C['RK6'],label=r'RK6 ($s=7$)'); a.plot([],[],color=C['RK4'],label=r'RK4 ($s=4$)')
a.set_xlabel(r'Re $z$'); a.set_ylabel(r'Im $z$'); a.set_xlim(-6.6,0.45); a.set_ylim(-5.4,5.4)
a.legend(loc='lower left',fontsize=6,handlelength=1.2,borderaxespad=0.1); lab(a,'(a)',0.0,1.02)
a.annotate(r'$\beta=%.3f$'%cert['DC6RK2/4']['beta'],xy=(-5.626,0),xytext=(-6.4,1.2),fontsize=6.3,arrowprops=dict(arrowstyle='-',lw=0.5))
# (b) |R(iy)|-1
b=ax[1]; yy=np.logspace(-2,np.log10(12),600)
for c,key,nm in ((cdc,'DC','DC6RK2/4'),(c6,'RK6','RK6'),(c4,'RK4','RK4')):
    s=np.abs(R(c,1j*yy))-1; b.plot(yy,s,color=C[key],label=nm)
b.set_xscale('log'); b.set_yscale('symlog',linthresh=1e-12,linscale=0.5); b.axhline(0,color='k',lw=0.5)
b.set_ylim(-1.2,1e2); b.set_yticks([-1,-1e-6,0,1e-6,1e-2,1e2]); b.set_yticklabels([r'$-1$',r'$-10^{-6}$','0',r'$10^{-6}$',r'$10^{-2}$',r'$10^{2}$'])
b.set_xlabel(r'$y$'); b.set_ylabel(r'$|R(iy)|-1$'); b.legend(loc='upper left',fontsize=6,borderaxespad=0.1); lab(b,'(b)',0.0,1.02)
b.axvline(2*np.sqrt(2),color=C['RK4'],lw=0.5,ls=':'); b.text(2*np.sqrt(2)*1.05,-0.9,r"$2\sqrt{2}$",fontsize=6,color=C['RK4'])
# (c) per-evaluation real-axis reach
c_=ax[2]; names=['RK4','RK6','DC6RK2/4']; beta=[cert['RK4']['beta'],cert['RK6 (Butcher)']['beta'],cert['DC6RK2/4']['beta']]; s_=[4,7,21]
cols=[C['RK4'],C['RK6'],C['DC']]; pos=np.arange(3); v=[b_/n for b_,n in zip(beta,s_)]
c_.bar(pos,v,0.55,color=cols)
for p,vv,bb,nn in zip(pos,v,beta,s_): c_.text(p,vv+0.015,'%.2f'%vv,ha='center',fontsize=6.3); c_.text(p,vv/2,r'$\frac{%.2f}{%d}$'%(bb,nn),ha='center',va='center',fontsize=6.5,color='white')
c_.set_xticks(pos); c_.set_xticklabels(names,fontsize=6.3); c_.set_ylim(0,0.86); c_.grid(False)
c_.set_ylabel(r'$\beta/s$ (reach per evaluation)'); lab(c_,'(c)',0.0,1.02)
save(fig,'fig_stability')
# ---------------- Fig 2: local errors
L=json.load(open(D+'local_error_hp.json')); fig,ax=plt.subplots(1,3,figsize=(7.0,2.2),sharey=False,gridspec_kw=dict(wspace=0.42))
ttl=['linear, $\\lambda=-3$','Prothero–Robinson, $\\lambda=-10$','stiff Bernoulli (scaled steps)']
for a,(nm,rows),t,l in zip(ax,L.items(),ttl,'abc'):
    k=np.array([r['k'] for r in rows])
    a.loglog(k,[r['true'] for r in rows],'o-',color=C['DC'],label=r'true error of $y_{n+1}$')
    a.loglog(k,[r['emb5'] for r in rows],'v-',color=C['DC0'],label=r'Richardson value $\hat y$')
    a.loglog(k,[r['est1'] for r in rows],'s--',color=C['BDF'],mfc='none',label=r'est1 $=\|y_{n+1}-\hat y\|$')
    a.loglog(k,[r['est0'] for r in rows],'^--',color=C['RK4'],mfc='none',label=r'est0 $=\|y_{n+1}-w_5\|$')
    i=3; slope_line(a,k[i],[r['true'] for r in rows][i]*0.12,7,k[-2],r'$k^7$'); slope_line(a,k[i],[r['est0'] for r in rows][i]*4,5,k[-2],r'$k^5$')
    a.set_title(t,fontsize=7.2); a.set_xlabel(r'step size $k$'); lab(a,'(%s)'%l,0.0,1.14)
ax[0].set_ylabel('single-step error'); ax[0].legend(loc='lower right',fontsize=5.8,borderaxespad=0.1)
save(fig,'fig_local')
# ---------------- Fig 3: ablation
f=json.load(open(D+'fixed.json')); A=f['ablation']; N=np.array(A['N']); k=2.0/N
fig,ax=plt.subplots(1,2,figsize=(7.0,2.35),gridspec_kw=dict(wspace=0.28))
a=ax[0]
for key,c,m,ls,nm in (('DC q=4 (full)',C['DC'],'o','-',r'DC6 ($q=4$)'),('DC q=3',C['DC0'],'s','-',r'DC5 ($q=3$)'),('DC q=2','#e87ba4','P','-',r'DC4 ($q=2$)'),('RK4',C['RK4'],'^','--','RK4'),('RK6',C['RK6'],'v','--','RK6')):
    e=np.maximum(np.array(A[key]),1e-17); a.loglog(k,e,marker=m,ls=ls,color=c,label=nm)
slope_line(a,k[2],A['DC q=4 (full)'][2]*0.2,6,k[-1],'6'); slope_line(a,k[3],A['DC q=3'][3]*0.2,5,k[-1],'5'); slope_line(a,k[2],A['DC q=2'][2]*0.2,4,k[-1],'4')
a.set_xlabel(r'step size $k$'); a.set_ylabel('max error on $[0,2]$'); a.legend(loc='lower right',ncol=1,fontsize=6); a.set_title('corrector order $q$',fontsize=7.5); lab(a,'(a)',0.0,1.12)
a=ax[1]
for key,c,m,ls,nm in (('DC q=4 (full)',C['DC'],'o','-','full: $a$ and $b$'),('q=4, only a',C['BDF6'],'s','--','only $a$ ($b=0$)'),('q=4, only b',C['RK4'],'^','--','only $b$ ($a=0$)'),('q=4, none (RK2 midpoint)',C['LSODA'],'v',':','none (midpoint)')):
    a.loglog(k,np.maximum(np.array(A[key]),1e-17),marker=m,ls=ls,color=c,label=nm)
slope_line(a,k[2],A['q=4, none (RK2 midpoint)'][2]*3,2,k[-1],'2')
a.set_xlabel(r'step size $k$'); a.legend(loc='lower right',fontsize=6); a.set_title('ablation of the two corrections',fontsize=7.5); lab(a,'(b)',0.0,1.12)
save(fig,'fig_ablation')
