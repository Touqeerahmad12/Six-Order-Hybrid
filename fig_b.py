from figstyle import *
f=json.load(open(D+'fixed.json'))
beta=dict(RK4=2.785293563,RK6=2.856108978,DC=5.626756053)
# ---------- fixed-step on stiff problems
fig,axs=plt.subplots(2,2,figsize=(7.0,4.5),gridspec_kw=dict(wspace=0.26,hspace=0.40))
names=[('ProtheroRobinson',r'Prothero–Robinson, $\lambda=-1000$',1000.0),('Bernoulli','stiff Bernoulli',None),('B5','B5-type (eigenvalues $-10\\pm1000i$)',None),('Kaps',r'Kaps, $\varepsilon=10^{-4}$',1e4+2)]
for a,(nm,tt,rho),l in zip(axs.ravel(),names,'abcd'):
    P=f[nm]; k=np.array(P['k'])
    for key,ck,lbl in (('RK4','RK4','RK4'),('RK6','RK6','RK6 (Butcher)'),('DC6RK2/4','DC','DC6RK2/4'),('BDF6','BDF6','BDF6')):
        e=np.array([np.nan if (x is None or not np.isfinite(x)) else x for x in P[key]],float)
        a.loglog(k,e,marker=MK[ck],ls=LS[ck],color=C[ck],label=lbl,ms=2.8,mfc='none' if ck=='BDF6' else None)
    if rho:
        for ck in ('RK4','DC'): a.axvline(beta[ck]/rho,color=C[ck],lw=0.6,ls=':')
    a.set_title(tt,fontsize=7.4); a.set_xlabel(r'step size $k$'); lab(a,'(%s)'%l,0.0,1.13)
    a.set_ylim(1e-14,1e2)
axs[0,0].set_ylabel('max global error'); axs[1,0].set_ylabel('max global error'); axs[0,1].legend(loc='lower right',fontsize=6)
save(fig,'fig_fixed_stiff')
# ---------- work-precision, exact-solution problems
W=json.load(open(D+'wp_exact.json'))
ORD=[('DC6 (est: Richardson)','DCr',r'DC6 est1'),('DC6 (est: RK4-sub)','DC0',r'DC6 est0'),('GBS6','GBS6','GBS6 (extrap.)'),('DOP853','DOP853','DOP853'),('RK45','RK45','RK45'),('Radau','Radau','Radau'),('BDF','BDF','BDF'),('LSODA','LSODA','LSODA')]
def wp_axes(ax,data,title,l):
    for key,ck,nm in ORD:
        L=data.get(key)
        if not L: continue
        nfe=np.array([x['nfe'] for x in L],float); err=np.array([x['err'] for x in L],float)
        err=np.where((err>0)&np.isfinite(err),err,np.nan)
        o=np.argsort(nfe)
        ax.loglog(nfe[o],err[o],marker=MK[ck],ls=('none' if ck=='LSODA' else LS[ck]),color=C[ck],label=nm,ms=2.6,mfc='none' if ck in('Radau','BDF','LSODA') else None,lw=0.9)
    ax.set_title(title,fontsize=7.4); ax.set_xlabel('function evaluations'); lab(ax,'(%s)'%l,0.0,1.13)
fig,axs=plt.subplots(2,2,figsize=(7.0,4.6),gridspec_kw=dict(wspace=0.26,hspace=0.40))
for a,(nm,tt),l in zip(axs.ravel(),[('PR',r'Prothero–Robinson, $\lambda=-1000$'),('Bern','stiff Bernoulli'),('B5','B5-type'),('Kaps','Kaps')],'abcd'):
    wp_axes(a,W[nm],tt,l); a.set_ylim(1e-15,1e0)
axs[0,0].set_ylabel('max error over steps'); axs[1,0].set_ylabel('max error over steps')
h,lb=axs[0,0].get_legend_handles_labels(); fig.legend(h,lb,loc='lower center',ncol=8,fontsize=6.2,bbox_to_anchor=(0.5,-0.03),columnspacing=1.0,handlelength=1.8)
save(fig,'fig_wp_exact')
# ---------- non-exact problems
Wn=json.load(open(D+'wp_nonexact.json'))
fig,axs=plt.subplots(1,3,figsize=(7.0,2.4),gridspec_kw=dict(wspace=0.32))
for a,(nm,tt),l in zip(axs,[('vdP',r'van der Pol, $\mu=100$'),('Robertson','Robertson'),('Oregonator','Oregonator')],'abc'):
    if nm in Wn: wp_axes(a,Wn[nm],tt,l)
    a.set_ylim(1e-15,1e0)
axs[0].set_ylabel('scaled final-time error')
h,lb=axs[0].get_legend_handles_labels(); fig.legend(h,lb,loc='lower center',ncol=8,fontsize=6.2,bbox_to_anchor=(0.5,-0.17),columnspacing=1.0,handlelength=1.8)
save(fig,'fig_wp_nonexact')
# ---------- reliability: err vs tol for the two estimators
fig,axs=plt.subplots(1,2,figsize=(7.0,2.5),gridspec_kw=dict(wspace=0.25))
cols=dict(PR='#2a78d6',Bern='#eb6834',B5='#008300',Kaps='#d55181')
mk=dict(PR='o',Bern='s',B5='^',Kaps='D'); nmz=dict(PR='Prothero–Robinson',Bern='Bernoulli',B5='B5-type',Kaps='Kaps')
for a,(key,tt,l,pexp) in zip(axs,[('DC6 (est: Richardson)','est1 (Richardson): $e\\propto \\mathrm{tol}$','a',1.0),('DC6 (est: RK4-sub)','est0 (RK4 sub-steps): $e\\propto \\mathrm{tol}^{6/5}$','b',1.2)]):
    for p in ('PR','Bern','B5','Kaps'):
        L=[x for x in W[p][key] if x['tol']<=1e-3]; tol=np.array([x['tol'] for x in L]); err=np.array([x['err'] for x in L])
        a.loglog(tol,err,marker=mk[p],color=cols[p],label=nmz[p],ms=2.8)
    xs=np.array([1e-12,1e-4]); a.loglog(xs,1e-2*xs**pexp/1e-4**pexp*1.0,color='#888',ls=':',lw=0.8); a.text(0.97,0.95,'dotted: slope %s'%('1' if pexp==1 else '6/5'),transform=a.transAxes,ha='right',va='top',fontsize=6.3,color='#555')
    a.loglog(xs,xs,color='#bbbbbb',ls='-',lw=0.5)
    a.set_title(tt,fontsize=7.4); a.set_xlabel('tolerance'); lab(a,'(%s)'%l,0.0,1.12)
    a.invert_xaxis()
axs[0].set_ylabel('final / max global error'); axs[0].legend(loc='lower left',fontsize=6.2)
save(fig,'fig_reliability')
