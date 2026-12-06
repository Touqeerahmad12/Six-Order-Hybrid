from figstyle import *
m=json.load(open(D+'misc.json'))
fig=plt.figure(figsize=(7.0,2.35))
a=fig.add_axes([0.06,0.2,0.36,0.68]); lam=-np.array(m['stiffness']['lam'])
for key,ck,nm in (('DC6 est-Rich','DCr','DC6 est1'),('DC6 est-RK4','DC0','DC6 est0'),('DOP853','DOP853','DOP853'),('RK45','RK45','RK45'),('Radau','Radau','Radau'),('BDF','BDF','BDF')):
    nfe=[x['nfe'] if x else np.nan for x in m['stiffness'][key]]
    a.loglog(lam,nfe,marker=MK[ck],ls=LS[ck],color=C[ck],label=nm,ms=3,mfc='none' if ck in('Radau','BDF') else None)
a.set_xlabel(r'stiffness $|\lambda|$'); a.set_ylabel('function evaluations'); a.legend(fontsize=6,ncol=2,loc='upper left'); lab(a,'(a)',0.0,1.1)
a.set_title(r'Prothero–Robinson, tol $=10^{-8}$',fontsize=7.4)
ctl=m['controller']; th=ctl['theta']; gm=ctl['gmax']
for pos,(key,tt,l) in zip(([0.52,0.2,0.205,0.68],[0.78,0.2,0.205,0.68]),(('PR(-1e3)','PR, $\\lambda=-1000$','b'),('vdP(100)','van der Pol, $\\mu=100$','c'))):
    ax=fig.add_axes(pos); M_=np.array([[ctl[key]['%.2f|%g'%(t_,g_)]['nfe'] for g_ in gm] for t_ in th],float)
    im=ax.imshow(M_,cmap='Blues',aspect='auto',origin='lower',vmin=M_.min()*0.9,vmax=M_.max()*1.25)
    for i in range(len(th)):
        for j in range(len(gm)):
            r_=ctl[key]['%.2f|%g'%(th[i],gm[j])]; ax.text(j,i,'%.1fk\n(%d)'%(r_['nfe']/1e3,r_['rej']),ha='center',va='center',fontsize=5.8,color='k')
    ax.set_xticks(range(len(gm))); ax.set_xticklabels([str(int(g)) for g in gm]); ax.set_yticks(range(len(th))); ax.set_yticklabels([str(t) for t in th])
    ax.set_xlabel(r'$g_{\max}$'); ax.grid(False); ax.set_title(tt,fontsize=7.4); lab(ax,'(%s)'%l,0.0,1.1)
    if l=='b': ax.set_ylabel(r'safety factor $\vartheta$')
    else: ax.set_yticklabels([])
save(fig,'fig_sensitivity')
