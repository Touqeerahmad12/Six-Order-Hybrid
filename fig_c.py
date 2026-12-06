from figstyle import *
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import LineCollection
# ---------- step-size histories
fig,axs=plt.subplots(2,3,figsize=(7.0,3.9),gridspec_kw=dict(wspace=0.36,hspace=0.18),sharex='col')
H={n:np.load(D+f'hist_{n}.npz') for n in ('vdP','Robertson','Oregonator')}
h=H['vdP']; m=h['t']>0; t=h['t'][m]; axs[0,0].plot(t,h['y'][m][:,0],color=C['DC'],lw=0.8); axs[0,0].set_ylabel(r'$y_1(t)$'); axs[0,0].set_title(r'van der Pol, $\mu=100$',fontsize=7.4)
axs[1,0].semilogy(t,h['k'][m],color=C['DC'],lw=0.8); axs[1,0].set_ylabel(r'step size $k_n$'); axs[1,0].set_xlabel('$t$')
h=H['Robertson']; m=h['t']>0; t=h['t'][m]
for j,(sc,cl,nm) in enumerate([(1,C['DC'],'$y_1$'),(1e4,C['RK4'],r'$10^4y_2$'),(1,C['BDF6'],'$y_3$')]): axs[0,1].semilogx(t,sc*h['y'][m][:,j],color=cl,lw=0.9,label=nm)
axs[0,1].legend(fontsize=6,loc='center left'); axs[0,1].set_title('Robertson',fontsize=7.4)
axs[1,1].loglog(t,h['k'][m],color=C['DC'],lw=0.8); axs[1,1].set_xlabel('$t$')
h=H['Oregonator']; m=h['t']>0; t=h['t'][m]
axs[0,2].semilogy(t,h['y'][m][:,1],color=C['DC'],lw=0.5); axs[0,2].set_ylabel(r'$y_2(t)$'); axs[0,2].set_title('Oregonator',fontsize=7.4)
axs[1,2].semilogy(t,h['k'][m],color=C['DC'],lw=0.4); axs[1,2].set_xlabel('$t$')
for a,l in zip(axs[0],'abc'): lab(a,'(%s)'%l,0.0,1.14)
save(fig,'fig_steps')
# ---------- Oregonator 3D phase portrait coloured by step size
h=H['Oregonator']; m=h['t']>0; Y=np.log10(h['y'][m]); K=np.log10(h['k'][m])
fig=plt.figure(figsize=(3.7,3.0)); ax=fig.add_axes([0.0,0.02,0.82,0.96],projection='3d')
from mpl_toolkits.mplot3d.art3d import Line3DCollection
P=Y.reshape(-1,1,3); seg=np.concatenate([P[:-1],P[1:]],axis=1); keep=np.max(np.abs(np.diff(Y,axis=0)),axis=1)<2.5
lc=Line3DCollection(seg[keep],cmap='Blues_r',linewidths=0.9); lc.set_array(0.5*(K[:-1]+K[1:])[keep]); lc.set_clim(K.min(),np.percentile(K,99.5)); ax.add_collection3d(lc)
ax.set_xlim(Y[:,0].min(),Y[:,0].max()); ax.set_ylim(Y[:,1].min(),Y[:,1].max()); ax.set_zlim(Y[:,2].min(),Y[:,2].max())
ax.plot([Y[0,0]],[Y[0,1]],[Y[0,2]],'o',color='#eb6834',ms=3.5,label='$t=0$'); ax.legend(loc='upper left',fontsize=6)
ax.set_xlabel(r'$\log_{10}y_1$',labelpad=-6); ax.set_ylabel(r'$\log_{10}y_2$',labelpad=-6); ax.set_zlabel(r'$\log_{10}y_3$',labelpad=-6)
ax.tick_params(labelsize=6,pad=-4); ax.view_init(elev=20,azim=-48)
for a_ in (ax.xaxis,ax.yaxis,ax.zaxis): a_.pane.set_alpha(0.0)
cax=fig.add_axes([0.86,0.25,0.02,0.5]); cb=fig.colorbar(lc,cax=cax); cb.set_label(r'$\log_{10}k_n$',fontsize=7); cb.ax.tick_params(labelsize=6)
save(fig,'fig_oregonator3d')
# ---------- Fisher 3D
F_=np.load(D+'fisher_traj.npz'); x=F_['x']; t=F_['t']; U=F_['y']; E=F_['err_exact']
fig=plt.figure(figsize=(7.0,2.55))
Xg,Tg=np.meshgrid(x,t)
a=fig.add_axes([0.0,0.02,0.31,0.90],projection='3d'); a.plot_surface(Xg,Tg,U,cmap='Blues',rstride=1,cstride=2,linewidth=0,antialiased=True,rasterized=True)
a.set_xlabel('$x$',labelpad=-6); a.set_ylabel('$t$',labelpad=-6); a.set_zlabel('$u$',labelpad=-6); a.view_init(26,-62); a.tick_params(labelsize=6,pad=-4); a.set_title('(a) numerical solution',fontsize=7.4,y=0.99)
b=fig.add_axes([0.31,0.02,0.30,0.90],projection='3d'); b.plot_surface(Xg,Tg,E*1e9,cmap='Oranges',rstride=1,cstride=2,linewidth=0,rasterized=True)
b.set_xlabel('$x$',labelpad=-6); b.set_ylabel('$t$',labelpad=-6); b.set_zlabel(r'$10^{9}|u_h-u|$',labelpad=-9); b.view_init(26,-62); b.tick_params(labelsize=6,pad=-4); b.set_title('(b) error vs exact solution',fontsize=7.4,y=0.99)
c=fig.add_axes([0.725,0.17,0.215,0.68]); cs=c.contourf(x,t,U,levels=np.linspace(0,1,11),cmap='Blues')
xf=[x[np.argmin(abs(u-0.5))] for u in U]; c.plot(xf,t,color='#eb6834',lw=1.0,label=r"$u=0.5$")
c.plot(np.full_like(t,x[0]+0.25),t,'_',color='k',ms=3,mew=0.6,label='accepted steps')
c.set_xlabel('$x$'); c.set_ylabel('$t$'); c.grid(False); c.legend(loc='lower right',fontsize=5.6,borderaxespad=0.2,framealpha=0.85,frameon=True,facecolor='white',edgecolor='none'); c.set_title('(c) contours and steps',fontsize=7.4)
cax=fig.add_axes([0.955,0.17,0.012,0.68]); cb=fig.colorbar(cs,cax=cax); cb.ax.tick_params(labelsize=6)
save(fig,'fig_fisher3d')
# ---------- PDE convergence
Fi=json.load(open(D+'fisher.json')); PO=json.load(open(D+'pde_order.json')); SB=json.load(open(D+'stabthr.json')) if __import__('os').path.exists(D+'stabthr.json') else None
fig,ax=plt.subplots(1,2,figsize=(7.0,2.4),gridspec_kw=dict(wspace=0.28))
sp=Fi['spatial']; Ms=np.array([r['M'] for r in sp]); er=np.array([r['err'] for r in sp])
a=ax[0]; a.loglog(Ms,er,'o-',color=C['DC'],label='DC6RK2/4 + sixth-order FD'); a.loglog(Ms,er[0]*(Ms/Ms[0])**-6.0,':',color='#888',label=r'$M^{-6}$')
a.set_xticks(Ms); a.set_xticklabels([str(int(m)) for m in Ms]); a.minorticks_off(); a.set_xlabel('grid points $M$'); a.set_ylabel(r'max error at $t=1$'); a.legend(fontsize=6.2,loc='lower left'); lab(a,'(a)',0.0,1.12)
for r_,e_ in zip(sp[1:],er[1:]): pass
rates=np.log2(er[:-1]/er[1:]); a.text(0.97,0.95,'observed spatial orders:\n'+', '.join('%.2f'%q for q in rates[1:]),transform=a.transAxes,ha='right',va='top',fontsize=6)
a=ax[1]; rows=PO['rows']; k=np.array([r['k'] for r in rows])
for key,ck,mk_,ls_,nm in (('RK4','RK4','^','--','RK4'),('RK6','RK6','v','--','RK6'),('DC6 q=4','DC','o','-','DC6 ($q=4$)'),('DC5 q=3','DC0','s','-','DC5 ($q=3$)'),('DC4 q=2','BDF','P','-','DC4 ($q=2$)')):
    e=np.array([np.nan if r[key] is None else r[key] for r in rows],float); a.loglog(k,e,marker=mk_,ls=ls_,color=C[ck],label=nm,ms=2.8)
a.set_xlabel('step size $k$'); a.set_ylabel(r'time error vs semi-discrete solution'); a.set_ylim(1e-14,1e-2); a.legend(fontsize=5.8,loc='upper left',ncol=1)
lab(a,'(b)',0.0,1.12); a.text(0.97,0.04,r'$M=80$; unstable runs omitted',transform=a.transAxes,fontsize=6,color='#555',ha='right')
save(fig,'fig_pde_conv')
# ---------- bistable reaction-diffusion
R=np.load(D+'rd_traj.npz'); x=R['x']; t=R['t']; U=R['y']; k=R['k']
fig=plt.figure(figsize=(7.0,2.55))
sel=np.arange(0,len(t),3); Xg,Tg=np.meshgrid(x,t[sel])
a=fig.add_axes([0.0,0.02,0.29,0.90],projection='3d'); a.plot_surface(Xg,Tg,U[sel],cmap='Blues',rstride=1,cstride=2,linewidth=0,rasterized=True)
a.set_xlabel('$x$',labelpad=-6); a.set_ylabel('$t$',labelpad=-6); a.set_zlabel('$u$',labelpad=-6); a.view_init(26,-58); a.tick_params(labelsize=6,pad=-4); a.set_title('(a) solution',fontsize=7.4,y=0.99)
b=fig.add_axes([0.41,0.17,0.185,0.68]); cs=b.contourf(x,t,U,levels=np.linspace(U.min(),U.max(),13),cmap='Blues'); b.set_xlabel('$x$'); b.set_ylabel('$t$'); b.grid(False); b.set_title('(b) contours',fontsize=7.4)
cax=fig.add_axes([0.61,0.17,0.012,0.68]); cb=fig.colorbar(cs,cax=cax); cb.ax.tick_params(labelsize=6)
c=fig.add_axes([0.755,0.17,0.235,0.68]); tm=0.5*(t[1:]+t[:-1]); c.semilogy(tm,k,color=C['DC'],lw=1.0,label='DC6 (tol $10^{-8}$)')
if SB:
    for key,ck,nm in (('DC6','DC',r'$\beta_{\rm DC6}/\rho$'),('RK6','RK6',r'$\beta_{\rm RK6}/\rho$'),('RK4','RK4',r'$\beta_{\rm RK4}/\rho$')): c.axhline(SB['RD'][key]['pred'],color=C[ck],ls='--',lw=0.7,label=nm)
c.set_xlabel('$t$'); c.set_ylabel('step size $k_n$'); c.set_ylim(5e-4,2e-2); c.legend(fontsize=5.8,loc='lower right',ncol=1); c.set_title('(c) step-size history',fontsize=7.4)
save(fig,'fig_rd')
