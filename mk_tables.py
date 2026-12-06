import json, numpy as np
D='/home/claude/work/data/'; T='/home/claude/work/paper/tables/'
W=json.load(open(D+'wp_exact.json')); Wn=json.load(open(D+'wp_nonexact.json'))
def nfe_to(L,E):
    c=[x['nfe'] for x in L if x['err']<=E and np.isfinite(x['err'])]
    return min(c) if c else None
def fmt(n):
    if n is None: return '--'
    if n>=1e6: return '%.1f\\,M'%(n/1e6)
    if n>=1e4: return '%.0f\\,k'%(n/1e3)
    if n>=1e3: return '%.1f\\,k'%(n/1e3)
    return '%d'%n
solv=[('DC6 (est: Richardson)','DC6 est1'),('DC6 (est: RK4-sub)','DC6 est0'),('DOP853','DOP853'),('RK45','RK45'),('Radau','Radau'),('BDF','BDF'),('LSODA','LSODA')]
probs=[('PR','PR',W),('Bern','Bernoulli',W),('B5','B5',W),('Kaps','Kaps',W),('vdP','vdP',Wn),('Robertson','Robertson',Wn),('Oregonator','Oregon.',Wn)]
rows=[]
for E in (1e-6,1e-9):
    lines=[]
    for key,nm in solv:
        cells=[]
        for pk,pn,src in probs:
            L=src[pk].get(key); cells.append(fmt(nfe_to(L,E)) if L else '--')
        lines.append(nm+' & '+' & '.join(cells)+' \\\\')
    rows.append(lines)
with open(T+'eff.tex','w') as f:
    f.write('\\begin{tabular}{@{}l'+'r'*len(probs)+'@{}}\\toprule\n')
    f.write('Solver & '+' & '.join(p[1] for p in probs)+' \\\\\\midrule\n')
    f.write('\\multicolumn{%d}{@{}l}{\\emph{target error $\\le 10^{-6}$}}\\\\\n'%(len(probs)+1)); f.write('\n'.join(rows[0])+'\n\\midrule\n')
    f.write('\\multicolumn{%d}{@{}l}{\\emph{target error $\\le 10^{-9}$}}\\\\\n'%(len(probs)+1)); f.write('\n'.join(rows[1])+'\n\\bottomrule\\end{tabular}\n')
# observed orders (ablation)
f=json.load(open(D+'fixed.json'))['ablation']; N=np.array(f['N'],float)
def slope(e,sel):
    e=np.array(e,float); idx=[i for i in sel if e[i]>2e-13]; x=np.log(2/N[idx]); y=np.log(e[idx]); return np.polyfit(x,y,1)[0]
out={}
for key in ['DC q=4 (full)','DC q=3','DC q=2','q=4, only a','q=4, only b','q=4, none (RK2 midpoint)','RK4','RK6']:
    out[key]=slope(f[key],range(1,7)); print(key,'%.2f'%out[key], ['%.1e'%x for x in f[key]])
json.dump(out,open(D+'orders.json','w'))
# reliability slopes
rel={}
for p in ('PR','Bern','B5','Kaps'):
    for key in ('DC6 (est: Richardson)','DC6 (est: RK4-sub)'):
        L=[x for x in W[p][key] if x['tol']<=1e-5]; tol=np.log([x['tol'] for x in L]); err=np.log([max(x['err'],1e-300) for x in L])
        rel[(p,key)]=np.polyfit(tol,err,1)[0]
for k,v in rel.items(): print(k,'%.2f'%v)
json.dump({'%s|%s'%k:v for k,v in rel.items()},open(D+'rel_slopes.json','w'))
# PDE summary
Fi=json.load(open(D+'fisher.json')); Rd=json.load(open(D+'rd.json'))
def at(L,tol): 
    for x in L:
        if abs(x['tol']-tol)<1e-20: return x
for nm,Dd in (('Fisher',Fi),('RD',Rd)):
    print(nm)
    for k,L in Dd['wp'].items():
        x=at(L,1e-8); print('  ',k,x)
# ---------- harmonic oscillator table
Hm=json.load(open(D+'misc.json'))['harmonic']
def s2(x):
    e=int(np.floor(np.log10(abs(x)))); m=x/10**e; return '$%.2f\\times10^{%d}$'%(m,e)
def sci(x):
    if not np.isfinite(x): return '$\\infty$'
    if x==0: return '0'
    if 1e-3<=abs(x)<1e4: return '%.6f'%x if abs(x-1)<0.5 else '%.4f'%x
    e=int(np.floor(np.log10(abs(x)))); m=x/10**e; return '$%.3f\\times10^{%d}$'%(m,e)
with open(T+'harm.tex','w') as f:
    f.write('\\begin{tabular}{@{}rrcccc@{}}\\toprule\n$k$ & $N$ & DC6RK2/4 observed & DC6RK2/4 $|R(ik)|^N$ & RK4 observed & RK6 observed \\\\\\midrule\n')
    for r in Hm:
        f.write('%.2f & %d & %s & %s & %s & %s \\\\\n'%(r['k'],r['N'],sci(r['DC6']['amp']),sci(r['DC6']['pred']),sci(r['RK4']['amp']),sci(r['RK6']['amp'])))
    f.write('\\bottomrule\\end{tabular}\n')
# ---------- stability thresholds + adaptive PDE summary
ST=json.load(open(D+'stabthr.json')); BETA=dict(RK4=2.785293563,RK6=2.856108978,DC6=5.626756053)
with open(T+'thr.tex','w') as f:
    f.write('\\begin{tabular}{@{}llrrrrr@{}}\\toprule\nProblem & Method & $\\beta$ & $k_{\\rm pred}=\\beta/\\rho$ & $k_{\\rm obs}$ & $k_{\\rm obs}/k_{\\rm pred}$ & $N_{\\rm crit}$ \\\\\\midrule\n')
    for pn,key,rhoname in (('Fisher','Fisher','$M=200$'),('Bistable','RD','$M=256$')):
        for m,nm in (('RK4','RK4'),('RK6','RK6'),('DC6','DC6RK2/4')):
            r=ST[key][m]; f.write('%s, %s ($\\rho=%.1f$) & %s & %.3f & %s & %s & %.3f & %d \\\\\n'%(pn,rhoname,ST[key]['rho'],nm,BETA[m],s2(r['pred']),s2(r['kcrit']),r['ratio'],r['Ncrit']))
        if pn=='Fisher': f.write('\\midrule\n')
    f.write('\\bottomrule\\end{tabular}\n')
def pick(L,tol):
    for x in L:
        if abs(x['tol']-tol)<1e-20: return x
with open(T+'pdeadapt.tex','w') as f:
    f.write('\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule\n & \\multicolumn{4}{c}{Fisher ($M=200$, $T=1$)} & \\multicolumn{4}{c}{bistable ($M=256$, $T=3$)} \\\\\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nSolver & steps & NFE & error & $\\mathrm{NFE}/\\mathrm{steps}$ & steps & NFE & error & $\\mathrm{NFE}/\\mathrm{steps}$ \\\\\\midrule\n')
    for key,nm in (('DC6 (est: Richardson)','DC6 est1'),('DC6 (est: RK4-sub)','DC6 est0'),('DOP853','DOP853'),('RK45','RK45'),('Radau','Radau'),('BDF','BDF')):
        cells=[]
        for Dd in (Fi,Rd):
            x=pick(Dd['wp'][key],1e-8); st=x.get('nacc',x.get('nsteps')); cells+= [str(st),'%d'%x['nfe'],s2(x['err']),'%.1f'%(x['nfe']/st)]
        f.write(nm+' & '+' & '.join(cells)+' \\\\\n')
    f.write('\\bottomrule\\end{tabular}\n')
print('tables done')
