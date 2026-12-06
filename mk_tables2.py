import json, numpy as np, sys
sys.path.insert(0,'/home/claude/work/src')
from mk_tables import fmt, nfe_to   # note: importing runs old script; harmless (rewrites old tables)
D='/home/claude/work/data/'; T='/home/claude/work/paper2/tables/'
Q=json.load(open(D+'qfam.json'))
# --- q-family table: NFE to reach 1e-6, 1e-9, 1e-12 per problem, DC4/DC5/DC6
probs=[('PR','PR'),('Bern','Bernoulli'),('B5','B5'),('Kaps','Kaps'),('vdP','vdP'),('Robertson','Robertson')]
with open(T+'qfam.tex','w') as f:
    f.write('\\begin{tabular}{@{}lccccccccc@{}}\\toprule\n& \\multicolumn{3}{c}{target $10^{-6}$} & \\multicolumn{3}{c}{target $10^{-9}$} & \\multicolumn{3}{c}{target $10^{-12}$}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nProblem & DC4 & DC5 & DC6 & DC4 & DC5 & DC6 & DC4 & DC5 & DC6\\\\\\midrule\n')
    for pk,pn in probs:
        cells=[]
        for E in (1e-6,1e-9,1e-12):
            vals=[nfe_to(Q[pk][k],E) for k in ('DC4','DC5','DC6')]
            best=min([v for v in vals if v is not None],default=None)
            for v in vals:
                s=fmt(v)
                cells.append('\\textbf{%s}'%s if (v is not None and v==best) else s)
        f.write(pn+' & '+' & '.join(cells)+' \\\\\n'); print(pn,[fmt(nfe_to(Q[pk][k],E)) for E in (1e-6,1e-9,1e-12) for k in ('DC4','DC5','DC6')])
    f.write('\\bottomrule\\end{tabular}\n')
# --- PDE table
F1=json.load(open(D+'fisher.json'))['wp']; R1=json.load(open(D+'rd.json'))['wp']; N1=json.load(open(D+'newpde.json'))
F2=json.load(open(D+'fisher2d.json'))['wp']; B2=json.load(open(D+'bistable2d.json'))['wp']
def getL(d1,d2,k):
    m={'DC6':('DC6 (q=4)',d2),'DC5':('DC5 (q=3)',d2),'DC4':('DC4 (q=2)',d2),'RKC':('RKC',d2),'GBS6':('GBS6',d2),'DOP853':('DOP853',d1),'RK45':('RK45',d1),'Radau':('Radau',d1),'BDF':('BDF',d1)}
    kk,src=m[k]; return src.get(kk)
cases=[('Fisher 1-D',F1,N1['fisher']),('bistable 1-D',R1,N1['bistable']),('Fisher 2-D',F2,F2),('bistable 2-D',B2,B2)]
order=['DC6','DC5','DC4','GBS6','RKC','DOP853','RK45','Radau','BDF']
with open(T+'pdewp.tex','w') as f:
    f.write('\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule\n& \\multicolumn{4}{c}{target $10^{-5}$} & \\multicolumn{4}{c}{target $10^{-8}$}\\\\\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nSolver & F1 & B1 & F2 & B2 & F1 & B1 & F2 & B2\\\\\\midrule\n')
    for k in order:
        cells=[]
        for E in (1e-5,1e-8):
            for ttl,d1,d2 in cases:
                L=getL(d1,d2,k); cells.append(fmt(nfe_to(L,E)) if L else '--')
        f.write({'DC6':'DC6','DC5':'DC5','DC4':'DC4'}.get(k,k)+' & '+' & '.join(cells)+' \\\\\n'); print(k,cells)
    f.write('\\bottomrule\\end{tabular}\n')
