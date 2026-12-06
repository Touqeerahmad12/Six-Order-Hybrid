import json,sys
sys.path.insert(0,'/home/claude/work/src')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from mk_tables import fmt, nfe_to
D='/home/claude/work/data/'; T='/home/claude/work/paper2/tables/'
Q=json.load(open(D+'qfam.json')); G=json.load(open(D+'gbs_wp.json')); WE=json.load(open(D+'wp_exact.json')); WN=json.load(open(D+'wp_nonexact.json'))
mp=[('PR','PR','PR'),('Bern','Bernoulli','Bern'),('B5','B5','B5'),('Kaps','Kaps','Kaps'),('vdP','vdP','vdP'),('Robertson','Robertson','Robertson')]
with open(T+'gbs.tex','w') as f:
    f.write('\\begin{tabular}{@{}lrrrrrrrrrr@{}}\\toprule\n& \\multicolumn{5}{c}{target $10^{-6}$} & \\multicolumn{5}{c}{target $10^{-9}$}\\\\\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\nProblem & DC6 & GBS4 & GBS6 & GBS8 & DOP853 & DC6 & GBS4 & GBS6 & GBS8 & DOP853\\\\\\midrule\n')
    for qk,gk,wk in mp:
        cells=[]
        for E in (1e-6,1e-9):
            vals=[nfe_to(Q[qk]['DC6'],E)]+[nfe_to(G[qk if qk in G else gk]['GBS%d'%o],E) for o in (4,6,8)]
            W=WE.get(wk) or WN.get(wk); vals.append(nfe_to(W['DOP853'],E))
            best=min([v for v in vals[:4] if v is not None],default=None)
            for i,v in enumerate(vals):
                s=fmt(v); cells.append('\\textbf{%s}'%s if (i<4 and v is not None and v==best) else s)
        f.write(gk+' & '+' & '.join(cells)+' \\\\\n')
    f.write('\\bottomrule\\end{tabular}\n')
print(open(T+'gbs.tex').read())
