import json, sys
res = {}
for fn in sys.argv[1:]:
    res.update(json.load(open(fn)))
probs = [p for p in ('F1', 'B1', 'F2', 'B2', 'F3') if p in res]
targets = (1e-5, 1e-8)
solvers = ['DC4', 'DC5', 'DC6', 'GBS6', 'RKC', 'DOP853', 'RK45', 'Radau', 'BDF']


def best(p, s, tgt, key='time'):
    L = [r for r in res[p].get(s, []) if r['err'] <= tgt]
    if not L: return None
    return min(L, key=lambda r: r[key])


def ms(r):
    if r is None: return '--'
    t = 1000*r['time']
    return '%.0f' % t if t >= 10 else '%.1f' % t


lines = [r'\begin{tabular}{@{}l' + 'r'*len(probs)*2 + '@{}}\\toprule']
lines.append('& ' + ' & '.join(r'\multicolumn{%d}{c}{target $10^{-%d}$}' % (len(probs), e) for e in (5, 8)) + r'\\')
lines.append(''.join(r'\cmidrule(lr){%d-%d}' % (2+i*len(probs), 1+(i+1)*len(probs)) for i in range(2)))
lines.append('Solver & ' + ' & '.join(probs*2) + r'\\\midrule')
summary = {}
for s in solvers:
    cells = []
    for tgt in targets:
        for p in probs:
            if s not in res[p]: cells.append('n/r'); continue
            r = best(p, s, tgt); cells.append(ms(r)); summary[(s, p, tgt)] = r
    lines.append(s + ' & ' + ' & '.join(cells) + r' \\')
lines.append(r'\bottomrule\end{tabular}')
open('/home/claude/rev/tables/cpu.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
# linear-algebra counts for implicit solvers (run that is fastest to reach the target)
lines = [r'\begin{tabular}{@{}ll' + 'r'*len([p for p in probs if 'Radau' in res[p]]) + '@{}}\\toprule']
pp = [p for p in probs if 'Radau' in res[p]]
lines.append('Solver & count & ' + ' & '.join(pp) + r'\\\midrule')
for s in ('Radau', 'BDF'):
    for key, lab in (('nfe', r'$f$'), ('njev', 'Jacobians'), ('nlu', 'LU')):
        cells = []
        for p in pp:
            r = best(p, s, 1e-8)
            cells.append('--' if r is None else str(r[key]))
        lines.append((s if key == 'nfe' else '') + ' & ' + lab + ' & ' + ' & '.join(cells) + r' \\')
    if s == 'Radau': lines.append(r'\addlinespace')
lines.append(r'\bottomrule\end{tabular}')
open('/home/claude/rev/tables/linalg.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
# ratios for text
for p in probs:
    for tgt in targets:
        d = {s: summary.get((s, p, tgt)) for s in solvers}
        print(p, tgt, {s: (None if r is None else round(1000*r['time'], 1)) for s, r in d.items()})
