import json, glob, os
d=json.load(open('../data/wp_nonexact.json')); m=json.load(open('../data/wp_oreg_main.json'))
for f in glob.glob('../data/wp_oreg_DOP853_*.json')+glob.glob('../data/wp_oreg_RK45_*.json'):
    r=json.load(open(f)); m.setdefault(r['meth'],[]).append(dict(tol=r['tol'],err=r['err'],nfe=r['nfe'],nsteps=r['nsteps']))
d['Oregonator']=m; json.dump(d,open('../data/wp_nonexact.json','w')); print({k:len(v) for k,v in m.items()})
