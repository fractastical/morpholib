import csv,itertools
from pathlib import Path
import numpy as np
from run import save,CASES

def load(file):
    with open(file) as f:return list(csv.DictReader(f))

raw=load('runs.csv')
by={(int(r['n']),r['case'],r['mode'],int(r['seed'])):r for r in raw}
assert len(raw)==len(by)==3600
sizes=(12,24,48)
def values(n,c,m,k):return np.array([float(by[n,c,m,i][k]) for i in range(30)])
fields='success residual steps commits swaps reads writes messages bits max_span dg micro_dg final peak seconds'.split()
summary=[]
for n,c,m in itertools.product(sizes,CASES,'ABCDE'):
    d=dict(n=n,case=c,mode=m)
    for k in fields:
        d[k]=values(n,c,m,k).mean() if by[n,c,m,0][k] else ''
    summary.append(d)
save('summary.csv',summary)
boot=np.random.default_rng(7101).integers(0,30,(10000,30))
results=[]
for n in sizes:
    def contrast(label,x):
        low,high=np.percentile(x[boot].mean(1),[2.5,97.5])
        results.append(dict(n=n,contrast=label,mean=x.mean(),low=low,high=high))
    contrast('B2-B0 DG A',values(n,'B2','A','dg')-values(n,'B0','A','dg'))
    for c in ('S0','S2','M1','M4'):
        for k,x,y in [('bits','C','B'),('swaps','C','B'),('success','D','C'),('steps','D','C')]:
            contrast(f'{c} {x}-{y} {k}',values(n,c,x,k)-values(n,c,y,k))
        contrast(f'{c} C primitive-commit DG',values(n,c,'C','micro_dg')-values(n,c,'C','dg'))
        if c.startswith('M'):
            for k in ('peak','final'):
                contrast(f'{c} D-C {k}',values(n,c,'D',k)-values(n,c,'C',k))
            for m in 'CD':contrast(f'{c} {m}-null final',values(n,c,m,'final')-(0.5-1/n))
save('contrasts.csv',results)
