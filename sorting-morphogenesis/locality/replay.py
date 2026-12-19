"""Reconstruct the registered C Selection traces with an independent loop and DG reducer."""
import random, math
from actors import Wire,line
from run import fixture,save
from verify import independent_dg,read

rows=read('runs.csv');example=[]
for r in rows:
    if r['case']!='S0' or r['mode']!='C':continue
    n,seed=int(r['n']),int(r['seed'])
    ix=random.Random(seed+3000);primitive=[];committed=[]
    def snapshot():
        x=[s.cell.key for s in sites]
        primitive.append(sum(x[i]>x[i+1] for i in range(n-1)))
        if (n,seed)==(48,0):
            example.append(dict(activation=t,primitive=len(primitive)-1,error=primitive[-1],commit=0,keys=' '.join(map(str,x))))
    wire=Wire(snapshot);sites=line(fixture(n,seed,'S0'),'C',wire)
    t=0;snapshot();committed.append(primitive[-1])
    for t in range(1,int(r['steps'])+1):
        k=wire.swaps;sites[ix.randrange(n)].activate(False)
        if wire.swaps!=k:
            committed.append(primitive[-1])
            if (n,seed)==(48,0):example[-1]['commit']=1
    assert wire.frames==int(r['messages']) and len(committed)==int(r['commits'])+1
    assert math.isclose(independent_dg(primitive),float(r['micro_dg']))
    assert math.isclose(independent_dg(committed),float(r['dg']))
assert len(example)==5418
save('example.csv',example)
