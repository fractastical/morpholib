"""Paired registered runs. Execute from this directory; no live research data required."""
import csv,random,hashlib,time,itertools,sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from actors import Cell,Wire,line
from baseline import original,controlled,CellStatus

CASES=('B0','B2','I0','I2','S0','S2','M1','M4')

def fixture(n,seed,case):
    kind=case[0]
    mult=int(case[1]) if kind=='M' else 1
    values=[i//mult+1 for i in range(n)]
    labels=list('BS'*(n//2) if kind=='M' else kind*n)
    random.Random(seed).shuffle(values)
    random.Random(seed+1000).shuffle(labels)
    frozen=random.Random(seed+2000).sample(range(n),0 if kind=='M' else int(case[1]))
    return [Cell(k,l,i in frozen) for i,(k,l) in enumerate(zip(values,labels))]

def dg(errors):
    runs=[]
    for a,b in zip(errors,errors[1:]):
        if a==b: continue
        if runs and runs[-1]*(b-a)>0: runs[-1]+=b-a
        else: runs.append(b-a)
    pairs=[(-y-x)/x for x,y in zip(runs,runs[1:]) if x>0]
    return sum(pairs)/len(pairs) if pairs else 0.

def error(keys): return sum(a>b for a,b in zip(keys,keys[1:]))
def agg(types): return sum(a==b for a,b in zip(types,types[1:]))/len(types)

def simulate(n,seed,case,mode):
    cells=fixture(n,seed,case)
    ix=random.Random(3000+seed); side=random.Random(4000+seed)
    micro=[]
    if mode=='A':
        sites,probe=original(cells)
        def state():return [Cell(s.value,s.cell_type[0],s.previous_status==CellStatus.FREEZE,
                                s.ideal_position[0] if s.cell_type=='Selection' else 0) for s in sites]
    else:
        wire=Wire(lambda:micro.append(error([s.cell.key for s in sites])))
        sites=line(cells,mode,wire)
        def state():return [s.cell for s in sites]
    errs=[error([c.key for c in cells])];micro.append(errs[0])
    ag=[agg([c.kind for c in cells])]
    trace=hashlib.sha256(); steps=swaps=0
    start=time.perf_counter()
    while steps<12*n*n and errs[-1]:
        p=ix.randrange(n);right=side.random()<0.5
        steps+=1
        if mode=='A':
            controlled(sites,p,right)
            changed=probe.swap_count>swaps
            moving=list.__getitem__(sites,p)
            cursor=moving.ideal_position[0] if moving.cell_type=='Selection' else 0
        else:
            k=wire.swaps;sites[p].activate(right);changed=wire.swaps>k
            cursor=sites[p].cell.cursor
        trace.update(bytes((p,cursor,int(changed))))
        if changed:
            swaps+=1
            snapshot=state()
            trace.update(bytes(x for c in snapshot for x in (c.key,ord(c.kind),c.frozen,c.cursor)))
            errs.append(error([c.key for c in snapshot]))
            ag.append(agg([c.kind for c in snapshot]))
    elapsed=time.perf_counter()-start
    final=state()
    assert Counter(c[:3] for c in final)==Counter(c[:3] for c in cells)
    a=mode=='A'
    if a: micro=errs
    return dict(n=n,seed=seed,case=case,mode=mode,success=int(errs[-1]==0),residual=errs[-1],
        steps=steps,commits=swaps,swaps=len(micro)-1,reads=sites.reads if a else '',writes=sites.writes if a else '',
        messages='' if a else wire.frames,bits='' if a else wire.frames*64,max_span='' if a else wire.max_span,
        dg=dg(errs),micro_dg=dg(micro),final=ag[-1],peak=max(ag),trace=trace.hexdigest(),seconds=elapsed)

def paired(job):
    results=[simulate(*job,m) for m in 'ABCDE']
    a,b,c,d,e=results
    assert a['trace']==b['trace']==c['trace'] and d['trace']==e['trace'],(job,results)
    assert all(r['max_span']<=1 for r in [c,d,e])
    return results

def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)

if __name__=='__main__':
    jobs=list(itertools.product((12,24,48),range(30),CASES))
    with ProcessPoolExecutor(6) as pool:
        rows=[row for batch in pool.map(paired,jobs) for row in batch]
    save('runs.csv',rows)
    print(len(rows),'paired observations verified')
