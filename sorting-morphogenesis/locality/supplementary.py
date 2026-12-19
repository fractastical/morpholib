"""Separate, non-replayable OS schedule sensitivity check and exact finite kernels."""
import itertools,threading,random,time
import numpy as np
from run import fixture,original,controlled,error,save,CASES,CellStatus
from actors import Cell,Wire,line

def native(n,seed,case):
    random.seed(seed)
    sites,probe=original(fixture(n,seed,case))
    start=threading.Barrier(n)
    def worker(a):
        start.wait()
        for _ in range(12*n):
            if a.previous_status!=CellStatus.FREEZE: a.move()
            time.sleep(0)
    # One OS thread per identity, bounded calls replacing the upstream infinite run loop.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(n) as pool: list(pool.map(worker,list(sites)))
    v=[a.value for a in sites]
    assert sorted(v)==sorted(c.key for c in fixture(n,seed,case))
    return dict(case=case,n=n,seed=seed,residual=error(v),success=int(not error(v)),swaps=probe.swap_count)

def cp(t):
    assert np.allclose(t.sum(1),1) and (t>=0).all()
    def h(p):return -(p*np.log2(np.maximum(p,1e-100))).sum(axis=-1)
    return (h(t.mean(0))-h(t).mean())/np.log2(len(t))

def exact(n,kind):
    states=list(itertools.permutations(range(1,n+1)))
    index={x:i for i,x in enumerate(states)}
    inv=[sum(a>b for a,b in itertools.combinations(x,2)) for x in states]
    labels=np.eye(max(inv)+1)[inv]
    matrices={k:np.zeros((len(states),)*2) for k in 'ABCDE'}
    for i,x in enumerate(states):
        cells=[Cell(v,kind) for v in x]
        for p,right in itertools.product(range(n),[True,False] if kind=='B' else [False]):
            sites,_=original(cells);controlled(sites,p,right)
            out={'A':tuple(a.value for a in sites)}
            for m in 'BCDE':
                actors=line(cells,m,Wire(lambda:None));actors[p].activate(right)
                out[m]=tuple(a.cell.key for a in actors)
            assert out['A']==out['B']==out['C'] and out['D']==out['E']
            for m,k in out.items(): matrices[m][i,index[k]]+=1
    for m,t in matrices.items():
        for step in ('raw','swap'):
            if step=='swap':
                np.fill_diagonal(t,0)
                stuck=np.where(t.sum(1)==0)[0];t[stuck,stuck]=1
            t=t/t.sum(1,keepdims=True)
            macro=labels.T@t@labels/labels.sum(0)[:,None]
            yield dict(n=n,kind=kind,mode=m,step=step,micro=cp(t),macro=cp(macro),delta=cp(macro)-cp(t))

if __name__=='__main__':
    save('native.csv',[native(12,s,c) for s in range(10) for c in CASES])
    save('ce.csv',[row for n in (4,5,6) for k in 'BS' for row in exact(n,k)])
