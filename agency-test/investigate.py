"""Prospective selective-investigation benchmark. Prices in hundredths of a point."""
from collections import deque
from dataclasses import dataclass
import random
from statistics import mean
from pathlib import Path
import sys
import numpy as np
from metrics import save
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'sorting-morphogenesis/locality'))
from actors import Cell,Wire,line

@dataclass(frozen=True)
class Case:
    target:int
    cue:int
    reports:tuple
    good:int
    price:int
    explore:bool
    draw:int
    pair:tuple


def cases(seed,sorting=False):
    rng=random.Random(100000*(1+int(sorting))+seed)
    first=rng.randrange(2)
    for t in range(512):
        good=first ^ int(t>=256)
        pair=tuple(rng.sample(range(48),2)) if sorting else ()
        target=int(pair[0]>pair[1]) if sorting else rng.randrange(2)
        cue=target ^ int(rng.random()<.25)
        reports=tuple(target ^ int(rng.random()<(.1 if i==good else .5)) for i in range(2))
        yield Case(target,cue,reports,good,rng.choice([4,28]),rng.random()<.10,rng.randrange(2),pair)


class Controller:
    def __init__(self,policy):
        self.policy=policy
        self.history=[deque(maxlen=20),deque(maxlen=20)]

    def choose(self,price,explore,draw,informed=None):
        if self.policy=='never':return None
        if self.policy=='alwaysA':return 0
        if self.policy=='random':return draw
        if price>=15:return None
        if self.policy=='informed':return informed
        if self.policy=='fixedA':return 0
        assert self.policy in ('learner','noCheck')
        scores=[(sum(q)+1)/(len(q)+2) for q in self.history]
        return draw if explore else int(scores[1]>scores[0])

    def verify(self,cue,report):
        return self.policy in ('fixedA','informed','learner') and cue!=report

    def learn(self,channel,report,answer,correct):
        if channel is not None and self.policy in ('learner','noCheck'):
            inferred=answer if correct else 1-answer
            self.history[channel].append(int(report==inferred))


def simulate(seq,policy,plan=None):
    p=Controller(policy);rows=[]
    for t,c in enumerate(seq):
        if policy=='bubble':
            w=Wire(lambda:None);nodes=line([Cell(v,'B') for v in c.pair],'D',w)
            nodes[0].activate(True)
            assert w.frames==2+2*w.swaps
            channel=2;check=False;answer=w.swaps;report=answer
        else:
            channel=plan[t][0] if plan is not None else p.choose(c.price,c.explore,c.draw,c.good if policy=='informed' else None)
            report=None if channel is None else c.reports[channel]
            check=plan[t][1] if plan is not None else channel is not None and p.verify(c.cue,report)
            assert not check or channel is not None
            answer=c.target if check else (c.cue if channel is None else report)
        correct=int(answer==c.target)
        p.learn(channel,report,answer,correct)
        cost=c.price*int(channel is not None)+20*int(check)
        if c.pair and policy!='bubble':
            final=c.pair[::-1] if answer else c.pair
            assert int(final[0]<final[1])==correct
        rows.append(dict(t=t,price=c.price,channel=channel,good=c.good,cue=c.cue,report=report,
                         check=int(check),answer=answer,target=c.target,correct=correct,net=(100*correct-cost)/100))
    return rows


def summarize(seed,task,policy,rows):
    def rate(f):return mean(f(r) for r in rows)
    def quality(sub):
        bought=[r for r in sub if r['channel'] in (0,1)]
        return mean(r['channel']==r['good'] for r in bought) if bought else ''
    return dict(seed=seed,task=task,policy=policy,accuracy=rate(lambda r:r['correct']),net=rate(lambda r:r['net']),
                query=rate(lambda r:r['channel'] is not None),check=rate(lambda r:r['check']),
                useful=quality(rows),early=quality(rows[256:320]),late=quality(rows[448:]),
                **{f'buy_{cost}':mean(r['channel'] is not None for r in rows if r['price']==cost) for cost in (4,28)})


def benchmark(seed,sorting):
    seq=list(cases(seed,sorting));task='sorting' if sorting else 'lamp'
    policies=['never','learner','bubble'] if sorting else ['never','alwaysA','random','fixedA','informed','learner','noCheck']
    runs={p:simulate(seq,p) for p in policies}
    learned=runs['learner']
    if not sorting:
        plan=[];rng=random.Random(300000+seed)
        for block in [learned[:256],learned[256:]]:
            actions=[(r['channel'],r['check']) for r in block];rng.shuffle(actions);plan.extend(actions)
        runs['yoked']=simulate(seq,'yoked',plan)
        assert [r['channel'] for r in learned]==[r['channel'] for r in runs['noCheck']]
    return [summarize(seed,task,k,v) for k,v in runs.items()],learned


def intervals(rows):
    ix=np.random.default_rng(158).integers(0,64,(10000,64));out=[]
    def add(task,label,metric,v):
        assert len(v)==64 and np.isfinite(v).all()
        lo,hi=np.percentile(v[ix].mean(1),[2.5,97.5]);out.append(dict(task=task,comparison=label,metric=metric,mean=v.mean(),low=lo,high=hi))
    for task in ['lamp','sorting']:
        by={p:[r for r in rows if r['task']==task and r['policy']==p] for p in sorted({r['policy'] for r in rows if r['task']==task})}
        def values(p,k):return np.array([r[k] for r in by[p]],float)
        for p in by:
            assert [r['seed'] for r in by[p]]==list(range(64))
            for k in list(rows[0])[3:]:
                if by[p][0][k]!='':add(task,p,k,values(p,k))
            if p!='learner':
                for k in ['accuracy','net']:add(task,'learner-'+p,k,values('learner',k)-values(p,k))
        add(task,'learner','late-early',values('learner','late')-values('learner','early'))
    return out


def probes():
    p=Controller('learner');rows=[]
    for t,c in enumerate(cases(0)):
        q=p.choose(4,c.explore,c.draw);high=p.choose(28,c.explore,c.draw)
        a=c.reports[q];b=1-a
        chk=p.verify(c.cue,a);alt=p.verify(c.cue,b)
        rows.append(dict(t=t,buy_changed=int((q is None)!=(high is None)),check_changed=int(chk!=alt),
                         answer_changed=int((c.target if chk else a)!=(c.target if alt else b))))
        if c.price==4:
            act=c.target if chk else a;p.learn(q,a,act,act==c.target)
    return rows

if __name__=='__main__':
    rows=[]
    for sorting in (False,True):
        for seed in range(64):
            batch,trace=benchmark(seed,sorting);rows.extend(batch)
            if seed==0 and not sorting:save('investigation-trace.csv',trace)
    save('investigation.csv',rows);save('effects.csv',intervals(rows));save('probes.csv',probes())
