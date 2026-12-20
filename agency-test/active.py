"""Simulated interventions. No calls to remote controllers or leaderboard."""
import random
import numpy as np
from metrics import entropy,transfer,save

MODES=('fixed','adaptive','random','replay')
PHASES=('identity','disturbance','inversion','xor')

def bitstream(seed,n):
    rng=random.Random(seed)
    return [rng.randrange(2) for _ in range(n)]

class Policy:
    def __init__(self,mode):
        self.mode=mode;self.table={}

    def action(self,x,z,plant,noise,replay):
        if self.mode=='adaptive':return self.table.get((x,z),x)
        if self.mode=='fixed':return plant ^ int(plant!=x)
        if self.mode=='random':return noise
        if self.mode=='replay':return replay
        raise ValueError(self.mode)

    def reward(self,x,z,a,correct):
        if self.mode=='adaptive':self.table[x,z]=a if correct else 1-a


def trial(seed,mode):
    # Independent streams; the same arrays across policies and interventions.
    xs,zs,noise,replay,flips=[bitstream(seed+1000*k,512) for k in range(1,6)]
    agent=Policy(mode);plant=0
    for block,name in enumerate(PHASES):
        correct=[];restore=[];actions=[];cues=[];cx=[];cz=[]
        for i in range(128*block,128*(block+1)):
            x,z=xs[i],zs[i]
            goal=(x,x,1-x,x^z)[block]
            args=(plant,noise[i],replay[i])
            a=agent.action(x,z,*args)
            cx.append(agent.action(1-x,z,*args)!=a)
            cz.append(agent.action(x,1-z,*args)!=a)
            actions.append(a);cues.append(2*x+z)
            correct.append(a==goal);agent.reward(x,z,a,a==goal)
            plant=a
            if block==1 and flips[i]:
                # Corrupt output after acting; one extra control step, hold goal/cues fixed.
                plant=1-plant
                if a==goal:
                    plant=agent.action(x,z,plant,noise[(i+1)%512],replay[(i+1)%512])
                    restore.append(plant==goal)
        yield dict(seed=seed,mode=mode,phase=name,early=np.mean(correct[:16]),late=np.mean(correct[-64:]),
                   accuracy=np.mean(correct),restore=np.mean(restore) if restore else '',opportunities=len(restore),
                   flip_x=np.mean(cx),flip_z=np.mean(cz),transfer=transfer(cues,actions))


def hidden(seed):
    hidden,sham,noise,replay=[bitstream(seed+1000*k,256) for k in range(6,10)]
    for access in ('sensor','sham'):
        for mode in (*MODES,'wire'):
            agent=Policy(mode);out=[]
            for i,target in enumerate(hidden):
                x=target if access=='sensor' else sham[i]
                a=x if mode=='wire' else agent.action(x,0,0,noise[i],replay[i])
                out.append(a);agent.reward(x,0,a,a==target)
            yield dict(seed=seed,mode=mode,access=access,accuracy=np.mean(np.equal(out,hidden)),
                       mutual=entropy(out)+entropy(hidden)-entropy(zip(out,hidden)))


def estimate(data,groups,metrics):
    result=[];indices=np.random.default_rng(291).integers(0,64,(10000,64))
    for group in sorted({tuple(r[k] for k in groups) for r in data}):
        rows=[r for r in data if tuple(r[k] for k in groups)==group]
        assert [r['seed'] for r in rows]==list(range(64))
        for metric in metrics:
            if all(r[metric]=='' for r in rows):continue
            v=np.array([r[metric] for r in rows],float)
            assert np.isfinite(v).all()
            lo,hi=np.percentile(v[indices].mean(1),[2.5,97.5])
            result.append(dict(group='/'.join(group),metric=metric,mean=v.mean(),low=lo,high=hi))
    return result


def run():
    a=[r for seed in range(64) for mode in MODES for r in trial(seed,mode)]
    h=[r for seed in range(64) for r in hidden(seed)]
    save('active.csv',a);save('hidden.csv',h)
    intervals=estimate(a,['phase','mode'],['early','late','accuracy','restore','flip_x','flip_z','transfer'])
    intervals+=estimate(h,['access','mode'],['accuracy','mutual'])
    diffs=[]
    for seed in range(64):
        x={(r['phase'],r['mode']):r for r in a if r['seed']==seed}
        y={(r['access'],r['mode']):r for r in h if r['seed']==seed}
        for phase,metric,m,n in [('disturbance','restore','fixed','replay'),('xor','late','adaptive','fixed'),('inversion','late','adaptive','fixed')]:
            diffs.append(dict(seed=seed,label=f'{phase}/{metric}/{m}-{n}',delta=x[phase,m][metric]-x[phase,n][metric]))
        for mode in (*MODES,'wire'):
            diffs.append(dict(seed=seed,label=f'sensor-sham/{mode}',delta=y['sensor',mode]['accuracy']-y['sham',mode]['accuracy']))
    save('intervals.csv',intervals+estimate(diffs,['label'],['delta']))

if __name__=='__main__':run()
