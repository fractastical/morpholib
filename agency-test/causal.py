"""Uniform intervention over (previous output, cue). No passive data fitted."""
import numpy as np
import itertools
from metrics import save


def cp(t):
    assert np.allclose(t.sum(axis=1),1) and np.min(t)>=0
    def h(x):return -(x*np.log2(np.maximum(1e-50,x))).sum(axis=-1)
    return (h(t.mean(0))-h(t).mean())/np.log2(len(t))


def run():
    rows=[];states=list(itertools.product(range(2),repeat=2))
    for name,policy in [('constant',lambda a,x:0),('hold',lambda a,x:a),('random',lambda a,x:.5),('track',lambda a,x:x)]:
        t=np.array([[(policy(a,x) if b else 1-policy(a,x))/2 for b,z in states] for a,x in states])
        for axis,key in enumerate(('output','cue')):
            p=np.eye(2)[[s[axis] for s in states]]
            macro=p.T@t@p/2
            rows.append(dict(policy=name,projection=key,micro=cp(t),macro=cp(macro),delta=cp(macro)-cp(t)))
    save('causal.csv',rows)

if __name__=='__main__':run()
