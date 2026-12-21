import unittest, csv, itertools
from collections import Counter
from investigate import Controller,simulate,cases,benchmark,probes,intervals,save


def freeze():
    # Exploratory follow-up: reconstruct the learner's state at the change point.
    results=[]
    for seed in range(64):
        seq=list(cases(seed));rows=simulate(seq,'learner');p=Controller('learner')
        for r in rows[:256]:p.learn(r['channel'],r['report'],r['answer'],r['correct'])
        plan=[]
        for c in seq:
            q=p.choose(c.price,c.explore,c.draw)
            plan.append((q,q is not None and p.verify(c.cue,c.reports[q])))
        frozen=simulate(seq,'yoked',plan)
        for name,block in [('updating',rows),('frozen',frozen)]:
            part=block[256:];bought=[r for r in part if r['channel'] is not None]
            results.append(dict(seed=seed,policy=name,net=sum(r['net'] for r in part)/256,
                         useful=sum(r['channel']==r['good'] for r in bought)/len(bought)))
    return results

class Checks(unittest.TestCase):
    def test_mechanisms(self):
        rows=probes();self.assertEqual(sum(r['answer_changed'] for r in rows),125)
        self.assertTrue(all(r['buy_changed'] and r['check_changed'] for r in rows))
    def test_channels(self):
        for seed in range(64):
            seq=list(cases(seed));a=simulate(seq,'learner');b=simulate(seq,'noCheck')
            self.assertEqual([r['channel'] for r in a],[r['channel'] for r in b])
            for r in a:
                self.assertEqual(r['price']==4,r['channel'] is not None)
                self.assertEqual(r['check'],r['channel'] is not None and r['cue']!=r['report'])
                self.assertAlmostEqual(r['net'],r['correct']-.2*r['check']-.01*r['price']*(r['channel'] is not None))
            self.assertEqual(seq[255].good,1-seq[256].good)
    def test_blind(self):
        seq=list(cases(1));trial=simulate(seq,'learner')
        from dataclasses import replace
        for i in range(0,512,23):
            c=seq[i];other=replace(c,target=1-c.target,good=1-c.good,reports=c.reports[::-1]);r=simulate(seq[:i]+[other],'learner')[-1]
            self.assertEqual(r['channel'],trial[i]['channel'])
    def test_summary(self):
        rows=[]
        for task,seed in itertools.product((False,True),range(64)):
            batch,_=benchmark(seed,task);rows.extend(batch);d={x['policy']:x for x in batch}
            if task:self.assertEqual(d['bubble']['accuracy'],1)
            else:
                for k in ['check','query']:self.assertEqual(d['learner'][k],d['yoked'][k])
        with open('effects.csv') as f:expected=list(csv.DictReader(f))
        self.assertEqual([{k:str(v) for k,v in row.items()} for row in intervals(rows)],expected)

if __name__=='__main__':
    save('frozen.csv',freeze());unittest.main()
