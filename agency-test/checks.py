import unittest,csv,itertools,json,random,hashlib
from pathlib import Path
from collect import samples,SOURCES
from passive import replay,models,features
from active import Policy,trial,hidden
from metrics import entropy,transfer,lz76,save


def rows(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

class Tests(unittest.TestCase):
    def test_sources(self):
        data=list(map(json.loads,Path('signals.jsonl').read_text().splitlines()))
        self.assertEqual({(d['source'],d['seed']) for d in data},set(itertools.product(SOURCES,range(2))))
        self.assertEqual({d['provider'] for d in data if d['source']=='quantum'},{'anu','quantis'})
        snap={(r['source'],int(r['seed'])):r['digest'] for r in rows('passive') if r['stride']=='1'}
        for d in data:self.assertEqual(hashlib.sha256(bytes(map(int,d['bits']))).hexdigest(),snap[d['source'],d['seed']])
        self.assertEqual(snap['human',0],snap['human',1]);self.assertEqual(len(set(snap.values())),15)
        d=dict(durationMs=120000,intervalMs=200,changes=[dict(atMs=0,on=False),dict(atMs=201,on=True),dict(atMs=600,on=False)])
        self.assertEqual(samples(d)[:5],'00100')
    def test_replay(self):
        for n in range(10):
            for x in itertools.product(range(2),repeat=n):self.assertEqual(replay(x),list(x))
    def test_metrics(self):
        self.assertAlmostEqual(entropy([0,1]),1)
        self.assertAlmostEqual(features([0,1]*100)['H1'],0)
        self.assertAlmostEqual(transfer([0]*100,[0,1]*50),0)
        self.assertAlmostEqual(transfer([0,0,1,1]*100+[0],[0,0,1,1]*100+[0]),1)
        self.assertAlmostEqual(lz76([0]*16),.5)
        for n in range(2,9):
            for bits in itertools.product((0,1),repeat=n):
                i=c=0
                while i<n:
                    size=1
                    while i+size<n and any(bits[k:k+size]==bits[i:i+size] for k in range(i)):size+=1
                    i+=size;c+=1
                import math
                self.assertAlmostEqual(lz76(bits),c*math.log2(n)/n)
    def test_intervention(self):
        for seed in range(64):
            f=list(trial(seed,'fixed'));a=list(trial(seed,'adaptive'))
            self.assertEqual(f[1]['restore'],1);self.assertEqual(a[3]['late'],1)
            self.assertEqual(f[2]['accuracy'],0);self.assertEqual(f[3]['flip_z'],0)
            h={(r['mode'],r['access']):r['accuracy'] for r in hidden(seed)}
            for access in ['sham','sensor']:self.assertEqual(h['wire',access],h['fixed',access])
            for m in ['replay','random']:self.assertEqual(h[m,'sham'],h[m,'sensor'])
        self.assertEqual(len(rows('active')),1024);self.assertEqual(len(rows('hidden')),640)
    def test_guesses(self):
        for scope,target in [('api',[2,3,3]),('all',[3,4,2])]:
            self.assertEqual([sum(float(r['credit']) for r in rows('guesses') if r['scope']==scope and int(r['stride'])==s) for s in (1,2,4)],target)
    def test_projection(self):
        table={(r['policy'],r['projection']):float(r['delta']) for r in rows('causal')}
        self.assertEqual(table['hold','output'],.5);self.assertEqual(table['hold','cue'],-.5)
        self.assertEqual(table['track','output'],-.5)

if __name__=='__main__':unittest.main()
