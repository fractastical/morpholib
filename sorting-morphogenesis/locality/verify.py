"""Independent invariants and replay tests; run with assertions enabled."""
import csv, itertools, unittest
from actors import Cell,Wire,line
from run import fixture,simulate,paired,error,agg,dg,CASES,original,controlled,CellStatus

def read(name):
    with open(name) as f:return list(csv.DictReader(f))

def independent_dg(path):
    turns=[]
    for x in path:
        if turns and turns[-1]==x:continue
        if len(turns)>=2 and (x-turns[-1])*(turns[-1]-turns[-2])>0:turns.pop()
        turns.append(x)
    gains=[(x-z)/(y-x) for x,y,z in zip(turns,turns[1:],turns[2:]) if x<y>z]
    return sum(gains)/max(len(gains),1)

class TestLocality(unittest.TestCase):
    def test_route(self):
        for n in range(2,10):
            for p,q in itertools.permutations(range(n),2):
                init=fixture(n,7,'S2');path=[init]
                w=Wire(lambda:path.append([a.cell for a in sites]))
                sites=line(init,'C',w);sites[p].walk(q)
                target=init.copy();target[p],target[q]=init[q],init[p]
                self.assertEqual(path[-1],target)
                self.assertEqual(w.swaps,2*abs(p-q)-1)
                self.assertEqual(w.frames,6*abs(p-q)-4)
                for x,y in zip(path,path[1:]):
                    diff=[j for j in range(n) if x[j]!=y[j]]
                    self.assertEqual(diff[-1]-diff[0],1)
    def test_prefix(self):
        for perm in itertools.permutations(range(1,5)):
            for mask in range(16):
                cells=[Cell(k,'I',bool(mask>>j&1)) for j,k in enumerate(perm)]
                mem,_=original(cells);w=Wire(lambda:None);sites=line(cells,'D',w)
                for j,s in enumerate(sites):
                    self.assertFalse(any(hasattr(s,a) for a in ['pos','size','address']))
                    self.assertEqual(mem[j].is_enable_to_move(),not j or sites[j-1].prefix()[0])
                self.assertRaises(AssertionError,w.rpc,sites[0],sites[2],'read')
    def test_dg(self):
        for x in itertools.product(range(4),repeat=6):self.assertAlmostEqual(dg(x),independent_dg(x))
    def test_registered(self):
        rows=read('runs.csv');self.assertEqual(len(rows),3600)
        by={(int(r['n']),int(r['seed']),r['case'],r['mode']):r for r in rows}
        for n,i,c in itertools.product((12,24,48),range(30),CASES):
            a,b,r,d,e=[by[n,i,c,m] for m in 'ABCDE']
            self.assertEqual(a['trace'],b['trace']);self.assertEqual(a['trace'],r['trace']);self.assertEqual(d['trace'],e['trace'])
            for x in [a,b,r,d,e]:
                self.assertTrue(x['success']=='1' or int(x['steps'])==12*n*n)
                self.assertEqual(x['success']=='1',int(x['residual'])==0)
                if x!=a:self.assertEqual(int(x['bits']),64*int(x['messages']))
            for x in [r,d,e]:self.assertLessEqual(int(x['max_span']),1)
            if c=='M1':self.assertEqual(a['final'],d['final'])
            if c in ['B0','B2','I0','I2']:self.assertEqual(a['trace'],d['trace'])
            if i==0:
                for x in paired((n,i,c)):
                    for k,v in x.items():
                        if k!='seconds':self.assertEqual(str(v),by[n,i,c,x['mode']][k])
    def test_ce(self):
        rows=read('ce.csv');self.assertEqual(len(rows),60)
        for n in '456':
            for t in ['raw','swap']:
                def delta(k,m):return next(float(r['delta']) for r in rows if (r['n'],r['step'],r['kind'],r['mode'])==(n,t,k,m))
                self.assertAlmostEqual(delta('B','A'),delta('S','D'))
                self.assertAlmostEqual(delta('S','A'),delta('S','C'))
                self.assertLess(delta('S','A'),0)
                self.assertEqual(delta('B','A')>0,t=='swap')

if __name__=='__main__':unittest.main()
