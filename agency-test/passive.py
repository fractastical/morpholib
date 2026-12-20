import json,random,sys,math,hashlib,pathlib
from metrics import features,save
from active import Policy,bitstream
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'sorting-morphogenesis/locality'))
from actors import Cell,Wire,line


def models(seed):
    rng=random.Random(seed+40000);n=48
    keys=list(range(n));rng.shuffle(keys);wire=Wire(lambda:None)
    sites=line([Cell(k,'B') for k in keys],'D',wire);swaps=[]
    for _ in range(600):
        k=wire.swaps;sites[rng.randrange(n)].activate(rng.random()<.5)
        swaps.append(int(wire.swaps!=k))
    yield 'bubble',swaps
    cells=bitstream(seed+41000,101);center=[]
    for _ in range(600):
        center.append(cells[50]);cells=[cells[i-1]^(v|cells[(i+1)%101]) for i,v in enumerate(cells)]
    yield 'rule30',center
    for mode in ['fixed','adaptive']:
        p=Policy(mode);out=[];plant=0
        for i,(x,z) in enumerate(zip(bitstream(seed+42000,600),bitstream(seed+43000,600))):
            plant=p.action(x,z,plant,0,0);out.append(plant)
            p.reward(x,z,plant,plant==(x if i<300 else x^z))
        yield mode,out


def replay(bits):
    state=0;table=list(bits)+[0];out=[]
    for _ in bits:
        out.append(table[state]);state=min(state+1,len(bits))
    return out


def run(file):
    rows=[];guesses=[];seen={}
    for seed in (0,1):
        api=[(r['source'],list(map(int,r['bits']))) for r in map(json.loads,pathlib.Path(file).read_text().splitlines()) if r['seed']==seed]
        for source,bits in api+list(models(seed)):
            assert len(bits)==600 and set(bits)<={0,1}
            for stride in (1,2,4):
                x=bits[::stride];y=replay(x);assert x==y and features(x)==features(y)
                key=hashlib.sha256(bytes(x)).hexdigest()
                rows.append(dict(source=source,seed=seed,stride=stride,repeat_of=seen.get(key,''),digest=key,**features(x)))
                seen.setdefault(key,f'{source}/{seed}/{stride}')
    for stride in (1,2,4):
        for scope in ('api','all'):
            subset=[r for r in rows if r['stride']==stride and (scope=='all' or r['source'] in ('human','random','deterministic','quantum'))]
            for r in subset:
                if r['seed']==0:continue
                distances={s['source']:math.sqrt(sum((r[k]-s[k])**2 for k in ('H','H1','MI','LZ'))) for s in subset if s['seed']==0}
                closest=sorted(k for k,v in distances.items() if math.isclose(v,min(distances.values()),abs_tol=1e-12))
                guesses.append(dict(stride=stride,scope=scope,source=r['source'],nearest='|'.join(closest),ties=len(closest),credit=int(r['source'] in closest)/len(closest)))
    save('passive.csv',rows);save('guesses.csv',guesses)

if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'signals.jsonl')
