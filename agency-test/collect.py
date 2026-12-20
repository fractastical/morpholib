"""Fetch the public labeled Four Lights API. No challenge creation or score posts."""
import urllib.request, urllib.error, json, time, pathlib, sys
URL='https://bioelectricity.net/api/four-lights/signals/generate'
SOURCES=('human','deterministic','random','quantum')

def samples(data):
    changes=data['changes']
    assert changes and changes[0]['atMs']==0 and data['durationMs']==120000 and data['intervalMs']==200
    assert all(type(c['on']) is bool and 0<=c['atMs']<120000 for c in changes)
    assert all(a['atMs']<=b['atMs'] for a,b in zip(changes,changes[1:]))
    j=0;bits=[]
    for t in range(0,120000,200):
        while j+1<len(changes) and changes[j+1]['atMs']<=t:j+=1
        bits.append(int(changes[j]['on']))
    return ''.join(map(str,bits))

def fetch(source,mode):
    payload=dict(source=source,durationMs=120000,intervalMs=200,quantumMode=mode)
    req=urllib.request.Request(URL,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','User-Agent':'Morpholib/1.0 (https://github.com/fractastical/morpholib)'})
    with urllib.request.urlopen(req,timeout=30) as r:data=json.load(r)
    assert data['source']==source
    p=data['provenance'];provider=p.get('quantumProvider','')
    if source=='quantum':assert provider==mode and 'simulat' not in p['method'].lower()
    return dict(source=source,method=p['method'],provider=provider,bits=samples(data))

if __name__=='__main__':
    out=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'fresh.jsonl')
    with out.open('x') as f:
        for seed in range(2):
            for source in SOURCES:
                modes=['anu','quantis'][::1 if seed==0 else -1] if source=='quantum' else ['mixed']
                for mode in modes:
                    try: row=fetch(source,mode)
                    except urllib.error.HTTPError as e:
                        print(source,mode,e.code,flush=True)
                        if e.code!=503:raise
                        continue
                    print(source,row['method'],row['provider'],flush=True)
                    print(json.dumps(dict(seed=seed,**row)),file=f,flush=True);break
