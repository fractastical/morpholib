"""Fetch only the pinned upstream Python dependencies. No import until verified."""
import hashlib, pathlib, sys, urllib.request

REV = '1fd2bd5921c1f6b423a71f691d5189106a8a1020'
ROOT = pathlib.Path(__file__).resolve().parent

def verify(download=False):
    dest = ROOT/'.upstream/modules/multithread'
    dest.mkdir(parents=True,exist_ok=True)
    for line in (ROOT/'upstream.sha256').read_text().splitlines():
        digest,name=line.split()
        f=dest/name
        if not f.exists() and download:
            with urllib.request.urlopen(f'https://raw.githubusercontent.com/Zhangtaining/cell_research/{REV}/modules/multithread/{name}',timeout=30) as r:
                f.write_bytes(r.read())
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Absent or incorrect {name}; run python fetch.py')
    sys.path.insert(0,str(ROOT/'.upstream'))

if __name__=='__main__': verify(True)
