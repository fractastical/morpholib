"""Serial, synchronous message transactions. Only the harness holds the complete line.
Each RPC leg is a 64-bit frame; see README. Returned state is immutable.
"""
from typing import NamedTuple

class Cell(NamedTuple):
    key: int
    kind: str
    frozen: bool=False
    cursor: int=0

class Wire:
    def __init__(self, observe):
        self.frames=self.swaps=self.max_span=0
        self.observe=observe

    def rpc(self, src, dst, operation, *args):
        if src.mode!='B' and dst is not src.left and dst is not src.right:
            raise AssertionError('non-neighbor link')
        span=abs(src.pos-dst.pos) if src.mode=='B' else 1
        self.max_span=max(self.max_span,span)
        self.frames+=2  # request and response (including acknowledgement)
        return getattr(dst,operation)(*args)

class Site:
    def __init__(self,cell,wire,mode):
        self.cell=cell
        self.wire=wire
        self.mode=mode
        self.left=self.right=None

    def read(self):
        return self.cell.key,self.cell.frozen

    def replace(self,incoming):
        old=self.cell
        self.cell=incoming
        return old

    def exchange(self,other):
        self.cell=self.wire.rpc(self,other,'replace',self.cell)
        self.wire.swaps+=1
        self.wire.observe()

    def prefix(self):
        # Ordered reduction; a freeze resets the comparator, not an earlier failure.
        edge=self.left is None if self.mode=='D' else self.pos==0
        ok,last=(True,-1) if edge else self.wire.rpc(self,self.left,'prefix')
        if self.cell.frozen: return ok,-1
        return ok and last<=self.cell.key,self.cell.key

    def insert(self):
        if self.mode=='B':
            last=-1
            for j in range(self.pos):
                key,frozen=self.wire.rpc(self,self.address(j),'read')
                if not frozen and key<last: return
                last=-1 if frozen else key
        elif not self.wire.rpc(self,self.left,'prefix')[0]: return
        self.compare(self.left,True)

    def compare(self,other,left):
        if other is None: return
        key,_=self.wire.rpc(self,other,'read')
        if (self.cell.key<key if left else self.cell.key>key):
            self.exchange(other)

    def activate(self,right):
        if self.cell.frozen: return
        if self.cell.kind=='B':
            self.compare(self.right if right else self.left,not right)
        elif self.cell.kind=='I':
            if self.left is not None: self.insert()
        elif self.mode in ('D','E'):
            self.compare(self.left,True)
        else:
            self.select()

class IndexedSite(Site):
    def route(self,target):
        if self.pos==target: return self.read()
        hop=self.left if target<self.pos else self.right
        return self.wire.rpc(self,hop,'route',target)

    def walk(self,target):
        # At distance d>1, exchange, recursively transpose over d-1, undo first edge.
        hop=self.left if target<self.pos else self.right
        self.exchange(hop)
        if abs(self.pos-target)>1:
            self.wire.rpc(self,hop,'walk',target)
            self.exchange(hop)

    def select(self):
        t=self.cell.cursor
        if t==self.pos or t>=self.size: return
        key,frozen=(self.wire.rpc(self,self.address(t),'read') if self.mode=='B' else self.route(t))
        if frozen or self.cell.key>=key:
            self.cell=self.cell._replace(cursor=t+1)
        if self.cell.key<key:
            if self.mode=='B': self.exchange(self.address(t))
            else: self.walk(t)

def line(cells,mode,wire):
    assert mode in 'BCDE'
    cls=Site if mode=='D' else IndexedSite
    sites=[cls(c,wire,mode) for c in cells]
    for i,s in enumerate(sites):
        if i: s.left=sites[i-1]
        if i+1<len(sites): s.right=sites[i+1]
        if mode!='D': s.pos,s.size=i,len(sites)
        if mode=='B': s.address=sites.__getitem__
    return sites
