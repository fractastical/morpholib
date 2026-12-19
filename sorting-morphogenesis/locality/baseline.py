from fetch import verify
verify()
from modules.multithread.BubbleSortCell import BubbleSortCell
from modules.multithread.SelectionSortCell import SelectionSortCell
from modules.multithread.InsertionSortCell import InsertionSortCell
from modules.multithread.MultiThreadCell import CellStatus
from modules.multithread.CellGroup import GroupStatus
from modules.multithread.StatusProbe import StatusProbe
from types import SimpleNamespace
from threading import Lock
import random

class Memory(list):
    reads=writes=0
    def __getitem__(self,k):
        self.reads+=1
        return super().__getitem__(k)
    def __setitem__(self,k,v):
        self.writes+=1
        return super().__setitem__(k,v)

class Probe(StatusProbe):
    # Don't keep copies of every instrumentation snapshot.
    def record_sorting_step(self,snapshot): pass
    def record_cell_type(self,snapshot): pass

class Sink:
    def append(self,x): pass

def original(cells):
    memory=Memory()
    probe=Probe()
    lock=Lock()
    group=SimpleNamespace(group_id=0,status=GroupStatus.ACTIVE)
    kinds=dict(B=BubbleSortCell,I=InsertionSortCell,S=SelectionSortCell)
    for i,c in enumerate(cells):
        a=kinds[c.kind](i,c.key,lock,(i,0),memory,(0,0),(len(cells)-1,0),probe,True,[0],Sink())
        a.group=group
        if c.frozen: a.set_cell_to_freeze()
        memory.append(a)
    return memory,probe

def controlled(memory,p,right):
    a=list.__getitem__(memory,p) # selection by harness is not a policy read
    if a.status==CellStatus.FREEZE: return
    # Upstream Bubble consumes a random side and a separate zero-probability error draw.
    old=random.random
    if a.cell_type=='Bubble': random.random=lambda: 0.25 if right else 0.75
    try: a.move()
    finally: random.random=old
