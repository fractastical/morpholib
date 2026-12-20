"""Bits per sample except for normalized LZ76 and CP."""
from collections import Counter
from math import log2
import csv


def save(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def entropy(x):
    counts=Counter(x); n=sum(counts.values())
    return sum(v/n*log2(n/v) for v in counts.values())


def lz76(x):
    # Shortest new phrase; permit overlapping copies from a strictly earlier start.
    s=''.join(map(str,x)); i=count=0
    while i<len(s):
        j=i+1
        while j<len(s) and s[i:j] in s[:j-1]: j+=1
        i=j;count+=1
    return count*log2(len(s))/len(s)


def features(x):
    left,right=x[:-1],x[1:]
    cond=entropy(zip(left,right))-entropy(left)
    return dict(H=entropy(x),H1=cond,MI=entropy(right)-cond,LZ=lz76(x))


def transfer(cues,outputs):
    # Input arrives before output in each trial. Condition on preceding output.
    p,y=outputs[:-1],outputs[1:];u=cues[1:]
    return entropy(zip(p,y))+entropy(zip(p,u))-entropy(p)-entropy(zip(p,u,y))
