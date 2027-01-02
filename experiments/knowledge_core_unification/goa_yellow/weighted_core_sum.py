"""Exact weighted positive/complement degree-potential arithmetic.

Active capacities only. For active group i, d_i=a_i-1+sum positive caps =
U-1-sum nonpositive OTHER caps. U is exact current inventory total, not a
tightened cardinality cap. Choice is charged; smaller term count does not
guarantee smaller total work.
"""
from dataclasses import dataclass

MODES=('positive','complement','minimum')

@dataclass
class SumStats:
    active_builds: int=0
    active_updates: int=0
    positive_calls: int=0
    complement_calls: int=0
    terms: int=0

class ActiveCaps:
    def __init__(self,caps,m,stats):
        self.caps=caps;self.total=0;self.active=0
        m.pay(2);stats.active_builds+=1
        for i,a in enumerate(caps):
            m.pay(2);m.need(type(a) is int and a>=0,'active_capacity')
            if a:
                m.pay(1,2);self.total+=a;self.active|=1<<i
    def drop(self,i,m,stats):
        # Actual mutation must update sum+active together before later bounds.
        m.pay(4,4);a=self.caps[i]
        m.need(a>0 and bool(self.active&(1<<i)),'inactive_drop')
        self.total-=a;self.active&=~(1<<i);self.caps[i]=0;stats.active_updates+=1


def potential_degree(rows,nonadj,i,active,m,mode,stats):
    if mode not in MODES:raise ValueError('sum mode')
    m.pay(2,2);a=active.caps[i]
    m.need(a>0 and bool(active.active&(1<<i)),'inactive_degree')
    if mode=='minimum':
        m.pay(4,4);p=rows[i]&active.active;c=nonadj[i]&active.active
        pc=p.bit_count();cc=c.bit_count()
        positive=pc<=cc;mask=p if positive else c;terms=pc if positive else cc
    elif mode=='positive':
        m.pay(2,2);mask=rows[i]&active.active;terms=mask.bit_count();positive=True
    else:
        m.pay(2,2);mask=nonadj[i]&active.active;terms=mask.bit_count();positive=False
    m.pay(4)
    if positive:stats.positive_calls+=1
    else:stats.complement_calls+=1
    stats.terms+=terms;value=0
    while mask:
        m.pay(2,4);bit=mask&-mask;j=bit.bit_length()-1;mask^=bit;value+=active.caps[j]
    return a-1+value if positive else active.total-1-value
