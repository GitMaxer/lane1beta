"""Exact query-local per-reduce weighted degree-sum cache.

Row mode chosen on first query. Symmetric quotient watchers update stored sums
when capacities decrease. No persistent HKB or cross-reduce cache. Correct
for both k-plex/QC degree upper arithmetic, not a support theorem transfer.
"""
from dataclasses import dataclass

MODES=('positive','complement','minimum')

@dataclass
class CacheStats:
    active_builds: int=0
    compiled_positive: int=0
    compiled_complement: int=0
    hits: int=0
    compile_terms: int=0
    updates: int=0
    watcher_terms: int=0
    invalidations: int=0

class DegreeSumCache:
    def __init__(self,rows,nonadj,caps,m,mode,stats):
        if mode not in MODES:raise ValueError('initial sum mode')
        self.rows=rows;self.nonadj=nonadj;self.caps=caps;self.mode=mode;self.stats=stats
        self.total=0;self.active=0;self.compiled=0;self.positive=0;self.complement=0
        m.pay(3+len(caps));self.sums=[0]*len(caps);stats.active_builds+=1
        for i,a in enumerate(caps):
            m.pay(2);m.need(type(a) is int and a>=0,'cache_capacity')
            if a:m.pay(1,2);self.total+=a;self.active|=1<<i
    def degree(self,i,m):
        m.pay(3,3);m.need(type(i) is int and 0<=i<len(self.caps),'cache_index')
        bit=1<<i;a=self.caps[i];m.need(a>0 and bool(self.active&bit),'cache_inactive_degree')
        if self.compiled&bit:
            m.pay(3,1);self.stats.hits+=1
            return a-1+self.sums[i] if self.positive&bit else self.total-1-self.sums[i]
        if self.mode=='minimum':
            m.pay(4,4);p=self.rows[i]&self.active;c=self.nonadj[i]&self.active;pc=p.bit_count();cc=c.bit_count()
            positive=pc<=cc;mask=p if positive else c;terms=pc if positive else cc
        elif self.mode=='positive':
            m.pay(2,2);mask=self.rows[i]&self.active;terms=mask.bit_count();positive=True
        else:
            m.pay(2,2);mask=self.nonadj[i]&self.active;terms=mask.bit_count();positive=False
        value=0
        while mask:
            m.pay(2,4);b=mask&-mask;j=b.bit_length()-1;mask^=b;value+=self.caps[j]
        # Publish only after full compilation/store work paid. A cutoff in
        # summation cannot install a partial cached row.
        m.pay(6,3);self.sums[i]=value;self.compiled|=bit
        if positive:self.positive|=bit;self.stats.compiled_positive+=1
        else:self.complement|=bit;self.stats.compiled_complement+=1
        self.stats.compile_terms+=terms
        return a-1+value if positive else self.total-1-value
    def decrease(self,j,new,m):
        # Atomic precharge: no cap or sum mutation until all watcher updates
        # and a possible invalidation affordable. Rows are symmetric from
        # the previous full true-twin parity audit.
        m.pay(5,2);m.need(type(j) is int and 0<=j<len(self.caps),'update_index')
        old=self.caps[j];m.need(type(new) is int and 0<=new<old,'nondecreasing_or_bad_cap')
        delta=old-new;bit=1<<j
        m.pay(3,5);watchers=((self.rows[j]&self.positive)|(self.nonadj[j]&self.complement))&self.active
        count=watchers.bit_count()
        m.pay(8+3*count,8+4*count)
        todo=watchers
        while todo:
            b=todo&-todo;i=b.bit_length()-1;todo^=b;self.sums[i]-=delta
            if self.sums[i]<0:raise AssertionError('negative cached degree sum')
        self.total-=delta;self.caps[j]=new
        if not new:
            self.active&=~bit
            if self.compiled&bit:
                self.compiled&=~bit;self.positive&=~bit;self.complement&=~bit;self.sums[j]=0;self.stats.invalidations+=1
        self.stats.updates+=1;self.stats.watcher_terms+=count
