"""Research streaming exact-radius source index with epoch-bound reads.
Single-owner serialized commits; not a native owner transaction.
"""
from packed import MIH,WIDTH
class MutableMIH(MIH):
    def __init__(self,codes=None,parts=8):
        super().__init__(codes or {},parts);self.epoch=0
        # Stable sets allow constant-average posting deletion.
        self.tables=[{k:set(v) for k,v in t.items()} for t in self.tables]
    def _keys(self,code):
        if type(code) is not int or not 0<=code<(1<<WIDTH):raise ValueError('invalid code')
        return [(code>>(self.width*i))&self.mask for i in range(self.parts)]
    def edit(self,eid,code,expected_epoch):
        """code=None removes eid; new/changed code inserts or replaces.
        Stage touched posting buckets, then commit as one serial mutation.
        Same code is idempotent and does not advance version.
        """
        if expected_epoch!=self.epoch:raise ValueError('stale epoch')
        if type(eid) is not int or eid<0:raise ValueError('invalid owner')
        old=self.codes.get(eid)
        if code is None and old is None:raise ValueError('missing owner')
        if code==old:return self.epoch
        a=self._keys(old) if old is not None else None
        b=self._keys(code) if code is not None else None
        updates=[]
        for i,t in enumerate(self.tables):
            touched=set(([a[i]] if a is not None else [])+([b[i]] if b is not None else []))
            for k in touched:
                nxt=set(t.get(k,()))
                if a is not None and k==a[i]:
                    if eid not in nxt:raise ValueError('stale posting')
                    nxt.remove(eid)
                if b is not None and k==b[i]:nxt.add(eid)
                updates.append((i,k,nxt))
        # Prepared without mutating index; serialized callers must link
        # publication of this epoch with native owner/receipt commit.
        for i,k,nxt in updates:
            if nxt:self.tables[i][k]=nxt
            else:self.tables[i].pop(k,None)
        if code is None:del self.codes[eid]
        else:self.codes[eid]=code
        self.epoch+=1
        return self.epoch
    def radius(self,q,r,k=5,expected_epoch=None):
        if expected_epoch is not None and expected_epoch!=self.epoch:raise ValueError('stale epoch')
        self._keys(q)
        r=super().radius(q,r,k);r['epoch']=self.epoch;return r
