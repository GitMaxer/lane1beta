"""Exact packed Hamming and fixed-radius multi-index on same 128-bit source code.
No owner text/answer IDs in ranking. Radius exact by pigeonhole; may return <k.
"""
import heapq,itertools,functools,collections
WIDTH=128
def pack(x):
    bits=(x.detach().flatten()>0).tolist()
    if len(bits)!=WIDTH:raise ValueError('width')
    return sum(int(v)<<i for i,v in enumerate(bits))
def flat_knn(codes,q,k=5):
    return heapq.nsmallest(k,((int(code^q).bit_count(),eid) for eid,code in codes.items()))
@functools.lru_cache(maxsize=32)
def masks(width,t):
    return tuple(sum(1<<i for i in c) for d in range(t+1) for c in itertools.combinations(range(width),d))
class MIH:
    def __init__(self,codes,parts=8):
        if WIDTH%parts or parts<1:raise ValueError('partition')
        self.codes=dict(codes);self.parts=parts;self.width=WIDTH//parts
        self.mask=(1<<self.width)-1;self.tables=[collections.defaultdict(list) for _ in range(parts)]
        for eid,c in self.codes.items():
            for i,t in enumerate(self.tables):t[(c>>(self.width*i))&self.mask].append(eid)
    def radius(self,q,r,k=5):
        if type(r) is not int or not 0<=r<=WIDTH:raise ValueError('radius')
        t=r//self.parts
        if t>3:raise ValueError('bounded prototype limits substring enumeration')
        ms=masks(self.width,t);ids=set();inspected=0
        for i,table in enumerate(self.tables):
            s=(q>>(i*self.width))&self.mask
            for mask in ms:
                vals=table.get(s^mask,())
                ids.update(vals);inspected+=len(vals)
        ranked=heapq.nsmallest(k,((v,eid) for eid in ids if (v:=(self.codes[eid]^q).bit_count())<=r))
        return dict(ranked=ranked,n_candidates=len(ids),inspections=inspected,probe_count=len(ms)*self.parts,complete_topk=len(ranked)==k)
