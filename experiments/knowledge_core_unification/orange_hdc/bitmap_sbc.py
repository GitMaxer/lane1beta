"""Historical-only exact SBC threshold filter; no runtime/owner authority."""
from dataclasses import dataclass
import heapq,sys
from tools.probes.deep_research.historical_exact_dht import HistoricalExactDHT,_active,_match,_pack,_codes

def threshold(posts,maximum):
    """ge[t] is the set of row positions present in >=t distinct postings."""
    ge=[0]*(maximum+1)
    for i,p in enumerate(posts):
        for t in range(min(i+1,maximum),1,-1):ge[t]|=ge[t-1]&p
        if maximum:ge[1]|=p
    return tuple(ge)

def indices(mask):
    while mask:
        l=mask&-mask;yield l.bit_length()-1;mask^=l

@dataclass(frozen=True,slots=True,init=False)
class BitmapSBC:
    historical:HistoricalExactDHT
    postings:tuple
    group_counts:tuple
    index_bytes:int
    def __init__(self,history):
        if type(history)is not HistoricalExactDHT:raise ValueError('validated historical rows required')
        s,b,w=history.geometry;n=len(history._rows)
        # Bound actual dense bitmap payload, even when Python ints are sparse.
        if (s*b*w+b+1)*((n+7)//8)>16*1024*1024:raise ValueError('bitmap logical budget')
        width=(n+7)//8;post=[];counts=[bytearray(width)for _ in range(b+1)]
        for j in range(s):
            symbols=[[bytearray(width)for _ in range(2 if j==1 else w)]for _ in range(b)]
            for i,row in enumerate(history._rows):
                c=row.original_codes[j];byte=i//8;bit=1<<(i%8)
                if j==1:
                    active=_active(c,w);counts[active.bit_count()][byte]|=bit
                    for t in indices(active):symbols[t][1][byte]|=bit
                else:
                    for t,v in enumerate(c):symbols[t][v][byte]|=bit
            post.append(tuple(tuple(int.from_bytes(x,'little')for x in r)for r in symbols))
        posts=tuple(post);groups=tuple(int.from_bytes(x,'little')for x in counts)
        size=sum(sys.getsizeof(x)for p in posts for d in p for x in d)+sum(sys.getsizeof(x)for x in groups)
        object.__setattr__(self,'historical',history);object.__setattr__(self,'postings',posts);object.__setattr__(self,'group_counts',groups);object.__setattr__(self,'index_bytes',size)
    def candidates(self,q):
        s,b,w=self.historical.geometry
        if not _codes(q,s,b,w):raise ValueError('query geometry')
        out=[]
        for j,c in enumerate(q):
            if j==1:
                qa=_active(c,w);a=qa.bit_count()
                if not a:out.append(0);continue
                ge=threshold([self.postings[j][t][1]for t in indices(qa)],min(a,(a+b+4)//5))
                mask=0
                for count,g in enumerate(self.group_counts):
                    need=max(1,(a+count+4)//5)
                    if need<len(ge):mask|=g&ge[need]
                out.append(mask)
            else:
                need=(b+3)//4;out.append(threshold([self.postings[j][i][v]for i,v in enumerate(c)],need)[need])
        return tuple(out)
    def query(self,q,k=5,adaptive=True):
        if type(k)is not int or not 1<=k<=1024 or type(adaptive)is not bool:raise ValueError('query options')
        h=self.historical;s,b,w=h.geometry; masks=self.candidates(q); work=sum(m.bit_count()for m in masks)
        if adaptive and work>len(h._rows)*s*.25:return h._score(q,k),work,True
        packed=tuple(_pack(c,h._bits)for c in q);qa=_active(q[1],w)if s>1 else 0
        scores={};hits={}
        # Accumulate in native shard order, same scalar operation sequence.
        for j,mask in enumerate(masks):
            for i in indices(mask):
                eid,salience,codes,dg=h._packed[i]
                if j==1:
                    u=(qa|dg).bit_count();sim=(qa&dg).bit_count()/u if u else 0.
                else:sim=_match(packed[j],codes[j],b,h._bits,h._mask)/b
                if sim<.25:raise ArithmeticError('threshold filter false positive')
                scores[eid]=scores.get(eid,0.)+sim*(1.+.05*salience);hits[eid]=hits.get(eid,0)+1
        return tuple(heapq.nsmallest(k,((eid,sc,hits[eid])for eid,sc in scores.items()),key=lambda z:(-z[1],z[0]))),work,False
