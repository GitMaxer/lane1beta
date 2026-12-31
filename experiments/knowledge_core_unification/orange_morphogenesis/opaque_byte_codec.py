"""M424: reversible full BPE merge geometry over opaque byte IDs.
The native encoder's base cutoff hides some regular transformations. This
separate source-bound map expands through *all* known merge edges, learns
edits in the finest source alphabet and re-collapses with native merge
ranks before exact native address binding. No target label or decoder lookup
is consulted; predicted token identities are derived, not supplied.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from types import MappingProxyType

@dataclass(frozen=True)
class ByteCodec:
    children:object
    rank:object
    pin:str
    def expand(self,ids):
        ids=tuple(ids);out=[]
        if not ids or any(type(i)is not int or i<0 for i in ids):raise ValueError('explicit opaque token identities')
        stack=list(reversed(ids))
        while stack:
            i=stack.pop()
            if i<256:out.append(i)
            elif i in self.children:stack.extend(reversed(self.children[i]))
            else:raise ValueError('unresolved full BPE leaf')
            if len(out)+len(stack)>512:raise ValueError('bounded source length required')
        return tuple(out)
    def collapse(self,leaves):
        x=tuple(leaves)
        if not x or len(x)>512 or any(type(i)is not int or not 0<=i<256 for i in x):raise ValueError('canonical opaque byte sequence')
        while len(x)>1:
            available=[(self.rank[p][0],p,self.rank[p][1])for p in zip(x,x[1:])if p in self.rank]
            if not available:break
            _,pair,merged=min(available);out=[];i=0
            while i<len(x):
                if i+1<len(x)and (x[i],x[i+1])==pair:out.append(merged);i+=2
                else:out.append(x[i]);i+=1
            x=tuple(out)
        return x

def build_codec(encoder):
    voc=encoder.vocab;children={};ranks={}
    for (x,y),r in sorted(encoder.bpe_ranks.items(),key=lambda z:z[1]):
        if x not in voc or y not in voc or x+y not in voc:continue
        a,b,c=int(voc[x]),int(voc[y]),int(voc[x+y]);pair=(a,b)
        if c<256 or a>=c or b>=c or c in children or pair in ranks:raise ValueError('noncanonical GPT2 ranked merge graph')
        children[c]=pair;ranks[pair]=(int(r),c)
    pin=sha256(json.dumps(sorted((a,b,r,c)for (a,b),(r,c)in ranks.items()),separators=(',',':')).encode()).hexdigest()
    return ByteCodec(MappingProxyType(children),MappingProxyType(ranks),pin)
