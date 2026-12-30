"""Research HDC pointer candidate store with revision/commitment gate.

Authority is external; keys here are synthetic explicit source records. The
registry keeps a commitment, not the clear pointer. Geometry never invents
source authority or a decoder answer.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import hashlib,json
import numpy as np

def require(c,m):
    if not c:raise ValueError(m)

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

@dataclass(frozen=True,order=True)
class Key:
    identity:str;role:str;context:str;relation:str;source:str
    def __post_init__(self):
        require(all(type(v)is str and 0<len(v)<=256 for v in asdict(self).values()),'bounded source key')

@dataclass(frozen=True)
class Entry:
    revision:int;commitment:str;shard:int

def commitment(key,revision,pointer):return digest([asdict(key),revision,pointer])

def atom(seed,domain,value,d):
    h=hashlib.sha256(json.dumps([seed,domain,value],separators=(',',':'),ensure_ascii=False).encode()).digest()
    g=np.random.default_rng(int.from_bytes(h[:16],'little'))
    return (g.integers(0,2,size=d,dtype=np.int8)*2-1).astype(np.int8)

def code(seed,key,d):
    require(type(key)is Key,'typed synthetic key')
    out=np.ones(d,dtype=np.int8)
    for k,v in asdict(key).items():out*=atom(seed,k,v,d)
    return out

class VersionedBundle:
    def __init__(self,seed,d,vocab,shards=1,route='hash',cap=None,allow_growth=False):
        require(type(seed)is int and type(d)is int and d>0 and type(vocab)is int and vocab>1 and type(shards)is int and shards>0,'shape')
        require(route in ('hash','balanced')and(cap is None or(type(cap)is int and cap>0))and type(allow_growth)is bool,'routing')
        self.seed=seed;self.d=d;self.vocab=vocab;self.route=route;self.cap=cap;self.allow_growth=allow_growth
        self.book=np.stack([atom(seed,'pointer',i,d)for i in range(vocab)]);self.book_float=self.book.astype(np.float32)
        require(len({v.tobytes()for v in self.book})==vocab,'pointer code collision')
        self.bundles=[np.zeros(d,dtype=np.int32)for _ in range(shards)];self.loads=[0 for _ in range(shards)]
        self.directory={};self.tombstones={};self.epoch=0
    def _pointer(self,v):require(type(v)is int and 0<=v<self.vocab,'pointer domain')
    def _rev(self,v):require(type(v)is int and v>=0,'revision domain')
    def _query_code(self,k):return code(self.seed,k,self.d)
    def _binding_code(self,kc,p):return kc*self.book[p]
    def _binding(self,k,p):return self._binding_code(self._query_code(k),p)
    def _score_code(self,q,kc):
        require(self.d*int(np.abs(q.astype(np.int64)).max())<2**23,'unsafe exact score')
        return self.book_float@(q.astype(np.float32)*kc.astype(np.float32))
    def _choose(self,k):
        if self.route=='hash':
            j=int(digest(asdict(k))[:16],16)%len(self.bundles)
            if self.cap is None or self.loads[j]<self.cap:return j
        else:
            j=min(range(len(self.loads)),key=lambda i:(self.loads[i],i))
            if self.cap is None or self.loads[j]<self.cap:return j
        if self.allow_growth:return len(self.bundles)
        return None
    def _checked(self,v):
        b=v.astype(np.int64)
        require(np.all(b<=np.iinfo(np.int32).max)and np.all(b>=np.iinfo(np.int32).min),'counter overflow')
        return b.astype(np.int32)
    def insert(self,k,rev,p):
        require(type(k)is Key and k not in self.directory,'existing or invalid source');self._rev(rev);self._pointer(p)
        require(rev>self.tombstones.get(k,-1),'stale source revision')
        j=self._choose(k)
        if j is None:return False
        binding=self._binding(k,p).astype(np.int64)
        old=self.bundles[j] if j<len(self.bundles) else np.zeros(self.d,dtype=np.int32)
        new=self._checked(old.astype(np.int64)+binding);e=Entry(rev,commitment(k,rev,p),j)
        if j==len(self.bundles):self.bundles.append(new);self.loads.append(0)
        else:self.bundles[j]=new
        self.loads[j]+=1;self.directory[k]=e;self.epoch+=1;return True
    def _old(self,k,rev,p):
        self._rev(rev);self._pointer(p);require(type(k)is Key and k in self.directory,'unknown source')
        e=self.directory[k];require(e.revision==rev and e.commitment==commitment(k,rev,p),'stale or foreign pointer proof');return e
    def replace(self,k,rev,old,new_rev,new):
        e=self._old(k,rev,old);self._rev(new_rev);self._pointer(new);require(new_rev>rev,'nonmonotone revision')
        j=e.shard;delta=self._binding(k,new).astype(np.int64)-self._binding(k,old).astype(np.int64)
        updated=self._checked(self.bundles[j].astype(np.int64)+delta);new_entry=Entry(new_rev,commitment(k,new_rev,new),j)
        self.bundles[j]=updated;self.directory[k]=new_entry;self.epoch+=1
    def retract(self,k,rev,p,tombstone):
        e=self._old(k,rev,p);self._rev(tombstone);require(tombstone>rev,'nonmonotone retraction')
        j=e.shard;updated=self._checked(self.bundles[j].astype(np.int64)-self._binding(k,p).astype(np.int64))
        self.bundles[j]=updated;self.loads[j]-=1;del self.directory[k];self.tombstones[k]=tombstone;self.epoch+=1
    def query(self,k,rev,*,diagnostics=False):
        require(type(k)is Key and type(diagnostics)is bool,'typed source/diagnostics');self._rev(rev)
        e=self.directory.get(k)
        if e is None or e.revision!=rev:return dict(status='unqualified',epoch=self.epoch)
        q=self.bundles[e.shard];scores=self._score_code(q,self._query_code(k))
        candidate=int(scores.argmax());top=int(scores[candidate])
        sd=scores.copy();sd[candidate]=-np.inf;margin=top-int(sd.max())
        ok=e.commitment==commitment(k,rev,candidate)
        # raw candidate is diagnostics only; no unverified pointer returned to caller.
        r=dict(status='verified'if ok else'candidate_refused',candidate=candidate if ok else None,margin=margin,epoch=self.epoch,revision=rev,key=asdict(k))
        if diagnostics:r['raw_candidate']=candidate
        return r
    def current_receipt(self,k,r):
        e=self.directory.get(k)
        return bool(e is not None and r.get('status')=='verified'and r.get('epoch')==self.epoch and r.get('revision')==e.revision and r.get('key')==asdict(k)and type(r.get('candidate'))is int and 0<=r['candidate']<self.vocab and e.commitment==commitment(k,e.revision,r['candidate']))
    def resolve(self,keys_revs):
        require(bool(keys_revs)and len({k for k,_ in keys_revs})==len(keys_revs),'duplicate/empty source set')
        # Caller's externally qualified sources must agree on ONE semantic slot;
        # geometry cannot declare sources independent or promote an authority.
        require(len({(k.identity,k.role,k.context,k.relation)for k,_ in keys_revs})==1,'foreign semantic scope')
        rows=[self.query(k,r)for k,r in keys_revs]
        if not all(z['status']=='verified'for z in rows):return dict(status='unresolved',pointer=None)
        values={z['candidate']for z in rows}
        return dict(status='verified'if len(values)==1 else'conflict',pointer=next(iter(values))if len(values)==1 else None)
    def logical_bytes(self):
        meta=json.dumps(dict(directory=[[asdict(k),asdict(v)]for k,v in sorted(self.directory.items())],tombstones=[[asdict(k),v]for k,v in sorted(self.tombstones.items())],loads=self.loads,epoch=self.epoch),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
        return dict(counter_bytes=sum(v.nbytes for v in self.bundles),codebook_bytes=self.book.nbytes,float_cache_bytes=self.book_float.nbytes,authority_json_bytes=len(meta))
