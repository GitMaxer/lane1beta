"""Wave53: exact component-level connectome factoring and evidence-backed
cross-context structural priors. Storage shares immutable byte strings only.
A motif joins the reusable consensus only while >=2 independently validated
live UIDs retain the matching positive contact instance. No credit copied.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import numpy as np
from contextual_topological_engrams import TopologyStore, image_copy, image_digest, same
from contextual_engrams import FALLBACK

# Group structural identity with contact generation; floats remain separate.
GROUPS=((0,2),(1,),(3,),(4,))


class FactorizedConnectomeStore(TopologyStore):
    """Fixed base, exact independent pools for structure, weight, signed
    credit, importance. Keys contain actual bytes, so equality cannot alias
    through hash collisions. Sparse index can be serialized as uint32 row,
    uint8 group mask, uint32 pool ID per changed group. Pool dictionaries are
    convertible to deterministic dense ID arrays; Python overhead excluded.
    """
    def __init__(self,base,n,policy):
        super().__init__(base,n,policy,dense=False)
        self.pool={};self.refs=Counter()

    def _release(self,uid):
        old=self.banks.pop(uid,None)
        for group_keys in (old or {}).values():
            for key in group_keys:
                self.refs[key]-=1
                if not self.refs[key]:
                    del self.refs[key];del self.pool[key]

    def materialize(self,uid):
        self._allowed(uid)
        out=image_copy(self.base)
        for row,keys in self.banks.get(uid,{}).items():
            for key in keys:
                group=key[0]
                for field,data in zip(GROUPS[group],self.pool[key]):
                    out[field][row]=np.frombuffer(data,dtype=out[field].dtype)
        return out

    def commit(self,uid,img):
        self._allowed(uid)
        if uid in self.archives:raise ValueError("quarantined bank immutable")
        self._validate(img)
        if (img[0].shape!=self.base[0].shape or not same((img[0][:self.zrows],img[2][:self.zrows]),
                                                       (self.base[0][:self.zrows],self.base[2][:self.zrows]))):
            raise ValueError("zonal identity changed")
        rows={}
        for group,fields in enumerate(GROUPS):
            changed=np.zeros(len(img[0]),bool)
            for i in fields:
                v=np.uint64 if img[i].dtype==np.int64 else np.uint32
                changed|=np.any(img[i].view(v)!=self.base[i].view(v),axis=1)
            for row in np.flatnonzero(changed):
                r=int(row);payload=tuple(img[i][r].tobytes() for i in fields)
                key=(group,payload)
                if key not in self.pool:self.pool[key]=payload
                self.refs[key]+=1;rows.setdefault(r,[]).append(key)
        self._release(uid)
        self.banks[uid]={r:tuple(keys) for r,keys in rows.items()}
        assert same(self.materialize(uid),img)
        return image_digest(img)

    @property
    def numeric_bytes(self):
        return self.base_bytes+sum(sum(map(len,p)) for p in self.pool.values())
    @property
    def index_bytes(self):
        return sum(5+4*len(keys) for bank in self.banks.values() for keys in bank.values())
    @property
    def shared_rows(self):
        # Shared component refs (not entire five-field rows).
        return sum(n-1 for n in self.refs.values())
    @property
    def shared_structure_refs(self):
        return sum(n-1 for k,n in self.refs.items() if k[0]==0)
    @property
    def shared_component_bytes(self):
        return sum((n-1)*sum(map(len,self.pool[k])) for k,n in self.refs.items())

    def portable_groups(self):
        """Actual deterministic binary layout, separate group ID spaces.
        Self-describing container header not counted in both comparators.
        """
        pool=[];ids={}
        for group in range(len(GROUPS)):
            keys=sorted(k for k in self.pool if k[0]==group)
            for i,k in enumerate(keys):
                ids[k]=i;pool.extend(self.pool[k])
        index=[]
        for uid,bank in sorted(self.banks.items()):
            # Bank boundary and UID are shared outer metadata in both stores.
            for row,keys in sorted(bank.items()):
                mask=sum(1<<k[0] for k in keys)
                index.append(row.to_bytes(4,"little")+bytes((mask,))+
                             b"".join(ids[k].to_bytes(4,"little") for k in keys))
        a=b"".join(pool);b=b"".join(index)
        assert len(a)+self.base_bytes==self.numeric_bytes and len(b)==self.index_bytes
        return a,b


@dataclass(frozen=True)
class MotifWitness:
    uid:int
    source:int
    target:int
    slot:int
    generation:int
    cutoff:int
    validated_at:int
    mean_gain:float


class MotifConsensus:
    """Bounded provenance of causally accepted contacts. No weights or
    router state, no inferred context labels. Only ACTIVE donor UIDs count.
    Each donor witness must still match its current graph and generation.
    """
    def __init__(self,limit=96,min_donors=2):
        if type(limit) is not int or not 1<=limit<=512 or type(min_donors) is not int or not 2<=min_donors<=8:
            raise ValueError("consensus bounds")
        self.limit=limit;self.min_donors=min_donors;self.entries=OrderedDict()

    def observe(self,w):
        if (type(w) is not MotifWitness or w.uid<0 or min(w.source,w.target,w.slot,w.generation,w.cutoff)<0
            or w.source==w.target or w.generation<1 or w.validated_at<=w.cutoff
            or not np.isfinite(w.mean_gain) or w.mean_gain<=0):
            raise ValueError("witness domain")
        # Replacing a physical slot invalidates the old generation even
        # when its old target is later reintroduced.
        for key in list(self.entries):
            u,s,k=key
            if (u,s,k)==(w.uid,w.source,w.slot):del self.entries[key]
        key=(w.uid,w.source,w.slot)
        self.entries[key]=w
        while len(self.entries)>self.limit:self.entries.popitem(last=False)

    def forget(self,uid):
        for k in list(self.entries):
            if k[0]==uid:del self.entries[k]

    def live(self,store,exclude=None):
        active=set(store.occupants.values())
        images={}
        out=[]
        for v in self.entries.values():
            if v.uid not in active or v.uid==exclude:continue
            if v.uid not in images:images[v.uid]=store.materialize(v.uid)
            t,w,g,_,_=images[v.uid];r=store.zrows+v.source;k=v.slot
            if int(t[r,k])==v.target and int(g[r,k])==v.generation and float(w[r,k])>0:
                out.append(v)
        return out

    def candidates(self,uid,ranking,store):
        live=self.live(store,uid)
        by={}
        for witness in live:by.setdefault((witness.source,witness.target),{})[witness.uid]=witness
        return [(n,tuple(sorted(v.values(),key=lambda x:x.uid))) for n in ranking
                if len(v:=by.get((n.source,n.target),{}))>=self.min_donors]

    def motifs(self,store):
        by={}
        for v in self.live(store):by.setdefault((v.source,v.target),set()).add(v.uid)
        return tuple(sorted((s,t,tuple(sorted(u))) for (s,t),u in by.items() if len(u)>=self.min_donors))

    @property
    def payload_bytes(self):
        # Seven integer fields (int64) + float64 gain, fixed portable format.
        return 64*len(self.entries)
