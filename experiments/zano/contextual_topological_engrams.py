"""Wave52 exact context-owned topology/weight/credit images over one base.
A shared immutable row pool deduplicates literal equal rows, never aliases
mutable bank state. Lifecycle identities are Wave49 generations; structural
slot generations are local to each UID. Numeric + portable index payload
accounting excludes Python allocation overhead.
"""
from collections import Counter,OrderedDict
from dataclasses import dataclass
import hashlib
import numpy as np
from self_organizing_context import LifePolicy
from contextual_engrams import FALLBACK
from recurrent_neurogenesis import RowEdit
from predictive_structural_intelligence import CausalCone,ConeCertificate

DTYPES=(np.int64,np.float32,np.int64,np.float32,np.float32)


def image_digest(image):
    h=hashlib.sha256()
    for a in image:h.update(a.tobytes())
    return h.hexdigest()


def image_copy(image):
    return tuple(a.copy() for a in image)


def same(a,b):
    return all(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes() for x,y in zip(a,b))


@dataclass(frozen=True)
class TopologyTransfer:
    kind: str
    uid: int
    slot: int|None
    digest: str
    restored: bool=False


class TopologyStore:
    """Five fields per absolute contact row: target, weight, generation,
    signed credit, importance. Zonal target/generation immutable. Pool key
    is content SHA256; exact bytes checked even on a hash collision. Bank
    materialization always returns writable independent arrays.
    """
    def __init__(self,base,n,policy=LifePolicy(),*,dense=False):
        if type(n) is not int or n<1 or type(policy) is not LifePolicy or type(dense) is not bool:
            raise ValueError("store policy")
        self.n,self.policy,self.dense=n,policy,dense
        self.base=image_copy(base)
        self._validate(self.base)
        self.zrows=len(self.base[0])-n
        if self.zrows<n or self.zrows%n or np.any(self.base[2][:self.zrows]):
            raise ValueError("zonal geometry")
        for a in self.base:a.flags.writeable=False
        self.occupants={}
        self.archives=OrderedDict()
        self.banks={}
        self.pool={}
        self.refs=Counter()

    def _validate(self,img):
        if len(img)!=5 or any(not isinstance(a,np.ndarray) or a.dtype!=t or a.ndim!=2
            or a.shape!=img[0].shape or not np.isfinite(a).all() for a,t in zip(img,DTYPES)):
            raise ValueError("graph image domain")
        t,w,g,s,i=img
        if (min(t.shape)<1 or len(t)<2*self.n or len(t)%self.n or t.size>2_000_000
                or np.any(t<0) or np.any(t>=self.n) or np.any(w<0) or np.any(w>1)
                or np.any(g<0) or np.any(i<0)):
            raise ValueError("graph image values")
        sums=w.astype(np.float64).sum(1)
        if not np.all((sums==0)|(abs(sums-1)<=2e-6)):raise ValueError("normalization")
        if np.any(s[w==0]!=0) or np.any(i[w==0]!=0):raise ValueError("vacancy credit")

    def _allowed(self,uid):
        if uid!=FALLBACK and uid not in self.occupants.values() and uid not in self.archives:
            raise ValueError("unknown UID")

    def uid(self,slot):
        if slot==FALLBACK:return FALLBACK
        if slot not in self.occupants:raise ValueError("unoccupied slot")
        return self.occupants[slot]

    def _release(self,uid):
        old=self.banks.pop(uid,None)
        if self.dense or old is None:return
        for key in old.values():
            self.refs[key]-=1
            if not self.refs[key]:
                del self.refs[key];del self.pool[key]

    def materialize(self,uid):
        self._allowed(uid)
        old=self.banks.get(uid)
        if old is None:return image_copy(self.base)
        if self.dense:return image_copy(old)
        out=image_copy(self.base)
        for r,k in old.items():
            for a,b in zip(out,self.pool[k]):a[r]=b
        return out

    def commit(self,uid,img):
        self._allowed(uid)
        if uid in self.archives:raise ValueError("quarantined bank immutable")
        self._validate(img)
        if (img[0].shape!=self.base[0].shape or not same((img[0][:self.zrows],img[2][:self.zrows]),
                                                       (self.base[0][:self.zrows],self.base[2][:self.zrows]))):
            raise ValueError("zonal identity changed")
        if self.dense:
            self.banks[uid]=image_copy(img)
            for a in self.banks[uid]:a.flags.writeable=False
        else:
            changed=np.zeros(len(img[0]),bool)
            for a,b in zip(img,self.base):
                changed|=np.any(a.view(np.uint32 if a.dtype==np.float32 else np.uint64)!=
                                b.view(np.uint32 if b.dtype==np.float32 else np.uint64),axis=1)
            rows={}
            # Acquire new refs before old ones are released.
            for j in np.flatnonzero(changed):
                r=int(j);row=tuple(a[r].copy() for a in img);key=image_digest(row)
                if key in self.pool:
                    if not same(self.pool[key],row):raise AssertionError("row digest collision")
                else:
                    for a in row:a.flags.writeable=False
                    self.pool[key]=row
                self.refs[key]+=1;rows[r]=key
            self._release(uid);self.banks[uid]=rows
        assert same(self.materialize(uid),img)
        return image_digest(img)

    def transfer(self,events,active):
        out=[]
        for e in events:
            if e.kind=="retire":
                if self.occupants.get(e.slot)!=e.uid:raise AssertionError("retire UID")
                sha=image_digest(self.materialize(e.uid));del self.occupants[e.slot]
                self.archives[e.uid]=None
                out.append(TopologyTransfer("quarantine",e.uid,e.slot,sha))
                while len(self.archives)>self.policy.archive_limit:
                    u=next(iter(self.archives));sha=image_digest(self.materialize(u))
                    del self.archives[u];self._release(u)
                    out.append(TopologyTransfer("archive_evict",u,None,sha))
            elif e.kind=="admit":
                if e.slot in self.occupants or e.uid in self.occupants.values():raise AssertionError("slot ABA")
                restored=e.uid in self.archives
                self.archives.pop(e.uid,None);self.occupants[e.slot]=e.uid
                out.append(TopologyTransfer("activate",e.uid,e.slot,image_digest(self.materialize(e.uid)),restored))
            elif e.kind=="expire":
                if e.uid in self.archives:
                    sha=image_digest(self.materialize(e.uid));del self.archives[e.uid];self._release(e.uid)
                    out.append(TopologyTransfer("archive_expire",e.uid,None,sha))
            elif e.kind not in ("candidate","candidate_merge"):
                # No active merges: learner/scheduler identity must not alias
                # even if byte images happen to match.
                raise ValueError("unsupported lifecycle merge")
        if self.occupants!=active:raise AssertionError("occupancy drift")
        return tuple(out)

    def digest(self):
        h=hashlib.sha256()
        for uid in sorted({FALLBACK,*self.occupants.values(),*self.archives}):
            h.update(str(uid).encode()+b":"+image_digest(self.materialize(uid)).encode())
        h.update(str(sorted(self.occupants.items())).encode());h.update(str(tuple(self.archives)).encode())
        return h.hexdigest()

    @property
    def base_bytes(self):return sum(a.nbytes for a in self.base)
    @property
    def numeric_bytes(self):
        if self.dense:return self.base_bytes+sum(a.nbytes for image in self.banks.values() for a in image)
        return self.base_bytes+sum(a.nbytes for row in self.pool.values() for a in row)
    @property
    def index_bytes(self):
        return 0 if self.dense else 36*sum(len(b) for b in self.banks.values())
    @property
    def retained_bytes(self):return self.numeric_bytes+self.index_bytes
    @property
    def shared_rows(self):return sum(n-1 for n in self.refs.values())


class PrefixCone(CausalCone):
    """Wave51 reachability with actual common nonzero boundary state.
    Differences start empty, reachable support starts at actual state >0.
    This is essential: a silent suffix may carry earlier marker activity.
    """
    def from_state(self,episode_id,pulses,credit,state):
        a=np.asarray(state,np.float32)
        if a.shape!=(self.n,) or not np.isfinite(a).all() or np.any(a<0) or np.any(a>2):
            raise ValueError("prefix boundary state")
        # Validate all pulse and credit domains via inherited method.
        self.classify(episode_id,pulses,credit)
        reach=set(np.flatnonzero(a>0).tolist());delta=set()
        for tick in pulses:
            after=self._expand(delta)
            if self.source in reach:after.update(self.adj[self.source])
            external=set()
            for z,s,v in tick:
                if v>0:external.update(self.zadj[z][s])
            reach=self._expand(reach)|external;delta=after
            assert delta<=reach
        keys={i for i,x in enumerate(credit) if x!=0}
        return ConeCertificate(episode_id,not bool(delta&keys),tuple(sorted(delta)),tuple(sorted(keys)),len(pulses))


class DonorRegistry:
    """Bounded reference to successfully installed contact identities. Only
    prioritize a donor when recipient independently nominates same direction.
    The recipient still creates its own generation and validates its edit.
    No weights, eligibility or unverified links transferred between contexts.
    """
    def __init__(self,limit=64):
        if type(limit) is not int or not 1<=limit<=256:raise ValueError("donor bound")
        self.limit=limit;self.entries=OrderedDict()

    def observe(self,uid,nomination):
        if uid==FALLBACK:return
        key=(nomination.source,nomination.target,uid)
        self.entries[key]=None;self.entries.move_to_end(key)
        while len(self.entries)>self.limit:self.entries.popitem(last=False)

    def forget(self,uid):
        for k in list(self.entries):
            if k[2]==uid:del self.entries[k]

    def candidates(self,uid,ranking):
        # Donor bonus only among candidates supported by local signed evidence.
        # Rank donor candidates before others, preserving original ties/order.
        def donors(n):
            return tuple(sorted(k[2] for k in self.entries if k[:2]==(n.source,n.target) and k[2]!=uid))
        return sorted(((n,donors(n)) for n in ranking),key=lambda q:not bool(q[1]))
