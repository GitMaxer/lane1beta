"""Source-qualified, mutable complex-phase relation memory.

Working width is REAL dimensions (256 or 512), not number of local vertices.
Theta: frozen key basis and learned role permutations. M: superposed phase
statistics and separate, revocable witness journal. No endpoint catalog.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np


def freeze(a, dtype):
    a = np.ascontiguousarray(a, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def hashparts(*parts):
    h = sha256()
    for part in parts:
        b = part.tobytes() if isinstance(part,np.ndarray) else str(part).encode()
        h.update(len(b).to_bytes(8,'little')); h.update(b)
    return h.hexdigest()


def unit(x):
    x = np.asarray(x)
    with np.errstate(over='ignore',invalid='ignore'):
        mag=np.abs(x)
    if x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(mag).all() or np.any(mag<1e-8):
        raise ValueError('finite nonzero phases required')
    return freeze(x/mag,'<c8')


def vector(x, width):
    x = np.asarray(x)
    if x.shape != (width//2,) or not np.isfinite(x).all() or not np.allclose(abs(x),1,atol=2e-6):
        raise ValueError('unit complex state of declared real width required')
    return freeze(x,'<c8')


@dataclass(frozen=True)
class Theta:
    width: int
    contexts: tuple
    roles: tuple
    keys: np.ndarray
    permutations: np.ndarray

    def __post_init__(self):
        contexts,roles=tuple(self.contexts),tuple(self.roles)
        if any(type(v) is not str or not v or len(v)>256 for v in contexts+roles):
            raise ValueError('bounded context/role identity required')
        object.__setattr__(self,'contexts',contexts);object.__setattr__(self,'roles',roles)
        n = len(contexts)*len(roles)
        d = self.width//2
        if self.width not in (256,512) or not n or len(set(self.contexts))!=len(self.contexts) or len(set(self.roles))!=len(self.roles):
            raise ValueError('invalid binding inventory')
        k = freeze(self.keys,'<f4'); p = freeze(self.permutations,'<i4')
        if k.shape!=(n,n) or not np.allclose(k@k.T,np.eye(n),atol=2e-6):
            raise ValueError('orthogonal binding keys')
        if p.shape!=(len(self.roles),d) or any(not np.array_equal(np.sort(r),np.arange(d)) for r in p):
            raise ValueError('role permutations')
        object.__setattr__(self,'keys',k);object.__setattr__(self,'permutations',p)

    @property
    def pin(self):
        return hashparts('hmce2.phase-theta.v1',self.width,self.contexts,self.roles,self.keys,self.permutations)

    def index(self,context,role):
        return self.contexts.index(context)*len(self.roles)+self.roles.index(role)

    def perm(self,role):
        return self.permutations[self.roles.index(role)]


def learn_theta(width,contexts,roles,pairs,seed):
    """Learn a role's cross-coordinate correspondence from paired observations.
    A greedy one-to-one assignment, not a known ground truth permutation.
    Group-disjoint acquisition occurs later. Fit phases are discarded.
    """
    d=width//2; perms=[]
    for role in roles:
        samples=pairs[role]
        groups={g for g,_,_ in samples}
        if len(groups)<3 or len(groups)!=len(samples):
            raise ValueError('three distinct calibration groups required')
        x=np.stack([vector(x,width) for _,x,_ in samples])
        y=np.stack([vector(y,width) for _,_,y in samples])
        cross=np.abs(y.T@x.conj())/len(x)
        p=np.full(d,-1); used=np.zeros(d,bool)
        for pos in np.argsort(-cross.ravel(),kind='stable'):
            a,b=divmod(int(pos),d)
            if p[a]<0 and not used[b]:
                p[a]=b;used[b]=True
            if used.all():break
        perms.append(p)
    n=len(contexts)*len(roles);q,_=np.linalg.qr(np.random.default_rng(seed).normal(size=(n,n)))
    return Theta(width,tuple(contexts),tuple(roles),q,perms)


@dataclass(frozen=True)
class Witness:
    context: str
    role: str
    group: str
    source: str
    x: np.ndarray
    y: np.ndarray
    origin: str = 'external'

    @property
    def pin(self):
        return hashparts('hmce2.witness.v1',self.context,self.role,self.group,self.source,self.origin,self.x,self.y)


@dataclass(frozen=True)
class Read:
    status: str
    cue: np.ndarray
    witnessed: np.ndarray | None
    inferred: np.ndarray | None
    factual_mask: np.ndarray
    inferred_mask: np.ndarray
    source_pins: tuple
    memory_pin: str
    coherence: float
    cue_origin: str
    inference_pins: tuple
    execution_permitted: bool = False


class Memory:
    """M changes with experience; key/role operator parameters never mutate.
    Group names and origins are DECLARED experiment receipts, not authentication.
    Each context/role key addresses distributed phase statistics, not an answer.
    """
    def __init__(self,theta,*,read_only=False):
        self.theta=theta
        self.read_only=read_only
        self._events={}
        self._revoked=set()
        self._groups=set()
        self._sources=set()
        self._contents=set()
        self._role_index={}
        self._exact_index={}
        self._bundle=np.zeros((len(theta.keys),theta.width//2),dtype='<c8')
        self._counts=np.zeros(len(theta.keys),dtype='<i4')

    @property
    def pin(self):
        return hashparts(self.theta.pin,self._bundle,self._counts,tuple(sorted(self._events)),tuple(sorted(self._revoked)))

    @property
    def bundle(self):
        return freeze(self._bundle,'<c8')

    def _contribution(self,w):
        return w.y*w.x[self.theta.perm(w.role)].conj()

    def acquire(self,w):
        if self.read_only or w.origin!='external':return False
        i=self.theta.index(w.context,w.role)
        w=Witness(w.context,w.role,w.group,w.source,vector(w.x,self.theta.width),vector(w.y,self.theta.width),w.origin)
        if any(type(v) is not str or not v or len(v)>256 for v in (w.group,w.source)):
            raise ValueError('source and independent group required')
        group=(w.context,w.role,w.group)
        source=(w.context,w.role,w.source)
        content=hashparts(w.context,w.role,w.x,w.y)
        if w.pin in self._events or w.pin in self._revoked or group in self._groups or source in self._sources or content in self._contents:return False
        self._events[w.pin]=w;self._groups.add(group);self._sources.add(source);self._contents.add(content)
        self._bundle+=self.theta.keys[i,:,None]*self._contribution(w)[None,:]
        self._counts[i]+=1
        self._role_index.setdefault((w.context,w.role),set()).add(w.pin)
        for inverse,z in ((False,w.x),(True,w.y)):
            key=(w.context,w.role,inverse,hashparts(z))
            self._exact_index.setdefault(key,set()).add(w.pin)
        return True

    def revoke(self,pin):
        if self.read_only or pin not in self._events or pin in self._revoked:return False
        w=self._events[pin];i=self.theta.index(w.context,w.role)
        self._bundle-=self.theta.keys[i,:,None]*self._contribution(w)[None,:]
        self._counts[i]-=1; self._revoked.add(pin)
        self._role_index[w.context,w.role].remove(pin)
        for inverse,z in ((False,w.x),(True,w.y)):
            key=(w.context,w.role,inverse,hashparts(z))
            self._exact_index[key].remove(pin)
            if not self._exact_index[key]:del self._exact_index[key]
        return True

    def active(self,context,role):
        return tuple(self._events[p] for p in sorted(self._role_index.get((context,role),())))

    def operator(self,context,role):
        try:i=self.theta.index(context,role)
        except ValueError:return None,0.,'unknown_context_or_role'
        n=int(self._counts[i])
        if n<2:return None,0.,'insufficient_groups'
        # Distributed superposition -> unbind. Per-event target vectors and
        # exact witness table are NOT accessed to compute this operator.
        m=self.theta.keys[i]@self._bundle/n
        c=float(np.mean(abs(m)))
        if np.min(abs(m))<.70 or c<.90:return None,c,'conflict_or_unstable'
        return unit(m),c,'inferred'

    def read(self,x,context,role,*,inverse=False,cue_origin="observed"):
        if cue_origin not in ("observed","inferred"):raise ValueError("cue origin")
        x=vector(x,self.theta.width); d=len(x)
        phase,c,status=self.operator(context,role)
        factual=None; inferred=None;pins=()
        # Exact observation lane, separate from distributed inference. Only
        # active matching evidence; disagreement never resolves via prediction.
        if cue_origin=="observed" and context in self.theta.contexts and role in self.theta.roles:
            same=[self._events[p] for p in sorted(self._exact_index.get((context,role,inverse,hashparts(x)),()))]
            same=[w for w in same if np.array_equal(x,w.y if inverse else w.x)]
            if same:
                ys=[w.x if inverse else w.y for w in same]
                pins=tuple(sorted(w.pin for w in same))
                if all(np.array_equal(ys[0],y) for y in ys[1:]):
                    factual=ys[0]  # witnessed, not independently corroborated truth
                else:status='witness_conflict';phase=None
        if phase is not None:
            p=self.theta.perm(role)
            inferred=unit((x*phase.conj())[np.argsort(p)] if inverse else x[p]*phase)
        return Read(status,x,factual,inferred,freeze(np.full(d,factual is not None),bool),
                    freeze(np.full(d,inferred is not None),bool),pins,self.pin,c,cue_origin,
                    tuple(sorted(w.pin for w in self.active(context,role))) if inferred is not None else ())

    def compose(self,x,context,roles):
        """No intermediate IDs or endpoint catalogue. Order is consequential."""
        trace=[]
        for i,role in enumerate(roles):
            r=self.read(x,context,role,cue_origin="observed" if i==0 else "inferred");trace.append(r)
            if r.inferred is None:return tuple(trace)
            x=r.inferred
        return tuple(trace)

    def payload(self):
        """Deterministic cost receipt incl. witness vectors and all metadata.
        Not advertised as a production HKB wire codec.
        """
        meta=json.dumps(dict(version='hmce2.phase-memory.v1',theta=self.theta.pin,
            contexts=self.theta.contexts,roles=self.theta.roles,width=self.theta.width,
            events=[(p,w.context,w.role,w.group,w.source,w.origin,p in self._revoked)
                    for p,w in sorted(self._events.items())]),sort_keys=True,separators=(',',':')).encode()
        return (len(meta).to_bytes(8,'little')+meta+self._bundle.tobytes()+self._counts.tobytes()+
                b''.join(w.x.tobytes()+w.y.tobytes() for _,w in sorted(self._events.items())))

    @classmethod
    def from_payload(cls,theta,raw,*,read_only=False):
        """Rebuild sparse provenance indexes and verify stored statistics.
        Serialized rows are not newly authenticated external observations.
        """
        if type(raw) is not bytes or not 8<len(raw)<=64*1024*1024:
            raise ValueError('invalid memory size')
        n=int.from_bytes(raw[:8],'little')
        if not 0<n<=len(raw)-8:raise ValueError('invalid metadata length')
        meta=json.loads(raw[8:8+n])
        if set(meta)!={'version','theta','contexts','roles','width','events'} or (
            meta['version'],meta['theta'],meta['contexts'],meta['roles'],meta['width'])!=(
            'hmce2.phase-memory.v1',theta.pin,list(theta.contexts),list(theta.roles),theta.width):
            raise ValueError('wrong memory schema or theta')
        m=cls(theta);offset=8+n;b=m._bundle.nbytes;c=m._counts.nbytes;d=theta.width//2
        if type(meta['events']) is not list or len(raw)!=offset+b+c+len(meta['events'])*d*16:
            raise ValueError('invalid memory row count')
        bundle=np.frombuffer(raw[offset:offset+b],dtype='<c8').reshape(m._bundle.shape)
        counts=np.frombuffer(raw[offset+b:offset+b+c],dtype='<i4')
        offset+=b+c;revoked=[]
        for row in meta['events']:
            if type(row) is not list or len(row)!=7 or type(row[-1]) is not bool:raise ValueError('bad witness metadata')
            pin,context,role,group,source,origin,rev=row
            x=np.frombuffer(raw[offset:offset+d*8],dtype='<c8');offset+=d*8
            y=np.frombuffer(raw[offset:offset+d*8],dtype='<c8');offset+=d*8
            w=Witness(context,role,group,source,x,y,origin)
            if w.pin!=pin or not m.acquire(w):raise ValueError('bad witness pin or duplicate')
            if rev:revoked.append(pin)
        for pin in revoked:m.revoke(pin)
        if not np.array_equal(m._counts,counts) or not np.allclose(m._bundle,bundle,rtol=1e-5,atol=1e-5):
            raise ValueError('inconsistent distributed statistics')
        m._bundle=bundle.copy();m.read_only=read_only
        if m.payload()!=raw:raise ValueError('noncanonical memory serialization')
        return m

    @property
    def theta_bytes(self):
        return self.theta.keys.nbytes+self.theta.permutations.nbytes+len(repr((self.theta.contexts,self.theta.roles)).encode())
