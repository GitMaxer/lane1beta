"""R17 detached observed typed-lineage C64 navigation, never source inference."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,weakref
import numpy as np
from ziwago.memory.native_knowledge_core import HarmonicCode,Layout

RANKS=('d__','p__','c__','o__','f__','g__','s__')
GROUPS=((0,1,2),(3,4),(5,6))
WIDTHS=(24,24,16)
ROLE_SLICES=(slice(0,24),slice(24,48),slice(48,64))
RANK_EDGES=(0,8,16,24,36,48,56,64)
RANK_SLICES=tuple(slice(a,b) for a,b in zip(RANK_EDGES,RANK_EDGES[1:]))
METHODS=('global_hdc','role_hdc','rank_slots','fpe_role_half','fpe_role_one')
LAYOUT=Layout()

def checked_prefix(lineage):
    p=tuple(lineage)
    if not 1<=len(p)<=7 or any(not isinstance(s,str) or not s.startswith(r) or len(s)<=3 or any(c in s for c in (';','\t','\n')) for s,r in zip(p,RANKS)):raise ValueError('invalid explicit typed prefix')
    return p

def prefix_fingerprint(p):
    p=checked_prefix(p)
    h=hashlib.sha256(b'GEO11:prefix-fingerprint:v1\0'+';'.join(p).encode('utf-8')).digest()
    return int.from_bytes(h[:8],'little') or 1

def fingerprint56(p):
    p=checked_prefix(p);z=np.zeros(7,dtype='<u8')
    for i in range(len(p)):z[i]=prefix_fingerprint(p[:i+1])
    return z.tobytes()

def audit_fingerprints(lineages):
    seen={}
    for p in lineages:
        p=checked_prefix(p)
        for k in range(1,len(p)+1):
            v=p[:k];h=prefix_fingerprint(v)
            if h in seen and seen[h]!=v:raise ValueError('source prefix fingerprint collision; refuse')
            seen[h]=v
    return len(seen)

def source_inventory_sha(prefixes,archive_sha):
    h=hashlib.sha256(b'R17:source-inventory:v1\0'+archive_sha.encode()+b'\0')
    for p in prefixes:h.update(';'.join(p).encode()+b'\n')
    return h.hexdigest()

@dataclass(frozen=True,eq=False)
class PrefixPin:
    prefix:tuple
    fingerprint:bytes
    archive_sha:str
    inventory_sha:str
    issuer:object

class ObservedPrefixInventory:
    """Static authority fixture, explicit observed rank prefix rows only.

    The compact 56-byte fingerprints are checked against original literal
    identities and pinned provenance. Numeric navigation cannot mint a pin.
    Issued pins are owner-specific; no source mutation/runtime mapping here.
    """
    def __init__(self,lineages,depth,archive_sha):
        if type(depth) is not int or not 1<=depth<=7:raise ValueError('typed rank depth')
        if not isinstance(archive_sha,str) or len(archive_sha)!=64 or any(c not in '0123456789abcdef' for c in archive_sha):raise ValueError('archive SHA')
        prefixes=[]
        for x in lineages:
            p=checked_prefix(x)
            if len(p)<depth:raise ValueError('source lacks requested explicit depth')
            prefixes.append(p[:depth])
        self.prefixes=tuple(sorted(set(prefixes)));self.depth=depth;self.archive_sha=archive_sha
        if not self.prefixes:raise ValueError('empty source inventory')
        self.inventory_sha=source_inventory_sha(self.prefixes,archive_sha)
        self._index={p:i for i,p in enumerate(self.prefixes)}
        self.fingerprints=np.frombuffer(b''.join(fingerprint56(p) for p in self.prefixes),dtype='<u8').reshape(-1,7)
        if len(set(map(bytes,self.fingerprints)))!=len(self.prefixes):raise ValueError('inventory fingerprint collision')
        self._issuer=object();self._pins=weakref.WeakSet()
    def position(self,p):
        p=checked_prefix(p)
        if len(p)!=self.depth or p not in self._index:raise ValueError('prefix not directly observed in current source inventory')
        return self._index[p]
    def issue(self,p):
        i=self.position(p);q=PrefixPin(self.prefixes[i],self.fingerprints[i].tobytes(),self.archive_sha,self.inventory_sha,self._issuer);self._pins.add(q);return q
    def qualify(self,pin,candidate_index):
        if not isinstance(pin,PrefixPin) or pin not in self._pins or pin.issuer is not self._issuer or pin.archive_sha!=self.archive_sha or pin.inventory_sha!=self.inventory_sha:raise ValueError('foreign or unissued source prefix pin')
        if type(candidate_index) is not int or not 0<=candidate_index<len(self.prefixes):raise ValueError('invalid candidate index')
        return pin.prefix==self.prefixes[candidate_index] and pin.fingerprint==self.fingerprints[candidate_index].tobytes()

def _seedbytes(seed,tag,parts):
    return b'R17:C64:v1\0'+str(seed).encode()+b'\0'+tag.encode()+b'\0'+';'.join(parts).encode('utf-8')

def _signed(prefix,width,seed,tag):
    b=hashlib.shake_256(_seedbytes(seed,tag,prefix)).digest((width+7)//8)
    return (2*np.unpackbits(np.frombuffer(b,dtype=np.uint8))[:width].astype(np.float64)-1)/np.sqrt(width)

def _gaussian(prefix,width,seed,tag):
    b=hashlib.sha256(_seedbytes(seed,tag,prefix)).digest()
    rng=np.random.default_rng(int.from_bytes(b[:16],'little'));v=rng.normal(size=width)
    return v/np.linalg.norm(v)

def _phase(parts,m,seed,tag):
    b=hashlib.shake_256(_seedbytes(seed,tag,parts)).digest(4*m)
    u=(np.frombuffer(b,dtype='<u4').astype(np.float64)+.5)/2**32
    return 2*np.pi*(u-.5)

def _anchor(role,seed):
    return _signed(('empty',),WIDTHS[role],seed,f'anchor:{role}')

def _nonzero(v,role,seed):
    if not np.isfinite(v).all():raise ValueError('nonfinite code')
    return v if np.linalg.norm(v)>1e-12 else _anchor(role,seed)

def encode(prefix,method,seed):
    """Produce actual typed canonical HarmonicCode (64 FP32 scalars)."""
    p=checked_prefix(prefix)
    if method not in METHODS:raise ValueError('unsupported C64 navigation method')
    if type(seed) is not int:raise ValueError('typed seed')
    if method=='global_hdc':
        v=sum((_signed(p[:i+1],64,seed,'global-prefix') for i in range(len(p))),np.zeros(64))
        fields=[_nonzero(v[s],r,seed) for r,s in enumerate(ROLE_SLICES)]
    elif method=='role_hdc':
        fields=[]
        for r,(g,d) in enumerate(zip(GROUPS,WIDTHS)):
            v=sum((_signed(p[:i+1],d,seed,f'role-prefix:{r}') for i in g if i<len(p)),np.zeros(d))
            fields.append(_nonzero(v,r,seed))
    elif method=='rank_slots':
        v=np.zeros(64)
        for i in range(len(p)):
            sl=RANK_SLICES[i];v[sl]=_gaussian(p[:i+1],sl.stop-sl.start,seed,f'rank-slot:{i}')
        fields=[_nonzero(v[s],r,seed) for r,s in enumerate(ROLE_SLICES)]
    else:
        alpha=.5 if method=='fpe_role_half' else 1.;fields=[]
        for r,(g,d) in enumerate(zip(GROUPS,WIDTHS)):
            m=d//2;state=np.ones(m,dtype=np.complex128);acc=np.zeros(m,dtype=np.complex128)
            freq=_phase(('depth',),m,seed,f'depth-frequency:{r}')
            for i,token in enumerate(p):
                # Ordered cumulative multiplicative phase prefix. Typed rank
                # label and prior prefix orientation remain part of the code.
                state*=np.exp(1j*alpha*_phase((token,),m,seed,f'typed-token:{r}'))
                if i in g:acc+=state*np.exp(1j*freq*(i+1))
            v=np.empty(d,dtype=np.float64);v[::2]=acc.real;v[1::2]=acc.imag
            fields.append(_nonzero(v,r,seed))
    return HarmonicCode.from_fields(LAYOUT,fields)

def encode_array(prefix,method,seed):
    return np.concatenate(encode(prefix,method,seed).fields)

def score_dimensions(method,depth):
    if method=='global_hdc':return 64
    if method=='rank_slots':return RANK_EDGES[depth]
    return sum(d for g,d in zip(GROUPS,WIDTHS) if g[0]<depth)

def _cos_matrix(c,q):
    # Navigation only: BLAS FP32, no approximate source authority.
    den=np.linalg.norm(c,axis=1)[:,None]*np.linalg.norm(q,axis=1)[None,:]
    num=c@q.T
    valid=den>1e-12
    return np.clip(np.divide(num,den,out=np.zeros_like(num),where=valid),-1.,1.)

def navigation_scores(method,depth,candidates,queries):
    c=np.asarray(candidates);q=np.asarray(queries)
    if method not in METHODS or type(depth)is not int or not 1<=depth<=7 or c.ndim!=2 or q.ndim!=2 or c.shape[1]!=64 or q.shape[1]!=64 or c.dtype!=np.float32 or q.dtype!=np.float32 or not np.isfinite(c).all() or not np.isfinite(q).all():raise ValueError('typed C64 candidate/query geometry')
    if method=='global_hdc':return _cos_matrix(c,q)
    if method=='rank_slots':
        # Negative squared Euclidean distance of unit rank slots:
        # ||u-v||²=2-2*cos(u,v), exact ordering equivalent, no deeper slot read.
        score=np.zeros((len(c),len(q)),dtype=np.float32)
        for sl in RANK_SLICES[:depth]:score+=2*_cos_matrix(c[:,sl],q[:,sl])-2
        return score/depth
    sels=[s for g,s in zip(GROUPS,ROLE_SLICES) if g[0]<depth]
    return sum((_cos_matrix(c[:,s],q[:,s]) for s in sels),np.zeros((len(c),len(q)),dtype=np.float32))/len(sels)

def deterministic_noise(lineage,depth,mode,seed):
    b=hashlib.sha256(_seedbytes(seed,f'query-noise:{depth}:{mode}',lineage)).digest()
    r=np.random.default_rng(int.from_bytes(b[:16],'little'));v=r.normal(size=64)
    return (v/np.linalg.norm(v)).astype(np.float32)

def perturb(code,lineage,depth,mode,seed,regime):
    v=np.asarray(code,dtype=np.float32)
    if v.shape!=(64,)or not np.isfinite(v).all():raise ValueError('C64 query')
    if regime.startswith('noise:'):
        frac=float(regime.split(':',1)[1])
        if frac not in (0.,.05,.1,.25,.5):raise ValueError('predeclared noise regime only')
        return (v+np.float32(frac*np.linalg.norm(v))*deterministic_noise(lineage,depth,mode,seed)).astype(np.float32)
    z=v.copy()
    if regime=='swap_roles':z[:24]=v[24:48];z[24:48]=v[:24];return z
    if regime in ('phase_pi','phase_2pi'):
        theta=np.pi if regime=='phase_pi' else 2*np.pi
        re=v[:24:2];im=v[1:24:2];z[:24:2]=np.cos(theta)*re-np.sin(theta)*im;z[1:24:2]=np.sin(theta)*re+np.cos(theta)*im
        return z
    raise ValueError('unknown predeclared perturbation')

def retagged_alias(p):
    p=checked_prefix(p);a,b=(1,4)if len(p)>=5 else(0,len(p)-1)
    if a==b:raise ValueError('alias requires two typed ranks')
    q=list(p);q[a]=RANKS[a]+p[b][3:];q[b]=RANKS[b]+p[a][3:]
    return checked_prefix(q)
