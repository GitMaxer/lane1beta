"""Experimental nested typed geometric value, independent of cleanup.

The external observation witness is not part of C and is not an output
lookup. This module verifies derived bytes against an explicitly supplied
current witness; hashes bind bytes, not real-world truth or native authority.
"""
from dataclasses import dataclass
import hashlib,json,struct
import numpy as np

WIDTHS=(64,256,512)
BANDS=(32,96,128)
MAX_ID=(1<<32)-1
MAX_EPOCH=(1<<63)-1

def _strict_int(x,lo,hi):
    if type(x)is not int or not lo<=x<=hi:raise ValueError('bounded integer')
    return x
def _text(x):
    if type(x)is not str or not x or len(x.encode())>256:raise ValueError('bounded identity')
    return x
def _pin(x):
    if type(x)is not str or len(x)!=64 or any(c not in '0123456789abcdef'for c in x):raise ValueError('canonical SHA256')
    return x
def _json(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def _sha(b):return hashlib.sha256(b).hexdigest()

def phases(seed,ids,begin,end):
    """Stateless phase coordinates; deterministic on this numerical runtime."""
    _strict_int(seed,0,(1<<64)-1);_strict_int(begin,0,255);_strict_int(end,begin+1,256)
    ids=np.asarray(ids)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<0)or np.any(ids>MAX_ID):raise ValueError('bounded identity array')
    ids=ids.astype(np.uint64)[:,None];col=np.arange(begin,end,dtype=np.uint64)[None,:]
    with np.errstate(over='ignore'):
        x=ids*np.uint64(0x9E3779B97F4A7C15)+col*np.uint64(0xD1B54A32D192ED03)+np.uint64(seed)
        x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        x=x^(x>>np.uint64(31))
    angle=(x>>np.uint64(40)).astype(np.float64)*(2*np.pi/(1<<24))
    return (np.cos(angle)+1j*np.sin(angle)).astype('<c8')

@dataclass(frozen=True)
class TypedWitness:
    scope:str
    identity:str
    epoch:int
    archive_pin:str
    observations:tuple  # canonical tuples (role, sorted unique observed endpoints)
    def __post_init__(self):
        _text(self.scope);_text(self.identity);_strict_int(self.epoch,0,MAX_EPOCH);_pin(self.archive_pin)
        if type(self.observations)is not tuple or len(self.observations)>256:raise ValueError('bounded relations')
        last=-1
        for row in self.observations:
            if type(row)is not tuple or len(row)!=2:raise ValueError('canonical relation')
            r,ts=row;_strict_int(r,0,MAX_ID)
            if r<=last or type(ts)is not tuple or not 1<=len(ts)<=65535:raise ValueError('sorted unique nonempty relations')
            last=r;prev=-1
            for t in ts:
                _strict_int(t,0,MAX_ID)
                if t<=prev:raise ValueError('sorted unique endpoints')
                prev=t
    @property
    def pin(self):
        return _sha(_json(dict(scope=self.scope,identity=self.identity,epoch=self.epoch,archive_pin=self.archive_pin,observations=self.observations)))
    def by_role(self):return dict(self.observations)

def _allocation(obs,begin,cap,power):
    roles=sorted(obs)
    if not roles or len(roles)>cap:raise ValueError('too many roles for extension; explicit requalification required')
    weights=np.array([len(obs[r])**power for r in roles],float)
    raw=(cap-len(roles))*weights/weights.sum();length=1+np.floor(raw).astype(int)
    rank=np.argsort(-(raw-np.floor(raw)),kind='stable')
    length[rank[:cap-length.sum()]]+=1
    ends=np.r_[0,np.cumsum(length)]+begin
    return {r:(int(ends[i]),int(ends[i+1])) for i,r in enumerate(roles)}

def _validate_layout(layout,width):
    if type(layout)is not tuple or not layout or len(layout)>256:raise ValueError('canonical bounded chart spans')
    last=-1;segments=[];cap=width//2
    limits=[0,32,128,256]
    for row in layout:
        if type(row)is not tuple or len(row)!=2:raise ValueError('role spans')
        r,spans=row;_strict_int(r,0,MAX_ID)
        if r<=last or type(spans)is not tuple or not 1<=len(spans)<=3:raise ValueError('ordered chart roles')
        last=r;used=set();prev=-1
        for sp in spans:
            if type(sp)is not tuple or len(sp)!=2:raise ValueError('span tuple')
            a,b=sp;_strict_int(a,0,cap-1);_strict_int(b,a+1,cap)
            zone=next((k for k in range(3)if limits[k]<=a<b<=limits[k+1]),None)
            if zone is None or zone in used or a<=prev:raise ValueError('one span per immutable extension')
            used.add(zone);prev=a;segments.append((a,b))
    segments.sort()
    if segments[0][0]!=0 or segments[-1][1]!=cap or any(a[1]!=b[0]for a,b in zip(segments,segments[1:])):raise ValueError('complete nonoverlapping chart')

def _band(seed,targets,a,b):
    if not targets:return np.zeros(b-a,dtype='<c8')
    return (phases(seed,targets,a,b).sum(0)*len(targets)**(-.5)).astype('<c8')

@dataclass(frozen=True)
class NestedTypedGeometry:
    scope:str
    identity:str
    epoch:int
    source_pin:str
    seed:int
    width:int
    layout:tuple
    payload:bytes
    authority:bool=False
    def __post_init__(self):
        _text(self.scope);_text(self.identity);_strict_int(self.epoch,0,MAX_EPOCH);_pin(self.source_pin);_strict_int(self.seed,0,(1<<64)-1)
        if type(self.width)is not int or self.width not in WIDTHS or self.authority is not False:raise ValueError('derived geometry only')
        _validate_layout(self.layout,self.width)
        if type(self.payload)is not bytes or len(self.payload)!=4*self.width:raise ValueError('exact complex64 geometry payload')
        if not np.isfinite(np.frombuffer(self.payload,dtype='<c8')).all():raise ValueError('finite geometry')
    @property
    def values(self):return np.frombuffer(self.payload,dtype='<c8')
    @property
    def chart_pin(self):
        return _sha(_json(dict(seed=self.seed,width=self.width,layout=self.layout,policy='equal64_sqrt_extensions_energy50_v1')))
    @property
    def geometry_pin(self):return _sha(self.wire())
    def wire(self):
        h=_json(dict(scope=self.scope,identity=self.identity,epoch=self.epoch,source_pin=self.source_pin,seed=self.seed,width=self.width,layout=self.layout,authority=False,format='NTG1'))
        if len(h)>65535:raise ValueError('bounded chart header')
        return b'NTG1'+struct.pack('<H',len(h))+h+self.payload
    @classmethod
    def parse(cls,b):
        if type(b)is not bytes or len(b)<6 or b[:4]!=b'NTG1':raise ValueError('NTG1 wire')
        n=struct.unpack('<H',b[4:6])[0]
        if n==0 or len(b)<6+n:raise ValueError('truncated header')
        try:
            h=json.loads(b[6:6+n]);layout=tuple((r,tuple(tuple(s)for s in spans))for r,spans in h['layout'])
            if h.pop('format')!='NTG1':raise ValueError('format')
            h['layout']=layout
            obj=cls(**h,payload=b[6+n:])
        except (TypeError,KeyError,UnicodeDecodeError,json.JSONDecodeError,ValueError) as e:
            raise ValueError('invalid typed geometry')from e
        if obj.wire()!=b:raise ValueError('noncanonical wire')
        return obj
    def prefix(self,width):
        # Numeric view only. It may omit roles introduced in an extension.
        # Not a complete chart or current source qualification.
        if type(width)is not int or width not in WIDTHS or width>self.width:raise ValueError('known prefix')
        return self.payload[:4*width]
    def role_geometry(self,role):
        _strict_int(role,0,MAX_ID);spans=dict(self.layout).get(role)
        if spans is None:raise ValueError('unallocated role')
        return tuple(self.payload[8*a:8*b]for a,b in spans)

def _pack(witness,seed,width,layout,values):
    return NestedTypedGeometry(witness.scope,witness.identity,witness.epoch,witness.pin,seed,width,layout,np.asarray(values,dtype='<c8').tobytes())

def _derive(witness,seed,width,layout):
    obs=witness.by_role();available=dict(layout)
    if not set(obs)<=set(available):raise ValueError('unallocated observed role')
    v=np.zeros(width//2,dtype='<c8')
    for r,spans in layout:
        for a,b in spans:v[a:b]=_band(seed,obs.get(r,()),a,b)
    return v

def create(witness,seed):
    if type(witness)is not TypedWitness:raise ValueError('exact witness')
    _strict_int(seed,0,(1<<64)-1);obs=witness.by_role()
    layout=tuple((r,(span,))for r,span in _allocation(obs,0,32,0.).items())
    return _pack(witness,seed,64,layout,_derive(witness,seed,64,layout))

def verify(chart,witness):
    """Verify exact current derived bytes; NOT authenticity or execution permission."""
    if type(chart)is not NestedTypedGeometry or type(witness)is not TypedWitness:raise ValueError('exact values')
    if (chart.scope,chart.identity,chart.epoch,chart.source_pin)!=(witness.scope,witness.identity,witness.epoch,witness.pin):raise ValueError('stale or foreign witness')
    if _derive(witness,chart.seed,chart.width,chart.layout).tobytes()!=chart.payload:raise ValueError('geometry not derived from current observation')
    return True

def _transition(old,new):
    if type(old)is not TypedWitness or type(new)is not TypedWitness or (old.scope,old.identity)!=(new.scope,new.identity)or new.epoch!=old.epoch+1:raise ValueError('next exact witness epoch')

def revise(chart,old,new,role):
    """Only one preallocated role may change. Empty role retains tombstone."""
    verify(chart,old);_transition(old,new);_strict_int(role,0,MAX_ID)
    O=old.by_role();N=new.by_role();layout=dict(chart.layout)
    if role not in layout or any(O.get(r)!=N.get(r)for r in (set(O)|set(N))-{role})or O.get(role)==N.get(role):raise ValueError('exact single-role observation change')
    if not set(N)<=set(layout):raise ValueError('new category requires explicit extension')
    v=chart.values.copy()
    for a,b in layout[role]:v[a:b]=_band(chart.seed,N.get(role,()),a,b)
    result=_pack(new,chart.seed,chart.width,chart.layout,v)
    verify(result,new)
    return result

def extend(chart,old,new=None):
    """One exact width extension. May activate new witnessed relations in
    new coordinates only. No old role rewrite, no implicit rebalancing.
    """
    verify(chart,old);new=old if new is None else new
    if type(new)is not TypedWitness:raise ValueError('exact witness')
    if new!=old:
        _transition(old,new);O=old.by_role();N=new.by_role()
        # Existing observed relations cannot change during extension;
        # tombstone revival is a source revision, not a new layout.
        if any(O.get(r)!=N.get(r)for r in dict(chart.layout))or not(set(N)-set(O)):raise ValueError('only genuinely new observed roles')
    k=WIDTHS.index(chart.width)
    if k==len(WIDTHS)-1:raise ValueError('maximum width')
    width=WIDTHS[k+1];begin=chart.width//2;cap=(width-chart.width)//2
    layout={r:list(s)for r,s in chart.layout}
    for r,sp in _allocation(new.by_role(),begin,cap,.5).items():layout.setdefault(r,[]).append(sp)
    layout=tuple((r,tuple(s))for r,s in sorted(layout.items()))
    v=_derive(new,chart.seed,width,layout)
    if v[:begin].tobytes()!=chart.payload:raise ValueError('old prefix not preserved')
    result=_pack(new,chart.seed,width,layout,v);verify(result,new)
    return result
