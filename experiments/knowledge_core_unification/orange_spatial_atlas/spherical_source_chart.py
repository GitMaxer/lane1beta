"""Portable intrinsic spherical geometry; observed mixture and rotated
candidate are distinct. No external authority or receiver execution.
"""
from dataclasses import dataclass
import hashlib,json,struct
import numpy as np
from scipy.spatial.transform import Rotation
from .spherical_atlas import SphericalBand
from .spherical_rotor_generators import apply_band
from .nested_typed_geometry import _strict_int,_pin,_text

WIDTHS=(64,256,512)
def _json(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def _sha(b):return hashlib.sha256(b).hexdigest()

@dataclass(frozen=True)
class DirectionObservation:
    identity:str
    epoch:int
    archive_pin:str
    atoms:tuple # (observed source ID, exact direction tuple, amplitude)
    authority:bool=False
    def __post_init__(self):
        _text(self.identity);_strict_int(self.epoch,0,(1<<63)-1);_pin(self.archive_pin)
        if self.authority is not False or type(self.atoms)is not tuple or not 1<=len(self.atoms)<=256:raise ValueError('bounded observed mixture')
        prev=''
        for row in self.atoms:
            if type(row)is not tuple or len(row)!=3:raise ValueError('canonical atom')
            ident,x,w=row;_text(ident)
            if ident<=prev:raise ValueError('unique sorted atom IDs')
            prev=ident
            if type(x)is not tuple or len(x)!=3 or any(type(a)is not float or not np.isfinite(a)for a in x)or abs(np.linalg.norm(x)-1)>1e-7:raise ValueError('observed unit direction')
            if type(w)is not float or not np.isfinite(w)or not 0<w<=100.:raise ValueError('positive bounded amplitude')
    @property
    def pin(self):
        return _sha(_json(dict(identity=self.identity,epoch=self.epoch,archive_pin=self.archive_pin,atoms=self.atoms)))
    @property
    def points(self):return np.array([a[1]for a in self.atoms],float)
    @property
    def amplitudes(self):return np.array([a[2]for a in self.atoms],float)

@dataclass(frozen=True)
class SphericalValue:
    chart_pin:str
    observation_pin:str
    width:int
    payload:bytes
    authority:bool=False
    def __post_init__(self):
        _pin(self.chart_pin);_pin(self.observation_pin)
        if type(self.width)is not int or self.width not in WIDTHS or type(self.payload)is not bytes or len(self.payload)!=4*self.width or not np.isfinite(self.values).all()or self.authority is not False:raise ValueError('derived coordinate payload')
    @property
    def values(self):return np.frombuffer(self.payload,dtype='<f4')

@dataclass(frozen=True)
class RotatedCandidate:
    chart_pin:str
    origin_observation_pin:str
    width:int
    rotvec:tuple
    payload:bytes
    authority:bool=False
    execution_permitted:bool=False
    def __post_init__(self):
        _pin(self.chart_pin);_pin(self.origin_observation_pin)
        if type(self.width)is not int or self.width not in WIDTHS or type(self.payload)is not bytes or len(self.payload)!=4*self.width or not np.isfinite(self.values).all():raise ValueError('bounded candidate')
        if type(self.rotvec)is not tuple or len(self.rotvec)!=3 or any(type(a)is not float or not np.isfinite(a)for a in self.rotvec)or self.authority is not False or self.execution_permitted is not False:raise ValueError('derived rotation only')
    @property
    def values(self):return np.frombuffer(self.payload,dtype='<f4')

@dataclass(frozen=True)
class SphericalSourceChart:
    source_archive_pin:str
    calibration_pin:str
    bands:tuple
    mixes:tuple
    authority:bool=False
    def __post_init__(self):
        _pin(self.source_archive_pin);_pin(self.calibration_pin)
        if type(self.bands)is not tuple or len(self.bands)!=3 or type(self.mixes)is not tuple or len(self.mixes)!=3 or self.authority is not False:raise ValueError('three explicit nested bands')
        for b,spec in zip(self.bands,((0,7,0),(8,15,0),(16,21,28))):
            if type(b)is not SphericalBand or (b.lo,b.hi,b.pad)!=spec:raise ValueError('canonical spherical layout')
        for i,m in enumerate(self.mixes):
            if type(m)is not tuple or len(m)!=i+1 or any(type(w)is not float or not np.isfinite(w)or w<0 for w in m)or abs(sum(m)-1)>1e-9:raise ValueError('unit band mixture')
        # Prior metric ratios fixed when an extension adds weight (unless
        # previous weight mass is exactly zero).
        for i in (1,2):
            a=np.asarray(self.mixes[i][:-1]);old=np.asarray(self.mixes[i-1])
            if not np.allclose(a,old*a.sum(),atol=1e-9,rtol=0):raise ValueError('prior metric changed during extension')
    def wire(self):
        h=_json(dict(format='SSC1',source_archive_pin=self.source_archive_pin,calibration_pin=self.calibration_pin,
            bands=[dict(lo=b.lo,hi=b.hi,weights=b.weights,pad=b.pad)for b in self.bands],mixes=self.mixes,authority=False))
        if len(h)>8192:raise ValueError('bounded chart header')
        b=b'SSC1'+struct.pack('<H',len(h))+h;return b+hashlib.sha256(b).digest()
    @classmethod
    def parse(cls,b):
        if type(b)is not bytes or len(b)<38 or b[:4]!=b'SSC1'or hashlib.sha256(b[:-32]).digest()!=b[-32:]:raise ValueError('invalid spherical wire')
        n=struct.unpack('<H',b[4:6])[0]
        if not 0<n<=8192 or len(b)!=6+n+32:raise ValueError('chart size')
        try:
            h=json.loads(b[6:-32])
            if h.pop('format')!='SSC1':raise ValueError('format')
            h['bands']=tuple(SphericalBand(lo=q['lo'],hi=q['hi'],weights=tuple(q['weights']),pad=q['pad'])for q in h['bands'])
            h['mixes']=tuple(tuple(q)for q in h['mixes']);x=cls(**h)
        except (TypeError,KeyError,ValueError,UnicodeDecodeError,json.JSONDecodeError)as e:raise ValueError('invalid chart')from e
        if x.wire()!=b:raise ValueError('noncanonical chart')
        return x
    @property
    def pin(self):return _sha(self.wire())
    def encode(self,obs,width):
        if type(obs)is not DirectionObservation or obs.archive_pin!=self.source_archive_pin or type(width)is not int or width not in WIDTHS:raise ValueError('explicit observation and width')
        k=WIDTHS.index(width)+1
        z=np.concatenate([obs.amplitudes@b.encode(obs.points)for b in self.bands[:k]]).astype('<f4')
        return SphericalValue(self.pin,obs.pin,width,z.tobytes())
    def verify(self,value,obs):
        if type(value)is not SphericalValue or value!=self.encode(obs,value.width):raise ValueError('exact source-derived spherical value required')
        return True
    def similarity(self,a,b):
        if type(a)is not SphericalValue or type(b)is not SphericalValue or a.chart_pin!=self.pin or b.chart_pin!=self.pin or a.width!=b.width:raise ValueError('same chart and width')
        ix=WIDTHS.index(a.width);bounds=(0,64,256,512);s=0.
        for i,w in enumerate(self.mixes[ix]):
            s+=w*float(np.dot(a.values[bounds[i]:bounds[i+1]].astype(float),b.values[bounds[i]:bounds[i+1]].astype(float)))
        return s # unit point kernel; mixtures not normalized
    def rotate(self,value,obs,rotation):
        self.verify(value,obs)
        if not isinstance(rotation,Rotation)or not rotation.single:raise ValueError('explicit single rotation')
        r=tuple(map(float,rotation.as_rotvec()));bounds=(0,64,256,512);k=WIDTHS.index(value.width)+1
        z=np.concatenate([apply_band(b,value.values[bounds[i]:bounds[i+1]],r)[0]for i,b in enumerate(self.bands[:k])]).astype('<f4')
        return RotatedCandidate(self.pin,obs.pin,value.width,r,z.tobytes())
    def revise(self,value,old,new,atom_id):
        # A mixture has no per-atom protected coordinate regions.
        # Canonical re-sum from separately supplied current atoms; no
        # floating subtract-add is accepted as exact source commitment.
        self.verify(value,old);_text(atom_id)
        if type(new)is not DirectionObservation or new.archive_pin!=old.archive_pin or new.identity!=old.identity or new.epoch!=old.epoch+1:raise ValueError('next exact observation')
        O={a[0]:a for a in old.atoms};N={a[0]:a for a in new.atoms}
        if O.get(atom_id)==N.get(atom_id)or any(O.get(k)!=N.get(k)for k in (set(O)|set(N))-{atom_id}):raise ValueError('single explicit atom revision')
        return self.encode(new,value.width)
