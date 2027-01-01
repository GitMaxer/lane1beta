"""Portable bounded sparse learned harmonic C, independent of readout.
Observations are separate, numeric updates only affect supported planes.
Checks attest bytes supplied by caller, not external observation truth.
"""
from dataclasses import dataclass
import hashlib,json,struct
import numpy as np
from .nested_typed_geometry import _strict_int,_pin,_text

D=19;PLANES=32
def _json(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def _sha(b):return hashlib.sha256(b).hexdigest()
def _array(b,n):
    if type(b)is not bytes or len(b)!=4*n:raise ValueError('canonical float32 bytes')
    v=np.frombuffer(b,dtype='<f4')
    if not np.isfinite(v).all():raise ValueError('finite values')
    return v
def _bytes(x,n):
    a=np.asarray(x,dtype='<f4')
    if a.shape!=(n,)or not np.isfinite(a).all():raise ValueError('bounded vector')
    return a.tobytes()

@dataclass(frozen=True)
class PhaseObservation:
    identity:str
    epoch:int
    source_pin:str
    coordinates:bytes
    def __post_init__(self):
        _text(self.identity);_strict_int(self.epoch,0,(1<<63)-1);_pin(self.source_pin);_array(self.coordinates,D)
    @property
    def pin(self):
        return _sha(_json(dict(identity=self.identity,epoch=self.epoch,source_pin=self.source_pin))+self.coordinates)
    @property
    def values(self):return _array(self.coordinates,D)
    @classmethod
    def from_values(cls,identity,epoch,source_pin,values):return cls(identity,epoch,source_pin,_bytes(values,D))

@dataclass(frozen=True)
class PhasePoint:
    chart_pin:str
    observation_pin:str
    payload:bytes
    authority:bool=False
    def __post_init__(self):
        _pin(self.chart_pin);_pin(self.observation_pin);_array(self.payload,64)
        if self.authority is not False:raise ValueError('derived geometry only')
    @property
    def values(self):return _array(self.payload,64)

@dataclass(frozen=True)
class LearnedPhaseChart:
    source_archive_pin:str
    calibration_pin:str
    policy:str
    seed:int
    support:tuple
    frequencies:bytes
    weights:bytes
    mu:bytes
    sd:bytes
    authority:bool=False
    def __post_init__(self):
        _pin(self.source_archive_pin);_pin(self.calibration_pin);_text(self.policy);_strict_int(self.seed,0,(1<<63)-1)
        if type(self.support)is not tuple or len(self.support)!=PLANES or self.authority is not False:raise ValueError('canonical derived spectrum')
        for s in self.support:
            if type(s)is not tuple or not s or len(s)>D or any(type(i)is not int or not 0<=i<D for i in s)or tuple(sorted(set(s)))!=s:raise ValueError('sorted unique axis support')
        _array(self.frequencies,sum(map(len,self.support)));w=_array(self.weights,PLANES);_array(self.mu,D);sd=_array(self.sd,D)
        if np.any(w<=0)or abs(float(w.sum(dtype=np.float64))-1)>1e-5 or np.any(sd<=0):raise ValueError('positive weights and scales')
    @classmethod
    def from_model(cls,source_archive_pin,calibration_pin,policy,seed,model):
        s=tuple(tuple(r)for r in model['support'])
        values=tuple(tuple(r)for r in model['frequency_values'])
        # Reject malformed source models rather than silently truncating
        # either the plane roster or the axis/frequency association via zip.
        if len(s)!=PLANES or len(values)!=PLANES or any(len(r)!=len(v)for r,v in zip(s,values,strict=True)):
            raise ValueError('exact complete phase model support/frequency alignment')
        # Sort sparse supports canonically (random physical split may
        # supply unsorted axis lists), with same frequency association.
        pairs=[sorted(zip(r,v,strict=True))for r,v in zip(s,values,strict=True)]
        s=tuple(tuple(i for i,w in row)for row in pairs)
        f=[w for row in pairs for i,w in row]
        return cls(source_archive_pin,calibration_pin,policy,seed,s,_bytes(f,sum(map(len,s))),_bytes(model['weights'],PLANES),_bytes(model['mu'],D),_bytes(model['sd'],D))
    @property
    def chart_pin(self):return _sha(self.wire())
    def wire(self):
        h=_json(dict(source_archive_pin=self.source_archive_pin,calibration_pin=self.calibration_pin,policy=self.policy,seed=self.seed,support=self.support,authority=False))
        if len(h)>8192:raise ValueError('bounded header')
        b=b'LPC1'+struct.pack('<H',len(h))+h+self.frequencies+self.weights+self.mu+self.sd
        return b+hashlib.sha256(b).digest()
    @classmethod
    def parse(cls,b):
        if type(b)is not bytes or len(b)<38 or b[:4]!=b'LPC1' or hashlib.sha256(b[:-32]).digest()!=b[-32:]:raise ValueError('invalid phase chart wire')
        n=struct.unpack('<H',b[4:6])[0]
        if not 0<n<=8192 or 6+n>=len(b)-32:raise ValueError('bounded header')
        try:
            h=json.loads(b[6:6+n]);h['support']=tuple(tuple(i for i in s)for s in h['support'])
            f=4*sum(map(len,h['support']));tail=b[6+n:-32]
            if len(tail)!=f+4*(PLANES+2*D):raise ValueError('payload size')
            x=cls(**h,frequencies=tail[:f],weights=tail[f:f+128],mu=tail[f+128:f+204],sd=tail[f+204:])
        except (TypeError,KeyError,UnicodeDecodeError,json.JSONDecodeError,ValueError)as e:raise ValueError('invalid chart')from e
        if x.wire()!=b:raise ValueError('noncanonical chart')
        return x
    def normalized(self,raw):
        return np.tanh(np.float32(.5)*(raw-_array(self.mu,D))/_array(self.sd,D)).astype('<f4')
    def _planes(self,z,which,base=None):
        out=np.zeros(64,dtype='<f4')if base is None else base.copy()
        f=_array(self.frequencies,sum(map(len,self.support)));w=_array(self.weights,PLANES)
        first=0
        for k,r in enumerate(self.support):
            last=first+len(r)
            if k in which:
                a=np.sum(z[list(r)]*f[first:last],dtype=np.float32);scale=np.sqrt(w[k])
                out[2*k]=np.cos(a)*scale;out[2*k+1]=np.sin(a)*scale
            first=last
        return out
    def encode(self,observation):
        if type(observation)is not PhaseObservation or observation.source_pin!=self.source_archive_pin:raise ValueError('separate observation source archive required')
        z=self.normalized(observation.values);v=self._planes(z,set(range(PLANES)))
        return PhasePoint(self.chart_pin,observation.pin,v.tobytes())
    def verify(self,point,obs):
        if type(point)is not PhasePoint or point!=self.encode(obs):raise ValueError('exact source-derived C required')
        return True
    def revise(self,point,old,new):
        self.verify(point,old)
        if type(new)is not PhaseObservation or (old.identity,old.source_pin)!=(new.identity,new.source_pin)or new.epoch!=old.epoch+1:raise ValueError('current exact next observation')
        changed={i for i in range(D)if old.coordinates[4*i:4*i+4]!=new.coordinates[4*i:4*i+4]}
        if not changed:raise ValueError('no coordinate revision')
        affected={k for k,s in enumerate(self.support)if changed.intersection(s)}
        v=self._planes(self.normalized(new.values),affected,point.values)
        result=PhasePoint(self.chart_pin,new.pin,v.tobytes())
        # Exact independent full check is intentionally retained.
        self.verify(result,new)
        return result,tuple(sorted(affected))
