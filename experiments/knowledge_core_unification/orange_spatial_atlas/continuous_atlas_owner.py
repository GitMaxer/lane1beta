"""Process-local current-source owner for learned phase and spherical C.
Strict derived values only; no native authority, no candidate promotion.
"""
from dataclasses import dataclass
from secrets import token_hex
from threading import RLock
import hashlib
from .nested_typed_geometry import _text
from .learned_phase_chart import LearnedPhaseChart,PhaseObservation,PhasePoint
from .spherical_source_chart import SphericalSourceChart,DirectionObservation,SphericalValue

@dataclass(frozen=True)
class ContinuousLease:
    session:str
    scope:str
    identity:str
    epoch:int
    chart_pin:str
    source_pin:str
    width:int
    value_pin:str
    authority:bool=False

@dataclass(frozen=True)
class _Owned:
    scope:str
    chart:object
    obs:object
    value:object

class ContinuousAtlasOwner:
    def __init__(self):
        self._session=token_hex(32);self._lock=RLock();self._rows={};self._retired=set()
    @staticmethod
    def _key(scope,identity):return (scope,identity)
    def _lease(self,row):
        v=row.value;o=row.obs;w=64 if type(v)is PhasePoint else v.width
        pin=hashlib.sha256(v.payload).hexdigest()
        return ContinuousLease(self._session,row.scope,o.identity,o.epoch,v.chart_pin,o.pin,w,pin)
    def _require(self,l):
        if type(l)is not ContinuousLease or type(l.epoch)is not int or type(l.width)is not int or l.authority is not False or any(type(getattr(l,k))is not str for k in ('session','scope','identity','chart_pin','source_pin','value_pin')):raise ValueError('exact continuous lease')
        row=self._rows.get(self._key(l.scope,l.identity))
        if row is None or self._lease(row)!=l:raise ValueError('stale or foreign lease')
        return row
    def register(self,scope,chart,observation,width=64):
        _text(scope)
        if type(width)is not int:raise ValueError('explicit width')
        if type(chart)is LearnedPhaseChart and type(observation)is PhaseObservation and width==64:v=chart.encode(observation)
        elif type(chart)is SphericalSourceChart and type(observation)is DirectionObservation:v=chart.encode(observation,width)
        else:raise ValueError('compatible exact source and chart type')
        key=self._key(scope,observation.identity)
        with self._lock:
            if key in self._rows or key in self._retired:raise ValueError('identity previously registered')
            row=_Owned(scope,chart,observation,v);self._rows[key]=row;return self._lease(row)
    def read(self,l):
        with self._lock:
            r=self._require(l);r.chart.verify(r.value,r.obs);return r.value
    def _replace(self,l,r,obs,value):
        r.chart.verify(value,obs);n=_Owned(r.scope,r.chart,obs,value);self._rows[self._key(l.scope,l.identity)]=n;return self._lease(n)
    def revise(self,l,observation,*,atom_id=None):
        with self._lock:
            r=self._require(l)
            if type(r.chart)is LearnedPhaseChart:
                if atom_id is not None:raise ValueError('coordinate revision has no atom ID')
                v,_=r.chart.revise(r.value,r.obs,observation)
            else:v=r.chart.revise(r.value,r.obs,observation,atom_id)
            return self._replace(l,r,observation,v)
    def extend(self,l):
        with self._lock:
            r=self._require(l)
            if type(r.chart)is not SphericalSourceChart or l.width==512:raise ValueError('only next spherical width extension')
            w=256 if l.width==64 else 512
            v=r.chart.encode(r.obs,w)
            if v.payload[:len(r.value.payload)]!=r.value.payload:raise ValueError('prefix integrity')
            return self._replace(l,r,r.obs,v)
    def rotate_candidate(self,l,rotation):
        with self._lock:
            r=self._require(l)
            if type(r.chart)is not SphericalSourceChart:raise ValueError('no implicit learned phase rotation')
            return r.chart.rotate(r.value,r.obs,rotation)
    def retire(self,l):
        with self._lock:
            self._require(l);k=self._key(l.scope,l.identity);del self._rows[k];self._retired.add(k)
