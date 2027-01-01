"""A45 readout-independent Atlas wire boundary (no native permission).

C representation, source identity, chart and provenance are distinct.
The HKB query is an independently supplied object, never synthesized
by casting a 64D atlas code to HMCE's 64 labelled navigation channels.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,struct
import numpy as np
from .source_atlas import _pin

MAGIC=b"CSA1"
KINDS=("continuous_point","weighted_point","temporal_rotor","role_bundle","context_factor","topology_tour")
STATES=("observed_geometry","derived_geometry","candidate_geometry")


def _name(x):
    if type(x)is not str or not 1<=len(x.encode())<=256 or x.strip()!=x or "\0"in x:raise ValueError("bounded opaque identifier")
    return x

def _epoch(x):
    if type(x)is not int or not 0<=x<2**53:raise ValueError("wire-safe epoch")
    return x

def _json(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()

@dataclass(frozen=True,init=False,eq=False)
class AtlasEnvelope:
    scope:str
    context:str
    identity:str
    epoch:int
    source_pin:str
    chart_pin:str
    base_chart_pin:str
    topology_pin:str
    kind:str
    state:str
    factors:tuple[int,...]
    dtype:str
    values:np.ndarray
    def __init__(self,*,scope,context,identity,epoch,source_pin,chart_pin,base_chart_pin,topology_pin,kind,state,factors,values,dtype="<f8"):
        for x in (scope,context,identity):_name(x)
        _epoch(epoch)
        for x in (source_pin,chart_pin,base_chart_pin,topology_pin):_pin(x)
        if type(kind)is not str or kind not in KINDS or type(state)is not str or state not in STATES or type(dtype)is not str or dtype not in ("<f4","<f8"):
            raise ValueError("typed geometry representation")
        if type(factors)is not tuple or not factors or any(type(x)is not int or x<=0 for x in factors):raise ValueError("explicit factor layout")
        v=np.asarray(values,dtype=dtype)
        if v.ndim!=1 or len(v)not in (64,256,512)or sum(factors)!=len(v)or not np.isfinite(v).all():raise ValueError("bounded finite C")
        for k in ("scope","context","identity","epoch","source_pin","chart_pin","base_chart_pin","topology_pin","kind","state","factors","dtype"):object.__setattr__(self,k,locals()[k])
        object.__setattr__(self,"values",np.frombuffer(v.tobytes(),dtype=dtype))

    @property
    def authority(self):return False
    @property
    def execution_permitted(self):return False
    @property
    def width(self):return len(self.values)

    def wire(self):
        obj={k:getattr(self,k)for k in ("scope","context","identity","epoch","source_pin","chart_pin","base_chart_pin","topology_pin","kind","state","factors","dtype")}
        obj.update(version="atlas.geometry.v1",width=self.width,authority=False,execution_permitted=False)
        head=_json(obj);raw=MAGIC+struct.pack("<I",len(head))+head+self.values.tobytes()
        return raw+sha256(raw).digest()

    @classmethod
    def parse(cls,raw):
        if type(raw)is not bytes or not 40<=len(raw)<=32768 or raw[:4]!=MAGIC or sha256(raw[:-32]).digest()!=raw[-32:]:raise ValueError("wire format/checksum")
        n=struct.unpack("<I",raw[4:8])[0]
        if not 0<n<=8192 or 8+n>=len(raw)-32:raise ValueError("bounded header")
        def unique(pairs):
            obj=dict(pairs)
            if len(obj)!=len(pairs):raise ValueError("duplicate key")
            return obj
        o=json.loads(raw[8:8+n].decode("utf8"),object_pairs_hook=unique)
        keys=set("version scope context identity epoch source_pin chart_pin base_chart_pin topology_pin kind state factors dtype width authority execution_permitted".split())
        if type(o)is not dict or set(o)!=keys or o["version"]!="atlas.geometry.v1" or o["authority"]is not False or o["execution_permitted"]is not False or type(o["width"])is not int or o["width"]not in (64,256,512)or type(o["factors"])is not list or o["dtype"]not in ("<f4","<f8"):raise ValueError("strict atlas header")
        payload=raw[8+n:-32]
        if len(payload)!=o["width"]*np.dtype(o["dtype"]).itemsize:raise ValueError("payload length")
        for k in ("version","authority","execution_permitted","width"):del o[k]
        o["factors"]=tuple(o["factors"]);o["values"]=np.frombuffer(payload,dtype=o["dtype"])
        x=cls(**o)
        if x.wire()!=raw:raise ValueError("noncanonical wire")
        return x

    def prefix_matches(self,other):
        """Numerical prefix association, not identity/source authorization."""
        if type(other)is not AtlasEnvelope or self.width>other.width or other.factors[:len(self.factors)]!=self.factors:return False
        return (self.scope,self.context,self.identity,self.epoch,self.source_pin,self.base_chart_pin,self.topology_pin,self.kind,self.state,self.dtype)==(other.scope,other.context,other.identity,other.epoch,other.source_pin,other.base_chart_pin,other.topology_pin,other.kind,other.state,other.dtype)and self.values.tobytes()==other.values[:self.width].tobytes()


def validate_current(view,*,scope,context,identity,epoch,source_pin,chart_pin):
    if type(view)is not AtlasEnvelope or (view.scope,view.context,view.identity,view.epoch,view.source_pin,view.chart_pin)!=(_name(scope),_name(context),_name(identity),_epoch(epoch),_pin(source_pin),_pin(chart_pin)):
        raise ValueError("current independent source/chart identity required")
    return view

@dataclass(frozen=True)
class HKBConcordance:
    status:str
    atlas_sha:str
    query_sha:str
    authority:bool=False
    execution_permitted:bool=False


def inspect_hkb_reference(view,query_packet,*,expected_query_sha,source_pin,chart_pin,epoch,scope,context,identity):
    """Existing independently sourced HKB Query; no fill from Atlas.
    Scope/context/provenance checks do not imply coordinate compatibility.
    """
    from experiments.knowledge_core_unification.hkb.contract import Query
    if type(query_packet)is not bytes or sha256(query_packet).hexdigest()!=_pin(expected_query_sha):raise ValueError("independent HKB packet receipt")
    validate_current(view,scope=scope,context=context,identity=identity,epoch=epoch,source_pin=source_pin,chart_pin=chart_pin)
    q=Query.parse(query_packet)
    if q.scope!=view.scope or q.context!=view.context or q.provenance!=view.source_pin or q.uncertain:
        raise ValueError("HKB source/scope/context mismatch or uncertain")
    return HKBConcordance("separate_geometry_only",sha256(view.wire()).hexdigest(),expected_query_sha)
