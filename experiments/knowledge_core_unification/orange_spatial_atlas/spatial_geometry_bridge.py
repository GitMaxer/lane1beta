"""One readout-neutral SpatialPacket for current typed/phase/spherical C.
Exact source lease and derived payload, no cue cast or execution.
Independent HKB Query parser and metadata-only downstream references.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,struct
import numpy as np
from .nested_typed_owner import NestedTypedOwner
from .continuous_atlas_owner import ContinuousAtlasOwner
from .learned_phase_chart import PhasePoint
from .spherical_source_chart import SphericalValue,RotatedCandidate
from .atlas_envelope import _name
from .source_atlas import _pin

KINDS=('typed_role_bundle','learned_phase_point','spherical_mixture')
def _sha(b):return sha256(b).hexdigest()
def _json(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
@dataclass(frozen=True)
class SpatialPacket:
    scope:str
    context:str
    identity:str
    epoch:int
    source_pin:str
    chart_pin:str
    kind:str
    width:int
    payload:bytes
    authority:bool=False
    execution_permitted:bool=False
    def __post_init__(self):
        for x in (self.scope,self.context,self.identity):_name(x)
        _pin(self.source_pin);_pin(self.chart_pin)
        if type(self.epoch)is not int or not 0<=self.epoch<(1<<53)or type(self.kind)is not str or self.kind not in KINDS or type(self.width)is not int or self.width not in (64,256,512):raise ValueError('bounded spatial metadata')
        if self.kind=='learned_phase_point'and self.width!=64:raise ValueError('phase chart width')
        if type(self.payload)is not bytes or len(self.payload)!=4*self.width or not np.isfinite(np.frombuffer(self.payload,dtype='<f4')).all()or self.authority is not False or self.execution_permitted is not False:raise ValueError('derived spatial coordinates only')
    def wire(self):
        h=_json(dict(format='SPA1',scope=self.scope,context=self.context,identity=self.identity,epoch=self.epoch,source_pin=self.source_pin,chart_pin=self.chart_pin,kind=self.kind,width=self.width,authority=False,execution_permitted=False))
        b=b'SPA1'+struct.pack('<H',len(h))+h+self.payload;return b+sha256(b).digest()
    @classmethod
    def parse(cls,b):
        if type(b)is not bytes or len(b)<38 or b[:4]!=b'SPA1'or sha256(b[:-32]).digest()!=b[-32:]:raise ValueError('invalid spatial packet')
        n=struct.unpack('<H',b[4:6])[0]
        if not 0<n<=8192 or 6+n>=len(b)-32:raise ValueError('bounded header')
        try:
            h=json.loads(b[6:6+n])
            if h.pop('format')!='SPA1':raise ValueError('format')
            x=cls(**h,payload=b[6+n:-32])
        except (TypeError,KeyError,ValueError,UnicodeDecodeError,json.JSONDecodeError)as e:raise ValueError('invalid packet')from e
        if x.wire()!=b:raise ValueError('noncanonical packet')
        return x

@dataclass(frozen=True)
class SpatialReference:
    consumer:str
    schema:str
    wire_sha:str
    consumer_pin:str
    status:str
    authority:bool=False
    execution_permitted:bool=False

class SpatialGeometryBridge:
    def __init__(self,owner,*,context):
        if type(owner)not in (NestedTypedOwner,ContinuousAtlasOwner):raise ValueError('actual strict local owner')
        self._owner=owner;self._context=_name(context)
    def issue(self,l):
        C=self._owner.read(l)
        if type(self._owner)is NestedTypedOwner:
            kind='typed_role_bundle';width=C.width
        elif type(C)is PhasePoint:kind='learned_phase_point';width=64
        elif type(C)is SphericalValue:kind='spherical_mixture';width=C.width
        else:raise ValueError('not a source-derived geometry')
        p=SpatialPacket(l.scope,self._context,l.identity,l.epoch,l.source_pin,l.chart_pin,kind,width,C.payload)
        return p
    def verify(self,l,packet):
        if type(packet)is bytes:packet=SpatialPacket.parse(packet)
        if type(packet)is not SpatialPacket or packet.wire()!=self.issue(l).wire():raise ValueError('exact current source spatial packet required')
        return packet
    def inspect_hkb(self,l,packet,query_packet,*,expected_query_sha):
        from experiments.knowledge_core_unification.hkb.contract import Query
        p=self.verify(l,packet)
        if type(query_packet)is not bytes or _sha(query_packet)!=_pin(expected_query_sha):raise ValueError('independent exact query digest')
        q=Query.parse(query_packet)
        if (q.scope,q.context,q.provenance)!=(p.scope,p.context,p.source_pin)or q.uncertain or not any(o.identity==p.identity for o in q.orientations):raise ValueError('separate query source/context mismatch')
        # External query parsing may outlive the source lease. Recheck the
        # exact current owner before emitting even a metadata-only reference.
        self.verify(l,p)
        return SpatialReference('hkb','atlas.spatial.v1',_sha(p.wire()),expected_query_sha,'separate_geometry_only')
    def inspect_receiver(self,l,packet,*,consumer,schema,source_pin,chart_pin,width,kind,adapter_pin):
        p=self.verify(l,packet)
        if type(consumer)is not str or consumer not in ('zap','post_ca3')or schema!='atlas.spatial.v1':raise ValueError('explicit consumer metadata')
        if type(width)is not int or (_pin(source_pin),_pin(chart_pin),width,kind)!=(p.source_pin,p.chart_pin,p.width,p.kind):raise ValueError('exact declared geometry mismatch')
        return SpatialReference(consumer,schema,_sha(p.wire()),_pin(adapter_pin),'metadata_only')
