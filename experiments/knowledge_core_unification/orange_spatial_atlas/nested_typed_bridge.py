"""Readout-neutral typed value -> existing Atlas envelope plus sidecar.

No C coordinates are cast to the labelled HMCE/HKB cue64. HKB Query is
independently supplied and digest bound. ZAP/post-CA3 contracts are
inspection-only placeholders for independently calibrated consumers, not
implemented receiver paths or permission to execute.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from .atlas_envelope import AtlasEnvelope,inspect_hkb_reference,_name
from .nested_typed_owner import NestedTypedOwner
from .source_atlas import _pin

def _sha(b):return sha256(b).hexdigest()
def _json(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def _base(chart):
    layout=[(r,tuple((a,b)for a,b in spans if b<=32))for r,spans in chart.layout];layout=[(r,s)for r,s in layout if s]
    return _sha(_json(dict(seed=chart.seed,width=64,layout=layout,policy='equal64_sqrt_extensions_energy50_v1')))
def _atlas(chart,context):
    layout=chart.layout;factors={64:(64,),256:(64,192),512:(64,192,256)}[chart.width]
    return AtlasEnvelope(scope=chart.scope,context=context,identity=chart.identity,epoch=chart.epoch,source_pin=chart.source_pin,
        chart_pin=chart.chart_pin,base_chart_pin=_base(chart),topology_pin=_sha(_json(layout)),kind='role_bundle',
        state='derived_geometry',factors=factors,values=np.frombuffer(chart.payload,dtype='<f4'),dtype='<f4')

@dataclass(frozen=True)
class TypedAtlasPacket:
    atlas:bytes
    chart:bytes
    authority:bool=False
    execution_permitted:bool=False

@dataclass(frozen=True)
class ConsumerReference:
    consumer:str
    schema:str
    atlas_sha:str
    chart_sha:str
    source_pin:str
    chart_pin:str
    width:int
    adapter_pin:str
    status:str='metadata_only'
    authority:bool=False
    execution_permitted:bool=False

class TypedAtlasBridge:
    def __init__(self,owner,*,context):
        if type(owner)is not NestedTypedOwner:raise ValueError('actual local owner required')
        self._owner=owner;self._context=_name(context)
    def issue(self,lease):
        chart=self._owner.read(lease);view=_atlas(chart,self._context)
        # Revalidate exact lease at boundary; later use still rechecks.
        self._owner.verify_packet(lease,chart.wire())
        return TypedAtlasPacket(view.wire(),chart.wire())
    def verify(self,lease,packet):
        if type(packet)is not TypedAtlasPacket or packet.authority is not False or packet.execution_permitted is not False:raise ValueError('derived packet only')
        chart=self._owner.verify_packet(lease,packet.chart)
        view=AtlasEnvelope.parse(packet.atlas)
        if _atlas(chart,self._context).wire()!=view.wire():raise ValueError('atlas does not match exact current typed geometry and layout')
        return view
    def inspect_hkb(self,lease,packet,query_packet,*,expected_query_sha):
        from experiments.knowledge_core_unification.hkb.contract import Query
        view=self.verify(lease,packet)
        result=inspect_hkb_reference(view,query_packet,expected_query_sha=expected_query_sha,source_pin=view.source_pin,
            chart_pin=view.chart_pin,epoch=view.epoch,scope=view.scope,context=view.context,identity=view.identity)
        q=Query.parse(query_packet)
        if not any(o.identity==view.identity for o in q.orientations):raise ValueError('distinct HKB entity reference')
        return result
    def inspect_receiver(self,lease,packet,*,consumer,schema,source_pin,chart_pin,width,adapter_pin):
        # No claim receiver exists; this is only an explicit geometry
        # handoff receipt for a named independently calibrated adapter.
        view=self.verify(lease,packet)
        if type(consumer)is not str or consumer not in ('zap','post_ca3')or type(schema)is not str or schema!='atlas.role_bundle.v1':
            raise ValueError('explicit typed derived geometry consumer')
        if (_pin(source_pin),_pin(chart_pin),width)!=(view.source_pin,view.chart_pin,view.width)or type(width)is not int:
            raise ValueError('consumer source/chart/width mismatch')
        return ConsumerReference(consumer,schema,_sha(packet.atlas),_sha(packet.chart),view.source_pin,view.chart_pin,view.width,_pin(adapter_pin))
