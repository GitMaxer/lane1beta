"""Current source-owned Atlas wire content (not a transport execution lease).

A45 verifies envelope metadata but cannot authenticate its numeric payload.
Bind a wire view to actual SourceAtlas.read(current lease) at each use.
The current owner is an explicit dependency; a checksum or claimed source
pin in an untrusted packet is not sufficient. No native permission.
"""
from dataclasses import dataclass
from hashlib import sha256
from .atlas_envelope import AtlasEnvelope,_name
from .source_atlas import SourceAtlas,AtlasLease,_pin
import numpy as np

@dataclass(frozen=True)
class VerifiedGeometry:
    envelope_sha:str
    source_pin:str
    epoch:int
    width:int
    authority:bool=False
    execution_permitted:bool=False

class SourceEnvelopeBridge:
    def __init__(self,owner,*,scope,context,base_chart_pin,topology_pin):
        if type(owner)is not SourceAtlas:raise ValueError("actual source owner required")
        self._owner=owner
        self._scope=_name(scope);self._context=_name(context)
        self._base=_pin(base_chart_pin);self._topology=_pin(topology_pin)
        if self._base!=owner.base_chart:raise ValueError("actual owner base chart required")

    def issue(self,lease):
        if type(lease)is not AtlasLease:raise ValueError("current source lease required")
        value=self._owner.read(lease)
        if value.shape!=(lease.width,) or value.dtype!=np.dtype("float64"):
            raise ValueError("canonical source geometry")
        # This source atlas has interleaved pure anchor rows; it must not
        # describe them as contiguous semantic factors. Bands are explicit.
        factors={64:(64,),256:(64,192),512:(64,192,256)}[lease.width]
        view=AtlasEnvelope(scope=self._scope,context=self._context,
              identity=lease.identity,epoch=lease.revision,source_pin=lease.source,
              chart_pin=lease.chart,base_chart_pin=self._base,topology_pin=self._topology,
              kind="weighted_point",state="derived_geometry",factors=factors,values=value)
        # Revalidate the exact source lease after construction. A concurrent
        # update after return can still occur: verify again at use.
        self._owner.read(lease)
        return view

    def verify(self,packet,lease):
        view=AtlasEnvelope.parse(packet)
        actual=self.issue(lease)
        if view.wire()!=actual.wire():
            raise ValueError("geometry bytes do not equal current source-owned content")
        return VerifiedGeometry(sha256(packet).hexdigest(),lease.source,lease.revision,lease.width)
