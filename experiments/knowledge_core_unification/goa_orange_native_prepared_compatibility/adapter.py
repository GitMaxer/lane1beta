"""N23: opt-in, redundant direct qualification of prepared singleton reads.

This is a research compatibility gate, not a faster authority path. G05 is
unchanged and is solely responsible for native RoleAddress/lease selection.
Only our port-bound, exact whitelisted session types can submit receipts;
energy pair reads are never reinterpreted as singleton roles. No decoder,
training, external HKB or caller-created source receipts are accepted.
"""
from contextlib import contextmanager
from dataclasses import dataclass,field
import weakref
from ..goa_orange_reading.reading import (LocalReadingSession,LocalPhaseChart,ReadResult,
                                         _activation_pin,_signature)
from ..goa_orange_reading.hybrid_screen import HybridScreenSession
from ..goa_orange_reading.residual_screen import ResidualScreenSession
from ..goa_orange_reading.projection_screen import ProjectionScreenSession
from ..goa_orange_integration.native_selection import NativeSelection,select_native_roles
from ..goa_orange_native.role_bridge import open_native_read
from ziwago.memory.native_knowledge_core import Activation,HarmonicCode,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

_ALLOWED=(HybridScreenSession,ResidualScreenSession,ProjectionScreenSession)


@dataclass(frozen=True)
class OrientationInput:
    chart:LocalPhaseChart
    delta:tuple
    phase_roles:tuple=ROLES


@dataclass(frozen=True,eq=False)
class CompatibilitySelection:
    selection:NativeSelection
    receipts:tuple
    activation_pin:str
    prepared_qualification_calls:int
    direct_qualification_calls:int
    direct_scoring_reads:int
    prepared_payload_bytes:int
    direct_payload_bytes:int
    direct_metadata_pages:int
    execution_permitted:bool=field(default=False,init=False)


def _score_receipt(r):
    return (_signature(r),r.zones_read,r.complete_threshold_set,r.complete_local_threshold_set,r.certified_global_topk,
            tuple((h.source,h.fields,h.interactions,h.score,h.zap_weight,h.rank)for h in r.hits))


class PreparedNativeCompatibility:
    """One caller-serialized exact native Port/View/Bank/epoch cut.

    This coordinator constructs an approved reader, rather than accepting an
    arbitrary existing session; its read results are still ordinary live
    stock ReadResults. Context epoch is independently checked because
    LocalReadingSession itself binds bank/revision, not CoordinateView epoch.
    No cross-process or hostile Python in-process security is claimed.
    """
    def __init__(self,adapter,reader_type,*,max_prepared_bytes):
        if type(adapter)is not NKB2GeometryPort or type(adapter.view)is not CoordinateView or not any(reader_type is cls for cls in _ALLOWED):
            raise ValueError('exact stock port/view and known prepared session required')
        adapter.view._guard(adapter.owner,adapter.bank)
        self._adapter=adapter;self._owner=adapter.owner;self._view=adapter.view;self._bank=adapter.bank
        self._epoch=self._view._epoch;self._revision=self._bank.revision;self._bank_pin=self._bank.fingerprint()
        self._reader=reader_type(self._bank,max_prepared_bytes=max_prepared_bytes);self._reader_type=reader_type;self._bound_reader=self._reader
        self._issued=weakref.WeakSet()

    @property
    def reader(self):return self._reader

    def _guard(self,adapter):
        if (adapter is not self._adapter or adapter.owner is not self._owner or adapter.view is not self._view
                or adapter.bank is not self._bank or self._reader is not self._bound_reader or type(self._reader)is not self._reader_type
                or self._reader.bank is not self._bank or self._reader.revision!=self._revision):
            raise ValueError('foreign owner/view/bank or prepared session')
        self._view._guard(self._owner,self._bank)
        if self._view._epoch!=self._epoch or self._bank.revision!=self._revision or self._bank.fingerprint()!=self._bank_pin:
            raise ValueError('stale prepared native compatibility cut')

    def select(self,adapter,results,*,code,activation,orientations=(None,None,None),min_gap=.05):
        self._guard(adapter)
        if type(code)is not HarmonicCode or type(activation)is not Activation or sum(code.layout.roles)!=64:
            raise ValueError('exact native 64D code and activation required')
        if type(results)is not tuple or len(results)!=3 or any(type(r)is not ReadResult or r.active_roles!=(i,)for i,r in enumerate(results)):
            raise ValueError('three exact ordered singleton role receipts required; no pair/energy substitution')
        if type(orientations)is not tuple or len(orientations)!=3:
            raise ValueError('explicit role orientation tuple required')
        self._reader._check(code,activation)
        qualified=self._reader.qualify_results(*results,activation=activation)
        direct=LocalReadingSession(self._bank);reads=[]
        for i,(r,o) in enumerate(zip(qualified,orientations,strict=True)):
            kw={}
            if o is not None:
                if type(o)is not OrientationInput or type(o.chart)is not LocalPhaseChart or type(o.delta)is not tuple or type(o.phase_roles)is not tuple:
                    raise ValueError('exact role orientation required')
                kw=dict(chart=o.chart,delta=o.delta,phase_roles=o.phase_roles)
            # Exact direct role read over the identical ZAP subset, threshold,
            # limit and orientation. G05 then qualifies those direct results.
            q=direct.read(code,activation,active=(i,),zones=r.zones_read,threshold=r.threshold,limit=r.limit,progressive=False,**kw)
            if _score_receipt(q)!=_score_receipt(r):
                raise ValueError('prepared result differs from exact direct stock role result')
            reads.append(q)
        self._guard(adapter)
        selection=select_native_roles(adapter,direct,tuple(reads),activation=activation,min_gap=min_gap)
        self._guard(adapter)
        out=CompatibilitySelection(selection,qualified,_activation_pin(activation),1,selection.qualification_calls,len(reads),
              sum(r.counts.payload_bytes_read for r in results),sum(r.counts.payload_bytes_read for r in reads),
              sum(r.counts.metadata_pages for r in reads))
        self._issued.add(out)
        return out

    @contextmanager
    def open_observe(self,adapter,result,*,activation,budget=1):
        self._guard(adapter)
        if (type(result)is not CompatibilitySelection or result not in self._issued
                or result.selection.status!='candidate_only' or result.selection.prepared is None
                or type(activation)is not Activation or _activation_pin(activation)!=result.activation_pin):
            raise ValueError('exact current issued compatibility selection and activation required')
        self._reader.qualify_results(*result.receipts,activation=activation)
        # Stock transport only. No mode or gain override in this diagnostic.
        with open_native_read(adapter,result.selection.prepared,mode='observe',budget=budget) as out:
            yield out
        self._guard(adapter)
