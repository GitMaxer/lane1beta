"""Integrator-side validation of externally produced HKB/native acquisition receipts.

This is the missing *input contract*, not a producer/authenticator or second
memory. It consumes an independently maintained owner association and actual
local acquisition Event receipt. A native Event value, Page.event string,
exact code, HKB label, or receipt digest alone is insufficient. No graph
search, geometry construction, acquisition, physical run, or HKB write.
"""
from dataclasses import dataclass
from .nested_handoff import DAGEnvelope,DAGLeaf,DAGSource,DAGCut,NativeDAGInput,MAX_RECEIPTS
from .goa_native import FactPin,NativeBinding,_sha,bounded_native_capacity,MAX_NATIVE_PREFLIGHT_CAPACITY,NativeInventoryQuote,quote_native_inventory
from .live_cut_guard import LIVE,FIXTURE,_int
from .selected_acquisition_lane import SelectedAcquisition,require_selected_lane_authority,verify_association_selected_lane


@dataclass(frozen=True,slots=True)
class AssociationRow:
    leaf_node:str
    leaf_ordinal:int
    fact:FactPin
    native:DAGSource  # supplied by external owner; never rebuilt from similarity
    acquisition_event:object  # actual stock Event (value alone not authenticated)
    observed_event_receipt:str # independent local observer receipt, not Event.key
    selected_acquisition:SelectedAcquisition|None=None # required for LIVE


@dataclass(frozen=True,slots=True,eq=False)
class AssociationBatch:
    origin:str
    authority:object
    clock:object
    world:object
    owner:object
    bank:object
    epoch:int
    tick:int
    cortex_tick:int
    bank_revision:int
    snapshot:object
    envelope_seal:str
    law_digest:str
    rows:tuple[AssociationRow,...]

    def same(self,x):
        return (type(x) is AssociationBatch and
                all(getattr(self,k) is getattr(x,k) for k in ('authority','clock','world','owner','bank')) and
                self.key==x.key)

    @property
    def key(self):
        return (self.origin,self.epoch,self.tick,self.cortex_tick,self.bank_revision,self.snapshot,
                self.envelope_seal,self.law_digest,self.rows)


@dataclass(frozen=True,slots=True)
class AssociationAdmission:
    cut:DAGCut
    batch:AssociationBatch  # bounded external acquisition capture for one-use comparison
    receipt_count:int
    groups:tuple[tuple[str,tuple[str,...]],...]
    # Number of groups is descriptive, not statistical independence.
    independent_evidence_qualified:bool=False
    inventory_quote:NativeInventoryQuote|None=None
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False


class ExternalAssociationAdapter:
    """Current external association reader for NestedNativeGuard.capture_current.

    `read_batch` and `authenticate_acquisition` belong to a real independent
    owner holding the exclusive native cut; neither can be synthesized from
    GOA output. `authenticate_acquisition(batch,row,page)` must verify exact
    live HKB Fact↔physical acquired Page AND actual local Event receipt in
    that owner's acquisition ledger, including the event/source association.
    Authentication cost is external. This adapter does not invent an epoch,
    call stock learn/acquire, or certify an arbitrary supplied Event as real.

    Fixture mode must be explicitly opted in and remains detached end-to-end.
    Repeated HKB independence groups are retained with all observed rows;
    reused physical event/page/receipt across distinct leaf rows refuses.
    """
    def __init__(self,*,read_batch,authenticate_acquisition,authority,clock,owner,bank,allow_fixture=False,authenticate_selected=None,max_bank_capacity=MAX_NATIVE_PREFLIGHT_CAPACITY,max_page_references=None):
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
        if (not callable(read_batch) or not callable(authenticate_acquisition) or authority is None or
                clock is None or owner is None or type(bank) is not NativeKnowledgeCore or type(allow_fixture) is not bool):
            raise ValueError('external acquisition owner and observer authority required')
        self._read=read_batch;self._authenticate=authenticate_acquisition;self._authority=authority;self._clock=clock
        self._owner=owner;self._bank=bank;self._fixture=allow_fixture;self._authenticate_selected=authenticate_selected
        self._capacity=bounded_native_capacity(bank,max_bank_capacity);self._capacity_limit=max_bank_capacity;self._page_reference_cap=max_page_references
        from .native_inventory_abi import NativeInventoryABI
        self._inventory_abi=NativeInventoryABI(self._bank,None) if max_page_references is not None else None
        self._chem=owner.chemistry;self._cortex=owner.moe_cortex

    def _inventory_guard(self):
        if self._inventory_abi is not None:self._inventory_abi.check()
        bounded_native_capacity(self._bank,self._capacity_limit,expected=self._capacity)
        if self._owner.chemistry is not self._chem or self._owner.moe_cortex is not self._cortex:
            raise ValueError('native clock incarnation changed during association')
    def _checked_batch(self,world,env):
        self._inventory_guard()
        b=self._read()
        self._inventory_guard()
        if (type(b) is not AssociationBatch or b.origin not in (LIVE,FIXTURE) or b.authority is not self._authority or
            b.clock is not self._clock or b.world is not world or b.owner is not self._owner or b.bank is not self._bank or
            b.snapshot!=env.snapshot or b.envelope_seal!=env.seal or b.law_digest!=env.law_digest or
            world.version!=env.snapshot.generation or world.scope_versions.get(env.snapshot.context)!=env.snapshot.scope_version or
            b.bank_revision!=self._bank.revision or type(b.rows) is not tuple or len(b.rows)!=len(env.leaves)):
            raise ValueError('external association cut/Map/law catalog mismatch')
        require_selected_lane_authority(b,self._authenticate_selected)
        if b.origin==FIXTURE:
            if not self._fixture:raise ValueError('detached association cannot enter live mode')
        else:
            from hkb.core import Map
            from ziwago.organism.physiology import OrganismPhysiology
            if type(world) is not Map or type(self._owner.chemistry) is not OrganismPhysiology:raise ValueError('actual HKB and native chemistry required')
        for n in (b.epoch,b.tick,b.cortex_tick,b.bank_revision):_int(n)
        if b.tick!=b.cortex_tick or b.tick!=_int(self._owner.chemistry.tick) or b.cortex_tick!=_int(self._owner.moe_cortex.global_clock_tick):raise ValueError('source association cut clock drift')
        return b

    def admit(self,world,env:DAGEnvelope,inputs:tuple[NativeDAGInput,...]):
        if self._inventory_abi is not None:self._inventory_abi.check_source()
        from ziwago.memory.native_knowledge_core import Event
        from ziwago.memory.native_knowledge_coordinates import CoordinateLease
        if (type(env) is not DAGEnvelope or type(env.leaves) is not tuple or
                not 1<=len(env.leaves)<=MAX_RECEIPTS or env.completeness_qualified is not True or
                env.law_authority_qualified is not True or type(inputs) is not tuple or len(inputs)!=len(env.leaves)):
            raise ValueError('bounded qualified complete leaf envelope required')
        b=self._checked_batch(world,env)
        quote=quote_native_inventory('external_association',len(env.leaves),
                  sum(getattr(row,'selected_acquisition',None) is not None for row in b.rows),
                  self._capacity,max_page_references=self._page_reference_cap)
        # Bounded by number of requested leaf receipts. Bank.pages is stock
        # API; no copied global HKB or geometry index retained here.
        ids=set();pages=set();events=set();receipts=set();observations=set();groups={};sources=[]
        for leaf,row,item in zip(env.leaves,b.rows,inputs):
            self._inventory_guard()
            if (type(leaf) is not DAGLeaf or type(row) is not AssociationRow or type(item) is not NativeDAGInput or
                type(row.fact) is not FactPin or type(row.native) is not DAGSource or type(row.acquisition_event) is not Event or
                type(item.binding) is not NativeBinding or type(item.lease) is not CoordinateLease or type(item.lease.addresses) is not tuple or len(item.lease.addresses)!=3 or
                (leaf.node,leaf.ordinal,leaf.fact)!=(row.leaf_node,row.leaf_ordinal,row.fact) or
                (item.node,item.ordinal,item.binding.fact)!=(leaf.node,leaf.ordinal,leaf.fact)):
                raise ValueError('source association missing/permuted/foreign leaf')
            f=world.records.get(row.fact.id);p=row.fact;s=row.native;e=row.acquisition_event
            if (f is None or (f.key,f.scope,f.subject,f.role,f.obj,f.source,f.origin)!=(p.id,p.context,p.subject,p.predicate,p.object,p.source,'observation') or
                p.version!=env.snapshot.generation or p.scope_version!=env.snapshot.scope_version or p.context!=env.snapshot.context or
                p.source!=leaf.independence_group or (s.fact_id,s.group)!=(p.id,p.source)):
                raise ValueError('external source incorrectly bound to current HKB row/group')
            _sha(s.receipt_sha);_sha(row.observed_event_receipt)
            if (p.id in ids or item.binding.page_key in pages or e.key in events or s.receipt_sha in receipts or row.observed_event_receipt in observations):
                raise ValueError('physical source/association replay across distinct leaf receipts')
            page=next((x for x in self._bank.pages if x.key==item.binding.page_key),None)
            bind=item.binding
            if (page is None or (page.key,page.revision,page.fingerprint,page.event,page.zone)!=(bind.page_key,bind.page_revision,bind.page_sha,bind.page_event,bind.zone) or
                e.key!=page.event or e.zone!=page.zone or e.source!=page.code.fingerprint or e.tick>b.tick or
                not e.local_delivery or e.spikes<=0 or e.mesh_tags<=0 or e.energy<self._bank.min_energy):
                raise ValueError('no matching eligible current acquired Page/local Event receipt')
            # Exact current stock lease descriptors must be externally supplied,
            # not recomputed to conceal a mismatched producer receipt. The
            # nested native guard independently checks actual plan/role lanes.
            addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in item.lease.addresses)
            if (s.addresses!=addresses or s.activation_source!=item.lease.h.fingerprint or s.lineage!=item.lease.lineage or
                s.context_epoch!=item.lease.context_epoch or item.lease.bank_revision!=b.bank_revision or
                (s.active,s.weights,s.energy)!=(item.activation.zones,item.activation.weights,item.activation.energy)):
                raise ValueError('foreign or stale supplied lease association')
            # Crucial independent boundary: equality above is only consistency,
            # never authorization or physical occurrence authentication.
            verify_association_selected_lane(b,row,page,e,row.observed_event_receipt,self._authenticate_selected)
            if self._authenticate(b,row,page) is not True:
                raise ValueError('independent acquired-source/event authority refused')
            ids.add(p.id);pages.add(page.key);events.add(e.key);receipts.add(s.receipt_sha);observations.add(row.observed_event_receipt)
            groups.setdefault(p.source,[]).append(p.id);sources.append(s)
        fresh=self._checked_batch(world,env)
        if not b.same(fresh):raise ValueError('external source association cut moved during authentication')
        cut=DAGCut(b.origin,b.authority,b.clock,world,b.owner,b.bank,b.epoch,b.tick,b.cortex_tick,b.snapshot,b.bank_revision,b.envelope_seal,tuple(sources))
        return AssociationAdmission(cut,b,len(sources),tuple((k,tuple(v)) for k,v in groups.items()),inventory_quote=quote)

    def bind_capture(self,world,env,inputs):
        """One guard-local capture; exact full external batch must stay unchanged.

        Retain only the one bounded admission, including independent observed
        event receipt not represented in DAGCut. A new cut requires a new
        guard; this is not a durable event store or cross-guard replay policy.
        """
        initial=None
        def capture():
            nonlocal initial
            a=self.admit(world,env,inputs)
            if initial is None:initial=a.batch
            elif not initial.same(a.batch):raise ValueError('external acquisition receipt changed across guard capture')
            return a.cut
        return capture
