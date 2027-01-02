"""Detached recursive observed-leaf association, independent proof authority.

A current exact recursive certificate/selected value/complete alternatives
must requalify before any stock Page lookup. No fake NestedResult/DAGEnvelope
or derived native head. Every distinct observed receipt gets an explicit
external cut/source/Event association and exact current stock role plan;
repeated logical occurrences are references, not extra native geometry.
"""
from dataclasses import dataclass
from .recursive_handoff import RecursiveEnvelope,recursive_envelope
from .observed_source_contract import ObservedSourceClaim,verify_observed_source
from .goa_native import NativeBinding,native_page_geometry,MAX_LANES,MAX_STEPS,bounded_native_capacity,MAX_NATIVE_PREFLIGHT_CAPACITY,NativeInventoryQuote,quote_native_inventory
from .live_cut_guard import LIVE,FIXTURE,_int
from .selected_acquisition_lane import SelectedAcquisition,require_selected_lane_authority,verify_association_selected_lane

ROLES=('object','relation','context')
MAX_LEAVES=min(MAX_STEPS,MAX_LANES//3)

@dataclass(frozen=True,slots=True)
class RecursiveAssociationRow:
    occurrences:tuple[tuple[int,int,int],...] # (node, receipt ordinal, exact node rank)
    source:ObservedSourceClaim
    selected_acquisition:SelectedAcquisition|None=None # required for LIVE

@dataclass(frozen=True,slots=True)
class RecursiveNativeInput:
    occurrences:tuple[tuple[int,int,int],...]
    binding:NativeBinding
    lease:object
    activation:object

@dataclass(frozen=True,slots=True,eq=False)
class RecursiveAssociationBatch:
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
    catalog_pin:object
    proof_certificate:str
    envelope_seal:str
    selected:str
    alternatives:tuple
    rows:tuple[RecursiveAssociationRow,...]

    def same(self,x):
        return type(x) is RecursiveAssociationBatch and all(getattr(self,k) is getattr(x,k) for k in ('authority','clock','world','owner','bank')) and self.key==x.key
    @property
    def key(self):
        return (self.origin,self.epoch,self.tick,self.cortex_tick,self.bank_revision,self.snapshot,self.catalog_pin,
                self.proof_certificate,self.envelope_seal,self.selected,self.alternatives,self.rows)

@dataclass(frozen=True,slots=True)
class RecursiveSourceStep:
    occurrences:tuple[tuple[int,int,int],...]
    fact:object
    group:str
    source:object
    observed_event_receipt:str
    routes:tuple
    active:tuple[int,...]
    weights:tuple[float,...]
    energy:tuple[float,...]
    lineage:str
    context_epoch:int

@dataclass(frozen=True,slots=True,eq=False)
class RecursiveSourceAdmission:
    envelope:RecursiveEnvelope
    batch:RecursiveAssociationBatch
    steps:tuple[RecursiveSourceStep,...]
    groups:tuple[tuple[str,tuple[str,...]],...]
    inventory_quote:NativeInventoryQuote|None=None
    @property
    def independent_evidence_qualified(self):return False
    @property
    def conditional_law_authority_qualified(self):return False
    @property
    def production_association_permitted(self):return False
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False

class RecursiveSourceGuard:
    """One-use complete current recursive proof + all observed source receipts.

    `read_batch` and `authenticate_acquisition` come from an independent
    external owner; epoch/clock/source identities cannot be manufactured by
    GOA, and arbitrary callback outputs are not inherently trusted. Caller
    must hold actual exclusive paused native owner and current catalog/Map.
    This metadata/role plan preflight never fires, schedules or qualifies
    conditional law semantics as native truth. Fixture origin stays detached.
    """
    def __init__(self,*,read_batch,authenticate_acquisition,authority,clock,owner,bank,view,allow_fixture=False,authenticate_selected=None,max_bank_capacity=MAX_NATIVE_PREFLIGHT_CAPACITY,max_page_references=None):
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
        from ziwago.memory.native_knowledge_coordinates import CoordinateView
        if (not callable(read_batch) or not callable(authenticate_acquisition) or authority is None or clock is None or owner is None or
            type(bank) is not NativeKnowledgeCore or type(view) is not CoordinateView or type(allow_fixture) is not bool):
            raise ValueError('independent current recursive source/cut authority required')
        self._read=read_batch;self._authenticate=authenticate_acquisition;self._authority=authority;self._clock=clock
        self._owner=owner;self._bank=bank;self._view=view;self._fixture=allow_fixture;self._authenticate_selected=authenticate_selected
        self._capacity=bounded_native_capacity(bank,max_bank_capacity);self._capacity_limit=max_bank_capacity;self._page_reference_cap=max_page_references
        from .native_inventory_abi import NativeInventoryABI
        self._inventory_abi=NativeInventoryABI(self._bank,self._view) if max_page_references is not None else None
        self._chem=owner.chemistry;self._cortex=owner.moe_cortex;self._ticket=None;self._args=None;self._closed=False

    def _inventory_guard(self):
        if self._inventory_abi is not None:self._inventory_abi.check()
        bounded_native_capacity(self._bank,self._capacity_limit,expected=self._capacity)
        if self._owner.chemistry is not self._chem or self._owner.moe_cortex is not self._cortex:
            raise ValueError('native clock incarnation changed during recursive association')
    def _checked_batch(self,world,env):
        self._inventory_guard()
        b=self._read()
        self._inventory_guard()
        if (type(b) is not RecursiveAssociationBatch or b.origin not in (LIVE,FIXTURE) or b.authority is not self._authority or
            b.clock is not self._clock or b.world is not world or b.owner is not self._owner or b.bank is not self._bank or
            b.snapshot!=env.snapshot or b.catalog_pin!=env.catalog_pin or b.proof_certificate!=env.proof_certificate or
            b.envelope_seal!=env.seal or b.selected!=env.selected or b.alternatives!=env.alternatives or
            world.version!=env.snapshot.generation or world.scope_versions.get(env.snapshot.context)!=env.snapshot.scope_version or
            b.bank_revision!=self._bank.revision or type(b.rows) is not tuple or len(b.rows)!=len(env.receipts)):
            raise ValueError('external recursive association current cut/selection/catalog mismatch')
        require_selected_lane_authority(b,self._authenticate_selected)
        if b.origin==FIXTURE:
            if not self._fixture:raise ValueError('fixture cannot qualify a live recursive association')
        else:
            from ziwago.organism.physiology import OrganismPhysiology
            if type(self._chem) is not OrganismPhysiology:raise ValueError('actual native chemistry owner required')
        for n in (b.epoch,b.tick,b.cortex_tick,b.bank_revision):_int(n)
        if (self._owner.chemistry is not self._chem or self._owner.moe_cortex is not self._cortex or
            b.tick!=b.cortex_tick or b.tick!=_int(self._chem.tick) or b.cortex_tick!=_int(self._cortex.global_clock_tick)):
            raise ValueError('external recursive association native clock moved')
        return b

    def _preflight(self,binding,world,pin,query,laws,result,env,inputs,kwargs):
        if self._inventory_abi is not None:self._inventory_abi.check_source()
        from ziwago.memory.native_knowledge_coordinates import CoordinateLease,plan_role_read
        from ziwago.memory.native_knowledge_core import Event
        from .nested_handoff import DAGSource
        if type(env) is not RecursiveEnvelope:raise ValueError('explicit recursive envelope, not nested authority, required')
        before=self._checked_batch(world,env)
        fresh=recursive_envelope(binding,world,pin,query,laws,result,**kwargs)
        if fresh!=env:raise ValueError('current exact recursive selected witness/alternatives differ')
        b=self._checked_batch(world,env)
        if not before.same(b):raise ValueError('external recursive cut moved during proof qualification')
        if (not env.native_shape_fits_existing_caps or not 1<=len(env.receipts)<=MAX_LEAVES or
            type(inputs) is not tuple or len(inputs)!=len(env.receipts)):
            raise ValueError('bounded complete distinct recursive leaf inputs required')
        quote=quote_native_inventory('recursive_association',len(env.receipts),
                  sum(getattr(row,'selected_acquisition',None) is not None for row in b.rows),
                  self._capacity,max_page_references=self._page_reference_cap)
        ids=set();pages=set();events=set();receipts=set();observations=set();lineages=set();steps=[];groups={};context_epoch=None
        for leaf,row,item in zip(env.receipts,b.rows,inputs):
            self._inventory_guard()
            occurs=tuple((n,i,env.nodes[n].rank) for n,i in leaf.occurrences)
            if (type(row) is not RecursiveAssociationRow or type(item) is not RecursiveNativeInput or
                type(row.source) is not ObservedSourceClaim or type(item.binding) is not NativeBinding or
                type(item.lease) is not CoordinateLease or type(item.lease.addresses) is not tuple or len(item.lease.addresses)!=3 or row.occurrences!=occurs or item.occurrences!=occurs or
                row.source.fact!=leaf.fact or item.binding.fact!=leaf.fact or item.binding.tiles!=tuple((r,0) for r in ROLES)):
                raise ValueError('missing/permuted recursive leaf occurrence or rank mapping')
            # Check all occurrence indices against the exact independently
            # replayed logical witness. Shared references remain references.
            k=len(steps)
            if any(not 0<=n<len(env.nodes) or env.nodes[n].kind!='observed' or env.nodes[n].rank!=rank or
                   not 0<=i<len(env.nodes[n].receipt_indices) or env.nodes[n].receipt_indices[i]!=k for n,i,rank in occurs):
                raise ValueError('recursive leaf occurrence reference mismatch')
            # Detect aliased supplied physical identity before external auth,
            # so replay rejection is independent of an authority callback's
            # decision. Identity must still be independently verified below.
            claim=row.source
            if type(claim.event) is not Event or type(claim.native) is not DAGSource:
                raise ValueError('actual recursive source/Event claim required')
            if (leaf.fact.id in ids or item.binding.page_key in pages or claim.event.key in events or
                claim.native.receipt_sha in receipts or claim.observed_event_receipt in observations):
                raise ValueError('physical source/Event receipt replay across distinct recursive leaves')
            def authenticate_row(claim,page):
                verify_association_selected_lane(b,row,page,claim.event,claim.observed_event_receipt,self._authenticate_selected)
                return self._authenticate(b,row,page)
            v=verify_observed_source(world=world,snapshot=env.snapshot,expected_fact=leaf.fact,expected_group=leaf.independence_group,
                claim=row.source,native_owner=self._owner,bank=self._bank,lease=item.lease,activation=item.activation,binding=item.binding,
                cut_tick=b.tick,authenticate=authenticate_row)
            if (leaf.fact.id in ids or v.page_key in pages or v.event_key in events or v.source.receipt_sha in receipts or v.observed_event_receipt in observations):
                raise ValueError('physical source/Event receipt replay across distinct recursive leaves')
            self._inventory_guard()
            s=v.source;h=self._view.validate(item.lease,owner=self._owner,bank=self._bank)
            stock=plan_role_read(self._view,item.lease,item.activation)
            page=next(p for p in self._bank.pages if p.key==v.page_key)
            lanes=native_page_geometry(item.binding,page)
            if (s.activation_source!=h.fingerprint or stock.lineage!=s.lineage or stock.context_epoch!=s.context_epoch or
                stock.lineage in lineages or stock.bank_revision!=b.bank_revision or
                (context_epoch is not None and stock.context_epoch!=context_epoch) or stock.deferred or len(stock.routes)!=3 or stock.operator_calls!=0):
                raise ValueError('stale/incomplete stock recursive role plan')
            for expected,r in zip(lanes,stock.routes):
                a,l=r.address,r.lane
                if (expected.page_key,expected.kind,expected.page_revision,expected.page_sha,expected.page_event,expected.zone,expected.tile,expected.weight,expected.values64)!=(a.key,a.role,a.revision,a.page_sha,a.event,r.zone,l.index,l.weight,l.values.astype('<f4',copy=False).tobytes()) or (l.record,l.kind)!=(a.key,a.role):
                    raise ValueError('exact observed-recursive stock role lane mismatch')
            ids.add(leaf.fact.id);pages.add(v.page_key);events.add(v.event_key);receipts.add(s.receipt_sha);observations.add(v.observed_event_receipt);lineages.add(stock.lineage);context_epoch=stock.context_epoch
            groups.setdefault(leaf.independence_group,[]).append(leaf.fact.id)
            steps.append(RecursiveSourceStep(occurs,leaf.fact,leaf.independence_group,s,v.observed_event_receipt,lanes,item.activation.zones,item.activation.weights,item.activation.energy,stock.lineage,stock.context_epoch))
        self._inventory_guard()
        for item,step in zip(inputs,steps):
            if self._view.validate(item.lease,owner=self._owner,bank=self._bank).fingerprint!=step.source.activation_source:raise ValueError('recursive source changed during stock preflight')
        if not b.same(self._checked_batch(world,env)):raise ValueError('external recursive cut moved during stock association')
        return RecursiveSourceAdmission(env,b,tuple(steps),tuple((k,tuple(v)) for k,v in groups.items()),quote)

    def issue(self,binding,world,pin,query,laws,result,env,inputs,**kwargs):
        if self._closed or self._ticket is not None:raise ValueError('one-use recursive association guard')
        args=(binding,world,pin,query,laws,result,env,inputs,kwargs)
        try:self._ticket=self._preflight(*args)
        except Exception:self._closed=True;raise
        self._args=args;return self._ticket

    def consume(self,ticket):
        old=self._ticket;args=self._args;self._ticket=self._args=None
        if self._closed:raise ValueError('closed recursive association guard')
        self._closed=True
        if old is None or ticket is not old:raise ValueError('foreign/replayed recursive association ticket')
        fresh=self._preflight(*args)
        if not old.batch.same(fresh.batch) or old.envelope!=fresh.envelope or old.steps!=fresh.steps or old.inventory_quote!=fresh.inventory_quote:
            raise ValueError('recursive source association changed or ABA')
        return fresh
