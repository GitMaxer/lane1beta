"""Detached ordered typed DAG handoff: proof graph, never a scalar or scheduler.

A successful envelope is not a native logical conclusion. Every observed
receipt has an independently bound stock role lease; shared DAG nodes are
referenced rather than copied or collapsed. A nested Law is a conditional
application, not a native fact or a physical event. No geometry is invented.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .nested_reasoning import (NestedResult,NestedBudget,ProofNode,Claim,
                               verify_nested_replay,verify_nested_witnesses)
from .extraction import ExtractionBudget
from .goa_native import (SnapshotPin,FactPin,NativeBinding,ObservedLane,native_page_geometry,
                         cue_bytes,_sha,MAX_STEPS,MAX_LANES,bounded_native_capacity,MAX_NATIVE_PREFLIGHT_CAPACITY,NativeInventoryQuote,quote_native_inventory)
from .live_cut_guard import LIVE,FIXTURE,_int

MAX_RECEIPTS=min(MAX_STEPS,MAX_LANES//3)
ROLES=('object','relation','context')


def _hash(x):return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


@dataclass(frozen=True,slots=True)
class DAGLeaf:
    node:str
    ordinal:int
    fact:FactPin
    independence_group:str  # HKB source field is independence group, not row id


@dataclass(frozen=True,slots=True)
class DAGLaw:
    node:str
    law:str
    head:str
    path:tuple[str,...]
    guard:tuple[str,str]|None
    fit_groups:tuple[str,...]
    fit_versions:tuple[tuple[str,str],...]


@dataclass(frozen=True,slots=True)
class DAGEnvelope:
    snapshot:SnapshotPin
    input64:bytes
    root:str
    status:str
    proof_certificate:str
    law_digest:str
    nodes:tuple[ProofNode,...]  # ordered postorder, child IDs in law path order
    leaves:tuple[DAGLeaf,...]   # ordered first occurrence, all receipts on each leaf
    laws:tuple[DAGLaw,...]
    replay_work:int
    witness_work:int
    completeness_qualified:bool
    law_authority_qualified:bool
    seal:str
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False


def resolve_envelope(world,result,laws,*,cue64,replay_budget,verification_budget,
                     qualify_complete,qualify_law=None):
    """Independent current replay + witness validation + external completeness.

    `qualify_complete` is the independent applicable HKB/closure authority,
    never the result's Boolean alone. `qualify_law` qualifies exact current
    conditional applications, not a claim that the derived head was observed.
    Authority cost is external to reported replay/witness work. Only one
    unambiguous supported output is admitted. No native association inferred.
    """
    if (type(result) is not NestedResult or type(laws) is not tuple or
        type(replay_budget) is not NestedBudget or type(verification_budget) is not ExtractionBudget or
        result.status not in ('fact','conditional_derived') or not result.complete or
        result.execution_permitted or result.write_permitted or result.conflicts or result.unresolved or
        result.stale_laws or result.cycle_roles or len(result.values)!=1 or not callable(qualify_complete)):
        raise ValueError('one complete unambiguous current DAG required')
    cue=cue_bytes(cue64);snap=SnapshotPin(result.owner,result.generation,result.context,result.scope_version)
    if not verify_nested_replay(world,result,laws,budget=replay_budget):raise ValueError('current nested replay differs')
    verify=verify_nested_witnesses(world,result,laws,owner=snap.owner,verification_budget=verification_budget)
    if not verify.ok or qualify_complete(world,result,laws) is not True:
        raise ValueError('independent current witness and completion authority required')
    nodes={n.id:n for n in result.nodes};declared={l.key:l for l in laws};edges={e.id:e for e in result.view.edges}
    root=result.values[0].proof_node;ordered=[];leaves=[];used_laws=[];seen=set();visiting=set();fact_ids=set()
    def visit(ident):
        if ident in seen:return
        if ident in visiting or len(seen)+len(visiting)>=MAX_STEPS:raise ValueError('cyclic or oversized handoff DAG')
        visiting.add(ident);node=nodes[ident]
        if node.kind=='conditional_law':
            law=declared[node.law]
            if not callable(qualify_law) or qualify_law(world,law,node,result) is not True:
                raise ValueError('independent current conditional law authority required')
            for child in node.children:visit(child)
            if node.observed_guard is not None:visit(node.observed_guard)
            used_laws.append(DAGLaw(node.id,law.key,law.head,law.path,law.guard,law.sources,law.fit_versions))
        elif node.kind=='observed':
            for ri,receipt in enumerate(node.receipts):
                f=FactPin.from_edge(edges[receipt.id]);row=world.records.get(f.id)
                if (f.id in fact_ids or len(leaves)>=MAX_RECEIPTS or row is None or
                    (row.key,row.scope,row.subject,row.role,row.obj,row.source,row.origin)!=(f.id,f.context,f.subject,f.predicate,f.object,f.source,'observation')):
                    raise ValueError('missing/duplicate or oversized observed receipt')
                fact_ids.add(f.id);leaves.append(DAGLeaf(ident,ri,f,row.source))
        else:raise ValueError('unexpected DAG node')
        visiting.remove(ident);seen.add(ident);ordered.append(node)
    visit(root)
    if not leaves or (result.status=='fact')!= (not used_laws):raise ValueError('inconsistent proof kind')
    if world.version!=snap.generation or world.scope_versions.get(snap.context)!=snap.scope_version:
        raise ValueError('current HKB changed during envelope')
    seal=_hash(('goa.nested.handoff.v1',result.certificate,cue.hex(),root,
        tuple(n.id for n in ordered),tuple((l.node,l.ordinal,l.fact.key,l.independence_group) for l in leaves),
        tuple((l.node,l.law,l.head,l.path,l.guard,l.fit_groups,l.fit_versions) for l in used_laws)))
    return DAGEnvelope(snap,cue,root,result.status,result.certificate,result.law_digest,tuple(ordered),
                       tuple(leaves),tuple(used_laws),result.work,verify.work,True,True,seal)


@dataclass(frozen=True,slots=True)
class NativeDAGInput:
    node:str
    ordinal:int
    binding:NativeBinding
    lease:object
    activation:object


@dataclass(frozen=True,slots=True)
class DAGSource:
    """Independent external fact/source-to-current-native association receipt."""
    fact_id:str
    group:str
    receipt_sha:str
    activation_source:str
    addresses:tuple
    active:tuple[int,...]
    weights:tuple[float,...]
    energy:tuple[float,...]
    lineage:str
    context_epoch:int


@dataclass(frozen=True,slots=True,eq=False)
class DAGCut:
    origin:str
    authority:object
    clock:object
    world:object
    owner:object
    bank:object
    epoch:int
    tick:int
    cortex_tick:int
    snapshot:SnapshotPin
    bank_revision:int
    envelope_seal:str
    sources:tuple[DAGSource,...]
    def same(self,x):
        return type(x) is DAGCut and all(getattr(self,k) is getattr(x,k) for k in ('authority','clock','world','owner','bank')) and self.key==x.key
    @property
    def key(self): return (self.origin,self.epoch,self.tick,self.cortex_tick,self.snapshot,self.bank_revision,self.envelope_seal,self.sources)


@dataclass(frozen=True,slots=True)
class DAGNativeStep:
    leaf:DAGLeaf
    source:DAGSource
    routes:tuple[ObservedLane,...]
    lineage:str
    context_epoch:int
    active:tuple[int,...]
    weights:tuple[float,...]
    energy:tuple[float,...]
    interaction_indices:tuple[int,...]


@dataclass(frozen=True,slots=True,eq=False)
class DAGPreflight:
    envelope:DAGEnvelope
    cut:DAGCut
    steps:tuple[DAGNativeStep,...]
    inventory_quote:NativeInventoryQuote|None=None
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False


class NestedNativeGuard:
    """All-or-refuse stock role-plan preflight under a trusted external cut.

    The producer owns exact Map identity, monotonic ABA-safe cut, exclusive
    pause and independently acquired source mapping. No scheduler is called.
    Ticket consumed once; consumption repeats proof and stock plan checks.
    """
    def __init__(self,*,capture_current,authority,clock,owner,bank,view,allow_fixture=False,max_bank_capacity=MAX_NATIVE_PREFLIGHT_CAPACITY,max_page_references=None):
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
        from ziwago.memory.native_knowledge_coordinates import CoordinateView
        if (not callable(capture_current) or authority is None or clock is None or owner is None or
            type(bank) is not NativeKnowledgeCore or type(view) is not CoordinateView or type(allow_fixture) is not bool):
            raise ValueError('exact independent owner/clock/source authority required')
        self.capture=capture_current;self.authority=authority;self.clock=clock;self.owner=owner;self.bank=bank;self.view=view
        self.fixture=allow_fixture;self.ticket=None;self.args=None;self.closed=False
        self._capacity=bounded_native_capacity(bank,max_bank_capacity);self._capacity_limit=max_bank_capacity;self._page_reference_cap=max_page_references
        from .native_inventory_abi import NativeInventoryABI
        self._inventory_abi=NativeInventoryABI(self.bank,self.view) if max_page_references is not None else None
        self._chem=owner.chemistry;self._cortex=owner.moe_cortex

    def _inventory_guard(self):
        if self._inventory_abi is not None:self._inventory_abi.check()
        bounded_native_capacity(self.bank,self._capacity_limit,expected=self._capacity)
        if self.owner.chemistry is not self._chem or self.owner.moe_cortex is not self._cortex:
            raise ValueError('native clock incarnation changed during DAG handoff')
    def _cut(self,world,env):
        self._inventory_guard()
        c=self.capture()
        self._inventory_guard()
        if (type(c) is not DAGCut or c.authority is not self.authority or c.clock is not self.clock or
            c.world is not world or c.owner is not self.owner or c.bank is not self.bank or
            c.origin not in (LIVE,FIXTURE) or c.snapshot!=env.snapshot or c.envelope_seal!=env.seal or
            type(c.sources) is not tuple or len(c.sources)!=len(env.leaves) or
            c.bank_revision!=self.bank.revision or world.version!=env.snapshot.generation or
            world.scope_versions.get(env.snapshot.context)!=env.snapshot.scope_version):raise ValueError('foreign or stale external DAG cut')
        if c.origin==FIXTURE:
            if not self.fixture:raise ValueError('fixture cannot qualify a live handoff')
        else:
            from hkb.core import Map
            from ziwago.organism.physiology import OrganismPhysiology
            if type(world) is not Map or type(self.owner.chemistry) is not OrganismPhysiology:raise ValueError('actual stock owner and HKB required')
        for n in (c.epoch,c.tick,c.cortex_tick,c.bank_revision):_int(n)
        if c.tick!=c.cortex_tick or c.tick!=_int(self.owner.chemistry.tick) or c.cortex_tick!=_int(self.owner.moe_cortex.global_clock_tick):raise ValueError('current physical clocks disagree')
        ids=set();receipts=set()
        for leaf,s in zip(env.leaves,c.sources):
            if type(s) is not DAGSource or s.fact_id!=leaf.fact.id or s.group!=leaf.independence_group or type(s.addresses) is not tuple or len(s.addresses)!=3 or s.fact_id in ids or s.receipt_sha in receipts:
                raise ValueError('missing/duplicate/foreign source receipt')
            _sha(s.receipt_sha);_sha(s.activation_source);ids.add(s.fact_id);receipts.add(s.receipt_sha)
        return c

    def _preflight(self,world,result,laws,inputs,kwargs):
        if self._inventory_abi is not None:self._inventory_abi.check_source()
        from ziwago.memory.native_knowledge_coordinates import CoordinateLease,plan_role_read
        self._inventory_guard()
        before=self.capture()
        self._inventory_guard()
        env=resolve_envelope(world,result,laws,**kwargs);c=self._cut(world,env)
        if not c.same(before):raise ValueError('external DAG cut moved during proof qualification')
        if type(inputs) is not tuple or len(inputs)!=len(env.leaves):raise ValueError('all ordered leaf receipts require native lease')
        quote=quote_native_inventory('nested',len(env.leaves),0,self._capacity,max_page_references=self._page_reference_cap)
        steps=[];used=set();used_pages=set();epoch=None
        for leaf,s,item in zip(env.leaves,c.sources,inputs):
            self._inventory_guard()
            if (type(item) is not NativeDAGInput or type(item.binding) is not NativeBinding or type(item.lease) is not CoordinateLease or type(item.lease.addresses) is not tuple or len(item.lease.addresses)!=3 or
                (item.node,item.ordinal,item.binding.fact)!=(leaf.node,leaf.ordinal,leaf.fact) or
                item.binding.tiles!=tuple((r,0) for r in ROLES) or item.binding.page_key in used_pages):raise ValueError('ambiguous/foreign/permuted leaf mapping')
            page=next((p for p in self.bank.pages if p.key==item.binding.page_key),None)
            expected=native_page_geometry(item.binding,page)
            h=self.view.validate(item.lease,owner=self.owner,bank=self.bank)
            stock=plan_role_read(self.view,item.lease,item.activation)
            addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in item.lease.addresses)
            if (s.activation_source!=h.fingerprint or s.addresses!=addresses or
                (s.active,s.weights,s.energy,s.lineage,s.context_epoch)!=(item.activation.zones,item.activation.weights,item.activation.energy,stock.lineage,stock.context_epoch) or stock.lineage in used or
                stock.bank_revision!=c.bank_revision or (epoch is not None and stock.context_epoch!=epoch) or
                stock.deferred or len(stock.routes)!=3 or stock.operator_calls!=0):raise ValueError('invalid current ordered role plan')
            used.add(stock.lineage);used_pages.add(item.binding.page_key);epoch=stock.context_epoch
            for pin,r in zip(expected,stock.routes):
                a,l=r.address,r.lane
                if (pin.page_key,pin.kind,pin.page_revision,pin.page_sha,pin.page_event,pin.zone,pin.tile,pin.weight,pin.values64)!=(a.key,a.role,a.revision,a.page_sha,a.event,r.zone,l.index,l.weight,l.values.astype('<f4',copy=False).tobytes()) or (l.record,l.kind)!=(a.key,a.role):
                    raise ValueError('exact stock geometry differs from current source pin')
            steps.append(DAGNativeStep(leaf,s,expected,stock.lineage,stock.context_epoch,item.activation.zones,item.activation.weights,item.activation.energy,stock.interaction_indices))
        self._inventory_guard()
        for item,step in zip(inputs,steps):
            if self.view.validate(item.lease,owner=self.owner,bank=self.bank).fingerprint!=step.source.activation_source:raise ValueError('source changed during plan')
        if not c.same(self._cut(world,env)):raise ValueError('external DAG cut changed')
        return DAGPreflight(env,c,tuple(steps),quote)

    def issue(self,world,result,laws,inputs,**kwargs):
        if self.closed or self.ticket is not None:raise ValueError('one-use DAG guard')
        try:self.ticket=self._preflight(world,result,laws,inputs,kwargs)
        except Exception:self.closed=True;raise
        self.args=(world,result,laws,inputs,kwargs);return self.ticket

    def consume(self,ticket):
        old=self.ticket;args=self.args;self.ticket=self.args=None
        if self.closed:raise ValueError('closed DAG guard')
        self.closed=True
        if old is None or ticket is not old:raise ValueError('foreign/replayed DAG ticket')
        fresh=self._preflight(*args)
        if not old.cut.same(fresh.cut) or old.envelope!=fresh.envelope or old.steps!=fresh.steps or old.inventory_quote!=fresh.inventory_quote:raise ValueError('DAG handoff changed or ABA')
        return fresh
