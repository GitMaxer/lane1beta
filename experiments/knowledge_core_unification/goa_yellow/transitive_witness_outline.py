"""Non-executing typed nonlinear copy-SCC witness outline.

No stock Request, RecursiveEnvelope, DAGEnvelope, role lease, geometry, C/ZAP
or HKB law/support promotion. Requalifies the exact current complete
transitive result AND one explicit selected expanded witness independently.
Metadata carries literal existing canonical 64D input bytes, ordered law
children/guards and actual positive observed receipt occurrences. The local
Map identity fence and current content pin are not an external owner-wide
clock/cut or acquisition authority. No provider, cache or native dependency.
"""
from dataclasses import dataclass,replace,asdict
from hashlib import sha256
import json
from .goa_native import SnapshotPin,FactPin,_validate_cue
from .hkb_direct import HKBReadBinding,_binding_current
from .law_catalog import CatalogPin,CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .nested_reasoning import Claim
from .recursive_reasoning import RecursiveBudget,RankedNode
from .transitive_copy_scc import (TransitiveSCCResult,TransitiveValue,
    verify_transitive_scc,expand_transitive_witness,verify_expanded_transitive_witness)
from .extraction import _edge

MAX_TEXT=256
MAX_COMPACT=2048
MAX_NODES=512
MAX_RECEIPTS=256
MAX_LEAF_USES=1024
MAX_ALTERNATIVES=512
MAX_MISSING=1024
MAX_LAW_METADATA=4096
MAX_PAYLOAD_BYTES=262144

@dataclass(frozen=True,slots=True)
class OutlineBudget:
    max_compact_entries:int=1024
    max_nodes:int=128
    max_receipts:int=128
    max_leaf_uses:int=512
    max_alternatives:int=256
    max_missing_guards:int=512
    max_law_metadata:int=2048
    max_payload_bytes:int=131072
    def __post_init__(self):
        for v,limit in zip((self.max_compact_entries,self.max_nodes,self.max_receipts,
                self.max_leaf_uses,self.max_alternatives,self.max_missing_guards,
                self.max_law_metadata,self.max_payload_bytes),
                (MAX_COMPACT,MAX_NODES,MAX_RECEIPTS,MAX_LEAF_USES,MAX_ALTERNATIVES,
                 MAX_MISSING,MAX_LAW_METADATA,MAX_PAYLOAD_BYTES),strict=True):
            if type(v)is not int or not 1<=v<=limit:raise ValueError('explicit bounded outline caps required')

@dataclass(frozen=True,slots=True)
class OutlineAlternative:
    object:str
    status:str # actual observed or conditional_law
    rank_bound:int

@dataclass(frozen=True,slots=True)
class OutlineNode:
    id:int
    claim:Claim
    rank:int
    kind:str
    children:tuple[int,...] # exact logical path order, topological node IDs
    guard:int|None
    law:str|None
    receipt_indices:tuple[int,...] # original receipt order

@dataclass(frozen=True,slots=True)
class OutlineLaw:
    node:int
    key:str
    head:str
    path:tuple[str,...]
    guard:tuple[str,str]|None
    fit_source_groups:tuple[str,...] # declaration metadata only
    fit_versions:tuple[tuple[str,str],...]
    rank:int

@dataclass(frozen=True,slots=True)
class OutlineFact:
    fact:FactPin
    domain:str
    target_type:str
    source_group:str # declared group, not independence authentication

@dataclass(frozen=True,slots=True)
class OutlineReceiptUse:
    # Logical path from selected root; nonnegative ordered child index,
    # -1 guard edge. Never physical phase/clock/lane order.
    logical_path:tuple[int,...]
    kind:str # root_observed | premise | guard
    node:int
    receipt_ordinal:int
    fact_index:int

@dataclass(frozen=True,slots=True)
class TransitiveWitnessOutline:
    snapshot:SnapshotPin
    catalog_pin:CatalogPin
    input64:bytes
    query:Query
    result_status:str
    selected:str
    selected_status:str
    selected_rank:int
    selected_rank_bound:int
    alternatives:tuple[OutlineAlternative,...]
    root:int
    nodes:tuple[OutlineNode,...]
    facts:tuple[OutlineFact,...] # distinct actual observed Fact IDs only
    receipt_uses:tuple[OutlineReceiptUse,...] # every ordered logical use retained
    laws:tuple[OutlineLaw,...]
    missing_guards:tuple[tuple[str,str],...]
    closure_work:int
    expansion_work:int
    selected_witness_work:int
    export_work:int
    sealed_payload_bytes:int
    seal:str # exact outline replay diagnostic, NOT full compact result digest
    version:str='goa.transitive-witness-outline.v1'
    complete_current_closure:bool=True
    selected_witness_replayed:bool=True
    cue_syntax_only:bool=True
    logical_order_only:bool=True
    empirical_law_authority:bool=False
    hkb_support_qualified:bool=False
    source_authenticated:bool=False
    current_native_cut_authenticated:bool=False
    candidate_mapping_verified:bool=False
    production_association_permitted:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def unique_value(self):return len(self.alternatives)==1

@dataclass(frozen=True,slots=True)
class OutlineAttempt:
    status:str
    reason:str
    outline:TransitiveWitnessOutline|None
    closure_work:int
    expansion_work:int
    selected_witness_work:int
    export_work:int
    unreceipted_phase_grant:int
    work:int
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True,slots=True)
class OutlineCheck:
    ok:bool
    reason:str
    work:int
    execution_permitted:bool=False

class _Refuse(Exception):pass
class _Cap(Exception):pass
class _Meter:
    def __init__(self,total):self.total=total;self.work=0
    @property
    def remaining(self):return self.total-self.work
    def charge(self,n=1):
        if type(n)is not int or n<0:raise _Refuse('invalid_work_receipt')
        if n>self.remaining:raise _Cap('outline_work_budget')
        self.work+=n

def _exact(ok,why):
    if not ok:raise _Refuse(why)

def _text(x,m):
    # Bound before encoding. Work is logical character storage/scan units,
    # not elapsed CPU, HKB energy or a heap cap.
    _exact(type(x)is str and 0<len(x)<=MAX_TEXT,'bounded_typed_text')
    m.charge(1+len(x))
    _exact(len(x.encode('utf8'))<=MAX_TEXT and '\0' not in x,'bounded_typed_text')
    return x

def _valid_current(binding,world,expected_world,pin):
    return (world is expected_world and type(binding)is HKBReadBinding and _binding_current(binding) and
        type(world)is binding.map_type and world.version==pin.generation and
        world.scope_versions.get(pin.context)==pin.scope_version)

def _payload_hash(payload,m,cap):
    # Avoid a complete canonical string/bytes materialization. Payload object
    # already bounded by explicit metadata/occurrence/text caps; no claim
    # that it bounds the proof verifier's intermediate memory. Encode/hash
    # only accepted chunks; no partial seal on refusal.
    enc=json.JSONEncoder(ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))
    h=sha256();n=0
    for part in enc.iterencode(payload):
        raw=part.encode('utf8');m.charge(1+len(raw))
        if len(raw)>cap-n:raise _Cap('outline_payload_byte_limit')
        h.update(raw);n+=len(raw)
    return h.hexdigest(),n

def _build_transitive_outline(binding,world,pin,query,laws,result,*,expected_world,selected_object,input64,
        total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),outline_budget=OutlineBudget(),_compact=False,_include_payload=False):
    """Bounded current complete result + selected witness → detached outline.

    expected_world is the caller's exact paused/local immutable Map object;
    it is not retained and does not authenticate a durable current cut. Exact
    selection required even for singleton. Other alternatives remain explicit.
    Subphase work is actual verifier/expander receipts; metadata emission and
    canonical payload hashing separately count logical units. An unexpected
    phase failure with no receipt conservatively charges the phase grant.
    All refusals contain no partial witness or typed lane authority.
    """
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded aggregate outline work required')
    if type(budget)is not RecursiveBudget or type(catalog_budget)is not CatalogBudget or type(outline_budget)is not OutlineBudget:
        raise ValueError('explicit exact outline and verifier caps required')
    m=_Meter(total_work_units);o=outline_budget;cw=xw=vw=unknown=0
    def out(st,why,outline=None):
        cls=OutlineAttempt
        if _compact:
            from .compact_transitive_outline import CompactOutlineAttempt
            cls=CompactOutlineAttempt
        attempt=cls(st,why,outline,cw,xw,vw,m.work-cw-xw-vw-unknown,unknown,m.work)
        return (attempt,None) if _include_payload else attempt
    def phase(fn,grant):
        nonlocal unknown
        # The old actual solver budget has its own cap. Never infer zero
        # physical or source work from an ad-hoc verifier error.
        try:r=fn()
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError,RecursionError,RuntimeError,OverflowError):
            m.charge(grant);unknown+=grant;raise _Refuse('verification_phase_no_receipt')
        if type(getattr(r,'work',None))is not int or not 0<=r.work<=grant:
            m.charge(grant);unknown+=grant;raise _Refuse('verification_phase_invalid_receipt')
        m.charge(r.work);return r
    try:
        m.charge()
        _exact(type(result)is TransitiveSCCResult,'unsupported_nontransitive_or_aggregate_result')
        _exact(type(pin)is CatalogPin and type(query)is Query and query.object is None and type(laws)is tuple
            and type(result.pin)is CatalogPin and type(result.query)is Query and result.pin==pin and result.query==query and result.complete is True
            and result.execution_permitted is False and result.write_permitted is False and result.hkb_support_qualified is False
            and result.status in ('fact','conditional_derived') and type(result.values)is tuple and 1<=len(result.values)<=o.max_alternatives
            and type(result.tree)is tuple and len(result.tree)+len(result.values)+int(result.root_cycle is not None)<=o.max_compact_entries
            and type(result.missing_guards)is tuple and len(result.missing_guards)<=o.max_missing_guards,'bounded_complete_current_transitive_result_required')
        _exact(_valid_current(binding,world,expected_world,pin),'foreign_or_stale_current_map')
        _text(selected_object,m);_validate_cue(input64);m.charge(512) # literal existing <64d bytes
        snap=SnapshotPin(pin.owner,pin.generation,pin.context,pin.scope_version)
        # One exact selected value, not implied by geometry, ranked list or
        # multiplicity. Whole alternative inventory independently certified
        # in the following compact result verification.
        m.charge(len(result.values));matches=[x for x in result.values if type(x)is TransitiveValue and type(x.object)is str and x.object==selected_object]
        _exact(len(matches)==1,'selected_value_unavailable_or_ambiguous')
        grant=min(m.remaining,budget.max_work_units)
        r=phase(lambda:verify_transitive_scc(binding,world,laws,result,pin=pin,query=query,
            budget=replace(budget,max_work_units=grant),catalog_budget=catalog_budget),grant);cw=r.work
        _exact(r.ok,'current_complete_transitive_verification:'+r.reason)
        _exact(_valid_current(binding,world,expected_world,pin),'current_map_changed_after_closure')
        # Bound compact input AND expansion shape before its structural
        # verifier. Actual expander uses max_values for both compact tree/value
        # inventory and emitted nodes; independent max_nodes then limits
        # export. Work cap always applies even if compact inventory > node cap.
        maxv=min(budget.max_values,o.max_compact_entries)
        grant=min(m.remaining,budget.max_work_units)
        exp=phase(lambda:expand_transitive_witness(result,selected_object,total_work_units=grant,
             budget=replace(budget,max_work_units=grant,max_values=maxv)),grant);xw=exp.work
        _exact(exp.complete and type(exp.nodes)is tuple and bool(exp.nodes),'bounded_selected_witness_expansion:'+exp.reason)
        _exact(len(exp.nodes)<=o.max_nodes,'outline_node_cap')
        grant=min(m.remaining,budget.max_work_units)
        v=phase(lambda:verify_expanded_transitive_witness(binding,world,laws,result,exp,pin=pin,query=query,
             budget=replace(budget,max_work_units=grant,max_values=maxv),catalog_budget=catalog_budget),grant);vw=v.work
        _exact(v.ok,'current_selected_witness_verification:'+v.reason)
        _exact(_valid_current(binding,world,expected_world,pin),'current_map_changed_after_witness')

        for x in (pin.owner,pin.generation,pin.context,pin.scope_version,pin.catalog_digest,pin.source_sha256,query.subject,query.predicate,result.status):_text(x,m)
        m.charge(len(laws));bylaw={l.key:l for l in laws}
        _exact(len(bylaw)==len(laws),'duplicate_law_metadata')
        gl=binding.read_fn.__globals__;ft=gl.get('Fact');rt=gl.get('Role')
        _exact(type(ft)is type and type(rt)is type,'actual_fact_role_types_unavailable')
        alts=[]
        for a in result.values:
            m.charge();_text(a.object,m);_text(a.status,m)
            _exact(type(a)is TransitiveValue and a.status in ('observed','conditional_law') and type(a.rank_bound)is int and 0<=a.rank_bound<=budget.max_rank,'invalid_current_alternative')
            alts.append(OutlineAlternative(a.object,a.status,a.rank_bound))
        missing=[]
        for a,pred in result.missing_guards:
            m.charge();_text(a,m);_text(pred,m);missing.append((a,pred))
        nodes=[];facts=[];fact_by_id={};lawuses=[];law_metadata=0
        for n in exp.nodes:
            m.charge(1+len(n.children)+len(n.receipts)+int(n.guard is not None))
            _exact(type(n)is RankedNode and n.id==len(nodes) and type(n.claim)is Claim,'invalid_expanded_node')
            for label in (n.claim.subject,n.claim.predicate,n.claim.object,n.kind):_text(label,m)
            refs=[]
            if n.kind=='observed':
                role=world.schema.get(n.claim.predicate)
                _exact(type(role)is rt and role.name==n.claim.predicate and world.entities.get(n.claim.subject)==role.domain and world.entities.get(n.claim.object)==role.target and type(role.functional)is bool,'actual_current_role_type_mismatch')
                _text(role.domain,m);_text(role.target,m)
                for r in n.receipts:
                    m.charge(4);_exact(type(r)is Receipt,'invalid_actual_receipt')
                    for label in (r.id,r.source,r.version,r.scope_version):_text(label,m)
                    f=world.records.get(r.id)
                    _exact(type(f)is ft and f.key==r.id,'actual_current_fact_type_or_key')
                    e=_edge(world,f,n.claim.subject,n.claim.predicate,snap.context,snap.scope_version,role)
                    fp=FactPin.from_edge(e)
                    _exact((fp.id,fp.subject,fp.predicate,fp.object,fp.source,fp.version,fp.scope_version)==(r.id,n.claim.subject,n.claim.predicate,n.claim.object,r.source,r.version,r.scope_version),'exact_current_fact_pin_mismatch')
                    k=fact_by_id.get(fp.id)
                    of=OutlineFact(fp,role.domain,role.target,fp.source)
                    if k is None:
                        _exact(len(facts)<o.max_receipts,'distinct_observed_receipt_cap')
                        k=len(facts);fact_by_id[fp.id]=k;facts.append(of)
                    else:_exact(facts[k]==of,'conflicting_repeated_fact_pin')
                    refs.append(k)
            else:
                _exact(n.kind=='conditional_law','unsupported_witness_kind')
                l=bylaw.get(n.law);_exact(type(l)is binding.law_type and l.head==n.claim.predicate,'current_declared_law_metadata_mismatch')
                law_metadata+=len(l.path)+len(l.sources)+len(l.fit_versions)
                _exact(law_metadata<=o.max_law_metadata,'law_metadata_cap')
                m.charge(1+len(l.path)+len(l.sources)+len(l.fit_versions))
                for label in (l.key,l.head,*l.path,*l.sources):_text(label,m)
                if l.guard:
                    for label in l.guard:_text(label,m)
                for a,p in l.fit_versions:_text(a,m);_text(p,m)
                lawuses.append(OutlineLaw(n.id,l.key,l.head,l.path,l.guard,l.sources,l.fit_versions,n.rank))
            nodes.append(OutlineNode(n.id,n.claim,n.rank,n.kind,n.children,n.guard,n.law,tuple(refs)))
        # Every logical observed receipt occurrence is retained in root-
        # traversal body order, then per-law guard. Repeated uses are not
        # collapsed or interpreted as additional sources. Paths refer only
        # to exact DAG child ordinals; no acquisition chronology.
        uses=[];todo=[(len(nodes)-1,(), 'root_observed')]
        while todo:
            i,path,kind=todo.pop();m.charge(1+len(path))
            _exact(0<=i<len(nodes) and len(path)<=o.max_nodes,'invalid_or_unbounded_logical_path')
            n=nodes[i]
            if n.kind=='observed':
                for ordinal,k in enumerate(n.receipt_indices):
                    _exact(len(uses)<o.max_leaf_uses,'ordered_actual_occurrence_cap')
                    m.charge(1+len(path));uses.append(OutlineReceiptUse(path,kind,i,ordinal,k))
            else:
                if n.guard is not None:todo.append((n.guard,path+(-1,),'guard'))
                for j,k in reversed(tuple(enumerate(n.children))):todo.append((k,path+(j,),'premise'))
        root=nodes[-1];selected=matches[0]
        _exact(root.claim==Claim(query.subject,query.predicate,selected_object) and root.rank<=selected.rank_bound
            and (root.kind=='observed')==(selected.status=='observed') and uses,'selected_root_mismatch')
        _exact(_valid_current(binding,world,expected_world,pin),'current_map_changed_during_outline')
        # Bounded deterministic exact transport metadata seal. Full compact
        # result itself independently replayed each call (not hashed
        # wholesale/unmetered); only this selected outline+all alternatives
        # serialized. Equal valid alternative compact proofs can yield
        # equal outline; that is not a transferable source credential.
        payload=('goa.transitive-witness-outline.v1',asdict(snap),asdict(pin),input64.hex(),
            asdict(query),result.status,selected_object,selected.status,root.rank,selected.rank_bound,
            tuple(asdict(a) for a in alts),root.id,tuple(asdict(n) for n in nodes),tuple(asdict(f) for f in facts),
            tuple(asdict(u) for u in uses),tuple(asdict(l) for l in lawuses),tuple(missing))
        if _compact:
            from .compact_transitive_outline import _encode,CompactWitnessOutline,CompactOutlineAttempt
            wire,seal=_encode(payload,input64,m,o)
            _exact(_valid_current(binding,world,expected_world,pin),'current_map_changed_at_seal')
            compact=CompactWitnessOutline(wire,seal,len(wire),cw,xw,vw,m.work-cw-xw-vw)
            attempt=CompactOutlineAttempt('qualified_nonexecuting_compact_outline','current_conditional_witness_metadata_only',
                    compact,cw,xw,vw,m.work-cw-xw-vw,unknown,m.work)
            return (attempt,payload) if _include_payload else attempt
        seal,nbytes=_payload_hash(payload,m,o.max_payload_bytes)
        _exact(_valid_current(binding,world,expected_world,pin),'current_map_changed_at_seal')
        outline=TransitiveWitnessOutline(snap,pin,input64,query,result.status,selected_object,selected.status,root.rank,selected.rank_bound,
            tuple(alts),root.id,tuple(nodes),tuple(facts),tuple(uses),tuple(lawuses),tuple(missing),
            cw,xw,vw,m.work-cw-xw-vw,nbytes,seal)
        return out('qualified_nonexecuting_outline','current_conditional_witness_metadata_only',outline)
    except (_Cap,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError,UnicodeError) as e:
        return out('refused',str(e)[:MAX_TEXT])

def build_transitive_outline(binding,world,pin,query,laws,result,*,expected_world,selected_object,input64,
        total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),outline_budget=OutlineBudget()):
    """Original current qualified verbose outline (unchanged public semantics)."""
    return _build_transitive_outline(binding,world,pin,query,laws,result,expected_world=expected_world,
        selected_object=selected_object,input64=input64,total_work_units=total_work_units,budget=budget,
        catalog_budget=catalog_budget,outline_budget=outline_budget)

def verify_transitive_outline(binding,world,pin,query,laws,result,outline,*,expected_world,selected_object,input64,
        total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),outline_budget=OutlineBudget()):
    """Exact detached reissue/equality only; no standalone outline trusted."""
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK or type(outline_budget)is not OutlineBudget:
        raise ValueError('explicit bounded outline check caps required')
    if type(outline)is not TransitiveWitnessOutline:return OutlineCheck(False,'wrong_outline_type',0)
    # Basic constructed shape refusal before equality comparison.
    if any(type(x)is not tuple or len(x)>lim for x,lim in (
            (outline.nodes,outline_budget.max_nodes),(outline.facts,outline_budget.max_receipts),
            (outline.receipt_uses,outline_budget.max_leaf_uses),(outline.alternatives,outline_budget.max_alternatives),
            (outline.missing_guards,outline_budget.max_missing_guards),(outline.laws,outline_budget.max_nodes))):
        return OutlineCheck(False,'oversize_outline_shape',0)
    if (any(type(x)is not OutlineNode for x in outline.nodes) or
        any(type(x)is not OutlineFact for x in outline.facts) or
        any(type(x)is not OutlineReceiptUse or type(x.logical_path)is not tuple or len(x.logical_path)>outline_budget.max_nodes for x in outline.receipt_uses) or
        any(type(x)is not OutlineAlternative for x in outline.alternatives) or
        any(type(x)is not OutlineLaw for x in outline.laws) or
        type(outline.input64)is not bytes or len(outline.input64)!=512 or
        type(outline.seal)is not str or len(outline.seal)!=64):
        return OutlineCheck(False,'invalid_outline_shape',0)
    a=build_transitive_outline(binding,world,pin,query,laws,result,expected_world=expected_world,selected_object=selected_object,
        input64=input64,total_work_units=total_work_units,budget=budget,catalog_budget=catalog_budget,outline_budget=outline_budget)
    if a.outline is None:return OutlineCheck(False,'current_outline_mismatch:'+a.reason,a.work)
    # Comparison has its own conservative logical byte/reference quote,
    # charged before exact equality. No claim measured CPU or external I/O.
    quote=a.outline.sealed_payload_bytes+64
    if quote>total_work_units-a.work:return OutlineCheck(False,'outline_equality_work_budget',a.work)
    ok=a.outline==outline
    return OutlineCheck(ok,'exact_current_outline_reissued' if ok else 'current_outline_mismatch:exact_shape_or_content',a.work+quote)
