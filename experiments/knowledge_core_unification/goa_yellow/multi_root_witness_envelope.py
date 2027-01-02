"""Non-executing selected witnesses of an exact current multi-root regular batch.

One independent current full batch closure check, then root-bit selected
parent path only. No full per-root RegularResult projection, no global
graph/fact/geometry, no native/source/clock/candidate/empirical authority.
Exact actual receipt, law declaration, logical proof subtree and cue byte
interning across roots retains ALL root-specific ordered leaf occurrences.
"""
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .goa_native import SnapshotPin,FactPin,_validate_cue
from .hkb_direct import HKBReadBinding,_binding_current
from .law_catalog import CatalogPin,CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .nested_reasoning import Claim
from .recursive_reasoning import RecursiveBudget
from .regular_recursive import ProductState,ProductLink,RegularValue,ObservedHop,Production
from .multi_root_regular import (MultiRootRegularResult,RootClosure,RootAnswer,RootLinkGroup,RootAcceptGroup,
    verify_multi_root_regular,MAX_ROOTS)
from .extraction import _edge

VERSION='goa.multi-root-selected-witness.v1'
MAX_TEXT=256
@dataclass(frozen=True,slots=True)
class MultiRootEnvelopeBudget:
    max_roots:int=32
    max_group_entries:int=4096
    max_nodes:int=2048
    max_receipts:int=512
    max_occurrences:int=8192
    max_alternatives:int=2048
    max_missing_guards:int=2048
    max_path_steps:int=512
    max_law_metadata:int=4096
    max_payload_bytes:int=262144
    def __post_init__(self):
        for v,h in zip((self.max_roots,self.max_group_entries,self.max_nodes,self.max_receipts,self.max_occurrences,
                        self.max_alternatives,self.max_missing_guards,self.max_path_steps,self.max_law_metadata,self.max_payload_bytes),
                       (MAX_ROOTS,16384,4096,2048,16384,8192,8192,1024,8192,1048576),strict=True):
            if type(v)is not int or not 1<=v<=h:raise ValueError('explicit bounded multi-root envelope caps required')

@dataclass(frozen=True,slots=True)
class RootSelection:
    query:Query
    selected_object:str|None # None only for exact current unknown root with zero alternatives
    input64:bytes

@dataclass(frozen=True,slots=True)
class RootAlternative:
    object:str
    status:str
    rank:int

@dataclass(frozen=True,slots=True)
class SharedFact:
    fact:FactPin
    domain:str
    target_type:str
    source_group:str # declared group only

@dataclass(frozen=True,slots=True)
class SharedDeclaration:
    key:str
    head:str
    path:tuple[str,...]
    guard:tuple[str,str]|None
    fit_source_groups:tuple[str,...]
    fit_versions:tuple[tuple[str,str],...]

@dataclass(frozen=True,slots=True)
class SharedWitnessNode:
    claim:Claim
    rank:int
    kind:str
    children:tuple[int,...]
    guard:int|None
    declaration:int|None
    receipt_indices:tuple[int,...]

@dataclass(frozen=True,slots=True)
class RootReceiptUse:
    ordinal:int # exact root traversal order; path reconstructible from DAG
    kind:str
    node:int
    receipt_ordinal:int
    fact_index:int

@dataclass(frozen=True,slots=True)
class RootProofOutline:
    query:Query
    status:str
    selected:str|None
    selected_status:str|None
    selected_rank:int|None
    alternatives:tuple[RootAlternative,...]
    missing_guards:tuple[tuple[str,str],...]
    cue_index:int
    root_node:int|None
    acceptance_group:int|None
    terminal_to_root_link_groups:tuple[int,...]
    receipt_uses:tuple[RootReceiptUse,...]
    @property
    def unique_value(self):return len(self.alternatives)==1

@dataclass(frozen=True,slots=True)
class MultiRootWitnessEnvelope:
    snapshot:SnapshotPin
    catalog_pin:CatalogPin
    cues:tuple[bytes,...]
    facts:tuple[SharedFact,...]
    declarations:tuple[SharedDeclaration,...]
    nodes:tuple[SharedWitnessNode,...]
    roots:tuple[RootProofOutline,...]
    verification_work:int
    index_work:int
    selected_export_work:int
    seal_work:int
    sealed_payload_bytes:int
    seal:str
    version:str=VERSION
    complete_current_batch:bool=True
    actual_selected_witnesses_checked:bool=True
    cue_syntax_only:bool=True
    logical_order_only:bool=True
    source_authenticated:bool=False
    hkb_support_qualified:bool=False
    empirical_law_authority:bool=False
    current_native_cut_authenticated:bool=False
    candidate_mapping_verified:bool=False
    production_association_permitted:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True,slots=True)
class MultiRootEnvelopeAttempt:
    status:str
    reason:str
    envelope:MultiRootWitnessEnvelope|None
    verification_work:int
    index_work:int
    selected_export_work:int
    seal_work:int
    unreceipted_phase_grant:int
    work:int
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True,slots=True)
class MultiRootEnvelopeCheck:
    ok:bool
    reason:str
    work:int
    execution_permitted:bool=False

class _Refuse(Exception):pass
class _Cap(Exception):pass
class _Meter:
    def __init__(self,total):self.total=total;self.work=0;self.texts={}
    @property
    def remaining(self):return self.total-self.work
    def charge(self,n=1):
        if type(n)is not int or n<0:raise _Refuse('invalid_work_receipt')
        if n>self.remaining:raise _Cap('multi_root_envelope_work_budget')
        self.work+=n

def _exact(ok,why):
    if not ok:raise _Refuse(why)

def _text(x,m):
    _exact(type(x)is str and 0<len(x)<=MAX_TEXT,'bounded_typed_text')
    # Local exact immutable object validation interning only. Keep the
    # actual string strongly held for this one call; every reference still
    # charged, repeated known identity avoids repeated UTF-8 scans.
    m.charge();k=id(x)
    if m.texts.get(k) is x:return x
    m.charge(len(x));_exact(len(x.encode('utf8'))<=MAX_TEXT and '\0' not in x,'bounded_typed_text')
    m.texts[k]=x;return x

def _current(b,w,expected,pin):
    return (w is expected and type(b)is HKBReadBinding and _binding_current(b) and type(w)is b.map_type
            and w.version==pin.generation and w.scope_versions.get(pin.context)==pin.scope_version)

def _seal(payload,m,cap):
    enc=json.JSONEncoder(ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
    h=sha256();n=0
    for part in enc.iterencode(payload):
        raw=part.encode('utf8');m.charge(1+len(raw))
        if len(raw)>cap-n:raise _Cap('multi_root_envelope_payload_bytes')
        h.update(raw);n+=len(raw)
    return h.hexdigest(),n

def _payload(snapshot,pin,cues,facts,decls,nodes,roots):
    # Fixed versioned positional metadata, no full-batch result hashing.
    # Shared actual FactPin uses existing exact field order; IDs, source
    # groups, role types and literal cue hex retained.
    return (VERSION,(snapshot.owner,snapshot.generation,snapshot.context,snapshot.scope_version),
            (pin.owner,pin.generation,pin.context,pin.scope_version,pin.catalog_digest,pin.law_count,pin.source_sha256),
            tuple(c.hex()for c in cues),
            tuple((f.fact.key,f.domain,f.target_type,f.source_group)for f in facts),
            tuple((d.key,d.head,d.path,d.guard,d.fit_source_groups,d.fit_versions)for d in decls),
            tuple(((n.claim.subject,n.claim.predicate,n.claim.object),n.rank,n.kind,n.children,n.guard,n.declaration,n.receipt_indices)for n in nodes),
            tuple(((r.query.subject,r.query.predicate,r.query.object),r.status,r.selected,r.selected_status,r.selected_rank,
                   tuple((a.object,a.status,a.rank)for a in r.alternatives),r.missing_guards,r.cue_index,r.root_node,r.acceptance_group,
                   r.terminal_to_root_link_groups,tuple((u.ordinal,u.kind,u.node,u.receipt_ordinal,u.fact_index)for u in r.receipt_uses))for r in roots))

def _build_multi_root_envelope(binding,world,pin,queries,laws,result,*,expected_world,selections,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),envelope_budget=MultiRootEnvelopeBudget(),_streaming=False):
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded aggregate multi-root envelope work required')
    if type(budget)is not RecursiveBudget or type(catalog_budget)is not CatalogBudget or type(envelope_budget)is not MultiRootEnvelopeBudget:
        raise ValueError('explicit bounded multi-root verifier and envelope caps required')
    m=_Meter(total_work_units);o=envelope_budget;vw=iw=sw=unknown=0;sealwork=0
    def out(st,why,env=None):
        # On refusal, unclassified current phase work remains selected export
        # unless a known no-receipt verifier grant is charged separately.
        return MultiRootEnvelopeAttempt(st,why,env,vw,iw,m.work-vw-iw-sealwork-unknown,sealwork,unknown,m.work)
    try:
        m.charge()
        _exact(type(result)is MultiRootRegularResult and type(pin)is CatalogPin and result.pin==pin and type(laws)is tuple
            and type(queries)is tuple and 1<=len(queries)<=o.max_roots and type(result.queries)is tuple and result.queries==queries
            and result.complete is True and result.execution_permitted is False and result.write_permitted is False and result.hkb_support_qualified is False
            and type(result.roots)is tuple and len(result.roots)==len(queries) and type(result.link_groups)is tuple
            and type(result.acceptance_groups)is tuple and len(result.link_groups)+len(result.acceptance_groups)<=o.max_group_entries
            and type(selections)is tuple and len(selections)==len(queries),'bounded_complete_current_multi_root_required')
        _exact(_current(binding,world,expected_world,pin),'foreign_or_stale_current_map')
        # Caller must explicitly name each root in original batch order and
        # supply literal existing bytes. No derived cue, identity or selection.
        for q,s in zip(queries,selections,strict=True):
            m.charge();_exact(type(q)is Query and type(s)is RootSelection and type(s.query)is Query and s.query==q
                and q.object is None and (s.selected_object is None or type(s.selected_object)is str),'explicit_ordered_root_selection_required')
            _text(q.subject,m);_text(q.predicate,m)
            if s.selected_object is not None:_text(s.selected_object,m)
            _validate_cue(s.input64);m.charge(512)
        grant=min(m.remaining,budget.max_work_units)
        try:v=verify_multi_root_regular(binding,world,laws,result,pin=pin,queries=queries,
                                       budget=replace(budget,max_work_units=grant),catalog_budget=catalog_budget)
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError,RecursionError,RuntimeError,OverflowError):
            m.charge(grant);unknown+=grant;raise _Refuse('batch_verifier_no_receipt')
        if type(getattr(v,'work',None))is not int or not 0<=v.work<=grant:
            m.charge(grant);unknown+=grant;raise _Refuse('batch_verifier_invalid_receipt')
        m.charge(v.work);vw=v.work;_exact(v.ok,'current_complete_multi_root_verification:'+v.reason)
        _exact(_current(binding,world,expected_world,pin),'current_map_changed_after_batch')
        for label in (pin.owner,pin.generation,pin.context,pin.scope_version,pin.catalog_digest,pin.source_sha256):_text(label,m)
        snap=SnapshotPin(pin.owner,pin.generation,pin.context,pin.scope_version)
        # One shared state→group-index list, not expanded root-state incidence
        # or projected full per-root closure. Actual verifier already checked
        # masks/ranks/grounding, selected path checks again select exact bit.
        start=m.work;links={}
        try:
            for i,g in enumerate(result.link_groups):
                m.charge(2);_exact(type(g)is RootLinkGroup and type(g.link)is ProductLink and type(g.roots)is int,'typed_link_group')
                links.setdefault(g.link.state,[]).append(i)
            m.charge(len(laws)+len(result.productions));bylaw={l.key:l for l in laws};byprod={p.key:p for p in result.productions}
            _exact(len(bylaw)==len(laws) and len(byprod)==len(result.productions),'duplicate_law_or_production')
        finally:iw=m.work-start
        gl=binding.read_fn.__globals__;ft=gl.get('Fact');rt=gl.get('Role')
        _exact(type(ft)is type and type(rt)is type,'actual_fact_role_types_unavailable')
        facts=[];factby={};decls=[];declby={};nodes=[];nodeby={};roots=[];cues=[];cueby={}
        countalt=countmissing=countuses=lawmeta=0
        def node(claim,rank,kind,children=(),guard=None,decl=None,refs=()):
            m.charge(1+len(children)+len(refs)+int(guard is not None))
            n=SharedWitnessNode(claim,rank,kind,children,guard,decl,refs)
            i=nodeby.get(n)
            if i is None:
                _exact(len(nodes)<o.max_nodes,'shared_witness_node_cap');i=len(nodes);nodes.append(n);nodeby[n]=i
            return i
        def observe(a,p,z,receipts):
            _exact(type(receipts)is tuple and 1<=len(receipts)<=budget.max_rows,'actual_observed_receipts_required')
            for label in (a,p,z):_text(label,m)
            role=world.schema.get(p)
            _exact(type(role)is rt and role.name==p and type(role.functional)is bool and world.entities.get(a)==role.domain and world.entities.get(z)==role.target,'actual_current_role_type_mismatch')
            _text(role.domain,m);_text(role.target,m)
            refs=[]
            for r in receipts:
                m.charge(4);_exact(type(r)is Receipt,'invalid_actual_receipt')
                for label in (r.id,r.source,r.version,r.scope_version):_text(label,m)
                k=factby.get(r.id)
                if k is None:
                    f=world.records.get(r.id)
                    _exact(type(f)is ft and f.key==r.id,'actual_current_fact_type_or_key')
                    e=_edge(world,f,a,p,snap.context,snap.scope_version,role)
                    fp=FactPin.from_edge(e)
                    _exact(len(facts)<o.max_receipts,'shared_distinct_fact_cap')
                    k=len(facts);facts.append(SharedFact(fp,role.domain,role.target,fp.source));factby[r.id]=k
                sf=facts[k];fp=sf.fact
                _exact((fp.id,fp.subject,fp.predicate,fp.object,fp.context,fp.source,fp.version,fp.scope_version,fp.polarity,fp.status,fp.functional,sf.domain,sf.target_type,sf.source_group)
                    ==(r.id,a,p,z,snap.context,r.source,r.version,r.scope_version,1,'observation',role.functional,role.domain,role.target,r.source),'exact_current_repeated_or_new_fact_pin_mismatch')
                refs.append(k)
            _exact(len(set(refs))==len(refs),'duplicate_observed_receipt_occurrence')
            return node(Claim(a,p,z),0,'observed',refs=tuple(refs))
        def obshop(h,a=None,p=None,z=None):
            _exact(type(h)is ObservedHop and (a is None or h.subject==a)and (p is None or h.predicate==p)and(z is None or h.object==z),'typed_actual_hop_mismatch')
            return observe(h.subject,h.predicate,h.object,h.receipts)
        def declaration(key,state,tail):
            nonlocal lawmeta
            p=byprod.get(key);l=bylaw.get(key)
            _exact(type(p)is Production and type(l)is binding.law_type and p.head==state.predicate==l.head and p.guard==l.guard
                and p.tail==tail and l.path==p.prefix+((tail,)if tail is not None else ()),'actual_declared_production_mismatch')
            i=declby.get(key)
            if i is None:
                lawmeta+=len(l.path)+len(l.sources)+len(l.fit_versions)
                _exact(lawmeta<=o.max_law_metadata,'shared_law_metadata_cap')
                m.charge(1+len(l.path)+len(l.sources)+len(l.fit_versions))
                for label in (l.key,l.head,*l.path,*l.sources):_text(label,m)
                if l.guard:
                    for label in l.guard:_text(label,m)
                for a,v in l.fit_versions:_text(a,m);_text(v,m)
                i=len(decls);declby[key]=i;decls.append(SharedDeclaration(l.key,l.head,l.path,l.guard,l.sources,l.fit_versions))
            return i,p
        def law_node(state,key,hops,guard,target,tailidx=None):
            _exact(type(state)is ProductState and type(hops)is tuple,'typed_selected_production')
            tail=nodes[tailidx].claim.predicate if tailidx is not None else None
            k,p=declaration(key,state,tail)
            _exact(len(hops)==len(p.prefix),'selected_ordered_prefix_length')
            cur=state.subject;cs=[]
            for pred,h in zip(p.prefix,hops,strict=True):
                i=obshop(h,cur,pred);cs.append(i);cur=nodes[i].claim.object
            if tailidx is not None:
                c=nodes[tailidx].claim
                _exact((c.subject,c.object)==(cur,target),'selected_tail_claim_mismatch')
                cs.append(tailidx);cur=c.object
            _exact(cur==target and bool(cs),'selected_chain_endpoint')
            if p.guard is None:_exact(guard is None,'unexpected_selected_guard');g=None
            else:g=obshop(guard,state.subject,*p.guard)
            rank=1+max([nodes[i].rank for i in cs]+([0]if g is not None else []))
            _exact(rank<=budget.max_rank,'selected_rank_limit')
            return node(Claim(state.subject,state.predicate,target),rank,'conditional_law',tuple(cs),g,k)
        for i,(r,q,s) in enumerate(zip(result.roots,queries,selections,strict=True)):
            m.charge()
            _exact(type(r)is RootClosure and r.query==q and type(r.values)is tuple and type(r.missing_guards)is tuple,'root_readout_shape')
            countalt+=len(r.values);countmissing+=len(r.missing_guards)
            _exact(countalt<=o.max_alternatives and countmissing<=o.max_missing_guards,'root_alternative_or_missing_cap')
            alts=[];match=[]
            for v in r.values:
                m.charge();_exact(type(v)is RootAnswer and v.status in ('observed','conditional_law') and type(v.rank)is int,'typed_root_alternative')
                _text(v.object,m);_text(v.status,m);alts.append(RootAlternative(v.object,v.status,v.rank))
                if v.object==s.selected_object:match.append(v)
            missing=[]
            for a,pred in r.missing_guards:
                m.charge();_text(a,m);_text(pred,m);missing.append((a,pred))
            ci=cueby.get(s.input64)
            if ci is None:ci=len(cues);cueby[s.input64]=ci;cues.append(s.input64)
            if s.selected_object is None:
                _exact(r.status=='unknown' and not r.values,'explicit_selected_value_required_for_nonempty_root')
                roots.append(RootProofOutline(q,r.status,None,None,None,tuple(alts),tuple(missing),ci,None,None,(),()))
                continue
            _exact(len(match)==1 and r.status in ('fact','conditional_derived'),'selected_root_alternative_unavailable_or_ambiguous')
            a=match[0];bit=1<<i
            _exact(type(a.acceptance)is int and 0<=a.acceptance<len(result.acceptance_groups),'selected_acceptance_index')
            ag=result.acceptance_groups[a.acceptance];v=ag.value
            _exact(type(ag)is RootAcceptGroup and type(v)is RegularValue and bool(ag.roots&bit)
                and (v.object,v.status,v.rank)==(a.object,a.status,a.rank),'selected_root_acceptance_mismatch')
            route=[];seen=set();x=v.terminal;last=None
            while True:
                m.charge();_exact(type(x)is ProductState and x not in seen and len(route)<o.max_path_steps,'selected_root_route_cycle_or_cap')
                seen.add(x);chosen=None
                for j in links.get(x,()):
                    m.charge();g=result.link_groups[j]
                    if g.roots&bit:
                        _exact(chosen is None,'duplicate_selected_root_state');chosen=j
                _exact(chosen is not None,'missing_selected_root_state')
                l=result.link_groups[chosen].link;route.append(chosen)
                _exact(l.state==x and (last is None or l.depth==last-1),'selected_root_ranked_link')
                last=l.depth
                if l.parent is None:
                    _exact(l.depth==0 and l.state==ProductState(q.subject,q.predicate),'foreign_selected_root')
                    break
                x=l.parent
            if v.production is None:
                _exact(not v.hops and v.guard is None,'selected_observed_terminal_shape')
                previous=observe(v.terminal.subject,v.terminal.predicate,v.object,v.observed_receipts)
            else:
                _exact(not v.observed_receipts,'selected_law_terminal_shape')
                previous=law_node(v.terminal,v.production,v.hops,v.guard,v.object)
            # Actual ordered production path, bottom-up in the exact selected
            # root-specific mask. Common suffixes intern exact subtrees only.
            for j in route[:-1]:
                m.charge();l=result.link_groups[j].link
                previous=law_node(l.parent,l.production,l.hops,l.guard,v.object,previous)
            n=nodes[previous]
            _exact(n.claim==Claim(q.subject,q.predicate,s.selected_object)and n.rank==a.rank and (n.kind=='observed')==(a.status=='observed'),'selected_expanded_root_mismatch')
            # Every exact traversal occurrence retained in order; an
            # explicit full path per occurrence would duplicate O(depth²)
            # indices. The topological child/guard order reconstructs each
            # logical path independently, not physical chronology.
            uses=[];todo=[(previous,0,'root_observed')]
            while todo:
                j,depth,kind=todo.pop();m.charge()
                _exact(depth<=o.max_path_steps,'ordered_root_use_path_cap')
                n=nodes[j]
                if n.kind=='observed':
                    for ordinal,k in enumerate(n.receipt_indices):
                        _exact(countuses<o.max_occurrences,'root_receipt_occurrence_cap')
                        countuses+=1;m.charge();uses.append(RootReceiptUse(len(uses),kind,j,ordinal,k))
                else:
                    if n.guard is not None:todo.append((n.guard,depth+1,'guard'))
                    for k in reversed(n.children):todo.append((k,depth+1,'premise'))
            _exact(bool(uses),'selected_witness_missing_actual_receipts')
            roots.append(RootProofOutline(q,r.status,s.selected_object,a.status,a.rank,tuple(alts),tuple(missing),ci,previous,a.acceptance,tuple(route),tuple(uses)))
        _exact(any(r.root_node is not None for r in roots),'no_selected_observed_or_conditional_witness')
        _exact(_current(binding,world,expected_world,pin),'current_map_changed_during_envelope')
        # Seal exact selected typed metadata only, not full compact closure
        # result. Current independent batch replay required every call.
        selected_work=m.work-vw-iw;start=m.work
        try:
            if _streaming:
                from .multi_root_streaming_seal import _streaming_seal
                seal,nbytes,_=_streaming_seal(snap,pin,cues,facts,decls,nodes,roots,m,o.max_payload_bytes)
            else:seal,nbytes=_seal(_payload(snap,pin,cues,facts,decls,nodes,roots),m,o.max_payload_bytes)
        finally:sealwork=m.work-start
        _exact(_current(binding,world,expected_world,pin),'current_map_changed_at_seal')
        env=MultiRootWitnessEnvelope(snap,pin,tuple(cues),tuple(facts),tuple(decls),tuple(nodes),tuple(roots),
                                     vw,iw,selected_work,sealwork,nbytes,seal)
        return out('qualified_nonexecuting_multi_root_envelope','current_root_specific_conditional_metadata_only',env)
    except (_Cap,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError,UnicodeError)as e:
        return out('refused',str(e)[:MAX_TEXT])

def build_multi_root_envelope(binding,world,pin,queries,laws,result,*,expected_world,selections,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),envelope_budget=MultiRootEnvelopeBudget()):
    """Original exact v1 builder; default seal implementation unchanged."""
    return _build_multi_root_envelope(binding,world,pin,queries,laws,result,expected_world=expected_world,selections=selections,
        total_work_units=total_work_units,budget=budget,catalog_budget=catalog_budget,envelope_budget=envelope_budget)

def _shape_check(e,m,o):
    """Bounded exact typed shell before replay/equality (not proof)."""
    def st(v):m.charge();_exact(type(v)is str and 0<len(v)<=MAX_TEXT,'envelope_text_type_or_length')
    def it(v,optional=False):
        m.charge();_exact(optional and v is None or type(v)is int and 0<=v<=MAX_WORK,'envelope_integer_type')
    def ts(v,limit):
        m.charge();_exact(type(v)is tuple and len(v)<=limit,'envelope_tuple_shape')
    def pair(v):
        ts(v,2);_exact(len(v)==2,'envelope_text_pair');st(v[0]);st(v[1])
    m.charge()
    _exact(type(e)is MultiRootWitnessEnvelope and type(e.snapshot)is SnapshotPin and type(e.catalog_pin)is CatalogPin,'wrong_multi_root_envelope_type')
    st(e.version);st(e.seal);_exact(e.version==VERSION and len(e.seal)==64,'envelope_version_or_seal')
    for k,v in (('complete_current_batch',True),('actual_selected_witnesses_checked',True),('cue_syntax_only',True),('logical_order_only',True),
        ('source_authenticated',False),('hkb_support_qualified',False),('empirical_law_authority',False),('current_native_cut_authenticated',False),
        ('candidate_mapping_verified',False),('production_association_permitted',False),('execution_permitted',False),('write_permitted',False)):
        m.charge();_exact(type(getattr(e,k))is bool and getattr(e,k)is v,'envelope_authority_flag')
    for n in (e.verification_work,e.index_work,e.selected_export_work,e.seal_work,e.sealed_payload_bytes):it(n)
    _exact(e.sealed_payload_bytes<=o.max_payload_bytes,'envelope_payload_limit')
    for t in (e.snapshot.owner,e.snapshot.generation,e.snapshot.context,e.snapshot.scope_version,e.catalog_pin.owner,
              e.catalog_pin.generation,e.catalog_pin.context,e.catalog_pin.scope_version,e.catalog_pin.catalog_digest,e.catalog_pin.source_sha256):st(t)
    it(e.catalog_pin.law_count)
    for xs,limit in ((e.cues,o.max_roots),(e.facts,o.max_receipts),(e.declarations,o.max_law_metadata),(e.nodes,o.max_nodes),(e.roots,o.max_roots)):ts(xs,limit)
    for c in e.cues:
        m.charge();_exact(type(c)is bytes and len(c)==512,'envelope_literal_cue')
    for f in e.facts:
        m.charge();_exact(type(f)is SharedFact and type(f.fact)is FactPin,'envelope_fact_type')
        p=f.fact
        for t in (p.id,p.subject,p.predicate,p.object,p.context,p.source,p.version,p.scope_version,p.status,f.domain,f.target_type,f.source_group):st(t)
        m.charge(2);_exact(type(p.polarity)is int and p.polarity==1 and type(p.functional)is bool,'envelope_fact_polarity')
    lawmeta=0
    for d in e.declarations:
        m.charge();_exact(type(d)is SharedDeclaration,'envelope_declaration_type')
        st(d.key);st(d.head);ts(d.path,o.max_law_metadata);ts(d.fit_source_groups,o.max_law_metadata);ts(d.fit_versions,o.max_law_metadata)
        lawmeta+=len(d.path)+len(d.fit_source_groups)+len(d.fit_versions);_exact(lawmeta<=o.max_law_metadata,'envelope_law_metadata_cap')
        for x in d.path+d.fit_source_groups:st(x)
        if d.guard is not None:pair(d.guard)
        for x in d.fit_versions:pair(x)
    for i,n in enumerate(e.nodes):
        m.charge();_exact(type(n)is SharedWitnessNode and type(n.claim)is Claim,'envelope_node_type')
        for x in (n.claim.subject,n.claim.predicate,n.claim.object,n.kind):st(x)
        it(n.rank);it(n.guard,True);it(n.declaration,True)
        _exact((n.guard is None or n.guard<i)and(n.declaration is None or n.declaration<len(e.declarations)),'envelope_node_reference')
        ts(n.children,o.max_path_steps);ts(n.receipt_indices,o.max_receipts)
        for x in n.children:it(x);_exact(x<i,'envelope_child_reference')
        for x in n.receipt_indices:it(x);_exact(x<len(e.facts),'envelope_fact_reference')
    ca=cm=cu=0
    for r in e.roots:
        m.charge();_exact(type(r)is RootProofOutline and type(r.query)is Query and r.query.object is None,'envelope_root_type')
        st(r.query.subject);st(r.query.predicate);st(r.status)
        if r.selected is not None:st(r.selected)
        if r.selected_status is not None:st(r.selected_status)
        for x in (r.selected_rank,r.root_node,r.acceptance_group):it(x,True)
        it(r.cue_index);_exact(r.cue_index<len(e.cues) and(r.root_node is None or r.root_node<len(e.nodes)),'envelope_root_reference')
        for xs,lim in ((r.alternatives,o.max_alternatives),(r.missing_guards,o.max_missing_guards),(r.receipt_uses,o.max_occurrences),(r.terminal_to_root_link_groups,o.max_path_steps)):ts(xs,lim)
        ca+=len(r.alternatives);cm+=len(r.missing_guards);cu+=len(r.receipt_uses)
        _exact(ca<=o.max_alternatives and cm<=o.max_missing_guards and cu<=o.max_occurrences,'envelope_root_aggregate_cap')
        for x in r.alternatives:
            m.charge();_exact(type(x)is RootAlternative,'envelope_alternative_type');st(x.object);st(x.status);it(x.rank)
        for x in r.missing_guards:pair(x)
        for x in r.terminal_to_root_link_groups:it(x);_exact(x<o.max_group_entries,'envelope_route_group_reference')
        for j,u in enumerate(r.receipt_uses):
            m.charge();_exact(type(u)is RootReceiptUse,'envelope_use_type')
            for x in (u.ordinal,u.node,u.receipt_ordinal,u.fact_index):it(x)
            st(u.kind);_exact(u.ordinal==j and u.node<len(e.nodes) and u.fact_index<len(e.facts),'envelope_use_reference')
    return True

def _verify_multi_root_envelope(binding,world,pin,queries,laws,result,envelope,*,expected_world,selections,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),envelope_budget=MultiRootEnvelopeBudget(),_streaming=False):
    if type(total_work_units)is not int or not 0<=total_work_units<=MAX_WORK or type(envelope_budget)is not MultiRootEnvelopeBudget:
        raise ValueError('explicit bounded multi-root envelope check caps required')
    pre=_Meter(total_work_units)
    try:_shape_check(envelope,pre,envelope_budget)
    except (_Cap,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError)as e:
        return MultiRootEnvelopeCheck(False,str(e)[:MAX_TEXT],pre.work)
    a=_build_multi_root_envelope(binding,world,pin,queries,laws,result,expected_world=expected_world,selections=selections,total_work_units=pre.remaining,
                                budget=budget,catalog_budget=catalog_budget,envelope_budget=envelope_budget,_streaming=_streaming)
    if a.envelope is None:return MultiRootEnvelopeCheck(False,a.reason,pre.work+a.work)
    quote=a.envelope.sealed_payload_bytes+64
    if quote>pre.remaining-a.work:return MultiRootEnvelopeCheck(False,'multi_root_envelope_comparison_budget',pre.work+a.work)
    ok=a.envelope==envelope and _current(binding,world,expected_world,pin)
    return MultiRootEnvelopeCheck(ok,'exact_current_multi_root_envelope_reissued'if ok else 'current_multi_root_envelope_mismatch',pre.work+a.work+quote)


def verify_multi_root_envelope(binding,world,pin,queries,laws,result,envelope,*,expected_world,selections,total_work_units,
        budget=RecursiveBudget(),catalog_budget=CatalogBudget(),envelope_budget=MultiRootEnvelopeBudget()):
    """Original v1 independent current reissue; default seal unchanged."""
    return _verify_multi_root_envelope(binding,world,pin,queries,laws,result,envelope,expected_world=expected_world,selections=selections,
        total_work_units=total_work_units,budget=budget,catalog_budget=catalog_budget,envelope_budget=envelope_budget)
