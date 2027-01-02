"""Detached typed recursive proof envelope, not a NestedResult or native lease.

Independently requalify the exact current ranked/fixed-point or compact
linear/right/left regular certificate and explicitly selected output. Return
one bounded ordered ranked witness and all output alternatives; no output
is promoted to a unique native fact or claimed independently supported HKB
truth. Actual leaves/receipts/groups are retained; repeated proof uses refer
to the same observed receipt, never duplicate geometry. No source mapping.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .recursive_reasoning import RecursiveResult,RecursiveBudget,RankedNode,verify_recursive
from .linear_recursive import LinearResult,verify_linear,expand_linear_witness
from .regular_recursive import RegularResult,verify_regular,expand_regular_witness
from .left_regular import LeftResult,verify_left_regular,expand_left_regular_witness
from .law_catalog import CatalogPin,CatalogBudget
from .proofs import Query,Receipt
from .nested_reasoning import Claim
from .extraction import _edge
from .goa_native import SnapshotPin,FactPin,cue_bytes,MAX_STEPS,MAX_LANES

MAX_NODES=512;MAX_RECEIPTS=256;MAX_OCCURRENCES=1024;MAX_ALTERNATIVES=512;MAX_EXPANSION_WORK=100000

@dataclass(frozen=True,slots=True)
class RecursiveEnvelopeBudget:
    max_nodes:int=128
    max_receipts:int=128
    max_occurrences:int=512
    max_alternatives:int=256
    max_expansion_work:int=20000
    def __post_init__(self):
        for n,m in ((self.max_nodes,MAX_NODES),(self.max_receipts,MAX_RECEIPTS),(self.max_occurrences,MAX_OCCURRENCES),(self.max_alternatives,MAX_ALTERNATIVES),(self.max_expansion_work,MAX_EXPANSION_WORK)):
            if type(n) is not int or not 1<=n<=m:raise ValueError('bounded positive recursive transport caps required')

@dataclass(frozen=True,slots=True)
class RankedOccurrence:
    node:int           # transport-local ordinal, always topological
    original_id:int    # original ranked ID or compact expanded ordinal
    claim:Claim
    rank:int
    kind:str
    children:tuple[int,...]
    guard:int|None
    law:str|None
    receipt_indices:tuple[int,...] # all actual receipts, original order

@dataclass(frozen=True,slots=True)
class RecursiveLeafReceipt:
    fact:FactPin
    independence_group:str
    occurrences:tuple[tuple[int,int],...] # (node, receipt ordinal)

@dataclass(frozen=True,slots=True)
class RankedLawUse:
    node:int
    law:str
    head:str
    path:tuple[str,...]
    guard:tuple[str,str]|None
    fit_groups:tuple[str,...]
    fit_versions:tuple[tuple[str,str],...]
    rank:int

@dataclass(frozen=True,slots=True)
class OutputAlternative:
    object:str
    status:str   # observed vs conditional, never proof of uniqueness
    rank:int

@dataclass(frozen=True,slots=True)
class RecursiveEnvelope:
    snapshot:SnapshotPin
    catalog_pin:CatalogPin
    input64:bytes
    query:Query
    selected:str
    selected_status:str
    selected_rank:int
    alternatives:tuple[OutputAlternative,...]
    root:int
    method:str
    proof_certificate:str
    verification_work:int
    expansion_work:int
    nodes:tuple[RankedOccurrence,...]
    receipts:tuple[RecursiveLeafReceipt,...]
    law_uses:tuple[RankedLawUse,...]
    missing_guards:tuple[tuple[str,str],...]
    seal:str
    @property
    def unique_value(self):return len(self.alternatives)==1
    @property
    def native_shape_fits_existing_caps(self):return len(self.nodes)<=MAX_STEPS and len(self.receipts)<=MAX_LANES//3
    @property
    def production_association_permitted(self):return False
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False

class _Meter:
    def __init__(self,b):self.b=b;self.work=0
    def charge(self,n=1):
        if self.work+n>self.b.max_expansion_work:raise ValueError('recursive envelope expansion work cap')
        self.work+=n


def _hash(v):return sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def recursive_envelope(binding,world,pin,query,laws,result,*,selected_object,cue64,
                       verification_budget:RecursiveBudget,catalog_budget:CatalogBudget,
                       envelope_budget=RecursiveEnvelopeBudget()):
    """Current exact independently verified result → bounded selected witness.

    ``pin`` and complete declared ``laws`` are caller-authorized, exact
    current catalog; recursive verifier proves least-fixed-point result
    relative to those declarations, not real-world truth. Verification work
    and bounded export work reported separately. A multi-valued set is
    explicitly retained even after caller selects a value for interpretation.
    No fake NestedResult and no use of DAG-native adapter. Any future native
    source association needs independent exact actual Page/Event/owner cut
    per distinct observed receipt plus independently qualified law semantics.
    """
    if (type(pin) is not CatalogPin or type(query) is not Query or type(laws) is not tuple or
        type(verification_budget) is not RecursiveBudget or type(catalog_budget) is not CatalogBudget or
        type(envelope_budget) is not RecursiveEnvelopeBudget or type(selected_object) is not str or not selected_object or
        type(result) not in (RecursiveResult,LinearResult,RegularResult,LeftResult) or
        result.pin!=pin or result.query!=query or result.complete is not True or
        result.execution_permitted or result.write_permitted or result.status not in ('fact','conditional_derived') or not result.values or
        len(result.values)>envelope_budget.max_alternatives):
        raise ValueError('explicit selected value and bounded complete current recursive result required')
    b=envelope_budget;m=_Meter(b);cue=cue_bytes(cue64);snap=SnapshotPin(pin.owner,pin.generation,pin.context,pin.scope_version)
    opts=dict(pin=pin,query=query,budget=verification_budget,catalog_budget=catalog_budget)
    if type(result) is RecursiveResult:
        if result.method not in ('delta','scan','dirty_scan'):raise ValueError('unknown ranked recursive method')
        verification=verify_recursive(binding,world,laws,result,completeness=True,completeness_mode='closure',**opts)
        if not verification.ok or not verification.completeness_checked:raise ValueError('current independent recursive closure refused: '+verification.reason)
        method='ranked:'+result.method
        alternatives=tuple(OutputAlternative(v,'observed' if result.nodes[i].kind=='observed' else 'conditional',result.nodes[i].rank) for v,i in result.values)
        matches=[i for v,i in result.values if v==selected_object]
        if len(matches)!=1:raise ValueError('selected value absent/ambiguous')
        root=matches[0];ordered=[];seen=set();active=set()
        # Ranked proof IDs refer strictly backwards; explicit stack keeps
        # traversal bounded even for long-chain/cyclic input attacks.
        todo=[(root,False)]
        while todo:
            ident,done=todo.pop();m.charge()
            if ident in seen:continue
            if done:
                active.remove(ident);seen.add(ident);ordered.append(ident);continue
            if ident in active or len(seen)+len(active)>=b.max_nodes:raise ValueError('recursive witness cycle/step cap')
            n=result.nodes[ident];active.add(ident);todo.append((ident,True))
            refs=n.children+((n.guard,) if n.guard is not None else ())
            m.charge(len(refs))
            for i in reversed(refs):todo.append((i,False))
        ordinal={ident:i for i,ident in enumerate(ordered)}
        raw=tuple((ident,result.nodes[ident].claim,result.nodes[ident].rank,result.nodes[ident].kind,
                   result.nodes[ident].law,result.nodes[ident].receipts,tuple(ordinal[j] for j in result.nodes[ident].children),
                   None if result.nodes[ident].guard is None else ordinal[result.nodes[ident].guard]) for ident in ordered)
    else:
        if type(result) is LinearResult:
            verify,expand,method=verify_linear,expand_linear_witness,'linear'
        elif type(result) is RegularResult:verify,expand,method=verify_regular,expand_regular_witness,'right_regular'
        else:verify,expand,method=verify_left_regular,expand_left_regular_witness,'left_regular'
        verification=verify(binding,world,laws,result,**opts)
        if not verification.ok:raise ValueError('current independent compact recursive closure refused: '+verification.reason)
        if type(result) is LinearResult:method+=':'+result.shape.orientation
        alternatives=tuple(OutputAlternative(v.object,'observed' if v.rank==0 else 'conditional',v.rank) for v in result.values)
        if sum(v.object==selected_object for v in result.values)!=1:raise ValueError('selected value absent/ambiguous')
        m.charge(len(result.tree)+len(result.values))  # bounded compact index preparation
        expanded=expand(result,selected_object,max_steps=b.max_nodes)
        # Compact right-recursive construction starts at the terminal seed
        # and builds back toward the root. Reorder *transport* occurrences by
        # the logical ordered body witness, not arbitrary construction order.
        # Retain exact original expansion ordinals, ranks and child refs.
        order=[];seen=set();active=set();todo=[(len(expanded)-1,False)]
        while todo:
            j,done=todo.pop();m.charge()
            if type(j) is not int or not 0<=j<len(expanded):raise ValueError('invalid expanded child index')
            if j in seen:continue
            if done:active.remove(j);seen.add(j);order.append(j);continue
            if j in active or len(seen)+len(active)>=b.max_nodes:raise ValueError('compact transport witness cycle/step cap')
            n=expanded[j];g=getattr(n,'guard',None);refs=n.children+((g,) if g is not None else ())
            m.charge(len(refs));active.add(j);todo.append((j,True))
            for k in reversed(refs):todo.append((k,False))
        if len(order)!=len(expanded):raise ValueError('unreachable compact witness occurrence')
        ordinal={j:i for i,j in enumerate(order)}
        raw=tuple((j,Claim(expanded[j].subject,expanded[j].predicate,expanded[j].object),expanded[j].rank,expanded[j].kind,
                   expanded[j].law,expanded[j].receipts,tuple(ordinal[k] for k in expanded[j].children),
                   None if getattr(expanded[j],'guard',None) is None else ordinal[expanded[j].guard]) for j in order)
    m.charge(len(alternatives))
    selected=next(v for v in alternatives if v.object==selected_object)
    if not raw or len(raw)>b.max_nodes:raise ValueError('recursive witness step cap')
    # Validate selected expansion against actual HKB current rows and typed
    # declarations independently of compact route encoding. Keep observed
    # duplicate node occurrences but deduplicate receipt metadata by Fact ID.
    bylaw={};m.charge(len(laws))
    for l in laws:
        if l.key in bylaw:raise ValueError('duplicate current catalog law')
        bylaw[l.key]=l
    nodes=[];receipts=[];receipt_by_id={};occurrences=[];law_uses=[];count=0
    for i,(ident,c,rank,kind,law_id,rs,children,guard) in enumerate(raw):
        m.charge(1+len(children)+len(rs)+int(guard is not None))
        if type(rank) is not int or rank<0 or type(c) is not Claim:raise ValueError('invalid ranked witness node')
        refs=[]
        if kind=='observed':
            if rank!=0 or not rs or law_id is not None or children or guard is not None:raise ValueError('invalid observed recursive leaf')
            role=world.schema.get(c.predicate)
            if role is None:raise ValueError('unknown current observed role')
            for j,r in enumerate(rs):
                count+=1;m.charge()
                if count>b.max_occurrences or type(r) is not Receipt:raise ValueError('recursive receipt occurrence cap')
                f=world.records.get(r.id)
                if f is None:raise ValueError('current recursive observation absent')
                edge=_edge(world,f,c.subject,c.predicate,snap.context,snap.scope_version,role)
                fp=FactPin.from_edge(edge)
                if (fp.id,fp.subject,fp.predicate,fp.object,fp.source,fp.version,fp.scope_version)!=(r.id,c.subject,c.predicate,c.object,r.source,r.version,r.scope_version):raise ValueError('recursive actual leaf source mismatch')
                k=receipt_by_id.get(fp.id)
                if k is None:
                    if len(receipts)>=b.max_receipts:raise ValueError('recursive distinct receipt cap')
                    k=len(receipts);receipt_by_id[fp.id]=k;receipts.append(fp);occurrences.append([])
                elif receipts[k]!=fp:raise ValueError('conflicting repeated observed receipt')
                occurrences[k].append((i,j));refs.append(k)
        elif kind=='conditional_law':
            law=bylaw.get(law_id)
            if law is None or law.head!=c.predicate or rs or len(children)!=len(law.path):raise ValueError('current recursive law shape mismatch')
            m.charge(len(law.path)+len(law.sources)+len(law.fit_versions));world.check(law,c.subject)
            current=c.subject;ranks=[]
            for role,j in zip(law.path,children):
                if type(j) is not int or not 0<=j<i:raise ValueError('recursive witness cyclic child')
                child=nodes[j];cp=child.claim
                if cp.subject!=current or cp.predicate!=role:raise ValueError('recursive law ordered path mismatch')
                current=cp.object;ranks.append(child.rank)
            if current!=c.object:raise ValueError('recursive law endpoint mismatch')
            if law.guard is None:
                if guard is not None:raise ValueError('unexpected recursive guard')
            else:
                if type(guard) is not int or not 0<=guard<i:raise ValueError('recursive observed guard index')
                g=nodes[guard]
                if g.kind!='observed' or g.claim!=Claim(c.subject,*law.guard):raise ValueError('recursive guard is not actual observed')
                ranks.append(g.rank)
            if not ranks or rank!=1+max(ranks):raise ValueError('recursive witness rank mismatch')
            law_uses.append(RankedLawUse(i,law.key,law.head,law.path,law.guard,law.sources,law.fit_versions,rank))
        else:raise ValueError('unknown recursive node kind')
        nodes.append(RankedOccurrence(i,ident,c,rank,kind,children,guard,law_id,tuple(refs)))
    final=nodes[-1]
    if (final.claim!=Claim(query.subject,query.predicate,selected_object) or final.rank!=selected.rank or
            ('observed' if final.kind=='observed' else 'conditional')!=selected.status):raise ValueError('selected recursive root mismatch')
    if world.version!=snap.generation or world.scope_versions.get(snap.context)!=snap.scope_version:raise ValueError('current recursive Map moved during export')
    leaves=tuple(RecursiveLeafReceipt(fp,fp.source,tuple(uses)) for fp,uses in zip(receipts,occurrences))
    # Certificate covers whole independently verified result, including other
    # values; envelope carries only the explicit bounded selected witness.
    m.charge(len(nodes)+len(leaves)+len(law_uses));certificate=result.certificate
    missing=tuple(getattr(result,'missing_guards',()))
    if len(missing)>verification_budget.max_demands:raise ValueError('recursive missing-guard bound')
    m.charge(len(missing))
    seal=_hash(('goa.recursive.envelope.v1',certificate,pin.catalog_digest,cue.hex(),selected_object,method,
                tuple((v.object,v.status,v.rank) for v in alternatives),
                tuple((n.original_id,(n.claim.subject,n.claim.predicate,n.claim.object),n.rank,n.kind,n.children,n.guard,n.law,n.receipt_indices) for n in nodes),
                tuple((l.fact.key,l.independence_group,l.occurrences) for l in leaves),missing))
    return RecursiveEnvelope(snap,pin,cue,query,selected_object,selected.status,selected.rank,alternatives,len(nodes)-1,method,certificate,verification.work,m.work,tuple(nodes),leaves,tuple(law_uses),missing,seal)


def verify_recursive_envelope(binding,world,pin,query,laws,result,envelope,*,selected_object,cue64,verification_budget,catalog_budget,envelope_budget=RecursiveEnvelopeBudget()):
    """Requalify against exact current complete result and explicit selection.

    This is detached metadata/witness replay, not an owner cut or native
    authorization. No standalone serialized envelope is trusted.
    """
    if type(envelope) is not RecursiveEnvelope:return False
    try:
        return recursive_envelope(binding,world,pin,query,laws,result,selected_object=selected_object,cue64=cue64,verification_budget=verification_budget,catalog_budget=catalog_budget,envelope_budget=envelope_budget)==envelope
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,AssertionError):
        return False
