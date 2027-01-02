"""Output-only exact structural compression of nested source batch explanations.

No persistent fact/answer cache, no HKB authority and no hash-based structural
equality. Wire header pins explicit current owner/Map/context/scope/catalog
and selected law declarations; referenced actual EdgeRef and LawDeclaration
records include full current source/version/type/ordered-law provenance.
Global witness node interning uses exact structural tuples over those records,
typed claims and ordered global child identities. Per-request local node IDs,
head receipts, statuses, root IDs, source inventories and explicit request
constraints reconstruct exactly. The strict current logical base is not
transmitted or trusted. External current verifier must recompute it.
"""
from dataclasses import dataclass
import json

from .extraction import EdgeRef
from .law_catalog import CatalogPin,LawDeclaration
from .proofs import Query
from .nested_source_independence import SourceProofNode,SourceCandidate,_text
from .nested_source_batch import SourceExclusionRequest,SourceBatchQualification,_PRODUCER_MODES,_TABLE_MODES


@dataclass(frozen=True)
class ExplanationBudget:
    max_work_units:int=1000000
    max_wire_bytes:int=8_000_000
    max_requests:int=64
    max_nodes:int=65536
    max_candidates:int=65536
    max_edges:int=4096
    max_laws:int=32
    max_group_sets:int=65536
    max_source_groups:int=1024
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):
            raise ValueError("nonnegative explanation caps required")
        if (self.max_work_units>10_000_000 or self.max_wire_bytes>32_000_000 or
                self.max_requests>64 or self.max_nodes>65536 or self.max_candidates>65536
                or self.max_edges>4096 or self.max_laws>32 or self.max_group_sets>65536
                or self.max_source_groups>1024):
            raise ValueError("explanation hard cap")


@dataclass(frozen=True)
class ExplanationHeader:
    pin:CatalogPin
    query:Query
    law_digest:str
    selection_digest:str


@dataclass(frozen=True)
class RequestExplanation:
    request:SourceExclusionRequest
    status:str
    reason:str
    producer_mode:str
    table_mode:str
    producer_work:int
    table_work:int
    witness_work:int
    positive_witnesses_checked:int
    table_relation_states:int
    table_updates:int
    table_dominated_states:int
    diagnostic_reason:str|None
    diagnostic_base_work:int
    diagnostic_support_work:int
    diagnostic_witness_work:int
    diagnostic_relation_states:int
    diagnostic_antichain_states:int
    diagnostic_dominated_states:int
    unobserved_conditional_values:tuple[str,...]
    candidates:tuple[SourceCandidate,...]
    nodes:tuple[SourceProofNode,...]


@dataclass(frozen=True)
class DecodedSourceExplanations:
    header:ExplanationHeader
    batch_status:str
    batch_reason:str
    validation_work:int
    base_work:int
    selected_law_work:int
    final_work:int
    strict_base_reads:int
    final_current_pin_verified:bool
    requests:tuple[RequestExplanation,...]
    observations:tuple[EdgeRef,...]
    laws:tuple[LawDeclaration,...]
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False


@dataclass(frozen=True)
class ExplanationEncode:
    ok:bool
    reason:str
    mode:str
    data:bytes|None
    work_units:int
    wire_bytes:int
    global_nodes:int=0
    shared_candidates:int=0
    group_sets:int=0


@dataclass(frozen=True)
class ExplanationDecode:
    ok:bool
    reason:str
    mode:str|None
    explanation:DecodedSourceExplanations|None
    work_units:int
    wire_bytes:int


class _Limit(Exception):pass
class _Invalid(Exception):pass


class _Meter:
    def __init__(self,b):
        self.b=b;self.work=0
    def charge(self,n=1):
        if self.work+n>self.b.max_work_units:raise _Limit("explanation_work_limit")
        self.work+=n
    def bytes(self,n):
        if n>self.b.max_wire_bytes:raise _Limit("explanation_wire_limit")
        self.charge((n+63)//64)


def _require(ok,reason):
    if not ok:raise _Invalid(reason)


def _str(x):
    _require(_text(x),"invalid_explanation_text");return x


def _integer(x,minimum=0):
    _require(type(x) is int and minimum<=x<=10_000_000,"invalid_explanation_integer")
    return x


def _boolean(x):
    _require(type(x) is bool,"invalid_explanation_boolean");return x


def _array(x,n=None,cap=None):
    _require(type(x) is list and (n is None or len(x)==n) and (cap is None or len(x)<=cap),
             "invalid_explanation_array")
    return x


def _digest_text(x,empty=False):
    if empty and x=="":return x
    _require(type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x),"invalid_explanation_digest")
    return x


def _tuple_text_wire(x,m,cap):
    a=_array(x,cap=cap);m.charge(len(a));return tuple(_str(y) for y in a)


def _header_wire(h):
    p=h.pin;q=h.query
    return [p.owner,p.generation,p.context,p.scope_version,p.catalog_digest,p.law_count,p.source_sha256,
            q.subject,q.predicate,q.object,h.law_digest,h.selection_digest]


def _header_from_wire(x):
    x=_array(x,12)
    p=CatalogPin(_str(x[0]),_digest_text(x[1]),_str(x[2]),_digest_text(x[3],True),
                 _digest_text(x[4]),_integer(x[5]),_digest_text(x[6]))
    _require(x[9] is None,"explanation_requires_open_query")
    return ExplanationHeader(p,Query(_str(x[7]),_str(x[8]),None),_digest_text(x[10]),_digest_text(x[11]))


def _edge_wire(e):
    return [e.id,e.subject,e.predicate,e.object,e.context,e.source,e.version,e.polarity,
            e.status,e.functional,e.scope_version]


def _edge_from_wire(x,h):
    x=_array(x,11)
    e=EdgeRef(_str(x[0]),_str(x[1]),_str(x[2]),_str(x[3]),_str(x[4]),_str(x[5]),
              _digest_text(x[6]),_integer(x[7]),_str(x[8]),_boolean(x[9]),_digest_text(x[10],True))
    _require(e.context==h.pin.context and e.version==h.pin.generation and
             e.scope_version==h.pin.scope_version and e.polarity==1 and e.status=="observation",
             "edge_snapshot_or_origin_mismatch")
    return e


def _law_wire(d):
    return [d.key,d.head,d.path,d.guard,d.sources,d.fit_versions]


def _law_from_wire(x,m):
    x=_array(x,6);path=_tuple_text_wire(x[2],m,4)
    _require(len(path)>0,"empty_law_path")
    guard=None if x[3] is None else _tuple_text_wire(_array(x[3],2),m,2)
    sources=_tuple_text_wire(x[4],m,256)
    pins=[]
    for p in _array(x[5],cap=256):
        m.charge(2);p=_array(p,2);pins.append((_str(p[0]),_digest_text(p[1])))
    key,head=_str(x[0]),_str(x[1])
    _require(head not in path and (guard is None or guard[0]!=head),"cyclic_law_shape")
    return LawDeclaration(key,head,path,guard,sources,tuple(pins))


def _request_wire(r):
    return [r.request_id,r.caller_exclusions,r.pairwise_distinct_leaves,r.producer_mode,r.table_mode,r.max_work_units]


def _request_from_wire(x,m,b):
    x=_array(x,6)
    exclusions=_tuple_text_wire(x[1],m,b.max_source_groups)
    _require(len(set(exclusions))==len(exclusions),"duplicate_request_exclusion")
    _require(x[3] in _PRODUCER_MODES and x[4] in _TABLE_MODES,"unknown_request_source_mode")
    return SourceExclusionRequest(_str(x[0]),exclusions,_boolean(x[2]),_str(x[3]),_str(x[4]),
                                  None if x[5] is None else _integer(x[5]))


def _outcome_wire(o):
    return [o.status,o.reason,o.producer_mode,o.table_mode,o.producer_work,o.table_work,o.witness_work,
            o.positive_witnesses_checked,o.table_relation_states,o.table_updates,o.table_dominated_states]


def _diag_wire(d):
    return [d.reason,d.base_work,d.support_work,d.witness_work,d.relation_states,d.antichain_states,
            d.dominated_states,d.unobserved_conditional_values]


class _Encoder:
    def __init__(self,batch,mode,b,m):
        self.batch=batch;self.mode=mode;self.b=b;self.m=m
        _require(type(batch) is SourceBatchQualification and batch.final_current_pin_verified and
                 batch.base is not None and batch.base.replay_verified and
                 batch.status in ("complete","partial","deferred") and
                 len(batch.outcomes)==batch.request_count<=b.max_requests,
                 "same_call_current_batch_required")
        n=batch.base.read.nested;s=batch.base.read.selection
        self.header=ExplanationHeader(s.pin,n.query,n.law_digest,n.selection_digest)
        self.old_edges={};self.old_laws={}
        for e in n.view.edges:
            m.charge();_require(e.id not in self.old_edges,"duplicate_current_observation")
            self.old_edges[e.id]=e
        for d in s.declarations:
            m.charge();_require(d.key not in self.old_laws,"duplicate_current_law")
            self.old_laws[d.key]=d
        self.edges=[];self.edge_ids={};self.laws=[];self.law_ids={}
        self.global_nodes=[];self.node_keys={};self.group_sets=[];self.group_keys={}
        self.candidate_table=[];self.candidate_keys={}
        self.count_nodes=self.count_candidates=0

    def edge(self,eid):
        self.m.charge()
        if eid in self.edge_ids:return self.edge_ids[eid]
        e=self.old_edges.get(eid)
        _require(type(e) is EdgeRef,"missing_current_edge_reference")
        if len(self.edges)>=self.b.max_edges:raise _Limit("explanation_edge_limit")
        self.m.charge(11)
        # Exact source/version/role/scope content, not hash/ID alone.
        _edge_from_wire(_edge_wire(e),self.header)
        i=len(self.edges);self.edges.append(e);self.edge_ids[eid]=i;return i

    def law(self,key):
        self.m.charge()
        if key in self.law_ids:return self.law_ids[key]
        d=self.old_laws.get(key)
        _require(type(d) is LawDeclaration,"missing_selected_law_reference")
        if len(self.laws)>=self.b.max_laws:raise _Limit("explanation_law_limit")
        self.m.charge(3+len(d.path)+len(d.sources)+2*len(d.fit_versions)+int(d.guard is not None))
        i=len(self.laws);self.laws.append(d);self.law_ids[key]=i;return i

    def group(self,groups):
        _require(type(groups) is tuple and len(groups)<=self.b.max_source_groups,"invalid_source_group_tuple")
        self.m.charge(len(groups));_require(all(_text(g) for g in groups),"invalid_source_group")
        if self.mode!="shared":return groups
        self.m.charge()
        if groups in self.group_keys:return self.group_keys[groups]
        if len(self.group_sets)>=self.b.max_group_sets:raise _Limit("explanation_group_table_limit")
        i=len(self.group_sets);self.group_sets.append(groups);self.group_keys[groups]=i;return i

    def global_node(self,row):
        self.m.charge(1+len(row))
        key=tuple(row)
        if key in self.node_keys:return self.node_keys[key]
        if len(self.global_nodes)>=self.b.max_nodes:raise _Limit("explanation_global_node_limit")
        # Child IDs are the exact ordered canonical structural identities,
        # actual edge/law table indices derive from their full pinned records.
        i=len(self.global_nodes);self.global_nodes.append(row);self.node_keys[key]=i;return i

    def outcome(self,o):
        self.m.charge()
        req=o.request;d=o.diagnostic
        if d is None:
            _require(o.status!="diagnostic_complete","missing_complete_diagnostic")
            return [_request_wire(req),_outcome_wire(o),None,[],[]]
        _require(o.status=="diagnostic_complete" and d.support_complete and d.base is self.batch.base
                 and not d.execution_permitted and not d.write_permitted and not d.hkb_support_qualified
                 and d.caller_exclusions==req.caller_exclusions
                 and d.pairwise_distinct_leaves is req.pairwise_distinct_leaves,
                 "invalid_complete_request_diagnostic")
        self.count_nodes+=len(d.nodes);self.count_candidates+=len(d.candidates)
        if self.count_nodes>self.b.max_nodes or self.count_candidates>self.b.max_candidates:
            raise _Limit("explanation_total_output_limit")
        local={};inverse={};records=[];previous=-1
        for n in d.nodes:
            self.m.charge()
            _require(type(n) is SourceProofNode and type(n.id) is int and n.id>previous,
                     "noncanonical_local_node")
            previous=n.id
            if n.kind=="observed":
                _require(n.observed_edge_id is not None and n.law_key is None and not n.children
                         and n.guard_edge_id is None,"malformed_observed_node")
                ei=self.edge(n.observed_edge_id);e=self.edges[ei]
                _require((n.subject,n.predicate,n.object)==(e.subject,e.predicate,e.object),
                         "observed_claim_mismatch")
                row=(0,ei)
            elif n.kind=="conditional":
                _require(n.observed_edge_id is None and n.law_key is not None and type(n.children) is tuple,
                         "malformed_conditional_node")
                li=self.law(n.law_key);law=self.laws[li]
                _require(n.predicate==law.head and len(n.children)==len(law.path),
                         "law_claim_or_path_mismatch")
                self.m.charge(len(n.children))
                _require(all(k in local for k in n.children),"forward_or_missing_local_child")
                child=n.children if self.mode=="full" else tuple(local[k] for k in n.children)
                guard=-1 if n.guard_edge_id is None else self.edge(n.guard_edge_id)
                row=(1,_str(n.subject),_str(n.predicate),_str(n.object),li,child,guard)
            else:raise _Invalid("unknown_witness_node")
            if self.mode=="full":
                local[n.id]=n.id;records.append([n.id,*row])
            else:
                gid=self.global_node(row);local[n.id]=gid
                self.m.charge();inverse.setdefault(gid,[]).append(n.id)
        if self.mode!="full":
            for n in d.nodes:
                self.m.charge(1+len(n.children));gid=local[n.id];r=[n.id,gid]
                # A noncanonical external-but-valid duplicate structural node
                # is still reconstructed *exactly*. Override local children
                # only when global inverse is ambiguous.
                if any(len(inverse[local[k]])!=1 for k in n.children):
                    r.append(n.children)
                records.append(r)
        cs=[]
        for c in d.candidates:
            self.m.charge()
            _require(type(c) is SourceCandidate,"malformed_source_candidate")
            ei=self.edge(c.head_edge_id);e=self.edges[ei]
            _require((e.object,e.source)==(c.object,c.head_group),"head_receipt_group_mismatch")
            status=_str(c.status);root=-1 if c.root_node is None else c.root_node
            _require(root==-1 or root in local,"unknown_candidate_root")
            leaf=self.group(c.leaf_groups);fit=self.group(c.selected_fit_groups)
            if self.mode!="shared":
                cs.append([ei,status,root,leaf,fit])
            else:
                gid=-1 if root==-1 else local[root]
                row=(ei,status,gid,leaf,fit)
                self.m.charge(5)
                cid=self.candidate_keys.get(row)
                if cid is None:
                    if len(self.candidate_table)>=self.b.max_candidates:raise _Limit("explanation_candidate_table_limit")
                    cid=len(self.candidate_table);self.candidate_keys[row]=cid;self.candidate_table.append(row)
                r=[cid]
                if gid!=-1 and len(inverse[gid])!=1:r.append(root)
                cs.append(r)
        return [_request_wire(req),_outcome_wire(o),_diag_wire(d),records,cs]

    def wire(self):
        requests=[];ids=set()
        for o in self.batch.outcomes:
            self.m.charge()
            _require(o.request.request_id not in ids,"duplicate_request_id")
            ids.add(o.request.request_id);requests.append(self.outcome(o))
        b=self.batch
        meta=[b.status,b.reason,b.validation_work,b.base_work,b.selected_law_work,b.final_work,
              b.strict_base_reads,b.final_current_pin_verified]
        return ["goa.source.explanation.1",self.mode,_header_wire(self.header),meta,
                [_edge_wire(e) for e in self.edges],[_law_wire(d) for d in self.laws],
                self.global_nodes,self.group_sets,self.candidate_table,requests]


def encode_source_explanations(batch,*,mode="shared",budget=ExplanationBudget()):
    """Canonical compact JSON bytes, not a qualification/authority receipt."""
    if mode not in ("full","nodes","shared"):raise ValueError("explicit codec mode required")
    m=_Meter(budget);enc=None;size=0
    try:
        enc=_Encoder(batch,mode,budget,m);wire=enc.wire()
        # Bounded streaming encode: charge bytes incrementally before retaining
        # chunks, never allocate beyond the declared wire bound.
        chunks=[];charged=0
        for chunk in json.JSONEncoder(ensure_ascii=False,separators=(",",":"),allow_nan=False).iterencode(wire):
            raw=chunk.encode("utf-8");new=size+len(raw)
            if new>budget.max_wire_bytes:raise _Limit("explanation_wire_limit")
            units=(new+63)//64
            m.charge(units-charged);charged=units;size=new;chunks.append(raw)
        data=b"".join(chunks)
        return ExplanationEncode(True,"exact_output_only_explanation",mode,data,m.work,size,
                                 len(enc.global_nodes),len(enc.candidate_table),len(enc.group_sets))
    except _Limit as e:return ExplanationEncode(False,str(e),mode,None,m.work,0)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError,RecursionError) as e:
        return ExplanationEncode(False,str(e),mode,None,m.work,0)


def _index(x,items,reason):
    _require(type(x) is int and 0<=x<len(items),reason);return x


class _Decoder:
    def __init__(self,wire,b,m):
        self.b=b;self.m=m
        wire=_array(wire,10)
        _require(wire[0]=="goa.source.explanation.1" and wire[1] in ("full","nodes","shared"),
                 "unknown_explanation_wire")
        self.mode=wire[1];self.header=_header_from_wire(wire[2])
        meta=_array(wire[3],8)
        self.meta=(_str(meta[0]),_str(meta[1]),*(_integer(x) for x in meta[2:7]),_boolean(meta[7]))
        _require(self.meta[0] in ("complete","partial","deferred") and self.meta[6]==1 and self.meta[7] is True,
                 "invalid_batch_meta")
        self.edges=[];self.laws=[];self.globals=[];self.group_sets=[];self.candidate_table=[]
        self.used_edges=set();self.used_laws=set();self.used_globals=set()
        self.used_groups=set();self.used_candidates=set()
        ei=set();li=set()
        for row in _array(wire[4],cap=b.max_edges):
            m.charge(11);e=_edge_from_wire(row,self.header)
            _require(e.id not in ei,"duplicate_wire_edge");ei.add(e.id);self.edges.append(e)
        for row in _array(wire[5],cap=b.max_laws):
            m.charge();d=_law_from_wire(row,m)
            _require(d.key not in li,"duplicate_wire_law");li.add(d.key);self.laws.append(d)
        gs=_array(wire[6],cap=b.max_nodes)
        _require(self.mode!="full" or not gs,"full_wire_has_global_nodes")
        signatures=set()
        for i,row in enumerate(gs):
            m.charge();n,sig=self.node(i,row,self.globals)
            _require(sig not in signatures,"duplicate_structural_global_node")
            signatures.add(sig);self.globals.append(n)
        group_rows=_array(wire[7],cap=b.max_group_sets)
        candidate_rows=_array(wire[8],cap=b.max_candidates)
        _require(self.mode=="shared" or not (group_rows or candidate_rows),"unexpected_candidate_sharing")
        group_keys=set()
        for row in group_rows:
            m.charge();g=_tuple_text_wire(row,m,b.max_source_groups)
            _require(len(set(g))==len(g) and g not in group_keys,"duplicate_source_group_set")
            group_keys.add(g);self.group_sets.append(g)
        candidate_keys=set()
        for row in candidate_rows:
            m.charge();r=_array(row,5)
            ei=_index(r[0],self.edges,"unknown_head_edge")
            status=_str(r[1]);root=_integer(r[2],-1)
            if root!=-1:_index(root,self.globals,"unknown_global_candidate_root")
            a=_index(r[3],self.group_sets,"unknown_leaf_group_set")
            z=_index(r[4],self.group_sets,"unknown_fit_group_set")
            key=(ei,status,root,a,z)
            _require(key not in candidate_keys,"duplicate_shared_candidate")
            candidate_keys.add(key);self.candidate_table.append(key)
        self.request_rows=_array(wire[9],cap=b.max_requests)
        _require(bool(self.request_rows),"empty_explanation_batch")
        self.total_nodes=self.total_candidates=0

    def edge(self,k):
        self.m.charge();i=_index(k,self.edges,"unknown_wire_edge")
        self.used_edges.add(i);return self.edges[i]

    def law(self,k):
        self.m.charge();i=_index(k,self.laws,"unknown_wire_law")
        self.used_laws.add(i);return self.laws[i]

    @staticmethod
    def _claims(node,law,children,guard):
        _require(node.predicate==law.head and len(children)==len(law.path),"wire_law_claim_mismatch")
        start=node.subject
        for p,c in zip(law.path,children):
            _require(c.subject==start and c.predicate==p,"wire_directed_child_mismatch")
            start=c.object
        _require(start==node.object,"wire_law_endpoint_mismatch")
        if law.guard is None:_require(guard is None,"wire_unexpected_guard")
        else:
            _require(guard is not None and (guard.subject,guard.predicate,guard.object)==(node.subject,*law.guard),
                     "wire_guard_claim_mismatch")

    def node(self,ident,row,previous):
        """Decode full structural node; previous local dict or global list."""
        r=_array(row);kind=r[0] if r else None
        _require(type(kind) is int and kind in (0,1),"invalid_structural_node_kind")
        if kind==0:
            _array(r,2);e=self.edge(r[1])
            return SourceProofNode(ident,"observed",e.subject,e.predicate,e.object,e.id),(0,r[1])
        _array(r,7);law=self.law(r[4]);children=_array(r[5],cap=4)
        self.m.charge(len(children));resolved=[]
        for k in children:
            _integer(k)
            if type(previous) is list:
                _index(k,previous,"forward_global_child")
                resolved.append(previous[k])
            else:
                _require(k in previous,"forward_local_child")
                resolved.append(previous[k])
        guard_idx=_integer(r[6],-1);guard=None if guard_idx==-1 else self.edge(guard_idx)
        n=SourceProofNode(ident,"conditional",_str(r[1]),_str(r[2]),_str(r[3]),
                          None,law.key,tuple(children),None if guard is None else guard.id)
        self.m.charge(len(children));self._claims(n,law,resolved,guard)
        return n,(1,r[1],r[2],r[3],r[4],tuple(children),guard_idx)

    def decode_nodes(self,rows):
        rows=_array(rows,cap=self.b.max_nodes)
        self.total_nodes+=len(rows)
        if self.total_nodes>self.b.max_nodes:raise _Limit("explanation_total_node_limit")
        local={};inverse={};mapping={};previous=-1
        if self.mode=="full":
            for row in rows:
                self.m.charge();r=_array(row);_require(len(r)>=2,"short_local_node")
                ident=_integer(r[0]);_require(ident>previous,"duplicate_or_noncanonical_local_id");previous=ident
                n,_=self.node(ident,r[1:],local);local[ident]=n
            return local,inverse,mapping
        for row in rows:
            self.m.charge();r=_array(row)
            _require(len(r) in (2,3),"invalid_local_global_map")
            ident=_integer(r[0]);gid=_index(r[1],self.globals,"unknown_structural_node")
            _require(ident>previous,"duplicate_or_noncanonical_local_id");previous=ident
            mapping[ident]=gid;inverse.setdefault(gid,[]).append(ident);self.used_globals.add(gid)
        for row in rows:
            self.m.charge();ident,gid=row[:2];g=self.globals[gid]
            ambiguous=any(len(inverse.get(k,()))!=1 for k in g.children)
            self.m.charge(len(g.children))
            if ambiguous:
                _require(len(row)==3,"ambiguous_local_child_mapping")
                children=tuple(_integer(k) for k in _array(row[2],cap=4))
                _require(len(children)==len(g.children) and
                         all(mapping.get(k)==z for k,z in zip(children,g.children)),
                         "local_child_structural_mismatch")
            else:
                _require(len(row)==2,"noncanonical_local_child_override")
                children=tuple(inverse[k][0] for k in g.children)
            _require(all(k in local for k in children),"forward_local_child")
            local[ident]=SourceProofNode(ident,g.kind,g.subject,g.predicate,g.object,g.observed_edge_id,
                                         g.law_key,children,g.guard_edge_id)
        return local,inverse,mapping

    def decode_candidates(self,rows,local,inverse):
        rows=_array(rows,cap=self.b.max_candidates)
        self.total_candidates+=len(rows)
        if self.total_candidates>self.b.max_candidates:raise _Limit("explanation_total_candidate_limit")
        out=[];previous=None
        for row in rows:
            self.m.charge();r=_array(row)
            if self.mode=="shared":
                _require(len(r) in (1,2),"invalid_shared_candidate_reference")
                cid=_index(r[0],self.candidate_table,"unknown_shared_candidate");self.used_candidates.add(cid)
                ei,status,gid,a,z=self.candidate_table[cid]
                self.used_groups.update((a,z));leaf=self.group_sets[a];fit=self.group_sets[z]
                if gid==-1:
                    _require(len(r)==1,"unexpected_candidate_root_override");root=-1
                elif len(inverse.get(gid,()))==1:
                    _require(len(r)==1,"noncanonical_candidate_root_override");root=inverse[gid][0]
                else:
                    _require(len(r)==2,"ambiguous_candidate_root")
                    root=_integer(r[1]);_require(root in inverse.get(gid,()),"local_candidate_root_mismatch")
            else:
                _array(r,5);ei=r[0];status=_str(r[1]);root=_integer(r[2],-1)
                leaf=_tuple_text_wire(r[3],self.m,self.b.max_source_groups)
                fit=_tuple_text_wire(r[4],self.m,self.b.max_source_groups)
            e=self.edge(ei);q=self.header.query
            _require((e.subject,e.predicate)==(q.subject,q.predicate),"candidate_not_current_query_head")
            _require(status in ("independent_conditional","no_independent_derivation","excluded_head_group"),
                     "unknown_source_diagnostic_status")
            self.m.charge(len(leaf)+len(fit))
            _require(len(set(leaf))==len(leaf) and len(set(fit))==len(fit),"duplicate_candidate_groups")
            if status=="independent_conditional":
                n=local.get(root)
                _require(n is not None and n.kind=="conditional" and
                         (n.subject,n.predicate,n.object)==(q.subject,q.predicate,e.object),
                         "candidate_conditional_root_mismatch")
            else:_require(root==-1 and not leaf and not fit,"nonpositive_candidate_has_witness")
            key=e.object,e.source
            _require(previous is None or key>previous,"duplicate_or_noncanonical_candidate");previous=key
            out.append(SourceCandidate(e.object,e.source,e.id,status,None if root==-1 else root,leaf,fit))
        return tuple(out)

    def decode_request(self,row):
        self.m.charge();r=_array(row,5);req=_request_from_wire(r[0],self.m,self.b)
        meta=_array(r[1],11);outcome=(*(_str(x) for x in meta[:4]),*(_integer(x) for x in meta[4:]))
        _require(outcome[0] in ("diagnostic_complete","deferred","refused","unqualified","not_attempted"),"unknown_request_outcome_status")
        if r[2] is None:
            _require(outcome[0]!="diagnostic_complete" and not _array(r[3]) and not _array(r[4]),
                     "nonpositive_request_explanation_mismatch")
            return RequestExplanation(req,*outcome,None,0,0,0,0,0,0,(),(),())
        _require(outcome[0]=="diagnostic_complete","diagnostic_request_not_complete")
        d=_array(r[2],8)
        dmeta=(_str(d[0]),*(_integer(x) for x in d[1:7]),
               _tuple_text_wire(d[7],self.m,4096))
        local,inverse,_=self.decode_nodes(r[3])
        candidates=self.decode_candidates(r[4],local,inverse)
        return RequestExplanation(req,*outcome,*dmeta,candidates,tuple(local.values()))

    def finish(self):
        requests=[];ids=set()
        for row in self.request_rows:
            r=self.decode_request(row)
            _require(r.request.request_id not in ids,"duplicate_wire_request_id")
            ids.add(r.request.request_id);requests.append(r)
        # No unreferenced dictionaries can smuggle unrelated source data.
        _require(len(self.used_edges)==len(self.edges) and len(self.used_laws)==len(self.laws)
                 and len(self.used_globals)==len(self.globals) and len(self.used_groups)==len(self.group_sets)
                 and len(self.used_candidates)==len(self.candidate_table),"unreferenced_dictionary_entry")
        complete=sum(r.diagnostic_reason is not None for r in requests)
        expected="complete" if complete==len(requests) else "partial" if complete else "deferred"
        _require(self.meta[0]==expected,"batch_status_or_request_inventory_mismatch")
        return DecodedSourceExplanations(self.header,*self.meta,tuple(requests),tuple(self.edges),tuple(self.laws))


def decode_source_explanations(data,*,budget=ExplanationBudget()):
    """Bounded atomic exact reconstruction; output is not current authority."""
    m=_Meter(budget);mode=None
    n=len(data) if type(data) is bytes else 0
    try:
        _require(type(data) is bytes,"explanation_bytes_required");m.bytes(n)
        def invalid_constant(x):raise _Invalid("invalid_json_constant")
        wire=json.loads(data.decode("utf-8"),parse_constant=invalid_constant)
        d=_Decoder(wire,budget,m);mode=d.mode
        out=d.finish()
        return ExplanationDecode(True,"exact_explanation_reconstruction_only",mode,out,m.work,n)
    except _Limit as e:return ExplanationDecode(False,str(e),mode,None,m.work,n)
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError,RecursionError,UnicodeError) as e:
        return ExplanationDecode(False,str(e),mode,None,m.work,n)
