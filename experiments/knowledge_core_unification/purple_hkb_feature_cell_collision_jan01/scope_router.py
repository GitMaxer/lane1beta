"""Typed input route from actual qualified source event IDs, not user scope
assertion or a maximum latent similarity. Distinct possible occurrences and
scopes remain separate candidate references, even if endpoints agree.
"""
import json
from ..hkb.contract import encode,require
from ..hkb.body import _receipt
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,Request,addr,coordinates,same
from ..purple_hkb_fast_tape_jan01.tape import raw_field
from ..purple_shared_law_jan01.exchange import binding,H
from .view import View
from .scoped import ScopedAccess
from .law import Law,issue
from .dormant import DormantFeature
from .enrolled import EnrolledLaw

def _route(parent,first,second,predicate,expected_scope,before):
    require(type(parent)is View and parent.current()and type(first)is tuple and type(second)is tuple and 1<=len(first)<=16 and 1<=len(second)<=16 and all(type(x)is str and len(x)==64 and bytes.fromhex(x).hex()==x for x in first+second)and tuple(sorted(set(first)))==first and tuple(sorted(set(second)))==second,'bounded exact actual source event ID candidates')
    require(type(predicate)is str and predicate.startswith('act-')and predicate in SCHEMA and parent.owner.roles.get(predicate)==SCHEMA[predicate]and(expected_scope is None or(type(expected_scope)is str and 0<len(expected_scope)<=128)),'typed target relation and optional expected scope')
    candidates=[];unqualified=[]
    for i in first:
        for j in second:
            a,b=parent.events.get(i),parent.events.get(j)
            if a is None or b is None or a.target()or b.target()or a.row.right!=b.row.left or a.row.scope!=b.row.scope or a.row.context!=b.row.context or a.row.partition!=b.row.partition or a.row.time+1!=b.row.time or not same(raw_field(a.row,'after'),raw_field(b.row,'before')):
                unqualified.append((i,j));continue
            place=(b.row.scope,b.row.context,b.row.time+1);target=addr(place,predicate,b.row.right)
            try:cell=coordinates(a.row,b.row,target,parent.owner.roles)
            except ValueError:unqualified.append((i,j));continue
            ka=addr((a.row.scope,a.row.context,a.row.time),a.row.predicate,a.row.left);kb=addr((b.row.scope,b.row.context,b.row.time),b.row.predicate,b.row.left)
            candidates.append(dict(first_event=i,second_event=j,first=ka,second=kb,target=target,scope=b.row.scope,cell=cell,first_pins=tuple(sorted(_receipt(p)for p in a.pins)),second_pins=tuple(sorted(_receipt(p)for p in b.pins)),chart_time_is_occurrence_order=False,source_authority=False,execution_permitted=False))
    if len(candidates)==1:status='unique_actual_source_route'if expected_scope is None or candidates[0]['scope']==expected_scope else'asserted_scope_mismatch'
    elif candidates:status='ambiguous_actual_prefixes'
    else:status='no_qualified_route'
    return dict(status=status,candidates=candidates,unqualified_pairs=tuple(unqualified),binding=before,request_sha=H(encode([first,second,predicate,expected_scope])),source_authority=False,execution_permitted=False)

def routes(parent,first,second,predicate,*,expected_scope=None):
    require(type(parent)is View and parent.current(),'actual current scope source');before=binding(parent.body);r=_route(parent,first,second,predicate,expected_scope,before);require(parent.current()and binding(parent.body)==before,'changed actual source route cut');return r

def read(parent,laws,first,second,predicate,feature=17,*,expected_scope=None):
    require(type(laws)is tuple and 1<=len(laws)<=8 and all(type(l)in(Law,DormantFeature,EnrolledLaw) and type(l.view)is ScopedAccess and l.view.body is parent.body and l.feature==feature for l in laws)and len({l.view.scope for l in laws})==len(laws),'explicit actual scoped access roster')
    initial=tuple(l.current()for l in laws);r=routes(parent,first,second,predicate,expected_scope=expected_scope);by_scope={l.view.scope:l for l in laws};out=[];chosen=None
    # An asserted scope never resolves several actual source occurrence pairs.
    if r['status'] in ('unique_actual_source_route','ambiguous_actual_prefixes'):
        for c in r['candidates']:
            l=by_scope.get(c['scope']);v=None
            if l is not None:
                q=Request(tuple(c['first']),tuple(c['second']),tuple(c['target']),tuple(c['cell']),'actual-receipt-router');v=l.view if l.view.parent is parent and l.view.current()else ScopedAccess(parent,c['scope']);d=json.loads(issue(v,l,((q,feature),)));require(d['binding']==r['binding'],'mixed current source cuts');v=d['results'][0]
            out.append(dict(route=c,evidence=v,status=v['result']['status']if v is not None else'no_local_access'))
        if r['status']=='unique_actual_source_route' and out[0]['evidence']is not None and out[0]['status'] in ('observed_fact','hypothesis'):chosen=out[0]
    require(parent.current()and binding(parent.body)==r['binding'] and all(not a or l.current()for a,l in zip(initial,laws,strict=True)),'changed actual scoped route or independent guard');wire=encode(dict(type='purple.actual-scope-receipt-router.v1',binding=r['binding'],route_status=r['status'],route_proof=r,candidates=out,chosen=chosen,uncertainty=dict(status=r['status'],probability=None),source_authority=False,execution_permitted=False));require(len(wire)<=8<<20 and parent.current()and binding(parent.body)==r['binding'] and all(not a or l.current()for a,l in zip(initial,laws,strict=True)),'bounded current actual typed route proof');return wire
def verify(raw,parent,laws,first,second,predicate,feature=17,*,expected_scope=None):
    try:return type(raw)is bytes and raw==read(parent,laws,first,second,predicate,feature,expected_scope=expected_scope)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False


def read_batch(parent,laws,inputs,feature=17):
    """Independent same-cut batched typed router. Deduplicate only exact route
    keys, never suppress an actual alternative. Output rows are exactly the
    ordinary single-case proof; one full source proof per scope, not case.
    """
    require(type(parent)is View and parent.current()and type(inputs)is tuple and 1<=len(inputs)<=64 and all(type(x)is tuple and len(x)==4 and type(x[0])is tuple and type(x[1])is tuple for x in inputs)and sum(len(x[0])*len(x[1])for x in inputs)<=4096,'bounded actual scope input batch')
    require(type(laws)is tuple and 1<=len(laws)<=8 and all(type(l)in(Law,DormantFeature,EnrolledLaw) and type(l.view)is ScopedAccess and l.view.body is parent.body and l.feature==feature for l in laws)and len({l.view.scope for l in laws})==len(laws),'explicit actual scoped access roster')
    initial=tuple(l.current()for l in laws);before=binding(parent.body);rs=tuple(_route(parent,a,b,p,e,before)for a,b,p,e in inputs);require(sum(len(v['candidates'])for v in rs)<=512,'bounded actual route occurrences');by={l.view.scope:l for l in laws};groups={k:{}for k in by}
    def key(c):return (c['first_event'],c['second_event'],tuple(c['target']))
    for r in rs:
        if r['status']not in ('unique_actual_source_route','ambiguous_actual_prefixes'):continue
        for c in r['candidates']:
            if c['scope']in groups:groups[c['scope']][key(c)]=Request(tuple(c['first']),tuple(c['second']),tuple(c['target']),tuple(c['cell']),'actual-receipt-router')
    require(all(len(x)<=64 for x in groups.values()),'bounded exact unique route batch per scope')
    results={}
    for s,qs in groups.items():
        if not qs:continue
        l=by[s];v=l.view if l.view.parent is parent and l.view.current()else ScopedAccess(parent,s);d=json.loads(issue(v,l,tuple((q,feature)for q in qs.values())));require(d['binding']==before,'mixed actual scope batch cut');results.update({(s,k):x for k,x in zip(qs,d['results'],strict=True)})
    out=[]
    for r in rs:
        cs=[];chosen=None
        if r['status']in ('unique_actual_source_route','ambiguous_actual_prefixes'):
            for c in r['candidates']:
                x=results.get((c['scope'],key(c)));cs.append(dict(route=c,evidence=x,status=x['result']['status']if x is not None else'no_local_access'))
            if r['status']=='unique_actual_source_route' and cs[0]['evidence']is not None and cs[0]['status'] in ('observed_fact','hypothesis'):chosen=cs[0]
        out.append(dict(type='purple.actual-scope-receipt-router.v1',binding=before,route_status=r['status'],route_proof=r,candidates=cs,chosen=chosen,uncertainty=dict(status=r['status'],probability=None),source_authority=False,execution_permitted=False))
    require(parent.current()and binding(parent.body)==before and all(not a or l.current()for a,l in zip(initial,laws,strict=True)),'changed actual batched scope source or independent guard');wire=encode(dict(type='purple.actual-scope-receipt-router-batch.v1',binding=before,rows=out,unique_scope_routes={s:len(x)for s,x in groups.items()},source_authority=False,execution_permitted=False));require(len(wire)<=32<<20 and parent.current()and binding(parent.body)==before and all(not a or l.current()for a,l in zip(initial,laws,strict=True)),'bounded current aggregate exact context proof');return wire

def verify_batch(raw,parent,laws,inputs,feature=17):
    try:return type(raw)is bytes and raw==read_batch(parent,laws,inputs,feature)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
