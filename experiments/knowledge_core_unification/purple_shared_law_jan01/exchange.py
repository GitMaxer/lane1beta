"""Explicit detached TapeLaw/sole M adapter, exact shared/stock carrier policy.
Only qualified source receipts fit the model. Numeric query values always come
from actual issued M, not source fallback. Feature-qualified training scope
is independently derived from actual current chains and disjoint from query.
"""
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require,Query
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,coordinates,same,Request
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from ..purple_persistent_shared_jan01.body import Body,valid_gate
from ..purple_persistent_shared_jan01.observer import SharedTape
def _keys(req):
    require(type(req)is Request,"typed request");keys=(req.first,req.second,req.target)
    for k in keys:
        require(type(k)is tuple and len(k)==7,"typed source address");Query.parse(_probe(k).wire())
    return keys

def H(x):return sha256(x).hexdigest()
def attach(owner):
    if type(owner)is Body:
        require(valid_gate(owner.gate)and type(owner.tape)is SharedTape and owner.tape.body is owner.gate,'trusted explicit shared tape adapter');g=owner.gate;t=owner.tape
    else:
        require(type(owner)is Observer and type(owner.body)is PersistentCompactGate,'trusted explicit stock persistent adapter');g=owner.body;t=owner
    require(g.guard.current()and t.owner is g.owner,'common source guard');return g,t

def binding(g):
    ep,gen,root=g._state();return dict(owner=g.owner._owner.namespace,epoch=ep,generation=gen,source_directory=root,atlas_root=g.owner._atlas._state.seal.hex(),journal_sha=H(g.owner.dumps()),state='current'if gen is not None else'pending')

def scope(t,law):
    require(type(law)is TapeLaw and law.tape is t and law.current(),'actual current law')
    i=FEATURES.index(law.feature);groups=set();entities=set();events=set();counts={'fit':0,'validate':0};cells=set()
    for c in leaves(t.roots[i]):
        require(c.alphas[i]is not None and c.cell not in cells and c.part in counts,'actual feature-qualified unique training chain');cells.add(c.cell);counts[c.part]+=1;groups.update(c.groups);events.update(c.events)
        for e in c.events:
            s=t.events[e];entities.update((s.row.left,s.row.right))
    require(tuple(sorted(groups))==law.groups and counts=={'fit':law.fit_count,'validate':law.cal_count},'actual train scope mismatch')
    sem,prov,v=t.roots_for(law.feature);proof=H(encode([law.feature,sem.hex(),prov.hex(),v,sorted(groups),sorted(entities),sorted(events)]))
    return dict(groups=groups,entities=entities,events=events,cells=cells,proof=proof,counts=counts,semantic=sem.hex(),provenance=prov.hex(),version=v)

def geometry(issued,keys,facts):
    out={};refusals={}
    for k,(s,f)in zip(keys,issued.read_batch(keys),strict=True):
        truth=facts[k]
        if s!='recovered' or f is None:refusals[k]=s;continue
        actual={i:(l,tuple(p))for i,l,p in f.rows};expected={i:(l,tuple(p))for i,l,p in truth.paired.rows}
        require(truth.evidence.status=='observed'and not truth.conflict_mask and not truth.insufficient_mask and same(actual,expected),'unqualified numeric geometry');out[k]=(actual,tuple(sorted(truth.evidence.pins)))
    return out,refusals

def issue(owner,law,queries):
    g,t=attach(owner);require(type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f in FEATURES for _,f in queries),'bounded typed queries')
    prior=binding(g);reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));require(len(keys)<=192,'query geometry bound')
    facts={k:factual(g.owner,_probe(k))for k in keys};issued=g.issued if prior['generation']is not None else None;geom,refusals=geometry(issued,keys,facts)if issued is not None else ({},{})
    history=HistoryIndex.issue(g.owner,capacity=4096);sc=scope(t.tape,law)if t.law_ready(law)else None;routes={};rows=[]
    for (_,f),(ka,kb,target)in zip(queries,reqkeys,strict=True):
        fact=facts[target];proofs=();model=None
        def stop(s):return Result(s,f)
        if issued is None:r=stop('pending_memory')
        elif target[3]not in SCHEMA or SCHEMA[target[3]]!=(target[4],target[6]):r=stop('unknown_role_or_relation')
        elif target in geom and f in geom[target][0]:
            l,p=geom[target][0][f];r=Result('observed_fact',f,p,l,geom[target][1])
        elif not history.current():r=stop('stale_exception_index')
        elif target in history.targets or history.overflow:r=stop('revoked_disputed_or_unknown_exception')
        elif fact.evidence.status not in ('unknown','ungrounded')and fact.evidence.pins:r=stop('target_not_qualified')
        elif sc is None:r=stop('stale_or_unqualified_law')
        elif f!=law.feature:r=stop('no_qualified_law')
        else:
            for k in (ka,kb):
                if k not in routes:routes[k]=route(g.owner,k)
            a,b=routes[ka],routes[kb];cell=None
            if a is None or b is None or not same(a.after,b.before):r=stop('unqualified_prefix')
            elif set(a.groups+b.groups)&sc['groups']or {a.row.left,a.row.right,b.row.left,b.row.right}&sc['entities']:r=stop('actual_training_scope_overlap')
            else:
                try:cell=coordinates(a.row,b.row,target,g.owner.roles)
                except ValueError:r=stop('unknown_chain')
            if cell is not None:
                if cell in sc['cells']:r=stop('actual_training_cell_overlap')
                elif any(v not in support for v,support in zip(cell,law.support,strict=True)):r=stop('outside_fit_support')
                elif ka not in geom or kb not in geom or f not in geom[kb][0]:r=stop('unrecoverable_prefix')
                else:
                    alpha=float(law.spec.predict(np.array([cell]))[0]);require(np.isfinite(alpha)and 0<=alpha<=1,'law outside domain');p=np.asarray(geom[kb][0][f][1]);q=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
                    r=Result('hypothesis',f,q,None,tuple(sorted(a.pins+b.pins)),law.proof,law.cal_max,alpha);proofs=((ka,geom[ka][1]),(kb,geom[kb][1]));model=dict(digest=law.digest,actual_training_scope_proof=sc['proof'],family=law.spec.family,cal_max=law.cal_max,fit_count=law.fit_count,cal_count=law.cal_count)
        rows.append(dict(result=asdict(r),factual=asdict(fact.evidence),model=model,blue=dict(origin='observed_geometry'if r.status=='observed_fact'else'hypothetical_geometry'if r.status=='hypothesis'else'unavailable',weights=r.weights,ordinal=r.level,feature=f,source_authority=False,execution_permitted=False),yellow=dict(status=r.status,typed_target=target,prefix_proofs=proofs,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False)))
    require(binding(g)==prior and history.current()and (issued is None or issued.current()),'source changed during batch')
    require((sc is None and not t.law_ready(law))or (sc is not None and t.law_ready(law)and sc['proof']==scope(t.tape,law)['proof']),'law changed during batch')
    return encode(dict(type='purple.shared-tape-law.v1',binding=prior,request_sha=H(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])),training_scope={k:sc[k]for k in ('proof','counts','semantic','provenance','version')}if sc else None,results=rows,source_authority=False,execution_permitted=False))

def verify(raw,owner,law,queries):
    try:return type(raw)is bytes and len(raw)<=8<<20 and raw==issue(owner,law,queries)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
