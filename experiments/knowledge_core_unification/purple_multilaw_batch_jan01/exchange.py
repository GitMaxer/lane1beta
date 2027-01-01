"""Atomic mixed-feature learned-law batch over one exact issued numeric M.
Union actual source and page decode once; independent per-feature law scope,
model proof and uncertainty. Split reconstructs exact legacy per-feature wire.
No numeric contents cached across requests and no authority/execute grants.
"""
from dataclasses import asdict
import numpy as np
from ..hkb.contract import encode,decode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from ..purple_shared_law_jan01.exchange import attach,_keys,geometry,H,binding,scope
from ..purple_shared_law_cache_jan01.cache import MetadataCache
VERSION='purple.multilaw.batch.v1';SINGLE='purple.shared-tape-law.v1';MAX_WIRE=8<<20

def issue(cache,laws,queries):
    require(type(cache)is MetadataCache and type(laws)is dict and type(queries)is tuple and 1<=len(queries)<=64,'bounded explicit mixed-feature adapter');g,t=attach(cache.body)
    require(all(type(f)is int and f in FEATURES for _,f in queries),'typed feature')
    fs=tuple(sorted({f for _,f in queries}));require(set(laws)==set(fs)and all(l is None or(type(l)is TapeLaw and l.feature==f)for f,l in laws.items()),'explicit exact per-feature law map')
    cached=cache.ensure();bind=cache.binding if cached else lambda:binding(g);get_scope=cache.get_scope if cached else lambda l:scope(t.tape,l)if t.law_ready(l)else None
    prior=bind();reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));require(len(keys)<=192,'bounded union source geometry')
    facts={k:factual(g.owner,_probe(k))for k in keys};issued=g.issued if prior['generation']is not None else None;geom,refusals=geometry(issued,keys,facts)if issued is not None else ({},{})
    history=cache.source()[0]if cached else HistoryIndex.issue(g.owner,capacity=4096);scopes={f:get_scope(laws[f])for f in fs};routes={};rows=[]
    for (_,f),(ka,kb,target)in zip(queries,reqkeys,strict=True):
        fact=facts[target];proofs=();model=None;law=laws[f];sc=scopes[f]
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
    require(bind()==prior and history.current()and (issued is None or issued.current()),'source changed during mixed batch')
    parts=[]
    for f in fs:
        sc=scopes[f];law=laws[f];again=get_scope(law);require((sc is None and again is None)or (sc is not None and again is not None and sc['proof']==again['proof']),'per-feature law changed during mixed batch')
        positions=tuple(i for i,(_,ff)in enumerate(queries)if ff==f);parts.append(dict(feature=f,positions=positions,request_sha=H(encode([(reqkeys[i],f)for i in positions])),training_scope={k:sc[k]for k in ('proof','counts','semantic','provenance','version')}if sc else None))
    require(bind()==prior and (issued is None or issued.current()),'source changed after final scope guard')
    page_ids={issued.memory._index[k]for k in keys if k in issued.memory._index}if issued is not None else set()
    data=dict(type=VERSION,binding=prior,request_sha=H(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])),components=parts,results=rows,source_authority=False,execution_permitted=False)
    raw=encode(data);require(len(raw)<=MAX_WIRE,'mixed frame cap')
    return raw,dict(unique_source_keys=len(keys),numeric_page_groups=len(page_ids),qualified_route_calls=len(routes),components=len(parts),queries=len(queries),recovered_keys=len(geom),numeric_calls=int(issued is not None),wire=len(raw))

def split(raw):
    """Pure deterministic legacy component reconstruction, NOT admission.
    Caller must independently verify against actual current source + model.
    """
    require(type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'mixed frame bytes');d=decode(raw,MAX_WIRE);require(type(d)is dict and encode(d)==raw and set(d)=={'type','binding','request_sha','components','results','source_authority','execution_permitted'}and d['type']==VERSION and d['source_authority']is False and d['execution_permitted']is False,'canonical mixed frame schema')
    rows=d['results'];parts=d['components'];require(type(rows)is list and 1<=len(rows)<=64 and type(parts)is list and 1<=len(parts)<=4,'bounded mixed frame')
    used=set();out={};prior=-1
    for p in parts:
        require(type(p)is dict and set(p)=={'feature','positions','request_sha','training_scope'},'component schema');f=p['feature'];pos=p['positions'];require(type(f)is int and f in FEATURES and f>prior and type(pos)is list and pos and pos==sorted(set(pos))and all(type(i)is int and 0<=i<len(rows)and i not in used for i in pos),'component partition');prior=f;used.update(pos)
        results=[rows[i]for i in pos];require(all(r['result']['feature']==f and r['result']['execution_permitted']is False and r['blue']['source_authority']is False and r['blue']['execution_permitted']is False and r['yellow']['source_authority']is False and r['yellow']['execution_permitted']is False for r in results),'feature isolation/authority')
        out[f]=encode(dict(type=SINGLE,binding=d['binding'],request_sha=p['request_sha'],training_scope=p['training_scope'],results=results,source_authority=False,execution_permitted=False))
    require(used==set(range(len(rows))),'omitted/duplicated component result');return out

def verify(raw,cache,laws,queries):
    try:return type(raw)is bytes and len(raw)<=MAX_WIRE and raw==issue(cache,laws,queries)[0]
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
