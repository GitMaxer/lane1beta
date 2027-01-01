"""Wave24 exact grouped numeric retrieval, source-derived metadata cache only."""
from dataclasses import asdict
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,route
from ..purple_shared_law_jan01.exchange import attach,_keys,geometry,H,issue as full_issue
from .cache import MetadataCache
def issue(cache,law,queries):
    require(type(cache)is MetadataCache,"trusted metadata cache adapter");owner=cache.body
    if not cache.ensure():return full_issue(owner,law,queries)
    g,t=attach(owner);require(type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f in FEATURES for _,f in queries),'bounded typed queries')
    prior=cache.binding();reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));require(len(keys)<=192,'query geometry bound')
    facts={k:factual(g.owner,_probe(k))for k in keys};issued=g.issued if prior['generation']is not None else None;geom,refusals=geometry(issued,keys,facts)if issued is not None else ({},{})
    history,_,_=cache.source();sc=cache.get_scope(law);routes={};rows=[]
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
    require(cache.binding()==prior and history.current()and (issued is None or issued.current()),'source changed during batch')
    require((sc is None and not t.law_ready(law))or (sc is not None and t.law_ready(law)and sc['proof']==cache.get_scope(law)['proof']),'law changed during batch')
    return encode(dict(type='purple.shared-tape-law.v1',binding=prior,request_sha=H(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])),training_scope={k:sc[k]for k in ('proof','counts','semantic','provenance','version')}if sc else None,results=rows,source_authority=False,execution_permitted=False))

def verify(raw,cache,law,queries):
    try:return type(raw)is bytes and len(raw)<=8<<20 and raw==issue(cache,law,queries)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
