"""Actual observed target and exact current geometry always take precedence.
Enrolled law proposes hypotheses only; not a new factual or action authority.
"""
from dataclasses import asdict
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_shared_law_jan01.exchange import _keys,geometry,binding,H
from .enrollment import Law,pin
from .packed import PackedLaw
from .projected_law import ProjectedLaw
from .dormant import Dormant

def issue(observer,law,queries):
    require(type(law)in (Law,PackedLaw,ProjectedLaw,Dormant) and law.observer is observer and type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f in FEATURES for _,f in queries),'exact actual enrolled law adapter')
    g=observer.body;prior=binding(g);reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));require(len(keys)<=192,'bounded source keys')
    facts={k:factual(g.owner,_probe(k))for k in keys};issued=g.issued if prior['generation']is not None else None;geom,_=geometry(issued,keys,facts)if issued is not None else ({},{})
    history=HistoryIndex.issue(g.owner,capacity=4096);sc=law.selection if law.current()else None;routes={};rows=[]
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
        elif sc is None:r=stop('stale_or_unqualified_enrollment')
        elif f!=law.feature:r=stop('no_qualified_law')
        else:
            for k in (ka,kb):
                if k not in routes:routes[k]=route(g.owner,k)
            a,b=routes[ka],routes[kb];cell=None
            if a is None or b is None or not same(a.after,b.before):r=stop('unqualified_prefix')
            elif any(g in sc.groups for g in a.groups+b.groups) or any(e in sc.entities for e in (a.row.left,a.row.right,b.row.left,b.row.right)):r=stop('actual_enrolled_scope_overlap')
            else:
                try:cell=coordinates(a.row,b.row,target,g.owner.roles)
                except ValueError:r=stop('unknown_chain')
            if cell is not None:
                if cell in sc.cells:r=stop('actual_enrolled_cell_overlap')
                elif any(v not in support for v,support in zip(cell,sc.support,strict=True)):r=stop('outside_fit_support')
                elif type(law)is ProjectedLaw and any(v not in support for v,support in zip(cell,law.spec.support,strict=True)):r=stop('outside_declared_projection_scope')
                elif ka not in geom or kb not in geom or f not in geom[kb][0]:r=stop('unrecoverable_prefix')
                else:
                    alpha=float(law.spec.predict(np.array([cell]))[0]);require(np.isfinite(alpha)and 0<=alpha<=1,'law outside domain');p=np.asarray(geom[kb][0][f][1]);q=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
                    r=Result('hypothesis',f,q,None,tuple(sorted(a.pins+b.pins)),sc.provenance,law.cal_max,alpha);proofs=((ka,geom[ka][1]),(kb,geom[kb][1]));model=dict(digest=law.digest,actual_enrolled_provenance=sc.provenance,actual_enrolled_semantic=sc.semantic,serial=law.serial,fit_count=sc.fit_count,cal_count=sc.cal_count,cal_max=law.cal_max)
                    if type(law)is ProjectedLaw:model.update(fit_count=law.scoped_fit,cal_count=law.scoped_cal,scoped_operator=True,scoped_cells=law.scoped_cells,original_access_digest=law.original_access_digest)
        rows.append(dict(result=asdict(r),factual=asdict(fact.evidence),model=model,
                         blue=dict(origin='observed_geometry'if r.status=='observed_fact'else'hypothetical_geometry'if r.status=='hypothesis'else'unavailable',weights=r.weights,ordinal=r.level,feature=f,confidence=None,source_authority=False,execution_permitted=False),
                         yellow=dict(status=r.status,typed_target=target,prefix_proofs=proofs,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False)))
    require(binding(g)==prior and history.current()and (issued is None or issued.current()),'source changed during selected law read')
    require((sc is None and not law.current())or(sc is not None and law.current()and law.selection is sc),'enrolled capability changed')
    return encode(dict(type='purple.explicit-enrollment-law.v1',binding=prior,request_sha=H(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])),training_scope=dict(semantic=sc.semantic,provenance=sc.provenance,member_count=len(sc.members),feature=sc.feature)if sc else None,results=rows,source_authority=False,execution_permitted=False))

def verify(raw,observer,law,queries):
    try:return type(raw)is bytes and len(raw)<=8<<20 and raw==issue(observer,law,queries)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
