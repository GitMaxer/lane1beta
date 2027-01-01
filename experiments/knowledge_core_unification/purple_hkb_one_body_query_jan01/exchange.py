"""One authoritative source containing training histories and independent query-prefix observations.

An observed query prefix is indexed by the Tape before it can become a
training chain. Raw tape-wide group membership is therefore not a sufficient
test of fit/cal leakage. Use independently reconstructed *actually used*
feature-qualified chain groups/entities/events, with exact current proof.
No target labels, peer model, or raw source values substituted for M.
"""
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_packed_domains_jan01.domains import row_at,operator,slot,Handle
from ..purple_hkb_one_owner_domains_jan01.gate import OneOwnerDomains
from ..purple_hkb_one_owner_domains_jan01.batch import training,same_train,_geometry
from ..purple_hkb_law_exchange_jan01.exchange import _binding,_keys

def used_scope(t,st):
    groups=set();entities=set();events=set();counts=0
    for c in leaves(t.roots[0]):
        require(c.alphas[0] is not None,'feature-qualified chain')
        counts+=1;groups.update(c.groups);events.update(c.events)
        for e in c.events:
            s=t._events[e];entities.update((s.row.left,s.row.right))
    require(tuple(sorted(groups))==st.groups,'actual training group set differs')
    sem,prov,v=t.roots_for(8)
    proof=sha256(encode([sem.hex(),prov.hex(),v,sorted(groups),sorted(entities),sorted(events)])).hexdigest()
    return dict(groups=groups,entities=entities,events=events,proof=proof,chains=counts,semantic=sem.hex(),provenance=prov.hex(),version=v)

def issue(gate,queries):
    require(type(gate)is OneOwnerDomains and type(queries)is tuple and 1<=len(queries)<=64,'actual same-source gate and bounded queries')
    body=gate.actual.body;owner=body.owner
    for req,f in queries:require(type(f)is int and f in FEATURES,'typed feature')
    reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));binding=_binding(body);model=training(gate)
    facts={k:factual(owner,_probe(k))for k in keys};geom,m=_geometry(body,keys,facts)if binding['memory_generation'] else ({},None)
    history=HistoryIndex.issue(owner,capacity=4096);routes={};domain_checks={};scope=used_scope(model[1],model[0])if model is not None else None;out=[]
    for (_,feature),(ka,kb,target)in zip(queries,reqkeys,strict=True):
        f=facts[target];model_info=None;prefix=()
        def stop(status):return Result(status,feature)
        if binding['memory_generation'] is None:r=stop('pending_memory')
        elif target[3]not in SCHEMA or SCHEMA[target[3]]!=(target[4],target[6]):r=stop('unknown_role_or_relation')
        elif target in geom and feature in geom[target][0]:
            l,p=geom[target][0][feature];r=Result('observed_fact',feature,p,l,geom[target][1])
        elif not history.current():r=stop('stale_exception_index')
        elif target in history.targets or history.overflow:r=stop('revoked_disputed_or_unknown_exception')
        elif f.evidence.status not in ('unknown','ungrounded')and f.evidence.pins:r=stop('target_not_qualified')
        elif feature!=8:r=stop('no_qualified_law')
        elif model is None:r=stop('stale_domain_gate')
        else:
            st,t,issued,authority=model
            if ka not in routes:routes[ka]=route(owner,ka)
            if kb not in routes:routes[kb]=route(owner,kb)
            a,b=routes[ka],routes[kb];cell=None
            if a is None or b is None or not same(a.after,b.before):r=stop('unqualified_prefix')
            elif set(a.groups+b.groups)&scope['groups'] or {a.row.left,a.row.right,b.row.left,b.row.right}&scope['entities']:
                r=stop('actual_training_scope_overlap')
            else:
                try:cell=coordinates(a.row,b.row,target,owner.roles)
                except ValueError:r=stop('unknown_chain')
            if cell is not None:
                i=slot(cell);h=st.handles[i];row=row_at(st.table,i)
                if i not in domain_checks:
                    domain_checks[i]=(type(h)is Handle and h.owner is gate and h.i==i and h.serial==row[0]and bool(row[1])and row[7]==operator(st.model,i))
                if not domain_checks[i]:r=stop('domain_unqualified')
                elif ka not in geom or kb not in geom or feature not in geom[kb][0]:r=stop('unrecoverable_prefix')
                else:
                    alpha=float(st.model.predict(np.array([cell]))[0])
                    if not np.isfinite(alpha)or not 0<=alpha<=1:r=stop('law_outside_domain')
                    else:
                        p=np.asarray(geom[kb][0][feature][1]);weights=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
                        r=Result('hypothesis',feature,weights,None,tuple(sorted(a.pins+b.pins)),row[6].hex(),row[5],alpha)
                        prefix=((ka,geom[ka][1]),(kb,geom[kb][1]))
                        model_info=dict(domain=i,serial=row[0],source_proof=row[6].hex(),operator_proof=row[7].hex(),fit_count=row[2],cal_count=row[3],
                                        cal_max=row[5],actual_training_scope_proof=scope['proof'],actual_independent_group_and_entity=True)
        blue=dict(type='purple.blue.same-owner-hypothesis.v1',origin='observed_geometry'if r.status=='observed_fact'else'hypothetical_geometry'if r.status=='hypothesis'else'unavailable',feature=feature,weights=r.weights,ordinal=r.level,confidence=None,source_authority=False,execution_permitted=False)
        yellow=dict(type='purple.yellow.same-owner-reference.v1',status=r.status,typed_target=target,observed_prefix_proofs=prefix,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False)
        source=asdict(f.evidence)|dict(micro_mask=hex(f.micro_mask),level_mask=hex(f.level_mask),conflict_mask=hex(f.conflict_mask),insufficient_mask=hex(f.insufficient_mask))
        out.append(dict(status=r.status,result=asdict(r),factual=source,domain_model=model_info,blue=blue,yellow=yellow))
    require(binding==_binding(body)and (m is None or m.current())and history.current(),'source changed during batch')
    require(same_train(model,training(gate)),'training source changed during batch')
    # Training groups/entities are not uploaded or treated as fact. Scope
    # proof is independently rebuilt from actual current feature chains.
    if scope is not None:require(scope['proof']==used_scope(model[1],model[0])['proof'],'training scope changed')
    return encode(dict(type='purple.same-owner-hypothesis.v1',binding=binding,training_scope={k:scope[k]for k in ('proof','chains','semantic','provenance','version')}if scope else None,
                    request_sha=sha256(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])).hexdigest(),results=out,source_authority=False,execution_permitted=False))
def verify(raw,gate,queries):
    try:return type(raw)is bytes and len(raw)<=8<<20 and raw==issue(gate,queries)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
