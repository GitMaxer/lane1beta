"""Bounded current-cut batch, exact authoritative source and actual numeric M.

One shared training admission validation per source cut, not per query or
per feature. Actual current-cut source checks at both batch edges; exact
domain operator digest and source qualification per unique requested domain.
Separate source facts, typed Yellow route proposals, and Blue numeric
hypotheses without ordinal/authority. No model or peer data is trusted.
"""
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,same,coordinates,field
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_hkb_packed_domains_jan01.domains import row_at,operator,slot,Handle
from ..purple_hkb_law_exchange_jan01.exchange import _keys,_binding,_IssuedM
from ..purple_hkb_unified_carrier_jan01.bridge import CARRIERS
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from .gate import OneOwnerDomains

def training(gate):
    if type(gate)is not OneOwnerDomains or not gate.state_admitted():return None
    o=gate.actual;s=o.status();t=o.tape;st=gate.state
    if not s.law_ready or t is None or t.token is not st.token or o.owner._owner is not gate.owner_id:return None
    issued=o.body.issued
    b=dict(owner=o.owner._owner.namespace,source_epoch=s.source_epoch,memory_generation=s.memory_generation,source_directory=issued.source_seal)
    return (st,t,issued,b)
def same_train(a,b):
    if a is None:return b is None
    return b is not None and a[0]is b[0]and a[1]is b[1]and a[2]is b[2]and a[3]==b[3]

def _geometry(body,keys,facts):
    m=_IssuedM(body)
    if not m.current():return {},m
    if type(body)is BodyInterface:rows=tuple(m.issued.memory.recover(k)for k in keys)
    else:rows=m.issued.read_batch(keys)
    out={}
    for k,(status,received) in zip(keys,rows,strict=True):
        f=facts[k]
        if status!='recovered' or received is None or f.evidence.status!='observed'or f.conflict_mask or f.insufficient_mask:continue
        actual={i:(level,tuple(w))for i,level,w in received.rows}
        if same(actual,field(f)):out[k]=(actual,tuple(sorted(f.evidence.pins)))
    return out,m

def issue(body,queries,gate):
    require(type(body)in CARRIERS and (gate is None or type(gate)is OneOwnerDomains),'trusted concrete bodies')
    require(type(queries)is tuple and 1<=len(queries)<=64,'bounded query batch')
    for req,f in queries:require(type(f)is int and f in FEATURES,'typed feature')
    reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));binding=_binding(body);model=training(gate)
    owner=body.owner;facts={k:factual(owner,_probe(k))for k in keys};geom,m=_geometry(body,keys,facts)if binding['memory_generation'] else ({},None)
    history=HistoryIndex.issue(owner,capacity=4096);routes={};domain_checks={};out=[]
    for (req,feature),(ka,kb,target)in zip(queries,reqkeys,strict=True):
        f=facts[target];model_info=None;prefix=()
        def stop(status):return Result(status,feature)
        if binding['memory_generation'] is None:r=stop('pending_memory')
        elif target[3]not in SCHEMA or SCHEMA[target[3]]!=(target[4],target[6]):r=stop('unknown_role_or_relation')
        elif target in geom and feature in geom[target][0]:
            l,p=geom[target][0][feature];r=Result('observed_fact',feature,p,l,geom[target][1])
        elif not history.current():r=stop('stale_exception_index')
        elif target in history.targets or history.overflow:r=stop('revoked_disputed_or_unknown_exception')
        elif f.evidence.status not in ('unknown','ungrounded')and f.evidence.pins:r=stop('target_not_qualified')
        elif feature!=8 or gate is None:r=stop('no_qualified_law')
        elif model is None:r=stop('stale_domain_gate')
        else:
            st,t,issued,authority=model
            if ka not in routes:routes[ka]=route(owner,ka)
            if kb not in routes:routes[kb]=route(owner,kb)
            a,b=routes[ka],routes[kb];cell=None
            if a is None or b is None or not same(a.after,b.before):r=stop('unqualified_prefix')
            elif set(a.groups+b.groups).intersection(t._groups):r=stop('source_group_overlap')
            else:
                try:cell=coordinates(a.row,b.row,target,owner.roles)
                except ValueError:r=stop('unknown_chain')
            if cell is not None:
                i=slot(cell);h=st.handles[i];row=row_at(st.table,i)
                if i not in domain_checks:
                    domain_checks[i]=(type(h)is Handle and h.owner is gate and h.i==i and h.serial==row[0] and bool(row[1])and row[7]==operator(st.model,i))
                if not domain_checks[i]:r=stop('domain_unqualified')
                elif ka not in geom or kb not in geom or feature not in geom[kb][0]:r=stop('unrecoverable_prefix')
                else:
                    alpha=float(st.model.predict(np.array([cell]))[0])
                    if not np.isfinite(alpha)or not 0<=alpha<=1:r=stop('law_outside_domain')
                    else:
                        p=np.asarray(geom[kb][0][feature][1]);q=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
                        r=Result('hypothesis',feature,q,None,tuple(sorted(a.pins+b.pins)),row[6].hex(),row[5],alpha)
                        prefix=((ka,geom[ka][1]),(kb,geom[kb][1]))
                        model_info=dict(authority=authority,domain=i,serial=row[0],source_proof=row[6].hex(),operator_proof=row[7].hex(),fit_count=row[2],cal_count=row[3],cal_max=row[5])
        blue=dict(type='purple.blue.domain-hypothesis.v1',origin='observed_geometry'if r.status=='observed_fact'else'hypothetical_geometry'if r.status=='hypothesis'else'unavailable',feature=feature,weights=r.weights,ordinal=r.level,confidence=None,source_authority=False,execution_permitted=False)
        yellow=dict(type='purple.yellow.typed-domain-reference.v1',status=r.status,typed_target=target,observed_prefix_proofs=prefix,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False)
        source=asdict(f.evidence)|dict(micro_mask=hex(f.micro_mask),level_mask=hex(f.level_mask),conflict_mask=hex(f.conflict_mask),insufficient_mask=hex(f.insufficient_mask))
        out.append(dict(status=r.status,result=asdict(r),factual=source,domain_model=model_info,blue=blue,yellow=yellow))
    require(binding==_binding(body)and (m is None or m.current())and history.current(),'source changed during batch')
    require(same_train(model,training(gate)),'training source changed during batch')
    return encode(dict(type='purple.domain-hypothesis-batch.v1',binding=binding,request_sha=sha256(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])).hexdigest(),
                    results=out,source_authority=False,execution_permitted=False))
def verify(raw,body,queries,gate):
    try:return type(raw)is bytes and len(raw)<=8<<20 and raw==issue(body,queries,gate)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
