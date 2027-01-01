"""Public multi-source prior capability, with current actual M and source facts.

All source cut changes visible, even an unrelated prior source. Unaffected
domain capabilities remain usable (old frame must be reissued). No prior
source is used as a factual source Pin. Receiver independently recomputes.
"""
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,same,coordinates
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_hkb_mixed_transfer_jan01.gate import row_at,operator,op_digest,Handle
from ..purple_hkb_packed_domains_jan01.domains import slot
from ..purple_hkb_unified_carrier_jan01.bridge import CARRIERS
from ..purple_hkb_law_exchange_jan01.exchange import _binding,_keys
from ..purple_hkb_one_owner_domains_jan01.batch import _geometry
from .authority import AuditedMixedGate,audited

def cut(t):
    o=t.owner;a=o._atlas;sem,prov,version=t.roots_for(8)
    return dict(owner=o._owner.namespace,source_epoch=a.epoch,atlas_root=a._state.seal.hex(),journal_size=len(o._journal),feature_semantic=sem.hex(),feature_provenance=prov.hex(),feature_version=version,current=t.current())

def train_view(g):
    if type(g)is not AuditedMixedGate or not g.current():return None
    st=g.state;lib=st.library
    require(all(audited(t)for t in lib.tapes),'unaudited source tape')
    auth=dict(target=cut(g.tape),independent_guard=cut(g.guard),library_digest=lib.digest.hex(),table_digest=sha256(st.table).hexdigest(),
              priors=tuple(dict(prior_digest=lib.prior_digest(i).hex(),current=lib.current(i),sources=tuple(cut(t)for t in lib.source_tapes(i)))for i in range(lib.n)))
    return st,auth

def same_view(a,b):
    if a is None:return b is None
    return b is not None and a[0]is b[0] and a[1]==b[1]

def issue(body,queries,gate):
    require(type(body)in CARRIERS and (gate is None or type(gate)is AuditedMixedGate),'trusted typed concrete bodies')
    require(type(queries)is tuple and 1<=len(queries)<=64,'bounded query batch')
    for req,f in queries:require(type(f)is int and f in FEATURES,'typed feature')
    reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));binding=_binding(body);model=train_view(gate);owner=body.owner
    facts={k:factual(owner,_probe(k))for k in keys};geom,m=_geometry(body,keys,facts)if binding['memory_generation'] else ({},None)
    history=HistoryIndex.issue(owner,capacity=4096);routes={};domain_checks={};out=[]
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
        elif feature!=8 or gate is None:r=stop('no_qualified_target_law')
        elif model is None:r=stop('stale_target_or_guard')
        else:
            st,auth=model;lib=st.library
            if ka not in routes:routes[ka]=route(owner,ka)
            if kb not in routes:routes[kb]=route(owner,kb)
            a,b=routes[ka],routes[kb];cell=None
            if a is None or b is None or not same(a.after,b.before):r=stop('unqualified_prefix')
            else:
                try:cell=coordinates(a.row,b.row,target,owner.roles)
                except ValueError:r=stop('unknown_chain')
            if cell is not None:
                i=slot(cell);h=st.handles[i];row=row_at(st.table,i);fam=row[1]
                if i not in domain_checks:
                    domain_checks[i]=(type(h)is Handle and h.gate is gate and h.i==i and h.serial==row[2]and bool(row[0])and lib.current(fam)and op_digest(lib,fam,i,row[11])==row[10])
                if not domain_checks[i]:r=stop('target_domain_unqualified')
                else:
                    training=(gate.tape,gate.guard)+lib.source_tapes(fam)
                    entities={a.row.left,a.row.right,b.row.left,b.row.right}
                    if any(entities&set(t._entities)or set(a.groups+b.groups)&set(t._groups)for t in training):r=stop('source_group_or_entity_overlap')
                    elif ka not in geom or kb not in geom or feature not in geom[kb][0]:r=stop('unrecoverable_prefix')
                    else:
                        alpha=float(operator(lib,fam,i,row[11]).predict(np.array([cell]))[0])
                        if not np.isfinite(alpha)or not 0<=alpha<=1:r=stop('law_outside_domain')
                        else:
                            p=np.asarray(geom[kb][0][feature][1]);weights=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
                            r=Result('hypothesis',feature,weights,None,tuple(sorted(a.pins+b.pins)),row[8].hex(),row[7],alpha)
                            prefix=((ka,geom[ka][1]),(kb,geom[kb][1]))
                            model_info=dict(domain=i,prior_family=fam,serial=row[2],target_domain_proof=row[8].hex(),independent_guard_domain_proof=row[9].hex(),
                                            operator_proof=row[10].hex(),fit_count=row[3],cal_count=row[4],guard_count=row[5],cal_max=row[6],guard_quantile_upper=row[7],prior=auth['priors'][fam])
        source=asdict(f.evidence)|dict(micro_mask=hex(f.micro_mask),level_mask=hex(f.level_mask),conflict_mask=hex(f.conflict_mask),insufficient_mask=hex(f.insufficient_mask))
        blue=dict(type='purple.blue.transfer-hypothesis.v1',origin='observed_geometry'if r.status=='observed_fact'else'hypothetical_geometry'if r.status=='hypothesis'else'unavailable',feature=feature,weights=r.weights,ordinal=r.level,confidence=None,source_authority=False,execution_permitted=False)
        yellow=dict(type='purple.yellow.typed-transfer-reference.v1',status=r.status,typed_target=target,observed_prefix_proofs=prefix,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False)
        out.append(dict(status=r.status,result=asdict(r),factual=source,domain_model=model_info,blue=blue,yellow=yellow))
    require(binding==_binding(body)and (m is None or m.current())and history.current(),'source changed during batch')
    require(same_view(model,train_view(gate)),'training source changed during batch')
    return encode(dict(type='purple.mixed-source-hypothesis-batch.v1',binding=binding,training=model[1]if model is not None else None,
                    request_sha=sha256(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])).hexdigest(),results=out,source_authority=False,execution_permitted=False))
def verify(raw,body,queries,gate):
    try:return type(raw)is bytes and len(raw)<=8<<20 and raw==issue(body,queries,gate)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
