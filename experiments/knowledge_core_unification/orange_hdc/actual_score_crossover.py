"""Read-only exact native observed first-feature × actual projector diagnostics."""
import hashlib
import torch
from native_flat_scope import require,t_sha,pin
from relation_acquisition import A,AH,B,BH,EOS

def current_source(core,bridge,sid,row):
    f=None
    try:
        q=bridge.declared[sid];cue,ctx=bridge.query[sid];p=row['preparation'][0]
        if not p.get('bound')or tuple(p.get('actual_source_ids',()))!=tuple(core.encode_text(q.prompt)):return None
        status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation)
        if f is None:return None
        if status!='QUALIFIED'or not bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,q.operation):return None
        return dict(source=sid,revision=cue.revision,raw_sha=hashlib.sha256(q.raw).hexdigest(),
                    bpe=list(core.encode_text(q.prompt)),fact=f.evidence_digest,epoch=f.fact_epoch)
    except (ValueError,RuntimeError,LookupError,TypeError,AttributeError):return None
    finally:
        if f is not None:bridge.fact_registry.release(f)

def capture(core,bridge,rows,weights):
    """Only existing actual free evaluations, no new physical tick."""
    require(bridge.active is None and core is bridge.core and set(rows)==set(A+AH+B+BH),'quiescent actual observed panel')
    loop=core.spiking_language_loop;old=pin(core);proof={}
    for sid,row in rows.items():
        p=current_source(core,bridge,sid,row)
        z=row['rows'][0]if row['rows']else None
        if p is None or z is None or not z['eventful']or 'feature'not in z or z['position']!=0 or 'target'not in z:
            proof[sid]=None;continue
        f=torch.tensor(z['feature'],dtype=torch.float32)
        if t_sha(f)!=z['feature_sha']:
            proof[sid]=None;continue
        key='all'if 'all'in weights else'old'if sid in A+AH else'new'
        proof[sid]=dict(source=p,feature=f,receipt=z,key=key)
    require(pin(core)==old,'source diagnostic changed native owner')
    w={k:v.detach().cpu().contiguous().clone()for k,v in weights.items()}
    for v in w.values():require(v.shape==(516,50257)and v.dtype==torch.float32 and bool(torch.isfinite(v).all()),'actual native full projector')
    return dict(owner=old,token_ids=tuple(loop.token_ids),proof=proof,weights=w,pins={k:t_sha(v)for k,v in w.items()})

def score(f,w,ids,target):
    s=f@w;col=ids.index(target);eos=ids.index(EOS);win=int(s.argmax());tmp=s.clone();tmp[col]=-torch.inf
    non=s.clone();non[eos]=-torch.inf;non[col]=-torch.inf;other=int(non.argmax())
    return dict(scores_sha=t_sha(s),winner=ids[win],margin=float(s[col]-tmp.max()),
                target_minus_eos=float(s[col]-s[eos])if col!=eos else None,
                strongest_other_content=ids[other],target_minus_other_content=float(s[col]-non[other]))

def crossover(first,last,*,private_ablation=False):
    require(first['token_ids']==last['token_ids'] and len(first['token_ids'])==50257,'exact actual vocabulary order')
    ids=first['token_ids'];out=[]
    for sid in A+AH+B+BH:
        a=first['proof'][sid];b=last['proof'][sid]
        if a is None or b is None or a['source']!=b['source'] or a['receipt']['target']!=b['receipt']['target']:
            out.append(dict(source=sid,status='source_or_observation_refused'));continue
        target=a['receipt']['target']
        s11=score(a['feature'],first['weights'][a['key']],ids,target)
        s33=score(b['feature'],last['weights'][b['key']],ids,target)
        verified=s11['scores_sha']==a['receipt']['scores_sha']and s33['scores_sha']==b['receipt']['scores_sha']
        if not verified:
            out.append(dict(source=sid,status='native_score_hash_refused',B1_native=s11,B3_native=s33));continue
        row=dict(source=sid,status='exact_first_score_crossover',B1_W1=s11,B1_W3=score(a['feature'],last['weights'][b['key']],ids,target),
                 B3_W1=score(b['feature'],first['weights'][a['key']],ids,target),B3_W3=s33)
        if private_ablation and sid in A+AH and 'new'in last['weights']:
            row['old_observed_feature_detached_private_B_W']=score(b['feature'],last['weights']['new'],ids,target)
        out.append(row)
    return dict(status='read_only_observed_first_score',B1_owner=first['owner'],B3_owner=last['owner'],
                B1_W_pins=first['pins'],B3_W_pins=last['pins'],rows=out,
                exact_rows=sum(x['status']=='exact_first_score_crossover'for x in out),no_counterfactual_free_generation=True)
