"""Actual source-training-only read probe, no synthetic missing gradient."""
import numpy as np
from selection import margins,utility,require
def choose_rect(probes,candidates,S,y,D,contexts,prior,quota,penalty=4.):
    probes=tuple(probes);candidates=tuple(candidates);S=np.array(S,np.float64);y=np.asarray(y,dtype=int);D=np.asarray(D,np.float64)
    n,k=S.shape;m=len(candidates);pi={s:i for i,s in enumerate(probes)}
    require(0<m<=n<=512 and len(pi)==n==len(contexts)==len(y) and len(set(candidates))==m and set(candidates)<=set(pi) and D.shape==(m,n,k) and np.isfinite(S).all()and np.isfinite(D).all()and np.all((0<=y)&(y<k)),"explicit rectangular actual probe/eligible candidate inventory")
    c=[contexts[pi[s]]for s in candidates];require(len(set(prior))==len(prior)>0 and type(quota)is int and quota>0 and quota*len(prior)==12 and all(v in prior for v in c),"exact prior-only balanced dose")
    base=S.copy();start=margins(S,y);ids=[];receipts=[]
    for _ in range(quota):
        for v in prior:
            pool=[i for i in range(m)if c[i]==v and i not in ids];require(bool(pool),"insufficient actual historical source candidates")
            j=min(pool,key=lambda i:(-utility(S+D[i],y,start,penalty),candidates[i]));before=utility(S,y,start,penalty);S+=D[j];ids.append(j);receipts.append(dict(source=candidates[j],utility_gain=utility(S,y,start,penalty)-before))
    return dict(chosen=[candidates[i]for i in ids],receipts=receipts,before=start.tolist(),after=margins(S,y).tolist(),objective=utility(S,y,start,penalty)-utility(base,y,start,penalty),execution_permitted=False)
def recover_actual_probe(core,Flat,row,phase,authority,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids):
    """Only original acquired source prompt; actual free physical evaluation
    at same restored owner, no teacher/held label input; if eventless refuse."""
    if row["split"]!="train"or row["key"]!=authority.source or tuple(row["response_ids"])!=authority.target[:-1] or not writer.leaf_current(row["key"]):raise RuntimeError("actual current original acquisition only")
    loop=core.spiking_language_loop;old=loop.decoder_input;features={}
    owner=nr.digest(core);clock=int(core.chemistry.tick);W=nr.data_sha256(loop.w_projector)
    def hook(vector):
        z=old(vector);features[nr.data_sha256(z)]=z.detach().clone();return z
    with orig.ar.hook(loop,"decoder_input",hook):
        p=orig.panel(core,Flat,[row],ids,nr,observe,GenerationCase,score_raw,f"training_probe-{phase}","fact",ctrl,emit,limit,max_tokens=1)[row["key"]]
    require(owner==nr.digest(core)and clock==core.chemistry.tick and W==nr.data_sha256(loop.w_projector),"read-only source probe exact restore")
    r=p["ranks"][0]if p["ranks"]else None;authorized=any(v["stage"]=="relation_selected"and v["authority"]for v in p["scoped"])
    usable=bool(r and r["position"]==0 and r["eventful"] and r["feature_sha256"]in features and authorized)
    if not usable:
        emit(dict(stage="probe_recovery",phase=phase,source=row["key"],acquired_pair=authority.pair_id,target=authority.target[0],status="UNAVAILABLE_ACTUAL_ONSET",authority=authorized,feature=None,physical_eval_ticks=p["actual"]["physical_ticks"],execution_permitted=False));return None
    f=features[r["feature_sha256"]];require(tuple(f.shape)==(516,)and nr.data_sha256(f)==r["feature_sha256"],"actual complete decoder feature join")
    receipt=dict(stage="probe_recovery",phase=phase,source=row["key"],acquired_pair=authority.pair_id,target=authority.target[0],status="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ",authority=authorized,feature=tensor(f),feature_digest=r["feature_sha256"],score_sha=r["score_f32_sha256"],physical_eval_ticks=p["actual"]["physical_ticks"],owner=owner,projector_sha=W,execution_permitted=False)
    emit(receipt);return f.detach().double().numpy(),receipt
