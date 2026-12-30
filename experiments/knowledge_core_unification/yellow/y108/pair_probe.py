"""Actual source-only paired current read, no forced tokens or authority."""
from projector_guard import sha
def req(v,m):
 if not v:raise RuntimeError(m)
def recover_pair(core,Flat,row,phase,authority,writer,ctrl,nr,observe,GenerationCase,score_raw,orig,tensor,emit,limit,ids):
    req(row["split"]=="train"and row["key"]==authority.source and tuple(row["response_ids"])==authority.target[:-1]and len(authority.target)==2 and authority.target[-1]==50256 and writer.leaf_current(row["key"]),"current original acquired source pair")
    loop=core.spiking_language_loop;old=loop.decoder_input;features={}
    owner=nr.digest(core);clock=int(core.chemistry.tick);W=nr.data_sha256(loop.w_projector);sidecar=writer._digest_rows()
    def hook(vector):
        z=old(vector);features[nr.data_sha256(z)]=z.detach().clone();return z
    tag=f"training_probe-pair-{phase}"
    with orig.ar.hook(loop,"decoder_input",hook):
        p=orig.panel(core,Flat,[row],ids,nr,observe,GenerationCase,score_raw,tag,"fact",ctrl,emit,limit,max_tokens=2)[row["key"]]
    req(owner==nr.digest(core)and clock==core.chemistry.tick and W==nr.data_sha256(loop.w_projector)and sidecar==writer._digest_rows(),"exact paired read-only owner restore")
    permitted=any(v["stage"]=="relation_selected"and v["authority"]for v in p["scoped"])
    ranks={r["position"]:r for r in p["ranks"]};actual=p["actual"]["decision_ids"]
    out={}
    for pos in (0,1):
        r=ranks.get(pos);target=authority.target[pos];prefix=list(authority.target[:pos])
        ok=bool(permitted and r and r["eventful"] and r["target"]==target and r["prefix"]==prefix and actual[:pos]==prefix and r["feature_sha256"]in features)
        if ok:
            f=features[r["feature_sha256"]];req(tuple(f.shape)==(516,)and nr.data_sha256(f)==r["feature_sha256"],"actual complete decoder feature join")
            out[str(pos)]=dict(status="ACTUAL_EVENTFUL_SOURCE_POSITION",target=target,prefix=prefix,feature=tensor(f),feature_digest=r["feature_sha256"],score_sha=r["score_f32_sha256"],winner=r["winner"],execution_permitted=False)
        else:out[str(pos)]=dict(status="UNAVAILABLE_ACTUAL_SOURCE_POSITION",target=target,prefix=prefix,feature=None,execution_permitted=False)
    rec=dict(stage="paired_source_probe",phase=phase,source=row["key"],acquired_pair=authority.pair_id,row=authority.row,target=list(authority.target),status="SOURCE_PAIR_OBSERVED",authority=permitted,owner=owner,clock=clock,sidecar=sidecar,projector_sha=W,physical_eval_ticks=p["actual"]["physical_ticks"],decision_ids=actual,learned_EOS=p["actual"]["learned_eos"],positions=out,execution_permitted=False)
    emit(rec);return rec
