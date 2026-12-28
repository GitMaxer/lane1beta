"""Detached preregistered native semantic STOP/CONTINUE audit, no fitted rescue."""
import argparse, contextlib, hashlib, json, math, random, resource, sys, time
from pathlib import Path
import numpy as np
import torch

PIN="4aa429014f4a06ddc96b5140081389e98d477b6b"
RUNTIME="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
SEED=71
SCENES=(("A","train","lantern","basket","green","yellow"),("B","train","candle","bottle","orange","purple"),
        ("A","heldout","ribbon","kite","green","yellow"),("B","heldout","ticket","jacket","orange","purple"))
ORDERS=((0,3,1,2),(2,1,3,0),(1,2,0,3))
MODULES=("spiking","dendritic","hippocampus")
def build_cases(core):
    out=[]
    for fam,split,a,b,x,y in SCENES:
        scene=f"The {a} is {x} and the {b} is {y}."
        for role,query,response in (("STOP",f"Name only the first item's color ({a}).",x),
                          ("CONTINUE",f"Name both items' colors in order ({a}, then {b}).",x+" "+y)):
            content=core.encode_text(response); stimulus=core.encode_text(scene+" "+query)
            out.append(dict(id=f"{split}-{fam}-{role}",family=fam,split=split,role=role,
                prompt=scene+" "+query,response=response,content=content,stimulus=stimulus,other=core.encode_text(y)[0]))
        s,c=out[-2:]
        assert len(s["content"])==1 and len(c["content"])==2 and c["content"][:1]==s["content"]
        assert c["content"][1]==s["other"] and s["content"][0]!=s["other"]
    assert len({tuple(c["stimulus"]) for c in out})==8
    return out

def classify(selected,expected,eos,finish):
    if finish=="learned_eos":
        if not selected or selected[-1]!=eos or eos in selected[:-1]:raise ValueError("invalid learned EOS")
        content=selected[:-1]
        if content==expected:return "exact_content_then_eos"
        if not content:return "immediate_eos"
        if content==expected[:len(content)] and len(content)<len(expected):return "premature_eos"
        if content[:len(expected)]==expected:return "overlong_eos"
        return "wrong_content_eos"
    if eos in selected:raise ValueError("EOS without native terminal")
    return {"no_mesh_event":"eventless","token_budget":"token_budget"}.get(finish,"other_terminal")

@contextlib.contextmanager
def observe(owner,name,fn):
    prior=getattr(owner,name);had=name in vars(owner)
    setattr(owner,name,fn(prior))
    try:yield
    finally:
        if had:setattr(owner,name,prior)
        else:delattr(owner,name)

def score_row(core,helpers,logits,ids,target,other,prefix,pos,out,event):
    from ziwago.organism.trainer_handoff import data_sha256
    assert tuple(ids)==tuple(range(50257))
    row=helpers.rank_metrics(logits,ids,target,eventful=event,eos=core.eos_token_id)
    row.update(prefix=list(prefix),position=pos,score_sha=data_sha256(logits),tick_ids=[int(f.tick_id) for f in out.zone_event_frames],
               argmax=int(ids[int(logits.argmax())]),vocab=len(ids))
    assert row["tick_ids"]
    if event:
        lp=logits.log_softmax(0);top=torch.argsort(logits,descending=True,stable=True)[:2].tolist()
        row.update(top=[int(ids[i]) for i in top],top_logp=[float(lp[i]) for i in top],
            eos_minus_other=float(logits[ids.index(core.eos_token_id)]-logits[ids.index(other)]) if other is not None else None)
        loop=core.spiking_language_loop
        direct=(loop.decoder_input(loop.last_features).to(loop.w_projector)@loop.w_projector).to(logits)
        assert torch.allclose(direct,logits,atol=2e-6,rtol=2e-6)
        row["linear_max_abs_error"]=float((direct-logits).abs().max())
    return row

def train_wave(core,helpers,pairs,ordered,wave):
    from ziwago.cortex.spiking_language import _PREDICTIONS
    loop=core.spiking_language_loop;observed=[];pending=[];all_components=[]
    def component(original):
        def wrapped(q,prefix,pos,*args,**kwargs):
            result=original(q,prefix,pos,*args,**kwargs)
            comp,out,_,ids=result
            assert tuple(ids)==tuple(range(50257))
            pending[:]=[(list(prefix),int(pos),comp["spiking"],out,ids)]
            all_components.append((list(prefix),int(pos)))
            return result
        return wrapped
    def learn(original):
        def wrapped(out,target,ids,*args,**kwargs):
            assert pending and pending[0][3] is out and pending[0][4]==ids
            prefix,pos,scores,_,_=pending.pop()
            receipt=_PREDICTIONS.get(loop)
            assert receipt is not None and receipt[0] is out and torch.equal(receipt[2],scores)
            row=score_row(core,helpers,scores,ids,target,None,prefix,pos,out,loop.last_spike_nonzero)
            row["native_credit_receipt_match"]=True
            update=original(out,target,ids,*args,**kwargs)
            row["update"]={k:update[k] for k in ("updated","status","loss","predicted_before_update",
                       "readout_applied_delta_norm","mesh_credit_event_ticks") if k in update}
            observed.append(row)
            return update
        return wrapped
    with observe(core,"_language_token_components",component),observe(loop,"learn",learn):
        report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=list(MODULES))
    expected=[]
    mapping={core._training_pair_id(p):c for p,c in zip(pairs,ordered)}
    pair_rows=[]
    for stat in report["pair_training_statuses"]:
        c=mapping[stat["pair_id"]]
        for r in stat["token_credit_receipts"]:
            expected.append((c,r))
        pair_rows.append({"case":c["id"],"status":{k:v for k,v in stat.items() if k!="token_credit_receipts"}})
    assert len(expected)==len(observed)
    for (c,r),row in zip(expected,observed):
        assert r["prefix_ids"]==row["prefix"] and r["target_token_id"]==row["target"] and r["target_position"]==row["position"]
        row.update(case=c["id"],native_train_receipt=r)
    return dict(stage="train_wave",wave=wave,components=len(all_components),teacher_calls=len(observed),
          unmatched_components=len(all_components)-len(observed),pairs=pair_rows,rows=observed,
          summary={k:v for k,v in report.items() if k in ("spiking_token_updates","spiking_eventless_tokens","spiking_neural_spike_tokens")})

def observe_distributions(core,helpers,c,rows,recovery):
    def factory(original):
        def wrapped(q,prefix,pos,*args,**kwargs):
            start=int(core.chemistry.tick)
            with helpers.observe_windows(core) as windows:
                tokens,logits,out,l5=original(q,prefix,pos,*args,**kwargs)
            end=int(core.chemistry.tick)
            frames,physical=helpers.verify_window_receipt(core,out,windows,start,end,recovery)
            event=core.spiking_language_loop.last_spike_nonzero
            ledger=core.last_token_evidence_trace[-1]
            assert ledger["mesh_event_available"] is event and ledger["prefix"]==list(prefix) and ledger["position"]==pos
            expected=c["content"]+[core.eos_token_id]
            target=expected[pos] if pos<len(expected) and list(prefix)==expected[:pos] else None
            row=score_row(core,helpers,logits,tokens,target,c["other"],prefix,pos,out,event)
            assert row["argmax"]==ledger["argmax_token_id"]
            row.update(tick_before=start,tick_after=end,physical_frames=physical,windows=windows)
            rows.append(row)
            return tokens,logits,out,l5
        return wrapped
    return observe(core,"_language_token_distribution",factory)

def validate_free(core,c,result,rows,width):
    selected=[];surface=[];used=[];terminal=None;logs=[]
    for i,rec in enumerate(result["token_evidence_trace"]):
        assert rec["prefix"]==selected and rec["position"]==i and terminal is None
        frames=[x["tick_id"] for x in rec["mesh_event_frames"]]
        matches=[(j,r) for j,r in enumerate(rows) if r["prefix"]==selected and r["position"]==i and
               r["tick_ids"]==frames and r["argmax"]==rec["argmax_token_id"] and r["eventful"]==rec["mesh_event_available"]]
        assert len(matches)==1
        j,row=matches[0];used.append(j);d=rec["decision"]
        if not row["eventful"]:
            assert not d["committed"] and d["selected_token_id"] is None
            terminal="no_mesh_event";continue
        token=d["selected_token_id"]
        assert d["committed"] and token in row["top"][:width] and d["branch_token_ids"]==selected+[token]
        logs.append(row["top_logp"][row["top"].index(token)])
        selected.append(token)
        if token==core.eos_token_id:
            assert d["surface_token_ids"]==[];terminal="learned_eos"
        else:
            assert d["surface_token_ids"]==[token];surface.append(token)
    if terminal is None:terminal="token_budget";assert len(selected)==4
    assert result["generation_finish_reason"]==terminal
    assert result["selected_decoder_decision_token_ids"]==selected and result["selected_surface_token_ids"]==surface
    assert result["pure_weight_generated_response"]==core.decode_tokens(surface).strip()
    return dict(finish=terminal,classification=classify(selected,c["content"],core.eos_token_id,terminal),
        selected=selected,surface=surface,selected_call_indices=used,selected_logp_sum=sum(logs),
        response=result["pure_weight_generated_response"],vte=result.get("vte_beams_evaluated",[]),rows=rows)

def run(args,emit):
    sys.path.insert(0,str(args.source))
    from tools.probes import native_full_vocab_retention as h
    from ziwago.app.data import TokenizedDialogPair
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
    start=time.monotonic()
    def guard():
        if time.monotonic()-start>args.seconds:raise TimeoutError("fixed wall deadline")
    source=h.source_identity(args.source)
    assert source["source_checkout_sha"]==PIN and source["runtime_source_sha256"]==RUNTIME and not source["source_checkout_tracked_dirty"]
    assets={n:hashlib.sha256((args.assets/"data/gpt2"/n).read_bytes()).hexdigest() for n in h.LOCAL_ASSET_SHA}
    assert assets==h.LOCAL_ASSET_SHA
    torch.set_num_threads(1);torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    emit(dict(stage="preregistration",source=source,assets=assets,seed=SEED,shape=[4,256],threads=1,scenes=SCENES,
          orders=ORDERS,modules=MODULES,teacher_targets=30,seconds=args.seconds,train_recovery=0,free_recovery=1,
          max_tokens=4,free_widths=[1,2],gate="4/4 exact greedy TRAIN with learned EOS; heldout never trained"))
    core=ZiwagoPureSynapticDialogueOrganismV14(root=args.assets,workers=1,cpu_threads=1,seed=SEED,
           cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    cases=build_cases(core);emit(dict(stage="panel",cases=cases,eos=core.eos_token_id))
    assert set(core._id_to_token_raw)==set(range(50257))
    with ExternalEvaluationBackupCache() as cache:
        for c in cases[:2]:
            guard();before=h.digest(core)
            try:
                with core.evaluation_context(external_backup_cache=cache):
                    result=core.pure_neural_generate_response(c["prompt"],max_tokens=4,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
            except RuntimeError as e:
                if "no learned vocabulary" not in str(e):raise
                result={"initial_status":"no_learned_vocabulary","error":str(e)}
            assert h.digest(core)==before
            emit(dict(stage="fresh_control",case=c["id"],result=result,restored=True))
    for wave,order in enumerate(ORDERS):
        guard();ordered=[cases[i] for i in order]
        pairs=[TokenizedDialogPair("semantic-stop-"+c["id"],c["stimulus"],c["content"]) for c in ordered]
        emit(train_wave(core,h,pairs,ordered,wave))
    h.check_vocab(core,tuple(range(50257)));pin=h.digest(core)
    emit(dict(stage="owner",sha=pin,vocab=50257,tick=int(core.chemistry.tick)))
    summaries=[]
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            guard();rows=[]
            with observe_distributions(core,h,c,rows,0):
                result=core.teacher_forced_likelihood(c["prompt"],c["response"],native_trace_diagnostics=True)
            assert h.digest(core)==pin
            assert len(rows)==len(c["content"])+1
            emit(dict(stage="teacher_readonly",case=c["id"],rows=rows,
                      native_trace=result["token_rank_trace"],native_termination=result["termination"],restored=True))
            for w in (1,2):
                guard();rows=[]
                with core.evaluation_context(external_backup_cache=cache):
                    with observe_distributions(core,h,c,rows,1):
                        result=core.pure_neural_generate_response(c["prompt"],max_tokens=4,use_ngrams=False,beam_width=w,branch_factor=w,
                                mesh_recovery_extra_windows=1,release_adaptation=True)
                    r=validate_free(core,c,result,rows,w)
                assert h.digest(core)==pin
                emit(dict(stage="free",case=c["id"],width=w,restored=True,**r))
                summaries.append(dict(case=c["id"],split=c["split"],width=w,classification=r["classification"]))
    gate=sum(r["split"]=="train" and r["width"]==1 and r["classification"]=="exact_content_then_eos" for r in summaries)==4
    h.verify_source_identity(source,h.source_identity(args.source))
    emit(dict(stage="terminal",gate=gate,status="admitted" if gate else "abstain_fresh_acquisition",summaries=summaries,
          final_sha=h.digest(core),seconds=time.monotonic()-start,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True);parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--seconds",type=int,default=325);args=parser.parse_args()
    def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False,default=str),flush=True)
    try:run(args,emit)
    except Exception as e:
        emit(dict(stage="incomplete",error=type(e).__name__,reason=str(e)));raise
if __name__=="__main__":main()
