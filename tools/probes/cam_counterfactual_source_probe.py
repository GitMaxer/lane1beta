"""Same-query, different valid-world native free-generation diagnostic. No target injection."""
import argparse, copy, json
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from tools.probes.cam_native_phase21 import MODULES, MODE, _build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase, run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import VersionDeclaration, bind_native_versions, resolve_native_eligibility
from ziwago.research.cam_eligible_bucket import eligible_bucket_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity

@contextmanager
def observe(core):
    """Observe actual decoder call, never change query, context, scores or output."""
    name="_language_token_distribution"
    original=getattr(core,name); had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def wrapped(q,prefix,pos,*args,**kwargs):
        theta=core.life.hippo.theta
        before=dict(index=theta._token_index,value=theta.current_theta(),spent=theta._retrieved_in_cycle,allowed=theta.retrieval_allowed(),blocks=core.life.hippo.theta_gate_blocks)
        tokens,logits,out,l5=original(q,prefix,pos,*args,**kwargs)
        after=dict(index=theta._token_index,value=theta.current_theta(),spent=theta._retrieved_in_cycle,allowed=theta.retrieval_allowed(),blocks=core.life.hippo.theta_gate_blocks)
        meta=copy.deepcopy(core._last_pool_c_meta)
        report=copy.deepcopy(core._last_tdr_report or {})
        rows.append(dict(pos=pos,prefix=list(prefix),q_sha=data_sha256(q),
                         theta_before=before,theta_after=after,meta=meta,tdr=report,mesh_context=copy.deepcopy(core._last_mesh_context),logits=logits.detach().cpu().tolist(),
                         vocab=list(tokens),eventful=bool(core.spiking_language_loop.last_spike_nonzero)))
        return tokens,logits,out,l5
    setattr(core,name,wrapped)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)

def fixture(core,seed):
    # Four distinct source presentations per key; common evaluation text never
    # tells the model which world is active. Counterbalance value order by seed.
    keys=[FactKey(f"entity-{i}","response","counterfactual") for i in range(2)]
    values=[("integrate","dendrites"),("apical","signals")]
    pairs=[];decl=[];line=[];specs=[]
    for j,key in enumerate(keys):
        a,b=values[j][::(-1 if (seed+j)%2 else 1)]
        for k,(value,start,end) in enumerate(((a,0,10),(b,10,20),(a,20,30),(b,20,30))):
            prompt=f"cuefam{j} cuefam{k+2} neurons"
            assert core.encode_text(value)!=core.encode_text(b if value==a else a)
            pairs.append(TokenizedDialogPair("cam_xcii_version_sources",core.encode_text(prompt),core.encode_text(value),2.5,split="train"))
            decl.append(VersionDeclaration(f"k{j}v{k}",key,value,start,end,"caller-fixture"))
            line.append((f"fact-{j}",k));specs.append(dict(key=j,value=value,start=start,end=end,prompt=prompt))
    return keys,pairs,tuple(decl),tuple(line),specs

def run(seed):
    c,*_=_build_forks(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["counterfactual",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick);records=[dict(episode_id=b.episode_id,record_id=b.record.record_id,value=b.record.value,acquired=b.record.acquired_at) for b in index.bindings]
        results=[]
        for j,key in enumerate(keys):
            prompt=f"cuefam{j} neurons"
            assert all(tuple(c.encode_text(prompt))!=tuple(x.stimulus_ids) for x in pairs)
            for world,v,k in (("A",5,end),("B",15,end),("conflict",25,end),("unknown",35,end),("future",5,0)):
                resolution=index.ledger.query(key,valid_at=v,known_at=k)
                expected=resolution.value if resolution.status=="known" else None
                case=GenerationCase(f"{j}-{world}",f"key-{j}",prompt,(expected or "quux",))
                decision=resolve_native_eligibility(index,key,valid_at=v,known_at=k)
                for regime in ("immediate","cue_hold4","cue_events4"):
                    arms={}
                    for arm in ("unscoped","native","expand"):
                        with c.evaluation_context(strict_content=True):
                            context=nullcontext((None,[],[])) if arm=="unscoped" else eligible_bucket_trial(index,key,valid_at=v,known_at=k,mode=arm,disposable=True)
                            with context as (d,rec,exp):
                                warm=[]
                                # Actual repeated presentation of the identical query.
                                # Same physical stimulus/exposure for the hold vs event arm.
                                # The token flag represents four declared presentations,
                                # not four hidden answer tokens or synthetic elapsed ticks.
                                if regime!="immediate":
                                    q=c.compute_stimulus_vec64(c.encode_text(prompt))
                                    for _ in range(4):
                                        pre=int(c.chemistry.tick)
                                        theta=c.life.hippo.theta
                                        before=theta._token_index
                                        result=c.life.tick(c,q.clone(),hippocampal_learning_override=False,token_event=regime=="cue_events4")
                                        h=c.life._last_hippo
                                        assert int(c.chemistry.tick)==pre+1 and len(result.zone_event_frames)==1 and result.zone_event_frames[0].tick_id==pre+1
                                        assert theta._token_index==before+int(regime=="cue_events4")
                                        warm.append(dict(tick=pre+1,q_sha=data_sha256(q),token_event=regime=="cue_events4",theta_before=before,theta_after=theta._token_index,theta=dict(h.theta),recalled_ids=list(h.recalled_episode_ids)))
                                before_generate=_identity(c)
                                with observe(c) as observed:
                                    r=run_native_generation_probe(c,[case],max_tokens=3,max_physical_ticks=256,max_seconds=60,detailed_delivery=True,release_adaptation=True,query_preparation_mode=MODE)
                                assert _identity(c)==before_generate
                        assert _identity(c)==anchor
                        row=r["rows"][0]
                        assert len(observed)==len(row["raw_decisions"])
                        for o,x in zip(observed,row["raw_decisions"],strict=True):
                            assert o["eventful"] is x["eventful"] and o["q_sha"]==x["query_sha256"]
                            assert o["vocab"][max(range(len(o["logits"])),key=o["logits"].__getitem__)]==x["argmax"]
                        arms[arm]=dict(decision=d,receipts=rec,expansions=exp,warm=warm,observed=observed,free=row)
                    results.append(dict(regime=regime,key=j,world=world,valid_at=v,known_at=k,prompt=prompt,expected=expected,decision=decision,arms=arms))
        assert _identity(c)==anchor
        print(seed,len(chrono),end,[(regime,arm,sum(x["arms"][arm]["free"]["completed_correct"] for x in results if x["regime"]==regime and x["expected"] is not None),sum(x["arms"][arm]["observed"][0]["eventful"] for x in results if x["regime"]==regime),sum(len(x["arms"][arm]["expansions"]) for x in results if x["regime"]==regime)) for regime in ("immediate","cue_hold4","cue_events4") for arm in ("unscoped","native","expand")],flush=True)
        return dict(seed=seed,source_sha256=source,anchor=anchor,train_ticks=end,records=records,specs=specs,chronology=chrono,results=results,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[971,977,983]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error("Require unused output, distinct bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_COUNTERFACTUAL_SOURCE_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
