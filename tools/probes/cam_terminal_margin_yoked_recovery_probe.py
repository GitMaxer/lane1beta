"""Actual yoke of strict vs expanded retrieval after certified W correction.

Reacquire TRAIN bank natively, apply one certified guarded W write, then
measure same-anchor held first/second source states and free outputs.
"""
import argparse,json
from pathlib import Path
from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,apply_terminal_margin
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_source_pair_credit_probe import observe
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_eligible_bucket import eligible_bucket_trial
from ziwago.research.cam_source_availability import AvailabilityPolicy,source_availability_trial
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256()
    manifest=training_manifest(pairs,MODULES,1,MODE)
    policy=AvailabilityPolicy("epistemic_simplex",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["terminal-margin-native",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone()
        fit=collect_split(c,index,keys,TRAIN_KEYS,end,policy)
        bank,admission=fit_bank(c,fit)
        assert bank is not None
        X,Y,T,selected,protected=bank
        update=apply_terminal_margin(c,policy=TerminalMarginPolicy(),X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
        assert update["actual_projector_atomic_writes"]==1
        W1=c.spiking_language_loop.w_projector.detach().clone()
        anchor=_identity(c)
        results=[]
        for j in HELD_KEYS:
            for world,v in (("A",5),("B",15),("unknown",35),("conflict",25)):
                key=keys[j];prompt=f"cuefam{j} corge"
                res=index.ledger.query(key,valid_at=v,known_at=end)
                expected=res.value if res.status=="known" else None
                case=GenerationCase(f"yoked-{j}-{world}",f"key-{j}",prompt,(expected or "halt",))
                def stage(mode,n):
                    stage_anchor=_identity(c);q=c.compute_stimulus_vec64(c.encode_text(prompt))
                    with eligible_bucket_trial(index,key,valid_at=v,known_at=end,mode=mode,disposable=True) as (decision,receipts,exp),source_availability_trial(c,policy,disposable=True,observe_states=True) as cues:
                        warm=[]
                        for _ in range(n):
                            t=int(c.chemistry.tick);theta=c.life.hippo.theta;before=theta._token_index
                            out=c.life.tick(c,q.clone(),hippocampal_learning_override=False,token_event=True)
                            assert int(c.chemistry.tick)==t+1 and theta._token_index==before+1 and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==t+1
                            warm.append(dict(tick=t+1,q_sha=data_sha256(q),token_index=theta._token_index,ids=list(c.life._last_hippo.recalled_episode_ids)))
                        prep=_identity(c)
                        with observe(c) as observed:
                            free=run_native_generation_probe(c,[case],max_tokens=3,max_physical_ticks=256,max_seconds=60,detailed_delivery=True,release_adaptation=True,query_preparation_mode=MODE)["rows"][0]
                        assert _identity(c)==prep and len(observed)==len(cues)==len(free["raw_decisions"])
                        for o,r,cu in zip(observed,free["raw_decisions"],cues,strict=True):
                            assert o["eventful"] is r["eventful"] and o["logits_sha256"]==r["raw_logits_sha256"] and o["sources"]==cu["source_ids"]
                            assert set(o["sources"])<=set(decision["allowed_ids"])
                    return dict(mode=mode,anchor_before=stage_anchor,anchor_after=prep,warm=warm,cues=cues,decision=decision,receipts=receipts,expansions=exp,free=free,observed=observed)
                second={}
                with c.evaluation_context(strict_content=True):
                    first=stage("native",4);after_first=_identity(c)
                    assert after_first==first["anchor_after"]
                    if not first["cues"][0]["supported"]:
                        for mode in ("native","expand"):
                            with c.evaluation_context(strict_content=True):
                                second[mode]=stage(mode,8)
                            assert _identity(c)==after_first
                            second[mode]["outer_after_first"]=after_first
                        a,b=second["native"],second["expand"]
                        assert a["anchor_before"]==b["anchor_before"], (a["anchor_before"],b["anchor_before"],after_first)
                        assert a["outer_after_first"]==b["outer_after_first"]==after_first
                        assert [(r["tick"],r["q_sha"],r["token_index"]) for r in a["warm"]]==[(r["tick"],r["q_sha"],r["token_index"]) for r in b["warm"]]
                        assert a["warm"][0]["tick"]==first["warm"][-1]["tick"]+1
                assert _identity(c)==anchor
                results.append(dict(key=j,world=world,expected=expected,first=first,second=second))
        return dict(seed=seed,source_sha256=source,geometry=[4,256,2],train_ticks=end,record_count=len(index.bindings),anchor=anchor,rows=results,initial_restored=True,fit=fit,admission=admission,selected=selected,protected=protected,update=update,start_projector=W0.tolist(),projector=W1.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=c.encode_text("next")[0],train_keys=TRAIN_KEYS)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1153]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=3 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_GUARDED_YOKED_SECOND_RECOVERY",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
    for f in rows:print(f["seed"],[(r["key"],r["world"],r["first"]["cues"][0]["state"],{m:x["cues"][0]["state"] for m,x in r["second"].items()}) for r in f["rows"]],flush=True)
if __name__=="__main__":main()
