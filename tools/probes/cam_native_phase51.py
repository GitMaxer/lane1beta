"""Actual integrated entropy-based expert budget on matched native language training."""
import argparse,json,random,copy
from pathlib import Path
import torch
from tools.probes.cam_native_phase9 import _build_forks,curriculum,_wave,_same_exposure,POLICIES,inventory,evaluate
from ziwago.research.cam_route_budget import route_budget_trial,calibrate_route_budget
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def build_route_fixture(seed):
    # Use the native 3-expert geometry and legal 2/3 route lock contract.
    # Never introduce an illegal single expert route into physical dwell.
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    c,old,*_=_build_forks(seed)
    cfg=copy.deepcopy(c.life.cfg)
    from ziwago.organism.physiology import OrganismPhysiology
    from ziwago.cortex.son_reflection import SONReflectiveColumn
    assert int(c.chemistry.tick)==0
    c.chemistry=OrganismPhysiology(3,cfg=copy.deepcopy(c.chemistry.physiology_cfg))
    c.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=seed)
    c.moe_cortex=SparselyGatedCorticalMoE(3,128,64,top_k_active=3,seed=seed)
    c.spiking_language_loop=CoincidenceLanguageLoop(c.moe_cortex,seed=seed+1)
    c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw))
    c.enable_integrated_organism(cfg)
    c._neuromod_reference=c._raw_neuromod_gains()
    return c,old

def run(seed):
    c,old=build_route_fixture(seed);wave,new_probe,fresh=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();init=data_sha256(origin)
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True)
        assert _identity(c)==digest
    try:
        # Target-free sensory calibration, disjoint from all language curriculum.
        c.learning_enabled=False;c.life.learning_enabled=False
        calibration_anchor=_identity(c);rng=torch.Generator().manual_seed(seed+50001)
        vectors=[torch.randn(c.moe_cortex.n_in,generator=rng)*.1 for _ in range(24)]
        with route_budget_trial(c,mode="observe",anchor_sha256=calibration_anchor,source_sha256=source,disposable=True,max_steps=32) as cal:
            for i,v in enumerate(vectors):
                pre=int(c.chemistry.tick)
                forced=[i%c.moe_cortex.n_columns,(i+1)%c.moe_cortex.n_columns] if i%7==0 else None
                o=c.life.tick(c,v,route_lock_ids=forced)
                assert int(c.chemistry.tick)==pre+1 and o.active_expert_ids==cal[-1]["active_ids"]
        policy=calibrate_route_budget(cal,source_sha256=source,n_columns=c.moe_cortex.n_columns)
        restore(origin,init)
        # Common old native learning, no routing scope.
        make,indices=curriculum(c,old,1,"cam_route_budget_old")
        pilot,plan=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(origin,init)
        trained,_=_wave(c,make,indices,1,init,source,policy=POLICIES["native"],contrast=.5,plan=plan);_same_exposure(pilot,trained)
        state=c.export_runtime_state();anchor=data_sha256(state);start_tick=int(c.chemistry.tick);baseline=evaluate(c,{"old":old},("native",))
        # Equal physical exposures under real native teacher dynamics.
        make,indices=curriculum(c,wave[:4],1,"cam_route_budget_new")
        newpilot,newplan=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=0.,pilot=True)
        restore(state,anchor)
        results={};yoked=None
        for mode in ("observe","low","adaptive","yoked"):
            opts=dict(calibration=policy) if mode=="adaptive" else dict(plan=yoked) if mode=="yoked" else {}
            with route_budget_trial(c,mode=mode,anchor_sha256=anchor,source_sha256=source,disposable=True,max_steps=4096,**opts) as rows:
                t,_=_wave(c,make,indices,2,anchor,source,policy=POLICIES["native"],contrast=.5,plan=newplan)
            _same_exposure(newpilot,t)
            assert len(rows)==t["physical_ticks"] and [r["physical_tick"] for r in rows]==list(range(start_tick+1,start_tick+len(rows)+1))
            eligible=[r for r in rows if not r["forced"] and r["native_k"]>=3]
            if mode=="adaptive":
                # Forced locks inherit the preceding actual route. Shuffle
                # only within equal subsequent lock-length strata so total
                # physical expert-ticks, not merely unconstrained counts, match.
                planned=[r["chosen_k"] for r in eligible];groups={}
                for j,r in enumerate(eligible):
                    i=r["ordinal"]+1
                    while i<len(rows) and rows[i]["forced"]:
                        assert set(rows[i]["active_ids"])==set(r["active_ids"])
                        i+=1
                    groups.setdefault(i-r["ordinal"]-1,[]).append(j)
                rng=random.Random(seed+7041)
                for js in groups.values():
                    values=[planned[j] for j in js];rng.shuffle(values)
                    for j,k in zip(js,values,strict=True):planned[j]=k
                yoked=tuple(planned)
            if mode=="yoked":
                assert sorted(r["chosen_k"] for r in eligible)==sorted(yoked)
                assert [r["forced"] for r in rows]==[r["forced"] for r in results["adaptive"]["routing"]]
                assert sum(r["actual_experts"] for r in rows)==sum(r["actual_experts"] for r in results["adaptive"]["routing"])
            # Default native evaluator after training, tests transfer rather
            # than changes to inference decode.
            evaluated=evaluate(c,{"old":old,"new_train_probe":new_probe[:2],"fresh":fresh},("native",))
            results[mode]=dict(training=t,routing=rows,evaluation=evaluated)
            print(seed,mode,len(rows),len(eligible),sum(r["actual_experts"] for r in rows),
                  [(k,v["conditional"]["correct_positions"],v["free"]["both_correct"]) for k,v in evaluated["results"]["native"].items()],flush=True)
            restore(state,anchor)
        return dict(seed=seed,source_sha256=source,calibration=cal,calibration_inputs_sha256=data_sha256(vectors),
            policy=policy.__dict__,old_training=trained,old_baseline=baseline,new_pilot=newpilot,yoked_plan=yoked,arms=results,initial_restored=True)
    finally:restore(origin,init)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[197,199,211]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Unique bounded seeds and unused output")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_ROUTING_BUDGET_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
