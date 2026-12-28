#!/usr/bin/env python3
"""Actual native A→B→A correction, fixed budget source drift refresh."""
from __future__ import annotations
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import FAMILIES,VALUES,SEEDS,source,paraphrase
from ziwago.research.native_continual import SequenceCase,feature_coordinates,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_archive import pack,restore
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.native_source_gate import parse_source_key
from ziwago.research.teacher_refresh_policy import TeacherRefreshPolicy,select_budget
from ziwago.app.data import TokenizedDialogPair
FAMILIES=FAMILIES+(("station",("clock","sign","gate","seat","rail","map","bell","lamp")),)
SEEDS=SEEDS+(4531,)
@torch.no_grad()
def run(path,f):
    seed=SEEDS[f];context,objects=FAMILIES[f];original=list(zip(objects[:4],VALUES[:4]));correction=list(zip(objects[:2],VALUES[4:6]));policy=TeacherRefreshPolicy(.25)
    with tempfile.TemporaryDirectory(prefix="lane-three-revision-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True
            def ep_inventory():
                return [dict(source=list(parse_source_key(e[5])),targets=list(e[5]["target_ids"]),episode=e[5]["dht_episode_id"]) for e in core.life.hippo.episodic.episodes if "key" in e[5]]
            def acquire(facts,wave,train):
                pairs=[];items=[]
                for j,(o,v) in enumerate(facts):
                    p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                    if len(y)!=1 or y[0] in q:raise RuntimeError("target in query")
                    pairs.append(TokenizedDialogPair("native-three-revision",q,y))
                    items.append((o,SequenceCase(f"{seed}:wave{wave}:{'learn' if train else 'refresh'}:{j}",f"{seed}:{o}",p,"old_train" if wave==1 else "new_train",tuple(y)+(core.eos_token_id,))))
                start=core.chemistry.tick
                stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]) if train else {"spiking_token_updates":0}
                ticks=core.chemistry.tick-start;core.life.hippo.theta.configure("token",3.);caps={};rec=[]
                for o,c in items:
                    cap,r=capture_teacher_positions(core,c);rec.append(r)
                    if not len(cap.features):raise RuntimeError("missing actual teacher")
                    w=torch.where(cap.targets==core.eos_token_id,.25,1.).double();caps[o]=(cap,w,receipt(cap,w))
                return caps,dict(train_ticks=ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),updates=stat["spiking_token_updates"])
            def evaluate(arm,facts,folded,wave):
                loop=core.spiking_language_loop;old=loop.w_projector.detach().clone();loop.w_projector.copy_(folded.materialize());cases=[]
                for j,(o,v) in enumerate(facts):
                    target=tuple(core.encode_text(v))+(core.eos_token_id,)
                    for k,p in (("exact",source(context,o)),("para",paraphrase(context,o))):
                        cases.append(SequenceCase(f"{seed}:{wave}:{arm}:{j}:{k}",f"{seed}:{wave}:{arm}:{j}:{k}",p,"old_holdout",target))
                try:report=score_closed_loop(core,tuple(cases),max_tokens=3)
                finally:loop.w_projector.copy_(old)
                groups={}
                for j,row in enumerate(report["rows"]):
                    k=j//2;kind="changed" if k<2 else "retained";z=groups.setdefault(kind,{"n":0,"exact":0,"first":0,"stale_target":0})
                    stale=(correction if wave==3 else original)[k][1] if k<2 else None
                    z["n"]+=1;z["exact"]+=int(row["completed_exact"]);z["first"]+=int(row["first_correct"])
                    if stale is not None and wave>1:z["stale_target"]+=int(tuple(row["decision_ids"])==tuple(core.encode_text(stale))+(core.eos_token_id,) and row["learned_eos"])
                return dict(arm=arm,groups=groups,ticks=report["physical_ticks"],raw=report)
            initial,cost=acquire(original,1,True);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);coords=feature_coordinates(loop)
            ledgers={};active={};history={};stages=[]
            for arm in ("history","conflict_only","refresh_all","budget"):
                l=WeightedTeacherLedger(vocab,coords,loop.d_features,ridge=.01);l.revise(add=tuple(initial.values()),expected_sha256=l.sha256());ledgers[arm]=l;active[arm]=dict(initial);history[arm]=list(initial.values())
            stages.append(dict(wave=1,cost=cost,native_episodes=ep_inventory(),arms=[evaluate("initial",original,ledgers["history"].solve(),1)]))
            for wave,changed in ((2,correction),(3,original[:2])):
                new,cost=acquire(changed,wave,True);episodes=ep_inventory();fresh,refresh_cost=acquire(original[2:],wave,False)
                if refresh_cost["train_ticks"] or episodes!=ep_inventory():raise RuntimeError("refresh changed native store")
                current=changed+original[2:];armrows=[];drifts={}
                for arm,l in ledgers.items():
                    blob=pack(l);l=restore(blob,vocab,coords,hashlib.sha256(blob).hexdigest());ledgers[arm]=l
                    add=list(new.values());remove=[]
                    if arm!="history":
                        for o,r in new.items():old=active[arm][o];remove.append((old[0].case_id,old[2]));active[arm][o]=r
                        assessments={o:policy.assess(active[arm][o][0],r[0],expected_targets=tuple(core.encode_text(dict(original)[o]))+(core.eos_token_id,)) for o,r in fresh.items()}
                        chosen=select_budget(assessments,1) if arm=="budget" else ()
                        for o,r in fresh.items():
                            old=active[arm][o];d=assessments[o];drifts[f"{arm}:{o}"]=d|{"budget_selected":o in chosen}
                            if arm=="refresh_all" or arm=="budget" and o in chosen:
                                remove.append((old[0].case_id,old[2]));add.append(r);active[arm][o]=r
                    else:history[arm].extend(add)
                    folded=l.revise(add=tuple(add),retract=tuple(remove),expected_sha256=l.sha256())
                    keep=history[arm] if arm=="history" else list(active[arm].values())
                    # Canonical active insertion order for same independent dense fit.
                    by={a.case_id:(a,w,d) for a,w,d in keep};keep=[by[i] for i in l.active]
                    ref=fit_weighted(torch.cat([a.features for a,w,d in keep]),torch.cat([a.targets for a,w,d in keep]),vocab,ridge=.01,weights=torch.cat([w for a,w,d in keep]))
                    if not torch.equal(ref,folded.materialize()):raise RuntimeError("exact revised teacher reconstruction")
                    rep=evaluate(arm,current,folded,wave);rep.update(archive_bytes=len(pack(l)),row_state=l.report(),retracted=len(remove));armrows.append(rep)
                conflicts=[]
                for (o,oldv),(_,newv) in zip(original[:2],correction,strict=True):
                    src=core.encode_text(source(context,o));a=core.encode_text(oldv)+[core.eos_token_id];b=core.encode_text(newv)+[core.eos_token_id]
                    aa=[r["episode"] for r in episodes if r["source"]==src and r["targets"]==a];bb=[r["episode"] for r in episodes if r["source"]==src and r["targets"]==b]
                    if not aa or not bb or set(aa)&set(bb):raise RuntimeError("native conflict history missing")
                    conflicts.append(dict(source=src,original=aa,correction=bb))
                stages.append(dict(wave=wave,cost=cost,refresh_cost=refresh_cost,drift=drifts,native_episodes=episodes,conflicts=conflicts,arms=armrows))
                print(seed,wave,[(r["arm"],r["groups"]) for r in armrows],flush=True)
            return dict(seed=seed,family=context,cutoff=policy.relative_cutoff,refresh_budget=1,stages=stages,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);r=run(a.assets,a.family);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    for s in r["stages"]:
        for arm in s["arms"]:arm.pop("raw")
    (d/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(r)
if __name__=="__main__":main()
