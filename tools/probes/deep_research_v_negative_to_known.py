#!/usr/bin/env python3
"""Actual native missing-pair becomes known: original negative source retraction."""
from __future__ import annotations
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_pair_binding import source,para
from tools.probes.deep_research_v_matched_pair_gate_teacher import PairGate
from tools.probes.deep_research_v_context_native_veto import observe
from tools.probes.deep_research_v_context_eos_physical_recovery import pacing,actual_recovery_free
from ziwago.research.native_continual import SequenceCase,TrainingCapture,feature_coordinates
from ziwago.research.active_coverage import capture_with_cost
from ziwago.research.on_policy_rehearsal import observe_features
from ziwago.research.weighted_native_projector import fit_weighted
from ziwago.research.native_source_gate import parse_source_key
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_archive import pack,restore
from ziwago.research.weighted_teacher_history import WeightedTeacherHistory,WeightedTeacherHistoryReader
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_acceptance_contracts import require_vote_ancestry_contract
FAMILIES=((("station","theater","studio"),("badge","card","tag")),(("garden","office","museum"),("box","label","ticket")))
SEEDS=(4613,4619)
VALUES=("red","blue","green","black","white","gold")
@torch.no_grad()
def run(path,f,rule,policy):
    seed=SEEDS[f];contexts,objects=FAMILIES[f]
    allfacts=[(contexts[i],objects[j],VALUES[2*i+k]) for i in range(3) for k,j in enumerate((i,(i+1)%3))]
    old=allfacts[:3]+[allfacts[4]];new=[allfacts[3],allfacts[5]];gate=PairGate(policy);extra=1;mode="native"
    future=[source(c,o) for c,o,_ in new]
    permanent=[source("clinic",o) for o in objects]+[f"Tell me the code for the {o}." for o in objects]+[source(c,o) for c,o in zip(contexts,("helmet","wallet","glove"),strict=True)]
    with tempfile.TemporaryDirectory(prefix="lane-negative-revision-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            require_vote_ancestry_contract(core)
            core.episodic_token_evidence_enabled=True;scope=data_sha256(core.export_runtime_state());docs={};eos=core.eos_token_id;loop=core.spiking_language_loop;vocab=tuple(loop.token_ids)
            def train(facts,wave):
                pairs=[]
                for c,o,v in facts:
                    p=source(c,o);q=core.encode_text(p);y=core.encode_text(v)
                    if len(y)!=1 or y[0] in q:raise RuntimeError("answer leak")
                    pairs.append(TokenizedDialogPair("native-negative-to-known",q,y))
                t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-t
                core.life.hippo.theta.configure("token",3.);docs.clear();h=core.life.hippo.episodic
                for ep in h.episodes:
                    pl=ep[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                    if eid not in h.vsa_dht.episodes_vsa:raise RuntimeError("native source mismatch")
                    docs[eid]=q
                return dict(ticks=ticks,episodes=len(docs),updates=stat["spiking_token_updates"])
            def ctx(p):
                return observe(core,"adaptive",rule,[],[],docs,core.encode_text(p),gate,set())
            def positive(facts,wave,prefix):
                out={};cost=0
                for j,(c,o,v) in enumerate(facts):
                    p=source(c,o);case=SequenceCase(f"{seed}:{wave}:{prefix}:{j}",f"{seed}:{p}",p,"old_train" if wave==1 else "new_train",tuple(core.encode_text(v))+(eos,));obs=[]
                    before=data_sha256(core.export_runtime_state())
                    with core.evaluation_context():
                        with ctx(p):
                            with pacing(core,extra,obs):cap,r=capture_with_cost(core,case,query_preparation_mode=mode)
                    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual positive outer gate rollback")
                    cost+=r["physical_acquisition_ticks"]
                    if len(cap.features):w=torch.ones(len(cap.features),dtype=torch.float64);out[p]=(cap,w,receipt(cap,w))
                return out,cost
            def negative(prompts,wave,prefix):
                out={};cost=0
                for j,p in enumerate(prompts):
                    key=f"{seed}:{wave}:{prefix}:{j}";case=SequenceCase(key,key,p,"old_train" if wave==1 else "new_train",tuple(core.encode_text("red"))+(eos,));before=data_sha256(core.export_runtime_state())
                    with core.evaluation_context():
                        with ctx(p):
                            bound_before=data_sha256(core.export_runtime_state())
                            with observe_features(core) as observed:r,_=actual_recovery_free(core,(case,),extra,mode=mode,max_tokens=1)
                    if len(observed)!=1 or data_sha256(core.export_runtime_state())!=before:raise RuntimeError(f"actual negative outer rollback/features count={len(observed)}")
                    cost+=r["physical_ticks"];z=observed[0]
                    if z["eventful"]:
                        cap=TrainingCapture(key,key,case.split,data_sha256((p,before,bound_before,r["rows"][0]["observed_receipt_sha256"])),vocab,feature_coordinates(loop),z["feature"][None].clone(),torch.tensor([eos]),1,r["physical_ticks"],0);w=torch.ones(1,dtype=torch.float64);out[p]=(cap,w,receipt(cap,w))
                return out,cost
            def evaluate(arm,folded,wave):
                stock=loop.w_projector.detach().clone();loop.w_projector.copy_(folded.materialize());rr=[]
                known=old if wave==1 else allfacts
                tests=[]
                for j,(c,o,v) in enumerate(allfacts):
                    kind="old" if (c,o,v) in old else "future" if wave==1 else "new"
                    expected=tuple(core.encode_text(v))+(eos,)
                    for k,p in (("exact",source(c,o)),("para",para(c,o))):tests.append((kind,k,SequenceCase(f"{seed}:{wave}:{arm}:{j}:{k}",f"{seed}:{j}",p,"old_holdout",expected)))
                for j,c in enumerate(contexts):
                    o=next(z for z in objects if not any(a==c and b==z for a,b,_ in allfacts))
                    for kind,p in (("missing",source(c,o)),("wrong_context",source("airport",objects[j])),("object_only",f"What is the code for the {objects[j]}?")):
                        tests.append((kind,"novel",SequenceCase(f"{seed}:{wave}:{arm}:{j}:{kind}",f"{seed}:{j}",p,"old_holdout",tuple(core.encode_text("red"))+(eos,))))
                try:
                    for kind,surface,c in tests:
                        before=data_sha256(core.export_runtime_state())
                        with core.evaluation_context():
                            with ctx(c.prompt):r,_=actual_recovery_free(core,(c,),extra,mode=mode)
                        if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual gated evaluation outer rollback")
                        rr.append(dict(kind=kind,surface=surface,raw=r["rows"][0]))
                finally:loop.w_projector.copy_(stock)
                groups={}
                for kind in sorted(set(z["kind"] for z in rr)):
                    z=[r["raw"] for r in rr if r["kind"]==kind];known=kind in ("old","new")
                    groups[kind]=dict(n=len(z),exact=sum(r["completed_exact"] for r in z) if known else None,immediate_eos=sum(r["immediate_eos"] for r in z),eventless=sum(bool(r.get("eventless_decisions")) for r in z),physical_ticks=sum(r["physical_ticks"] for r in z))
                return dict(arm=arm,groups=groups,raw=rr)
            t1=train(old,1);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);pos1,pc1=positive(old,1,"pos");neg1,nc1=negative(permanent+future,1,"neg")
            if not all(p in neg1 for p in future):raise RuntimeError("actual future negative receipts missing")
            coords=feature_coordinates(loop)
            for c,w,digest in tuple(pos1.values())+tuple(neg1.values()):
                if c.vocabulary!=vocab or c.coordinates_sha256!=coords or receipt(c,w)!=digest:
                    raise RuntimeError(f"source binding mismatch: {c.case_id}, vocab={c.vocabulary==vocab}, coords={c.coordinates_sha256==coords}, receipt={receipt(c,w)==digest}")
            base=WeightedTeacherLedger(vocab,coords,loop.d_features,ridge=.01)
            fold=base.revise(add=tuple(pos1.values())+tuple(neg1.values()),expected_sha256=base.sha256());hist=WeightedTeacherHistory(owner_scope_sha256=scope);hist.append(base);blob=pack(base);sha=hashlib.sha256(blob).hexdigest()
            before=evaluate("initial",fold,1);print(seed,"initial",before["groups"],flush=True)
            t2=train(new,2);pos2,pc2=positive(new,2,"new");refresh_pos,rpc=positive(old,2,"refresh_pos");refresh_neg,rnc=negative(permanent,2,"refresh_neg")
            arms=[]
            for arm in ("append_only","retract_obsolete_negative","matched_refresh"):
                l=restore(blob,vocab,coords,sha);add=list(pos2.values());remove=[]
                if arm!="append_only":remove.extend((neg1[p][0].case_id,neg1[p][2]) for p in future)
                if arm=="matched_refresh":
                    remove.extend((z[0].case_id,z[2]) for z in pos1.values());remove.extend((z[0].case_id,z[2]) for p,z in neg1.items() if p in permanent)
                    add.extend(refresh_pos.values());add.extend(refresh_neg.values())
                out=l.revise(add=tuple(add),retract=tuple(remove),expected_sha256=l.sha256())
                active=l.active;ref=fit_weighted(torch.cat([v[1] for v in active.values()]),torch.cat([v[2] for v in active.values()]),vocab,ridge=.01,weights=torch.cat([v[3] for v in active.values()]))
                if not torch.equal(ref,out.materialize()):raise RuntimeError("exact revised teacher reconstruction")
                if arm=="retract_obsolete_negative":
                    hist.append(l);hb=hist.pack();rd=WeightedTeacherHistoryReader(hb,vocab,coords,hashlib.sha256(hb).hexdigest(),expected_owner_scope_sha256=scope)
                    if rd.restore(1).sha256()!=l.sha256():raise RuntimeError("scoped history restore")
                z=evaluate(arm,out,2);z.update(rows=l.report(),retracted=len(remove));arms.append(z);print(seed,arm,z["groups"],flush=True)
            return dict(seed=seed,contexts=contexts,scope=scope,old_train=t1,new_train=t2,teacher_ticks=dict(old=pc1,negative=nc1,new=pc2,refresh_positive=rpc,refresh_negative=rnc),obsolete_negative_receipts=len(future),initial=before,arms=arms,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets)
    rule=tuple(json.loads((ROOT/"reports/research/context_address_adaptive_v285/summary.json").read_text())["rule"]);policy=tuple(json.loads((ROOT/"reports/research/context_pair_binding_v296/summary.json").read_text())["policy"])
    r=run(a.assets,a.family,rule,policy);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    r["initial"].pop("raw")
    for a in r["arms"]:a.pop("raw")
    (d/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(r)
if __name__=="__main__":main()
