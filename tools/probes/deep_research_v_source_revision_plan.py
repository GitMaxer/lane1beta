#!/usr/bin/env python3
"""Actual native missing context pair source inventory drives exact revision plan."""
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
from ziwago.research.source_revision_plan import observe_native_inventory,bind_observed_row,plan
from ziwago.research.anchored_folded_revision import anchored_revision,soft_anchored_revision
from ziwago.research.interference_anchor_selection import folded_source_drift,folded_source_loss_increase
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_acceptance_contracts import require_vote_ancestry_contract
FAMILIES=((("gallery","depot","workshop"),("badge","card","tag")),(("clinic","airport","bank"),("box","label","ticket")),(("market","station","library"),("stamp","card","tag")),(("office","garage","school"),("badge","label","card")))
VALUES=("red","blue","green","black")
@torch.no_grad()
def run(path,f,rule,policy,anchor=False,soft=False,budget=False,loss_budget=False,cheap_budget=False,budget_refit=False):
    seed=(4943,4949,5297,5303)[f];contexts,objects=FAMILIES[f];c,o=contexts,objects
    facts=[(c[0],o[0],VALUES[0]),(c[0],o[1],VALUES[1]),(c[1],o[0],VALUES[2]),(c[1],o[1],VALUES[3])]
    old=facts[:3];new=facts[3:];missing=source(*new[0][:2]);permanent=source(c[2],o[1]);gate=PairGate(policy);extra=1;mode="native"
    with tempfile.TemporaryDirectory(prefix="lane-source-revision-plan-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            require_vote_ancestry_contract(core)
            core.episodic_token_evidence_enabled=True;scope=data_sha256((seed,data_sha256(core.export_runtime_state())));docs={};eos=core.eos_token_id
            def train(facts,wave):
                pairs=[]
                for c,o,v in facts:
                    p=source(c,o);q=core.encode_text(p);y=core.encode_text(v)
                    if len(y)!=1 or y[0] in q:raise RuntimeError("answer leak")
                    pairs.append(TokenizedDialogPair("native-source-plan",q,y))
                t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-t
                core.life.hippo.theta.configure("token",3.);docs.clear();h=core.life.hippo.episodic
                for ep in h.episodes:
                    pl=ep[5];q=parse_source_key(pl);eid=pl["dht_episode_id"]
                    if eid not in h.vsa_dht.episodes_vsa:raise RuntimeError("native source mismatch")
                    docs[eid]=q
                return dict(ticks=ticks,episodes=len(docs),updates=stat["spiking_token_updates"])
            def ctx(p):return observe(core,"adaptive",rule,[],[],docs,core.encode_text(p),gate,set())
            def positive(facts,wave,inventory):
                out=[];cost=0
                for j,(c,o,v) in enumerate(facts):
                    p=source(c,o);case=SequenceCase(f"{seed}:{wave}:pos:{j}",f"{seed}:{p}",p,"old_train" if wave==1 else "new_train",tuple(core.encode_text(v))+(eos,));obs=[];before=data_sha256(core.export_runtime_state())
                    with core.evaluation_context():
                        with ctx(p):
                            with pacing(core,extra,obs):cap,r=capture_with_cost(core,case,query_preparation_mode=mode)
                    if data_sha256(core.export_runtime_state())!=before or not len(cap.features):raise RuntimeError("actual positive capture rollback")
                    cost+=r["physical_acquisition_ticks"];w=torch.ones(len(cap.features),dtype=torch.float64);b=bind_observed_row(inventory,tuple(core.encode_text(p)),cap,w);out.append((b,b.digest(),cap,w))
                return out,cost
            def negative(prompts,inventory,prefix="neg"):
                out=[];cost=0
                for j,p in enumerate(prompts):
                    key=f"{seed}:{prefix}:{j}";case=SequenceCase(key,key,p,"old_train",tuple(core.encode_text("red"))+(eos,));before=data_sha256(core.export_runtime_state())
                    with core.evaluation_context():
                        with ctx(p):
                            anchor=data_sha256(core.export_runtime_state())
                            with observe_features(core) as observed:r,_=actual_recovery_free(core,(case,),extra,mode=mode,max_tokens=1)
                    if len(observed)!=1 or data_sha256(core.export_runtime_state())!=before or not observed[0]["eventful"]:raise RuntimeError("actual negative feature unavailable")
                    cost+=r["physical_ticks"];z=observed[0];cap=TrainingCapture(key,key,case.split,data_sha256((p,before,anchor,r["rows"][0]["observed_receipt_sha256"])),vocab,feature_coordinates(loop),z["feature"][None].clone(),torch.tensor([eos]),1,r["physical_ticks"],0);w=torch.ones(1,dtype=torch.float64);b=bind_observed_row(inventory,tuple(core.encode_text(p)),cap,w);out.append((b,b.digest(),cap,w))
                return out,cost
            def evaluate(arm,fold):
                stock=loop.w_projector.detach().clone();loop.w_projector.copy_(fold.materialize());rr=[]
                tests=[("old",para(*x[:2]),tuple(core.encode_text(x[2]))+(eos,)) for x in old]+[("new",source(*new[0][:2]),tuple(core.encode_text(new[0][2]))+(eos,)),("new",para(*new[0][:2]),tuple(core.encode_text(new[0][2]))+(eos,)),("unrelated",permanent,tuple(core.encode_text("red"))+(eos,))]
                try:
                    for j,(kind,p,y) in enumerate(tests):
                        case=SequenceCase(f"{seed}:{arm}:{j}",f"{seed}:{j}",p,"old_holdout",y);before=data_sha256(core.export_runtime_state())
                        with core.evaluation_context():
                            with ctx(p):r,_=actual_recovery_free(core,(case,),extra,mode=mode,max_tokens=2)
                        if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual free rollback")
                        rr.append(dict(kind=kind,raw=r["rows"][0]))
                finally:loop.w_projector.copy_(stock)
                groups={}
                for kind in sorted(set(r["kind"] for r in rr)):
                    z=[r["raw"] for r in rr if r["kind"]==kind];groups[kind]=dict(n=len(z),exact=sum(r["completed_exact"] for r in z) if kind!="unrelated" else None,immediate_eos=sum(r["immediate_eos"] for r in z),eventless=sum(bool(r.get("eventless_decisions")) for r in z))
                return dict(arm=arm,groups=groups,raw=rr)
            t1=train(old,1);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);coords=feature_coordinates(loop);a=observe_native_inventory(core,scope,1)
            p1,pcost=positive(old,1,a);n1,ncost=negative((missing,permanent),a)
            l=WeightedTeacherLedger(vocab,coords,loop.d_features);add=lambda rows:tuple((z[2],z[3],z[0].teacher_receipt) for z in rows)
            initial_fold=l.revise(add=add(p1+n1),expected_sha256=l.sha256());base=pack(l);base_sha=hashlib.sha256(base).hexdigest()
            t2=train(new,2);b=observe_native_inventory(core,scope,2);p2,npcost=positive(new,2,b)
            kw=dict(scope=scope,expected_original=a.sha256(),expected_current=b.sha256(),negative_bindings=tuple((z[0],z[1]) for z in n1),positive_bindings=tuple(p2),ledger=l,expected_ledger=l.sha256(),eos=eos)
            planned=plan(a,b,**kw)
            expected=tuple((z[0].case_id,z[0].teacher_receipt) for z in n1 if z[0].key==tuple(core.encode_text(missing)))
            if planned["retract"]!=expected:raise RuntimeError("source-only plan differs from independently authored expected conflict")
            try:plan(a,b,**dict(kw,expected_current="0"*64))
            except ValueError:pass
            else:raise RuntimeError("stale plan accepted")
            arms=[]
            for arm,retract in (("append_only",()),("planned_original_retract",planned["retract"])):
                r=restore(base,vocab,coords,base_sha);w=r.revise(add=add(p2),retract=retract,expected_sha256=r.sha256())
                active=r.active;ref=fit_weighted(torch.cat([v[1] for v in active.values()]),torch.cat([v[2] for v in active.values()]),vocab,ridge=.01,weights=torch.cat([v[3] for v in active.values()]))
                if not torch.equal(ref,w.materialize()):raise RuntimeError("exact revised teacher reconstruction")
                arms.append(evaluate(arm,w));print(seed,arm,arms[-1]["groups"],flush=True)
            anchor_report=None;refresh_cost=None;budget_report=None
            if budget:
                # The last actual planned-retraction projector is the provisional
                # candidate. Selection uses ONLY old originally observed source
                # rows, before any current retained-source forward.
                drift=folded_source_drift(initial_fold,w,[z[2].features for z in p1])
                chosen=max(range(len(drift)),key=lambda j:(drift[j],-j));budget_report=dict(original_source_score_drift=drift,chosen_index=chosen,arms={})
                choices=[("first_source_budget",0),("predicted_drift_budget",chosen)]
                if loss_budget:
                    loss=folded_source_loss_increase(initial_fold,w,[(z[2].features,z[2].targets,z[3]) for z in p1])
                    bad=max(range(len(loss)),key=lambda j:(max(0.,loss[j]),-j));budget_report.update(original_source_loss_increase=loss,loss_selected_index=bad)
                    choices.append(("predicted_loss_budget",bad))
                if cheap_budget:
                    # Cheap first-decision actual observations from the current
                    # native owner under provisional candidate; source targets
                    # used only to score the raw first decision.
                    saved=loop.w_projector.detach().clone();loop.w_projector.copy_(w.materialize());screen=[];screen_ticks=0
                    try:
                        for j,(cc,oo,vv) in enumerate(old):
                            pp=source(cc,oo);yy=tuple(core.encode_text(vv))+(eos,);case=SequenceCase(f"{seed}:screen:{j}",f"{seed}:screen:{j}",pp,"old_holdout",yy);before=data_sha256(core.export_runtime_state())
                            with core.evaluation_context():
                                with ctx(pp):
                                    with observe_features(core) as observed:raw,_=actual_recovery_free(core,(case,),extra,mode=mode,max_tokens=1)
                            if data_sha256(core.export_runtime_state())!=before or len(observed)!=1:raise RuntimeError("actual source screen rollback")
                            obs=observed[0];rr=raw["rows"][0];screen_ticks+=raw["physical_ticks"]
                            prior=p1[j][2]
                            if prior.targets[0].item()!=yy[0]:raise RuntimeError("original first teacher feature not content")
                            drift_score=float((obs["feature"]-prior.features[0]).norm()/prior.features[0].norm()) if obs["eventful"] else None
                            screen.append(dict(index=j,old_actual_first_score_correct=bool(rr["first_correct"]),eventful=bool(obs["eventful"]),relative_first_feature_drift=drift_score,physical_ticks=raw["physical_ticks"],observed_receipt_sha256=rr["observed_receipt_sha256"]))
                    finally:loop.w_projector.copy_(saved)
                    selected=max(range(len(screen)),key=lambda j:(not screen[j]["old_actual_first_score_correct"],not screen[j]["eventful"],screen[j]["relative_first_feature_drift"] or 0.,-j))
                    budget_report.update(current_first_source_screen=screen,screen_physical_ticks=screen_ticks,screen_selected_index=selected)
                    choices.append(("actual_first_source_budget",selected))
                for n,(name,j) in enumerate(choices):
                    ps,pc=positive([old[j]],4+n,b);ns,nc=negative((permanent,),b,f"budget_neg_{n}")
                    olds=[p1[j],next(z for z in n1 if z[0].key==tuple(core.encode_text(permanent)))];curr=ps+ns
                    if any(z[0].key!=q[0].key or not torch.equal(z[2].targets,q[2].targets) or z[2].coordinates_sha256!=q[2].coordinates_sha256 or z[2].observed_positions!=q[2].observed_positions or z[2].eventless_positions!=q[2].eventless_positions for z,q in zip(olds,curr,strict=True)):
                        raise RuntimeError("budget retained source identity or position mismatch")
                    ox=torch.cat([z[2].features for z in olds]);cx=torch.cat([z[2].features for z in curr]);nx=torch.cat([z[2].features for z in p2]);ny=torch.cat([z[2].targets for z in p2]);ww=torch.cat([z[3] for z in p2])
                    aw,ar=anchored_revision(initial_fold,ox,cx,nx,ny,weights=ww)
                    budget_report["arms"][name]=dict(selected_index=j,physical_teacher_ticks=pc,physical_negative_ticks=nc,physical_screen_ticks=budget_report.get("screen_physical_ticks",0) if name=="actual_first_source_budget" else 0,anchor_report=ar)
                    arms.append(evaluate(name,aw));print(seed,name,budget_report["arms"][name],arms[-1]["groups"],flush=True)
                    if budget_refit:
                        partial=restore(base,vocab,coords,base_sha)
                        remove=planned["retract"]+tuple((z[0].case_id,z[0].teacher_receipt) for z in olds)
                        pw=partial.revise(add=add(ps+ns+p2),retract=remove,expected_sha256=partial.sha256())
                        active=partial.active;ref=fit_weighted(torch.cat([v[1] for v in active.values()]),torch.cat([v[2] for v in active.values()]),vocab,ridge=.01,weights=torch.cat([v[3] for v in active.values()]))
                        if not torch.equal(ref,pw.materialize()):raise RuntimeError("actual partial-refresh dense parity")
                        arms.append(evaluate(name+"_partial_refit",pw));print(seed,name+"_partial_refit",arms[-1]["groups"],flush=True)
            if anchor:
                retained_pos,rcost=positive(old,3,b);retained_neg,rncost=negative((permanent,),b,"refresh_neg")
                old_retained={z[0].key:z for z in p1+[z for z in n1 if z[0].key==tuple(core.encode_text(permanent))]}
                current_retained={z[0].key:z for z in retained_pos+retained_neg}
                if old_retained.keys()!=current_retained.keys():raise RuntimeError("actual retained source keys mismatch")
                pairs=[(old_retained[k],current_retained[k]) for k in old_retained]
                if any(not torch.equal(z[2].targets,q[2].targets) or z[2].coordinates_sha256!=q[2].coordinates_sha256 or z[2].observed_positions!=q[2].observed_positions or z[2].eventless_positions!=q[2].eventless_positions for z,q in pairs):
                    raise RuntimeError("actual retained source positions mismatch")
                old_rows=torch.cat([z[2].features for z,q in pairs]);cur_rows=torch.cat([q[2].features for z,q in pairs]);new_rows=torch.cat([z[2].features for z in p2]);new_y=torch.cat([z[2].targets for z in p2]);ww=torch.cat([z[3] for z in p2])
                refresh_cost=dict(positive=rcost,negative=rncost)
                rr=restore(base,vocab,coords,base_sha);ret=tuple((z[0].case_id,z[0].teacher_receipt) for z in p1+n1)
                refreshed=rr.revise(add=add(retained_pos+retained_neg+p2),retract=ret,expected_sha256=rr.sha256());arms.append(evaluate("matched_refresh",refreshed))
                try:
                    aw,anchor_report=anchored_revision(initial_fold,old_rows,cur_rows,new_rows,new_y,weights=ww)
                except ValueError as exc:anchor_report=dict(refused=str(exc),execution_permitted=False)
                else:arms.append(evaluate("hard_source_score_anchor",aw))
                if soft:
                    reports={}
                    for mu in (.1,1.):
                        sw,sr=soft_anchored_revision(initial_fold,old_rows,cur_rows,new_rows,new_y,retention_weight=mu)
                        k=f"soft_source_score_{mu:g}";reports[k]=sr;arms.append(evaluate(k,sw))
                    sw,sr=soft_anchored_revision(initial_fold,old_rows,cur_rows,new_rows,new_y,retention_weight=1.,energy_balance=True)
                    reports["soft_source_energy"]=sr;arms.append(evaluate("soft_source_energy",sw));anchor_report["soft_reports"]=reports
                print(seed,"anchor",anchor_report,[(x["arm"],x["groups"]) for x in arms[-2:]],flush=True)
            return dict(seed=seed,scope=scope,contexts=contexts,original_inventory=dict(entries=a.entries,sha256=a.sha256(),owner_sha256=a.owner_sha256),current_inventory=dict(entries=b.entries,sha256=b.sha256(),owner_sha256=b.owner_sha256),original_train=t1,new_train=t2,actual_acquisition_ticks=dict(old_teacher=pcost,negative=ncost,new_teacher=npcost,refresh=refresh_cost),planned=planned,expected_retract=expected,stale_rejected=True,anchor_report=anchor_report,budget_report=budget_report,arms=arms,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);q.add_argument("--anchor",action="store_true");q.add_argument("--soft",action="store_true");q.add_argument("--budget",action="store_true");q.add_argument("--loss-budget",action="store_true");q.add_argument("--cheap-budget",action="store_true");q.add_argument("--budget-refit",action="store_true");a=q.parse_args();torch.set_num_threads(1);check_assets(a.assets)
    rule=tuple(json.loads((ROOT/"reports/research/context_address_adaptive_v285/summary.json").read_text())["rule"]);policy=tuple(json.loads((ROOT/"reports/research/context_pair_binding_v296/summary.json").read_text())["policy"])
    r=run(a.assets,a.family,rule,policy,anchor=a.anchor,soft=a.soft,budget=a.budget,loss_budget=a.loss_budget,cheap_budget=a.cheap_budget,budget_refit=a.budget_refit);a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    for x in r["arms"]:x.pop("raw")
    (a.output_dir/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(r,flush=True)
if __name__=="__main__":main()
