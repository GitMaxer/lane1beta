"""Audit actual full-prefix projected gradient sketch retention."""
import argparse,json,random
from pathlib import Path
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_phase37_audit import reconstruct,counts


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[];live={}
    for r in rows:
        arms={};assert len({a["normalized_old"] for a in r["arms"].values()})==1==len({a["normalized_new"] for a in r["arms"].values()})
        full=r["arms"]["full"];ref_old=full["old_training"]["gate"]["rows"];ref_new=full["new_training"]["gate"]["rows"]
        actual_live={"no_replay":counts(r["ordinary_no_replay"])}
        for name,a in r["arms"].items():
            old=a["old_training"];new=a["new_training"];g=old["gate"]["rows"];cap=old["capture"]
            assert g==ref_old and new["gate"]["rows"]==ref_new
            assert old["physical_ticks"]==r["old_pilot"]["physical_ticks"]
            assert [v["frame_tick_ids"] for v in old["physical_receipts"]]==[v["frame_tick_ids"] for v in r["old_pilot"]["physical_receipts"]]
            by={(x["pair_index"],x["position"]):x for x in g}
            if name=="full":
                assert len(a["historical_bank"])==len(g);retained=g
            else:
                obs=cap["observed_priorities"];assert len(obs)==len(g)==cap["actual_observed_events"]
                rng=random.Random(cap["retention_seed"]);scores={};online=[];steps=0
                W=torch.tensor(old["gate"]["start_projector"],dtype=torch.float32)
                assert data_sha256(W)==old["gate"]["start_projector_sha256"]
                if name=="online_sketch":
                    gen=torch.Generator().manual_seed(cap["retention_seed"]);buckets=torch.randint(16,(W.shape[0],),generator=gen);sign=torch.randint(2,(W.shape[0],),generator=gen).double()*2.-1.
                    T=torch.zeros(16,W.shape[1],dtype=torch.float64);n=0
                for x,y in zip(obs,g,strict=True):
                    slot=(y["pair_index"],y["position"]);assert tuple(x["slot"])==slot
                    assert x["feature_sha256"]==data_sha256(torch.tensor(y["actual_read"],dtype=torch.float32))
                    assert x["target"]==y["target"] and x["tick"]==y["native_tick"] and x["applied_norm"]==y["actual_applied_norm"]
                    assert x["after_projector_sha256"]==y["after_projector_sha256"] and y["actual_projector_write"]
                    if name=="online_gram":
                        read=torch.tensor(y["actual_read"],dtype=torch.float32);err=torch.tensor(y["actual_error"],dtype=torch.float32)
                        W.add_(torch.outer(read,err),alpha=y["gain"])
                        assert data_sha256(W)==y["after_projector_sha256"]
                        candidates=online+[y]
                        if len(online)>=r["budget"]:
                            X=torch.tensor([v["actual_read"] for v in candidates],dtype=torch.float32)
                            z=torch.stack([f@W for f in X]);e=-torch.softmax(z,dim=1);cols=torch.tensor([v["target_col"] for v in candidates]);e[torch.arange(len(X)),cols]+=1.
                            K=(X.double()@X.double().T)*(e.double()@e.double().T);n=len(K)
                            costs=K.sum()/(n*n)-2*K.sum(dim=1)/n+K.diag();ticks=[v["native_tick"] for v in candidates]
                            victim=min(range(n),key=lambda j:(float(costs[j]),ticks[j]));rec=x["union"]
                            cs=[[v["pair_index"],v["position"]] for v in candidates]
                            assert rec["candidate_slots"]==cs and rec["candidate_ticks"]==ticks and rec["gram_sha256"]==data_sha256(K)
                            assert rec["gram_bytes"]==K.numel()*8 and rec["hypothetical_full_gradient_bytes"]==n*W.numel()*4
                            assert rec["union_objectives"]==costs.tolist() and rec["victim_slot"]==cs[victim] and rec["selected_objective"]==float(costs[victim])
                            del candidates[victim];steps+=1
                        else:assert x["union"] is None
                        online=candidates;value=0.
                    elif name=="online_sketch":
                        read=torch.tensor(y["actual_read"],dtype=torch.float32);err=torch.tensor(y["actual_error"],dtype=torch.float32)
                        z=read@W;ce=-torch.softmax(z,dim=0);ce[y["target_col"]]+=1.
                        # The retained sketch deliberately models pure CE from
                        # actual raw native logits, not the fork-augmented error
                        # that the native projector actually applies.
                        assert data_sha256(z)==y["raw_logits_sha256"]
                        W.add_(torch.outer(read,err),alpha=y["gain"]);assert data_sha256(W)==y["after_projector_sha256"]
                        p=torch.zeros(16,dtype=torch.float64);p.index_add_(0,buckets,read.double()*sign);T.add_(torch.outer(p,ce.double()));n+=1
                        assert x["sketch_prefix_sha256"]==data_sha256(T) and x["sketch_count"]==n and x["sketch_feature_sha256"]==data_sha256(p) and x["sketch_error_sha256"]==data_sha256(ce)
                        candidates=online+[(y,p,ce)]
                        if len(online)>=r["budget"]:
                            P=torch.stack([v[1] for v in candidates]);E=torch.stack([v[2].double() for v in candidates])
                            D=P.T@E-(r["budget"]/n)*T
                            costs=(D*D).sum()-2.*((P@D)*E).sum(1)+P.square().sum(1)*E.square().sum(1)
                            direct=[float((D-torch.outer(p0,e0)).square().sum()) for p0,e0 in zip(P,E,strict=True)]
                            assert torch.allclose(costs,torch.tensor(direct,dtype=torch.float64),atol=1e-10,rtol=0.)
                            ticks=[v[0]["native_tick"] for v in candidates];victim=min(range(len(costs)),key=lambda i:(float(costs[i]),ticks[i]))
                            rec=x["union"];cs=[[v[0]["pair_index"],v[0]["position"]] for v in candidates]
                            assert rec["candidate_slots"]==cs and rec["candidate_ticks"]==ticks and rec["full_prefix_count"]==n
                            assert rec["cumulative_sha256"]==data_sha256(T) and rec["union_costs"]==costs.tolist() and rec["victim_slot"]==cs[victim]
                            assert rec["selected_cost"]==float(costs[victim]) and rec["total_sketch_bytes"]==T.numel()*8
                            del candidates[victim];steps+=1
                        else:assert x["union"] is None
                        online=candidates;value=0.
                    else:value=y["actual_applied_norm"] if name=="delta" else float(y["native_tick"]) if name=="recent" else rng.random()
                    assert x["score"]==value;scores[slot]=(value,-y["native_tick"])
                if name=="online_gram":
                    assert data_sha256(W)==old["gate"]["end_projector_sha256"]
                    assert steps==len(g)-r["budget"]
                    winners={(v["pair_index"],v["position"]) for v in online}
                elif name=="online_sketch":
                    assert data_sha256(W)==old["gate"]["end_projector_sha256"] and n==len(g)
                    assert steps==len(g)-r["budget"]
                    winners={(v[0]["pair_index"],v[0]["position"]) for v in online}
                else:winners=set(sorted(scores,key=scores.get,reverse=True)[:r["budget"]])
                retained=[y for y in g if (y["pair_index"],y["position"]) in winners]
                slots=[(y["pair_index"],y["position"]) for y in retained]
                assert cap["retained_slots"]==[list(k) for k in slots]
                assert len(a["historical_bank"])==len(slots)==r["budget"]
                for b,key in zip(a["historical_bank"],slots,strict=True):
                    y=by[key]
                    assert tuple(b["retention_slot"])==key and b["actual_applied_norm"]==y["actual_applied_norm"]
                    assert b["after_projector_sha256"]==y["after_projector_sha256"] and b["retention_score"]==scores[key][0]
            # Independent old source/actual W replay reconstruction for
            # retained rows, with all original physical credit receipts.
            old_filtered={**old,"gate":{**old["gate"],"rows":retained}}
            rec=reconstruct({**a,"source_sha256":r["source_sha256"],"old_training":old_filtered,
                             "arms":{"error":a}})["error"]
            assert rec["events"]==r["budget"]
            actual_live[name]=counts(a["evaluation"])
            # Offline comparison against *all actual historical events* at
            # the common post-new projector; no full bank used by online arm.
            fullbank=full["historical_bank"];X=torch.tensor([v["feature"] for v in fullbank],dtype=torch.float32)
            W=torch.tensor(a["replay"]["start_projector"],dtype=torch.float32)
            cols=torch.tensor([v["token_ids"].index(v["target"]) for v in fullbank]);z=torch.stack([f@W for f in X]);e=-torch.softmax(z,dim=1);e[torch.arange(len(X)),cols]+=1.
            K=(X.double()@X.double().T)*(e.double()@e.double().T);inds={tuple(v["tick_ids"]):i for i,v in enumerate(fullbank)}
            if name=="full":selected=[inds[tuple(v["source_tick_ids"])] for v in a["replay"]["rows"]]
            else:selected=[inds[tuple(v["tick_ids"])] for v in a["historical_bank"]]
            mask=torch.full((len(K),),-r["budget"]/len(K),dtype=torch.float64);mask[selected]+=1.
            objective=float((mask@K@mask).clamp_min(0.))
            # Exact unprojected capture-time pure CE objective across the
            # independent full old control. The real fork-augmented native
            # error is a separate comparison (not used by the sketch).
            X0=torch.tensor([v["actual_read"] for v in ref_old],dtype=torch.float64)
            errs=[]
            for v in ref_old:
                z0=torch.tensor(v["actual_logits"],dtype=torch.float32)
                assert data_sha256(z0)==v["raw_logits_sha256"]
                e0=-torch.softmax(z0,dim=0);e0[v["target_col"]]+=1.
                errs.append(e0.double())
            E0=torch.stack(errs);actual_E=torch.tensor([v["actual_error"] for v in ref_old],dtype=torch.float64)
            XX=X0@X0.T;K0=XX*(E0@E0.T);Ka=XX*(actual_E@actual_E.T)
            m0=torch.full((len(K0),),-r["budget"]/len(K0),dtype=torch.float64);m0[selected]+=1.
            capture_objective=float((m0@K0@m0).clamp_min(0.))
            actual_error_objective=float((m0@Ka@m0).clamp_min(0.))
            arms[name]=dict(observed=len(g),retained=len(retained),feature_bytes=cap["feature_bytes"],capture_objective=capture_objective,
                            owner_bytes=a["accounted_owner_bytes"],historical=rec,global_post_new_objective=objective,capture_actual_error_objective=actual_error_objective,
                            online_evictions=steps if name in ("online_gram","online_sketch") else None)
        for name,groups in actual_live.items():
            dest=live.setdefault(name,{})
            for k,vals in groups.items():
                target=dest.setdefault(k,{})
                for field,value in vals.items():target[field]=target.get(field,0)+value
        samples.append(dict(seed=r["seed"],arms=arms,live=actual_live))
    return dict(status="AUDITED_NATIVE_FULL_PREFIX_SKETCH_RETENTION",source_sha256=rows[0]["source_sha256"],samples=samples,live=live,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
