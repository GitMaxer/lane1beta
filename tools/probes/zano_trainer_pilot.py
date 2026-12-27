"""Small matched native token-credit CPU pilot. Synthetic tiny vocabulary.
No G3, GPU, pretrained checkpoint, hyperparameter selection or deployment.
"""
from pathlib import Path
import copy
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tests"))
from test_zano_trainer_credit import fixture
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256

def run():
    torch.set_num_threads(1)
    train=[(1,3),(3,6),(6,1)]
    hold=[(3,1),(6,3),(1,6)]
    words={1:"neurons",3:"sensory",6:"dendrites"}
    rows=[]
    for seed in (17,29,53):
        for label,mode,glia,genesis in (("base","off",False,False),("shadow","shadow",False,False),
                                        ("atp","active",False,False),("zonal_sham","zonal_control",False,False),("glia","off",True,False),
                                        ("genesis","off",False,True),("combined","active",True,True)):
            c=fixture(mode,seed)
            # Same non-teaching warmup, then enable experimental paths on
            # their actual owners. Enabling event credit must see empty trace.
            c.life.tick(c,torch.ones(64)*.3,route_lock_ids=[0,1])
            c.life.cfg.zano_glial_nmda_enabled=glia
            if genesis:
                for col in c.moe_cortex.columns:
                    col.w_ff.enable_local_event_eligibility()
            pairs=[TokenizedDialogPair(f"synthetic-{i}",[a,b],[a,2]) for i,(a,b) in enumerate(train)]
            tick0=int(c.chemistry.tick)
            report=c.train_wave_with_neuromodulator_reward(pairs,training_modules=["spiking"])
            tick1=int(c.chemistry.tick)
            receipts=[r for p in report["pair_training_statuses"] for r in p["token_credit_receipts"]]
            budget=[r["zano_mesh_budget"] for r in receipts if "zano_mesh_budget" in r]
            budget_debit=sum(r["actual_zonal_debit"] for r in budget)
            for r in budget:
                assert set(r["credit_ticks"])<=set(r["forward_ticks"])
            rows_eval=[]
            for a,b in hold:
                before=data_sha256(c.export_runtime_state())
                result=c.teacher_forced_likelihood(f"{words[a]} {words[b]}",f"{words[a]} integrate",
                         use_tdr=False,native_trace_diagnostics=True)
                assert data_sha256(c.export_runtime_state())==before
                if not result.get("available"):
                    rows_eval.append(dict(prompt=[a,b],available=False,reason=result.get("reason")));continue
                eos=result.get("termination",{})
                rows_eval.append(dict(prompt=[a,b],available=True,
                    scored=result["scored_token_count"],content_count=result["target_token_count"],
                    content_errors=result["token_errors"],nll_sum=result["nll_sum"],
                    eos_scored=bool(eos.get("decision_available")),eos_correct=eos.get("correct"),
                    ranks=result["token_rank_trace"]))
            rows.append(dict(seed=seed,arm=label,train_ticks=tick1-tick0,
                 train_receipts=[dict(target=r["target_token_id"],loss=r["loss"],
                  status=r["loss_status"],predicted=r["predicted_before_update"]) for r in receipts],
                 accepted_credit_tokens=sum(r["mode"]=="accepted" for r in budget),
                 control_credit_tokens=sum(r["mode"]=="control" for r in budget),
                 shadow_credit_tokens=sum(r["mode"]=="shadow" for r in budget),
                 native_zonal_debit=budget_debit,atp=c.chemistry.zone_atp.tolist(),heldout=rows_eval))
    agg={}
    for arm in sorted(set(r["arm"] for r in rows)):
        rr=[r for r in rows if r["arm"]==arm];e=[x for r in rr for x in r["heldout"] if x["available"]]
        scored=sum(x["scored"] for x in e)
        agg[arm]=dict(train_ticks=sum(r["train_ticks"] for r in rr),
            credit_tokens=sum(r["accepted_credit_tokens"] for r in rr),
            zonal_control_tokens=sum(r["control_credit_tokens"] for r in rr),
            shadow_tokens=sum(r["shadow_credit_tokens"] for r in rr),
            train_content_scored=sum(x["status"]=="scored" and x["target"]!=31 for r in rr for x in r["train_receipts"]),
            train_content_correct=sum(x["status"]=="scored" and x["target"]!=31 and x["predicted"]==x["target"] for r in rr for x in r["train_receipts"]),
            train_eos_scored=sum(x["status"]=="scored" and x["target"]==31 for r in rr for x in r["train_receipts"]),
            train_eos_correct=sum(x["status"]=="scored" and x["target"]==31 and x["predicted"]==31 for r in rr for x in r["train_receipts"]),
            total_debit=sum(r["native_zonal_debit"] for r in rr),heldout_cases=len(e),
            content_scored=scored,content_total=sum(x["content_count"] for x in e),
            content_correct=scored-sum(x["content_errors"] for x in e),
            mean_nll=sum(x["nll_sum"] for x in e)/scored if scored else None,
            eos_scored=sum(x["eos_scored"] for x in e),eos_correct=sum(x["eos_correct"] is True for x in e))
    assert agg["base"]["mean_nll"]==agg["shadow"]["mean_nll"]
    assert all(v["train_ticks"]==agg["base"]["train_ticks"] for v in agg.values())
    return dict(rows=rows,summary=agg,scope="tiny controlled synthetic role flips; not G3, no free-generation or promotion claim")

if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
