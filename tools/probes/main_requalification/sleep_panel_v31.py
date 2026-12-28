"""Actual native main SWR qualification, with stock ancestry-only measurement.

Staged offline with V21 native revision journal. Explicitly exercised only
on small disposable native owners, never loaded by default runtime.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,random
from pathlib import Path
from types import SimpleNamespace
import torch
from tools.probes.deep_research_v_native_continual import make_core
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256
from .native_revision import NativeRevisionJournal,owner_sha256,append_native_revision
from .versioned_sleep import run_native_sleep_window
from .version_ancestry import observe_version_ancestry

ARMS=("all","current","matched","current_seeded","matched_seeded")


def fixture(seed):
    core=make_core(seed);core.life.hippo=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64,n_replay_batch=4),input_dim=64,seed=seed)
    h=core.life.hippo;g=torch.Generator().manual_seed(seed);fixtures=[];journal=NativeRevisionJournal();ro=core.dendritic_plateau_readout
    for token in range(1,18):ro._ensure_token_col(token)
    for i in range(8):
        q=(torch.rand(64,generator=g)>.5).float();ec=torch.randn(1,32,generator=g);dg=h.episodic.dg_code(ec,track_usage=False)
        h.episodic.reset_ca3_sequence();h.episodic.ca3_store(q);h.episodic.ca3_store(q)
        fixtures.append((q,ec,dg,(f"entity-{i}","relation","scope"),(2*i+1,2*i+2)))
    for v in range(2):
        for i,(q,ec,dg,key,targets) in enumerate(fixtures):
            source=hashlib.sha256(f"{seed}:{i}:{v}".encode()).hexdigest()
            journal,_=append_native_revision(h,journal,expected_journal_sha256=journal.sha256(),expected_owner_sha256=owner_sha256(h),
                semantic_key=key,version_id=f"{i}:v{v}",valid_from=v,valid_to=None,recorded_at=v+1,supersedes=f"{i}:v0" if v and i!=7 else None,
                ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),language_payload={"query":q,"target_ids":[targets[v]],"query_ca3_prediction":q,"key":f"{i}:{v}"},
                chronology=dict(source_sha256=source,trajectory_id="observation",step=0,tick=v*8+i,previous_tick=None),error=.6 if v==0 else .1)
    return core,journal,fixtures


def score(core,journal,fixtures,seed,arm,stage):
    ro=core.dendritic_plateau_readout;h=core.life.hippo;rows=[]
    for i,(q,ec,dg,key,targets) in enumerate(fixtures):
        logits=ro.apical_logits(ro.apical_episode_code(q));old,new=targets
        current=float(logits[ro.tok_to_col[new]]);past=float(logits[ro.tok_to_col[old]]);top=int(ro.col_to_tok[int(logits.argmax())])
        rec=SimpleNamespace(**h.verify(ec,dg=dg,ca3=q[None]))
        old_receipt=observe_version_ancestry(h,journal,rec,q,[],semantic_key=key,valid_at=0,known_at=2)
        new_receipt=observe_version_ancestry(h,journal,rec,q,[],semantic_key=key,valid_at=1,known_at=2)
        # Read-only ancestry, not filtered language votes: main baseline is
        # preserved, and a selected version may not win the actual vote.
        rows.append(dict(seed=seed,arm=arm,stage=stage,family=i,contested=i==7,old_token=old,current_token=new,apical_top_token=top,
            current_top=top==new,stale_top=top==old,current_margin=current-past,current_score=current,stale_score=past,
            native_old_support=set(old_receipt["selected_support_tokens"])=={old},
            native_current_support=set(new_receipt["selected_support_tokens"])=={new},
            native_current_max=set(new_receipt["selected_max_tokens"])=={new},
            native_contested_abstention=i==7 and new_receipt["route"]["selected_episode_id"] is None,
            stock_positive_ids=len(new_receipt["baseline_positive_ids"]),native_status=new_receipt["route"]["status"]))
    return rows


@torch.no_grad()
def run_seed(seed):
    core,journal,fixtures=fixture(seed);saved=core.export_runtime_state();before=data_sha256(saved)
    all_reports={};scores=[];windows=[]
    for arm in ARMS:
        core.load_runtime_state(saved,remove_missing_attributes=True)
        if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("unequal initial native sleep owner")
        scores.extend(score(core,journal,fixtures,seed,arm,"before"));reports=[]
        for t in range(12):
            allow=()
            if arm in ("matched","matched_seeded"):
                ref="current_seeded" if arm=="matched_seeded" else "current"
                ids=all_reports["current_seeded" if arm=="matched_seeded" else "all"][t]["selected_ids"]
                count=all_reports[ref][t]["writer_calls"]
                allow=tuple(random.Random(seed*1009+t).sample(ids,count))
            r=run_native_sleep_window(core,journal,valid_at=1,known_at=2,policy=arm,allow_ids=allow)
            if arm in ("current","matched") and r["selected_ids"]!=all_reports["all"][t]["selected_ids"]:raise RuntimeError("native SWR selections changed between arms")
            if arm=="matched_seeded" and r["selected_ids"]!=all_reports["current_seeded"][t]["selected_ids"]:raise RuntimeError("seeded selections changed")
            if arm in ("matched","matched_seeded") and r["writer_calls"]!=all_reports["current_seeded" if arm=="matched_seeded" else "current"][t]["writer_calls"]:raise RuntimeError("matched write count mismatch")
            if arm in ("current","current_seeded") and any(x["writer_called"] and not x["current"] for x in r["rows"]):raise RuntimeError("stale writer leakage")
            reports.append(r);windows.append(dict(seed=seed,arm=arm,window=t,**r))
        all_reports[arm]=reports;scores.extend(score(core,journal,fixtures,seed,arm,"after"))
    core.load_runtime_state(saved,remove_missing_attributes=True)
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("final exact core rollback failed")
    return windows,scores


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[821,823,827,829,839]);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error("unique seeds")
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True);windows=[];scores=[]
    for seed in a.seeds:
        w,s=run_seed(seed);windows.extend(w);scores.extend(s);print(seed,{arm:sum(x["writer_calls"] for x in w if x["arm"]==arm) for arm in ARMS},flush=True)
    with (directory/"windows.jsonl").open("w") as f:
        for r in windows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    with (directory/"scores.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0]),lineterminator="\n");w.writeheader();w.writerows(scores)
    summary={}
    for arm in ARMS:
        w=[x for x in windows if x["arm"]==arm];s=[x for x in scores if x["arm"]==arm and x["stage"]=="after" and not x["contested"]]
        c=[x for x in scores if x["arm"]==arm and x["stage"]=="after" and x["contested"]]
        summary[arm]=dict(windows=len(w),attempts=sum(x["attempted"] for x in w),write_calls=sum(x["writer_calls"] for x in w),
            current_writes=sum(r["writer_called"] and r["current"] for x in w for r in x["rows"]),
            stale_or_contested_writes=sum(r["writer_called"] and not r["current"] for x in w for r in x["rows"]),
            apical_updates=sum(x["stats"]["apical_replay_updates"] for x in w),known_queries=len(s),current_top=sum(x["current_top"] for x in s),
            stale_top=sum(x["stale_top"] for x in s),mean_current_margin=sum(x["current_margin"] for x in s)/len(s),
            native_old_support=sum(x["native_old_support"] for x in s),native_current_support=sum(x["native_current_support"] for x in s),
            native_current_max=sum(x["native_current_max"] for x in s),contested_abstained=sum(x["native_contested_abstention"] for x in c),
            mean_stock_positive_ids=sum(x["stock_positive_ids"] for x in s)/len(s),
            provenance_transitions=sum(x["transitions"]["accepted"] for x in w),physical_organism_ticks=sum(x["physical_organism_ticks"] for x in w))
    (directory/"summary.json").write_text(json.dumps(dict(schema="lane.main_sleep_v31",pin="5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f",seeds=a.seeds,arms=summary,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(summary)
if __name__=="__main__":main()
