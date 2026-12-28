"""Fresh actual REM-aged plus newly appended native cohort qualification."""
import argparse,hashlib,json
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .sleep_panel_v31 import fixture
from .native_revision import append_native_revision,owner_sha256
from .sleep_preview_v34 import preview_current_seeded,execute_selected_current

@torch.no_grad()
def run(seed,high_error=False):
    core,journal,fixtures=fixture(seed);h=core.life.hippo;ep=h.episodic
    native_rem=h.rem_recombine();journal.validate_owner(h)
    old_count=sum(x>=1 for x in ep.episode_epochs)
    q,ec,dg,key,_=fixtures[0]
    source=hashlib.sha256(f"{seed}:fresh-revision".encode()).hexdigest()
    journal,r=append_native_revision(h,journal,expected_journal_sha256=journal.sha256(),expected_owner_sha256=owner_sha256(h),
        semantic_key=key,version_id="0:v2",valid_from=2,valid_to=None,recorded_at=3,supersedes="0:v1",
        ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),language_payload={"query":q,"target_ids":[17],"query_ca3_prediction":q,"key":"0:v2"},
        chronology=dict(source_sha256=source,trajectory_id="observation",step=0,tick=16,previous_tick=None),error=2.5 if high_error else .1)
    if old_count!=16 or sum(x==0 for x in ep.episode_epochs)!=1:raise RuntimeError("actual native interleave cohort missing")
    rows=[];anchor=data_sha256(core.export_runtime_state())
    try:preview_current_seeded(core,journal,valid_at=2,known_at=3,adenosine=0.)
    except ValueError:pass
    else:raise RuntimeError("closed SWR gate planned")
    if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("refusal changed owner")
    for t in range(12):
        before=ep.interleaved_replays
        receipt=preview_current_seeded(core,journal,valid_at=2,known_at=3)
        chosen=receipt.current_ids[0]
        actual=execute_selected_current(core,journal,receipt,expected_sha256=receipt.sha256(),chosen=chosen)
        if ep.interleaved_replays!=before+1:raise RuntimeError("native interleave did not advance")
        rows.append(dict(seed=seed,window=t,interleave_before=before,interleave_after=ep.interleaved_replays,planned=receipt.selected_ids,
            chosen=chosen,actual=actual,predicted_rng_sha256=data_sha256(receipt.rng_after),exact=True))
    return dict(seed=seed,high_error=high_error,rem=native_rem,aged_residents=old_count,fresh_native_id=r["native_episode_id"],rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[919,929,937]);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--high-error",action="store_true");a=p.parse_args()
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True)
    runs=[run(seed,a.high_error) for seed in a.seeds]
    with (directory/("fresh_reverse.json" if a.high_error else "fresh_interleave.json")).open("w") as f:json.dump(runs,f,indent=2,allow_nan=False)
    print([(r["seed"],len(r["rows"]),r["aged_residents"]) for r in runs])
if __name__=="__main__":main()
