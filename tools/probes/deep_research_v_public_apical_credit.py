#!/usr/bin/env python3
"""Actual public sensory source clocked apical credit and invalid receipt guard."""
import argparse,json,sys,random
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_v19_spiking_language import tiny_core
from tools.probes.deep_research_v_durable_owner_history import streams
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
def state(col):return data_sha256(export_runtime_tree(col))
@torch.no_grad()
def run(a,source):
    records=[];inventory=json.loads(a.matched_inventory.read_text());selected=inventory["inventory"][a.offset:a.offset+a.records]
    for ordinal,(idx,x) in enumerate(source):
        label=int(selected[ordinal]["label"]);assert selected[ordinal]["index"]==idx
        seed=5663+ordinal;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=tiny_core()
        try:
            if getattr(core,"_neuromod_reference",None) is None:core._neuromod_reference=dict(core._raw_neuromod_gains())
            loop=core.spiking_language_loop;vocab=list(range(1,21 if a.acoustic else 11));loop.ensure_tokens(vocab);target=label+1
            # Fixed first nonzero actual event bin, source-only selection;
            # input-only repeat mapping to the real 64-D integrated fixture.
            ii=next(i for i,v in enumerate(x) if bool(v.norm()>0));v=x[ii];p=v.repeat((core.life.n_input+len(v)-1)//len(v))[:core.life.n_input]
            t=core.chemistry.tick
            out=core.life.present(core,p,plastic_override=True,hippocampal_learning_override=True,token_event_at_start=True,route_lock_ids=[0,1])
            ticks=core.chemistry.tick-t
            if ticks!=len(out.zone_event_frames):raise RuntimeError("actual physical source frame count")
            cols=core.moe_cortex.columns;before=[(c.pyr.v_a.clone(),c.dendrite.w_syn.clone(),c.w_sst_in.clone()) for c in cols];calls=[]
            # Observe the real local teacher call; the wrapped native method
            # executes normally. Actual source label supplied only to learn,
            # after physical forward.
            with ExitStack() as stack:
                for c in cols:calls.append(stack.enter_context(patch.object(c,"inject_apical_error",wraps=c.inject_apical_error)))
                r=loop.learn(out,target,vocab,task_modulation=1.5)
            guards=[];delta=[]
            for j,c in enumerate(cols):
                v0,w0,s0=before[j];d=dict(zone=j,apical_delta=float((c.pyr.v_a-v0).norm()),dendrite_weight_delta=float((c.dendrite.w_syn-w0).norm()),sst_weight_delta=float((c.w_sst_in-s0).norm()),observed_calls=len(calls[j].call_args_list))
                delta.append(d)
                for q in calls[j].call_args_list:
                    err=q.args[0].detach().clone();physical=q.kwargs.get("tick_id")
                    if physical is None or not bool(err.norm()>0):continue
                    before_bad=state(c);bad=c.inject_apical_error(err,f_mod=float(q.kwargs.get("f_mod",1.)),tick_id=int(physical)+1_000_000)
                    if state(c)!=before_bad or bool(bad.abs().max()>0):raise RuntimeError("invalid actual source tick admitted")
                    guards.append(dict(zone=j,actual_tick=physical,actual_projected_error_sha256=data_sha256(err),bad_tick=int(physical)+1_000_000,refused=True))
            records.append(dict(index=idx,label=label,source_input_sha256=data_sha256(x),source_bin=ii,actual_physical_ticks=ticks,actual_credit_event_ticks=r.get("mesh_credit_event_ticks"),apical_error_norm=r.get("apical_error_norm"),apical_error_norm_by_zone=r.get("apical_error_norm_by_zone"),local_delta=delta,actual_invalid_receipt_controls=guards))
        finally:
            if hasattr(core,"close"):core.close()
    return dict(records=records,release_permitted=False)
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--records",type=int,default=8);q.add_argument("--offset",type=int,default=0);q.add_argument("--acoustic",action="store_true");a=q.parse_args();torch.set_num_threads(1)
    r=run(a,streams(a));a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(len(r["records"]),sum(len(x["actual_invalid_receipt_controls"]) for x in r["records"]),flush=True)
if __name__=="__main__":main()
