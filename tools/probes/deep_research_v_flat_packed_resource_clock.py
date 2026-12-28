#!/usr/bin/env python3
"""V146 shadow packed resource clock on actual native Flat cortical synapse calls."""
from __future__ import annotations
import argparse,json,sys,tempfile,inspect
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from ziwago.research.native_continual import SequenceCase,compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.packed_resource_state import PackedResourceState
from ziwago.core.synapse import GenesisSynapse,_batch_mean
from ziwago.organism.trainer_handoff import data_sha256
@contextmanager
def observe(core,rows):
    native=GenesisSynapse.advance_time;sig=inspect.signature(native);states={};known={id(getattr(c,n)):(i,n) for i,c in enumerate(core.moe_cortex.columns) for n in ("w_ff","w_fb","w_rec")}
    @wraps(native)
    def watch(syn,*args,**kw):
        if id(syn) not in known:return native(syn,*args,**kw)
        b=sig.bind(syn,*args,**kw);b.apply_defaults();v=b.arguments;dt=float(v["dt"])
        if dt==0:return native(syn,*args,**kw)
        if v["_legacy_spend_first"]:raise RuntimeError("unexpected legacy resource path in full Flat")
        state=states.get(id(syn));reset=False
        if state is not None:
            try:equal=torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32))
            except ValueError:equal=False
        else:equal=False
        if not equal:state=PackedResourceState(syn.u_syn,syn.mask);states[id(syn)]=state;reset=True
        pre=_batch_mean(v["s_pre"].detach(),syn.n_pre,name="s_pre") if v["s_pre"] is not None else torch.zeros_like(syn.z_pre)
        pre=pre.clone();spend=bool(syn.externally_clocked) if v["spend_resource"] is None else bool(v["spend_resource"])
        if not spend or v["pre_active"] is False:pre=torch.zeros_like(pre)
        gln=float(getattr(syn,"glutamine_rate",1.));scalar=state.step(pre,dt,gln,syn.mask)
        r=native(syn,*args,**kw)
        if not torch.equal(state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise RuntimeError("full native resource clock mismatch")
        idx,name=known[id(syn)];rows.append(dict(column=idx,synapse=name,dt=dt,gln=gln,reset=reset,raw_positions=syn.u_syn.numel(),packed_positions=scalar,packed_state_bytes=state.storage()))
        return r
    GenesisSynapse.advance_time=watch
    try:yield
    finally:GenesisSynapse.advance_time=native
def cases(core,seed):
    rr={}
    for s,objs in (("train",("ribbon","parcel")),("holdout",("notebook","buckle"))):
        rr[s]=tuple(SequenceCase(f"{seed}:{s}:{o}:{c}",f"{seed}:{s}:{o}:{c}",f"The {o} carries a {c} stripe. Name its color.",f"old_{s}",tuple(core.encode_text(c))+(core.eos_token_id,)) for o in objs for c in ("red","blue"))
    return {"old":(rr["train"],rr["holdout"])}
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-flat-packed-resource-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;inv=cases(core,seed);codec=verify_codec(core,path,inv);initial=loop.w_projector.clone();teacher=[];trrows=[];free_rows=[];ticks=0
            for c in inv["old"][0]:
                a,ra=capture_teacher_positions(core,c)
                with observe(core,trrows):b,rb=capture_teacher_positions(core,c)
                if not torch.equal(a.features,b.features) or not torch.equal(a.targets,b.targets):raise RuntimeError("shadow packed teacher path mismatch")
                teacher.append(a);ticks+=ra["cost"]["physical_acquisition_ticks"]+rb["cost"]["physical_acquisition_ticks"]
            loop.w_projector.copy_(compute_projector_proposal(loop,teacher)["candidate"])
            before=data_sha256(core.export_runtime_state());baseline=score_closed_loop(core,inv["old"][1],max_tokens=3)
            with observe(core,free_rows):archived=score_closed_loop(core,inv["old"][1],max_tokens=3)
            if baseline!=archived or data_sha256(core.export_runtime_state())!=before:raise RuntimeError("full actual free receipt mismatch")
            loop.w_projector.copy_(initial)
            if not trrows or not free_rows:raise RuntimeError("no actual resource ticks observed")
            return dict(seed=seed,codec=codec,teacher_rows=trrows,free_rows=free_rows,teacher_feature_pairs=len(teacher),teacher_ticks=ticks,free_ticks=baseline["physical_ticks"]+archived["physical_ticks"],raw_free_pairs=len(baseline["rows"]),raw_free_equal=True,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[run(a.assets,2729)]
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n")
    v=[x for r in rr for k in ("teacher_rows","free_rows") for x in r[k]]
    s=dict(teacher_feature_pairs=sum(r["teacher_feature_pairs"] for r in rr),raw_free_pairs=sum(r["raw_free_pairs"] for r in rr),teacher_ticks=sum(r["teacher_ticks"] for r in rr),free_ticks=sum(r["free_ticks"] for r in rr),actual_native_synapse_calls=len(v),resource_resets=sum(x["reset"] for x in v),dense_positions=sum(x["raw_positions"] for x in v),packed_positions=sum(x["packed_positions"] for x in v),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
