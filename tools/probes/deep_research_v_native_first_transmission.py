#!/usr/bin/env python3
"""V212 actual native mesh first-only transmission diagnostic (not TTFS training)."""
from __future__ import annotations
import argparse,inspect,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
@contextmanager
def observe(core,arm,rows):
    mesh=core.moe_cortex.synaptic_mesh;cls=type(mesh);native=cls.integrate;sig=inspect.signature(native);name="_language_token_distribution";original=getattr(core,name);had=name in vars(core);prior=vars(core).get(name);state={"active":False,"seen":None,"window":0}
    @wraps(original)
    def window(*args,**kw):
        if state["active"]:raise RuntimeError("nested native decoder window")
        state["active"]=True;state["seen"]=None;state["window"]+=1
        try:return original(*args,**kw)
        finally:state["active"]=False;state["seen"]=None
    @wraps(native)
    def watch(self,*args,**kw):
        if self is not mesh or not state["active"]:return native(self,*args,**kw)
        b=sig.bind(self,*args,**kw);b.apply_defaults();z=b.arguments["spikes_by_zone"]
        if not bool(((z==0)|(z==1)).all()):raise RuntimeError("nonbinary actual spike transmission")
        raw=z.bool();seen=state["seen"]
        if seen is None:seen=torch.zeros_like(raw)
        first=raw&~seen;state["seen"]=seen|raw
        if arm=="first":b.arguments["spikes_by_zone"]=first.to(z.dtype)
        r=native(*b.args,**b.kwargs)
        rows.append(dict(window=state["window"],tick=b.arguments["tick_id"],native_emissions=int(raw.sum()),effective_transmissions=int((first if arm=="first" else raw).sum()),available_first=int(first.sum()),input_sha256=data_sha256(z),mesh_sha256=data_sha256((r.activity,r.final_source))))
        return r
    cls.integrate=watch;setattr(core,name,window)
    try:yield
    finally:
        cls.integrate=native
        if had:setattr(core,name,prior)
        else:delattr(core,name)
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-first-transmission-") as directory:
        core=construct(path,seed,Path(directory),False);core.episodic_token_evidence_enabled=True
        try:
            initial=core.export_runtime_state();anchor=data_sha256(initial);ticks=0
            for wave,facts in enumerate(((("comb","red"),("jug","blue"),("tray","green"),("hook","white")),(("badge","red"),("towel","blue"),("glove","green"),("ruler","white"))),1):
                pairs=[TokenizedDialogPair("native-first-transmission",core.encode_text(f"A {v} sticker marks the {o}. What color?"),core.encode_text(v)) for o,v in facts];start=core.chemistry.tick
                core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks+=core.chemistry.tick-start
            cases=tuple(SequenceCase(f"{seed}:{o}:{v}",f"{seed}:{o}:{v}",f"The {o} wears a {v} sticker. Name its color.","old_holdout",tuple(core.encode_text(v))+(core.eos_token_id,)) for o,v in (("pocket","red"),("shelf","blue"),("mug","green"),("brush","white")))
            before=data_sha256(core.export_runtime_state());reports={};traces={}
            for arm in ("native","first"):
                rows=[]
                with observe(core,arm,rows):reports[arm]=score_closed_loop(core,cases,max_tokens=3)
                if data_sha256(core.export_runtime_state())!=before:raise RuntimeError("actual owner rollback")
                traces[arm]=rows
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("initial owner rollback")
            return dict(seed=seed,training_ticks=ticks,reports=reports,traces=traces)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[]
    for seed in (3623,3631):
        r=run(a.assets,seed);runs.append(r);print(seed,{a:r["reports"][a]["exact"] for a in r["reports"]},flush=True);(d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    s=dict(training_ticks=sum(r["training_ticks"] for r in runs),metrics={},release_permitted=False)
    for arm in ("native","first"):
        v=[x for r in runs for x in r["traces"][arm]];f=[r["reports"][arm] for r in runs];s["metrics"][arm]=dict(actual_mesh_calls=len(v),actual_native_emissions=sum(x["native_emissions"] for x in v),effective_transmissions=sum(x["effective_transmissions"] for x in v),decoder_windows=sum(max(x["window"] for x in r["traces"][arm]) for r in runs),physical_ticks=sum(x["physical_ticks"] for x in f),exact=sum(x["exact"] for x in f),first_correct=sum(x["first_correct"] for x in f),cases=sum(x["cases"] for x in f))
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
