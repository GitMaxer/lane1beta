#!/usr/bin/env python3
"""Real target-blind query preparation arms: localize exact identity loss."""
from __future__ import annotations
import argparse,copy,json,sys
from functools import wraps
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_source_causal_v598 import run
from tools.probes.native_full_vocab_retention import observe_windows,verify_window_receipt,rank_metrics,digest
from tools.probes.deep_research.native_query_collision import collision_stages

MODES=("native","consistent","angle_control","addressed")

@torch.no_grad()
def probe(core,prompt,answer,ids,cache):
    start=int(core.chemistry.tick);before=digest(core);rows=[]
    target=core.encode_text(" "+answer)[0]
    for mode in MODES:
        with core.evaluation_context(external_backup_cache=cache):
            name="_language_token_distribution";original=getattr(core,name)
            had=name in vars(core);prior=vars(core).get(name);observed=[]
            @wraps(original)
            def observer(*args,**kwargs):
                q=args[0] if args else kwargs.get("q_vec")
                prefix=args[1] if len(args)>1 else kwargs.get("prefix")
                pos=args[2] if len(args)>2 else kwargs.get("pos")
                if observed or prefix!=[] or pos!=0:raise RuntimeError("nonfirst public distribution")
                tick=int(core.chemistry.tick)
                with observe_windows(core) as windows:
                    tokens,logits,out,l5=original(*args,**kwargs)
                end=int(core.chemistry.tick)
                frames,physical=verify_window_receipt(core,out,windows,tick,end,1)
                if tokens!=list(ids):raise RuntimeError("full native candidate inventory changed")
                loop=core.spiking_language_loop
                x=loop.decoder_input(loop.last_features).detach().cpu().clone()
                presented=getattr(out,"presented_input",None)
                if not isinstance(presented,torch.Tensor):raise RuntimeError("missing actual presented input")
                led=copy.deepcopy(core.last_token_evidence_trace[-1])
                observed.append(dict(mode=mode,eventful=loop.last_spike_nonzero,target=target,
                    query_sha256=data_sha256(q.detach().cpu()),input_sha256=data_sha256(presented.detach().cpu().flatten()),
                    feature_sha256=data_sha256(x),logits_sha256=data_sha256(logits),
                    metrics=rank_metrics(logits,tokens,target,eventful=loop.last_spike_nonzero,eos=core.eos_token_id),
                    frames=frames,physics=physical,distribution_ticks=end-tick,context=led["context"],
                    native_recall=led["recall"],cue_support=copy.deepcopy(getattr(core,"last_cue_support",None))))
                return tokens,logits,out,l5
            setattr(core,name,observer)
            try:
                result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,
                   beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,
                   query_preparation_mode=mode)
                if len(observed)!=1 or result.get("generation_route")!="beam_decoder" or result.get("main_beam_entered") is not True:
                    raise RuntimeError("missing real first public decision")
                if result.get("query_preparation_mode")!=mode:raise RuntimeError("query mode changed")
                rows.append(dict(**observed[0],physical_ticks=int(core.chemistry.tick)-start))
            finally:
                if had:setattr(core,name,prior)
                else:delattr(core,name)
        if int(core.chemistry.tick)!=start or digest(core)!=before:raise RuntimeError("query mode did not roll back")
    return dict(prompt=prompt,target_first_BPE=target,arms=rows,physical_ticks=sum(r["physical_ticks"] for r in rows),
                exact_runtime_rollback=True,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[5991,5993])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";run(seed,a.assets,path,probe_fn=probe)
        d=json.loads(path.read_text())
        d["geometry"]={kind:{mode:collision_stages([next(r for r in q["arms"] if r["mode"]==mode)
             for q in d["queries"] if q["kind"]==kind]) for mode in MODES} for kind in ("seen","heldout")}
        path.write_text(json.dumps(d,indent=2)+"\n")
        print(seed,d["status"],len(d["queries"]),d["query_ticks"],flush=True)
if __name__=="__main__":main()
