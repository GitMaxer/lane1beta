"""Detached native observation only. Real life.tick and native distribution; no training."""
import argparse, gzip, hashlib, json, random, subprocess, time
from pathlib import Path
import numpy as np
import torch
from source_chronology import Row, source_lift, state_differences, describe, algebra_controls
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

PIN="4aa429014f4a06ddc96b5140081389e98d477b6b"
ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
def seq(v):
    assert isinstance(v, torch.Tensor)
    a=v.detach().cpu().contiguous().reshape(-1).numpy().copy()
    assert np.isfinite(a).all()
    return a
def sh(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def dist(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape
    return {"equal":bool(np.array_equal(a,b)),"max_abs":float(np.max(np.abs(a-b))),"l2":float(np.linalg.norm(a-b))}
def physical(c,x,label):
    t0=int(c.chemistry.tick);mesh=c.moe_cortex.synaptic_mesh;s0=int(mesh.total_steps);h0=c.life._last_hippo
    out=c.life.tick(c,x,hippocampal_learning_override=False)
    frames=out.zone_event_frames
    assert len(frames)==1
    f=frames[0];tick=int(f.tick_id);h=c.life._last_hippo
    assert tick==int(c.chemistry.tick)==int(c.moe_cortex.global_clock_tick)==int(mesh.last_tick_id)==t0+1
    assert mesh.total_steps==s0+1 and f.chemistry.tick_id==tick and f.chemistry.phase=="awake"
    assert h is not None and h is not h0 and torch.equal(c.life.action_context,x)
    fs=seq(f.mesh_final_source);mid=seq(f.mesh_activity)
    return dict(tick=tick, label=label, input=seq(c.life.action_context).tolist(),
                router=seq(f.router_input).tolist(),ca3=seq(h.hippo.ca3).tolist(),
                ec=seq(h.hippo.ec).tolist(),mesh=mid.tolist(),
                mesh_source_sha256=sh(fs), mesh_source_selected=int(np.count_nonzero(fs!=-1)),
                mesh_recurrent_selected=int(np.count_nonzero(fs==-2)), mesh_nonzero=int(np.count_nonzero(mid)),
                spike_hash=sh(seq(f.spikes_by_zone)),active_zones=list(map(int,f.active_zone_ids)),
                recalled_episode_ids=list(map(int,h.recalled_episode_ids)),resonance=float(h.resonance))
def describe_channel(rows,key,is_state=False):
    data=[Row(r["tick"],key,np.asarray(r[key],dtype=np.float64)) for r in rows]
    cov=[(r["tick"],True) for r in rows];width=len(rows[0][key])
    assert width<=512
    fun=state_differences if is_state else source_lift
    return describe(fun(data,cov,width))
def q_read(c,loop,prompt,raw):
    t0=int(c.chemistry.tick)
    q,poles,first=c._prepare_language_query(prompt,raw.clone(),fast=True,hippocampal_learning_override=False)
    selected=list(map(int,c.last_selected_ca3_pole_indices))
    qd=c._decoder_query(q,poles);t1=int(c.chemistry.tick)
    tokens,logits,out,l5=c._language_token_distribution(qd,[],0,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=0)
    t2=int(c.chemistry.tick)
    assert len(tokens)==50257 and tuple(tokens)==tuple(range(50257))
    scores=seq(logits);assert len(scores)==len(tokens)
    event=bool(loop.last_spike_nonzero);evidence=c.last_token_evidence_trace[-1]
    assert event==bool(evidence["mesh_event_available"]) and not evidence["decision"]["committed"]
    read=seq(loop.decoder_input(loop.last_features)) if event else None
    ids=np.argsort(-scores,kind="stable")[:5];eos=int(c.eos_token_id)
    frames=[int(f.tick_id) for f in out.zone_event_frames]
    return dict(q=seq(q).tolist(),poles=[seq(p).tolist() for p in poles],decoder_q=seq(qd).tolist(),
                selected_ca3_ids=selected,prep_ticks=t1-t0,distribution_ticks=t2-t1,
                distribution_observed_frame_ticks=frames,
                distribution_expected_ticks=list(range(t1+1,t2+1)),read=read.tolist() if event else None,
                read_sha256=sh(read) if event else None,eventful=event,vocab_count=len(tokens),
                score_sha256=sh(scores),raw_top5_available=event,
                raw_top5_token_ids=[int(tokens[i]) for i in ids] if event else None,
                raw_eos_rank=int(1+(scores>scores[eos]).sum()) if event else None,
                eos_tied_count=int((scores==scores[eos]).sum()) if event else None,
                raw_eos_score=float(scores[eos]) if event else None,
                decision_status=evidence["decision_status"],committed=False),scores
def run(args):
    started=time.monotonic()
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    assert head==PIN and not subprocess.check_output(["git","status","--short","--untracked-files=no"],text=True).strip()
    assets={n:hashlib.sha256((args.assets/"data/gpt2"/n).read_bytes()).hexdigest() for n in ASSETS};assert assets==ASSETS
    torch.set_num_threads(1);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    c=ZiwagoPureSynapticDialogueOrganismV14(root=args.assets,workers=1,cpu_threads=1,seed=args.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    loop=c.spiking_language_loop;loop.ensure_tokens(tuple(range(50257)))
    assert set(c._id_to_token_raw)==set(range(50257)) and tuple(loop.token_ids)==tuple(range(50257))
    c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    prompt=" red fox blue bird"
    ids=c.encode_text(prompt);assert 2<=len(ids)<=8
    xs=torch.stack([c.get_vec64(i) for i in ids]);raw=c.compute_stimulus_vec64(ids)
    assert xs.ndim==2 and xs.shape[1]==64
    mean=xs.double().mean(0).to(xs.dtype)
    arms={"ordered":(xs,ids),"reverse":(xs.flip(0),ids[::-1]),
          "repeated_mean":(mean.repeat(len(ids),1),[None]*len(ids))}
    base=digest(c);t0=int(c.chemistry.tick);ms=int(c.moe_cortex.synaptic_mesh.total_steps)
    print("prepared",args.seed,ids,t0,base,flush=True)
    receipt=dict(source_commit=head,runtime_source_sha256=runtime_source_sha256(),assets=assets,seed=args.seed,
                 torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),
                 shape=[4,256],prompt=prompt,token_ids=ids,raw_prompt=seq(raw).tolist(),baseline=base,
                 flat_initial_tick=t0,arms={},detached_controls=algebra_controls(xs.double().numpy()))
    score_sets={};total_ticks=0
    with ExternalEvaluationBackupCache() as cache:
        for name,(vs,labels) in arms.items():
            assert digest(c)==base
            t_start=int(c.chemistry.tick);rows=[]
            with c.evaluation_context(external_backup_cache=cache,strict_content=True):
                for v,label in zip(vs,labels):rows.append(physical(c,v,label))
                paths={k:describe_channel(rows,k,k in ("ca3","mesh")) for k in ("input","router","ca3","mesh")}
                q,scores=q_read(c,loop,prompt,raw)
                ticks=int(c.chemistry.tick)-t_start;total_ticks+=ticks
                assert total_ticks<=100
                score_sets[name]=scores;receipt["arms"][name]=dict(rows=rows,paths=paths,query_read=q,physical_ticks=ticks)
            assert digest(c)==base and int(c.chemistry.tick)==t0 and int(c.moe_cortex.synaptic_mesh.total_steps)==ms
            receipt["arms"][name]["rollback_exact"]=True
            print(name,ticks,paths["input"]["summary"]["area_norm"],q["selected_ca3_ids"],q["eventful"],flush=True)
    receipt["comparisons"]={}
    ordered=receipt["arms"]["ordered"]
    for name in ("reverse","repeated_mean"):
        alt=receipt["arms"][name]
        receipt["comparisons"][name]=dict(source_sum=dist(ordered["paths"]["input"]["summary"]["sum_vector"],alt["paths"]["input"]["summary"]["sum_vector"]),
               q=dist(ordered["query_read"]["decoder_q"],alt["query_read"]["decoder_q"]),
               final_ca3=dist(ordered["rows"][-1]["ca3"],alt["rows"][-1]["ca3"]),
               final_mesh=dist(ordered["rows"][-1]["mesh"],alt["rows"][-1]["mesh"]),
               raw_scores=dist(score_sets["ordered"],score_sets[name]),
               read=dist(ordered["query_read"]["read"],alt["query_read"]["read"]) if ordered["query_read"]["eventful"] and alt["query_read"]["eventful"] else None)
    receipt["total_physical_ticks"]=total_ticks;receipt["elapsed_s"]=time.monotonic()-started
    with gzip.GzipFile(filename="",mode="wb",fileobj=args.out.open("wb"),mtime=0) as f:f.write(json.dumps(receipt,sort_keys=True,allow_nan=False,separators=(",",":")).encode())
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("arms","raw_prompt")},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,default=71);run(p.parse_args())

