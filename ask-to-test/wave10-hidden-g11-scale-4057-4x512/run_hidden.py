#!/usr/bin/env python3
"""Prospective G11 v2 hidden-role extension, exact donor seams and new source panel."""
from __future__ import annotations
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_g11 as g11
import source_hidden as sh
import panel_hidden as ph

DONOR_SHA="29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde"
ARMS=g11.ARMS
EOS=50256
SCALE_SHAPE=(4,512)
SCALE_START_FLOOR_KIB=5800000
SCALE_RSS_CAP_KIB=2600000
def req(v,m):
    if not v:raise RuntimeError(m)
def verify_donor():
    req(hashlib.sha256(Path(g11.__file__).read_bytes()).hexdigest()==DONOR_SHA,"exact immutable G11 donor")
    g11.verify_pins()

def unknown_panel(core,rows,ids,nr,observe,GenerationCase,score_raw,mode,gate,sources,emit,guard):
    out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest()
    with nr.ExternalEvaluationBackupCache()as cache:
        for x in rows:
            guard();ref=GenerationCase(x["key"],x["key"],x["prompt"],("diagnostic-only",));geo=[]
            with core.evaluation_context(external_backup_cache=cache):
                with gate.scope(),g11.source_scope(core,gate,sources,mode,geo.append,False),g11.rn.cap.observe_source(core,"stock")as events,observe(core,[],ids,1)as(ranks,receipts):
                    gen=core.pure_neural_generate_response(x["prompt"],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode="native",enable_multi_hop=False)
                end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True)
                raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
            req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,"exact unknown read-only owner restore")
            empty=[e for e in geo if e["stage"]=="relation_read"and e.get("empty_source_bank")]
            ap=[e for e in geo if e["stage"]=="actual_apical_context"]
            if mode!="stock":
                req(empty and all(e["eligible"]==0 and e["selected"]==-1 and not e["fallback"] for e in empty),"unknown cannot borrow foreign bank row")
                req(ap and all(e["row"] is None for e in ap),"unknown cannot borrow foreign apical context")
            r=dict(stage="panel",tag="unknown",mode=mode,key=x["key"],split="negative",expected=None,exact=None,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=geo,owner_after=pin,W_after=w,sidecar_after=side)
            emit(r);out[x["key"]]=r
    return out

def summarize(rows,pre,post):
    def first_event(r):return bool(r["ranks"]and r["ranks"][0]["eventful"])
    def acquired(k):
        a,b=pre[k],post[k]
        return not a["exact"]and first_event(a)and a["ranks"][0]["winner"]!=a["expected"][0]and b["exact"]
    result={}
    for stratum in ph.STAGES:
        rs=[x for x in rows if x["stratum"]==stratum];keys=[r["key"]for r in rs]
        pairs=[(k,k.replace("-sender","-recipient"))for k in keys if k.endswith("-sender")]
        req(len(keys)==8 and len(pairs)==4 and all(b in keys for a,b in pairs),"exact opposing-role group")
        result[stratum]=dict(n=len(keys),pre_exact=sum(bool(pre[k]["exact"])for k in keys),post_exact=sum(bool(post[k]["exact"])for k in keys),
                             post_first_eventful=sum(first_event(post[k])for k in keys),post_learned_eos=sum(bool(post[k]["actual"]["learned_eos"])for k in keys),
                             eventful_incorrect_to_exact=sum(acquired(k)for k in keys),
                             pairs=len(pairs),both_exact=sum(post[a]["exact"]and post[b]["exact"]for a,b in pairs),
                             both_acquired=sum(acquired(a)and acquired(b)for a,b in pairs),
                             first_score_distinct=sum(first_event(post[a])and first_event(post[b])and post[a]["ranks"][0]["score_f32_sha256"]!=post[b]["ranks"][0]["score_f32_sha256"]for a,b in pairs))
    return result

def run(a,emit):
    verify_donor();S,A0,truth=ph.inventory()
    req(a.seed==ph.SEED,"prospective fresh seed")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=g11.rn.ar.source(a.repo.resolve(),a.assets.resolve())
    sh.install(g11)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();req(g11.rn.ar.available()>=5033165,"bounded native start");req(g11.rn.ar.available()>=SCALE_START_FLOOR_KIB,"additional prospective scale start floor")
    def guard():
        req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and g11.rn.ar.available()>=1572864,"bounded disposable native scope")
        req(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=SCALE_RSS_CAP_KIB,"additional prospective scale RSS cap")
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=SCALE_SHAPE,speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        scale_layout=dict(columns=core.moe_cortex.n_columns,width=core.moe_cortex.neurons_per_column,total_neurons=core.moe_cortex.total_neurons,
                          native_input=core.moe_cortex.n_in,mesh_population=core.spiking_language_loop.mesh_population_size,
                          mesh_vector_encoder=list(core.spiking_language_loop.mesh_vector_encoder.shape),
                          SLL_features=core.spiking_language_loop.d_features,W_shape=list(core.spiking_language_loop.w_projector.shape),
                          start_floor_kib=SCALE_START_FLOOR_KIB,additional_RSS_cap_kib=SCALE_RSS_CAP_KIB)
        req(scale_layout==dict(columns=4,width=512,total_neurons=2048,native_input=64,mesh_population=512,mesh_vector_encoder=[512,256],
                               SLL_features=516,W_shape=[516,50257],start_floor_kib=5800000,additional_RSS_cap_kib=2600000),"actual scale/native64D/SLL interface")
        guard()
        A=g11.rn.ar.freeze(core,A0);rows=[r for r in A if r["response"]is not None];neg=[r for r in A if r["response"]is None]
        req(len(rows)==32 and len(neg)==2,"exact split")
        req(all(not (set(r["prompt_ids"])&set(ph.BADGE_IDS))for r in A),"hidden target absent actual public BPE")
        req(all(len(r["response_ids"])==1 and r["response_ids"][0]==ph.BADGE_IDS[ph.BADGES.index(r["response"])]for r in rows),"hidden one-token exact badge")
        witnesses=[]
        for s in S:
            actual,witness=sh.source_bpe(core,s);witnesses.append(dict(source=s.source_id,prompt_ids=actual,source_witness=witness))
        owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);snap=core.export_runtime_state();sp=nr.data_sha256(snap);tick=int(core.chemistry.tick)
        tstate=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        req(len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and tick==0 and getattr(core,"ca3_contrast_memory",None)is None,"fresh native owner without alternate memory")
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(nr.digest(core)==owner and nr.data_sha256(snap)==sp and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick,"exact pristine native owner restoration")
        emit(dict(stage="start",seed=a.seed,runtime=g11.rn.ar.RUNTIME,pins={m.__name__:v for m,v in g11.PINS.items()},cases=A,source_witnesses=witnesses,arms=ARMS,owner=owner,W=W,angle=g11.ANGLE,dose_tolerance=.05,
                  scale_layout=scale_layout,protocol="G11_v2_hidden_badge_literal_role_ref",source_authority="supplied_literal_grammar_both_participants_no_teacher_badge"))
        allarms={}
        for mode in ARMS:
            guard();restore();log=lambda r:emit(dict(r,arm=mode))
            gate=g11.Gate(core,S,"stock"if mode=="stock"else"keyed",log,capacity=32,key_fn=sh.source_key,parse_fn=sh.literal)
            bare=g11.panel(core,rows[:2],ids,nr,observe,GenerationCase,score_raw,"stock-bare",mode,gate,S,log,guard,wrapped=False)if mode=="stock"else None
            pre=g11.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"pre",mode,gate,S,log,guard)
            if bare is not None:
                for k in bare:
                    for field in ("actual","ranks","receipts","events"):
                        req(bare[k][field]==pre[k][field],"exact stock wrapper parity "+field)
                log(dict(stage="stock_wrapper_parity",status="PASS",cases=2))
            doses=[]
            try:
                for wave in (1,2,3):
                    schedule=ph.schedule(A,wave);scope=g11.rn.ar.PositionScope(core.spiking_language_loop,"stock_observe")
                    with gate.scope([r["key"]for r in schedule]),g11.source_scope(core,gate,S,mode,log,True),g11.rn.a2917.observe_training(core,Flat,"stock",schedule,wave,log,nr,guard):
                        t=g11.rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
                    req(t["physical_ticks"]==240,"fixed actual native teacher clock")
                    doses.append(dict(physical_ticks=t["physical_ticks"],scored=t["scored"],eventless=t["eventless"],actual_W_applied_norm_sum=sum(float(r["w_applied"])for r in scope.rows),
                                     actual_mesh_vector_encoder_applied_norm_sum=sum(float(r["actual_applied_norm"])for r in scope.rows),actual_temporal_applied_norm_sum=sum(float(r["temporal_applied"])for r in scope.rows),actual_mesh_applied_norm_sum=sum(float(r["mesh_applied"])for r in scope.rows)))
                post=g11.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"post",mode,gate,S,log,guard)
                unknown=unknown_panel(core,neg,ids,nr,observe,GenerationCase,score_raw,mode,gate,S,log,guard)
                sm=summarize(rows,pre,post);total=sum(d["actual_W_applied_norm_sum"]for d in doses)
                allarms[mode]=dict(summary=sm,total_W_path=total,unknown=[dict(key=k,actual=r["actual"]["decision_ids"],learned_eos=r["actual"]["learned_eos"])for k,r in unknown.items()])
                ro=core.dendritic_plateau_readout
                log(dict(stage="arm_terminal",status="COMPLETE",summary=sm,doses=doses,total_W_path=total,rows=len(gate.rows),row_keys=[sorted(map(repr,r))for r in gate.rows],
                         row_poles=[g11.rn.cap.tensor(q)for q in ro.w_ca3_attractors],trace_statuses=[ro.episode_trace_status(i)for i in range(len(gate.rows))],owner=nr.digest(core)))
            finally:
                restore();log(dict(stage="arm_restored",owner=owner,W=W,clock=tick))
        c=allarms["source_cue"]["total_W_path"];s=allarms["common_cue_sham"]["total_W_path"]
        dose_matched=max(c,s)>0 and abs(c-s)<=.05*max(c,s)
        emit(dict(stage="terminal",status="COMPLETE",arms=allarms,actual_W_path_matched=dose_matched,same_owner=nr.digest(core)==owner,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=[ph.SEED],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    verify_donor();req(g11.rn.ar.available()>=5033165,"donor pre-owner MemAvailable floor");req(g11.rn.ar.available()>=SCALE_START_FLOOR_KIB,"additional prospective scale pre-owner MemAvailable floor")
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            line=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(line.encode());req(written<=768*1024**2,"bounded log");f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
