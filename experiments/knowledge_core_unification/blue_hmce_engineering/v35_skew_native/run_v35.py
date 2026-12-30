#!/usr/bin/env python3
"""V35 fixed reversible role transform vs source/common/deranged sham, one actual map."""
from __future__ import annotations
import argparse,hashlib,json,random,resource,time,pickle
from pathlib import Path
import numpy as np
import run_g11 as g11
import source_hidden as sh
import panel_v35 as ph
import source_skew_v35 as carrier

DONOR_SHA="29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde"
ARMS=carrier.ARMS
EOS=50256
def req(v,m):
    if not v:raise RuntimeError(m)
def verify_donor():
    req(hashlib.sha256(Path(g11.__file__).read_bytes()).hexdigest()==DONOR_SHA,"exact immutable G11 donor")
    g11.verify_pins()
    root=Path(__file__).resolve().parent;pins=json.loads((root/"V35_DEPS_SHA256.json").read_text());req(all(hashlib.sha256((root/n).read_bytes()).hexdigest()==v for n,v in pins.items()),"exact donor and fixed skew source dependency pins")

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

def summary(rows,pre,post):
    def eventful(r):return bool(r["ranks"]and r["ranks"][0]["eventful"])
    def acquired(k):
        a,b=pre[k],post[k]
        return not a["exact"]and eventful(a)and a["ranks"][0]["winner"]!=a["expected"][0]and b["exact"]
    strata={}
    for st in ph.STAGES:
        rs=[x for x in rows if x["stratum"]==st];keys=[x["key"]for x in rs]
        req(len(keys)==8,"exact stratum")
        strata[st]=dict(n=8,pre_exact=sum(bool(pre[k]["exact"])for k in keys),pre_eventful_wrong=sum(eventful(pre[k])and pre[k]["ranks"][0]["winner"]!=pre[k]["expected"][0]for k in keys),
                         post_exact=sum(bool(post[k]["exact"])for k in keys),post_eventful=sum(eventful(post[k])for k in keys),
                         post_learned_eos=sum(bool(post[k]["actual"]["learned_eos"])for k in keys),strict_acquired=sum(acquired(k)for k in keys))
    links={}
    for name in ph.NAMES:
        for role in sh.ROLES:
            rr=[x for x in rows if x["reference"]==name and x["role"]==role]
            req(len(rr)==4 and {x["stratum"]for x in rr}==set(ph.STAGES)and len({x["response"]for x in rr})==1,"four exact link realizations")
            ks=[x["key"]for x in rr];links[f"{name}/{role}"]=dict(target=rr[0]["response"],target_ids=rr[0]["response_ids"],cases=ks,exact_count=sum(bool(post[k]["exact"])for k in ks),acquired_count=sum(acquired(k)for k in ks),
                                all_four_exact=all(post[k]["exact"]for k in ks),all_four_acquired=all(acquired(k)for k in ks))
    identities={}
    for name in ph.NAMES:
        a,b=links[f"{name}/sender"],links[f"{name}/recipient"]
        req(a["target"]!=b["target"],"two different hidden role facts")
        identities[name]=dict(sender=a["target"],recipient=b["target"],both_distinct_roles_all_four_exact=a["all_four_exact"]and b["all_four_exact"],both_distinct_roles_all_four_acquired=a["all_four_acquired"]and b["all_four_acquired"])
    return dict(strata=strata,links=links,identities=identities,
                complete_acquired_links=sum(x["all_four_acquired"]for x in links.values()),
                complete_distinct_role_identities=[k for k,x in identities.items()if x["both_distinct_roles_all_four_acquired"]])

def pre_hash(r):
    # Exclude evaluation target/rank metadata, include actual native outputs,
    # raw event geometry, actual score bytes by SHA and pristine owner/W.
    x=r["actual"]
    facts=dict(decisions=x["decision_ids"],observed=x["observed_output"],learned_eos=x["learned_eos"],physical_ticks=x["physical_ticks"],
               scores=[(a["score_f32_sha256"],a["winner"],a["eventful"])for a in r["ranks"]],events=r["events"],geometry=r["geometry"],
               owner=r["owner_after"],W=r["W_after"],side=r["sidecar_after"])
    return hashlib.sha256(json.dumps(facts,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def run(a,emit):
    verify_donor();req(a.seed==ph.SEED,"prospective fresh seed")
    sources={};base={}
    for mapping in ph.MAPS:sources[mapping],base[mapping]=ph.inventory(mapping)
    S=sources["M0"];req(S==sources["M1"],"same exact source inventory across mirror teachers")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=g11.rn.ar.source(a.repo.resolve(),a.assets.resolve())
    sh.install(g11)
    old_transport,carrier_contract=carrier.install(g11,S)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();req(g11.rn.ar.available()>=5033165,"bounded native start")
    def guard():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and g11.rn.ar.available()>=1572864,"bounded disposable native scope")
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        A={mapping:g11.rn.ar.freeze(core,b)for mapping,b in base.items()}
        for mapping,data in A.items():
            req(len(data)==34 and all(not(set(r["prompt_ids"])&set(ph.LABEL_IDS))for r in data),"hidden labels absent actual source BPE")
            req(all(r["response"] is None or list(r["response_ids"])==[ph.LABEL_IDS[ph.LABELS.index(r["response"])]]for r in data),"exact singleton hidden role teacher label")
        req(all(x["prompt_ids"]==y["prompt_ids"]for x,y in zip(A["M0"],A["M1"])),"same actual mirror source BPE")
        req(all(x["response"]!=y["response"]for x,y in zip(A["M0"],A["M1"])if x["response"]),"distinct mirror role label on each known source")
        witnesses=[]
        for s in S:
            actual,witness=sh.source_bpe(core,s);witnesses.append(dict(source=s.source_id,prompt_ids=actual,source_witness=witness))
        owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);snap=core.export_runtime_state();sp=nr.data_sha256(snap);tick=int(core.chemistry.tick)
        tstate=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def rng_sha():return hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state(),torch.get_rng_state().numpy().tobytes()),protocol=5)).hexdigest()
        rng=rng_sha();req(core.moe_cortex.n_columns==4 and core.moe_cortex.neurons_per_column==256 and core.moe_cortex.n_in==64 and list(core.spiking_language_loop.w_projector.shape)==[516,50257],"exact native interface")
        req(len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and tick==0 and getattr(core,"ca3_contrast_memory",None)is None,"fresh native owner without alternate memory")
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(nr.digest(core)==owner and nr.data_sha256(snap)==sp and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick and rng_sha()==rng,"exact pristine native owner/RNG restoration")
        emit(dict(stage="start",seed=a.seed,runtime=g11.rn.ar.RUNTIME,pins={m.__name__:v for m,v in g11.PINS.items()},cases_by_mapping=A,source_witnesses=witnesses,arms=ARMS,owner=owner,W=W,angle=g11.ANGLE,dose_tolerance=.05,
                  protocol="V35_fixed_shared_skew_single_map",mapping_actual="M0",carrier_contract=carrier_contract,actual_shape=[4,256],actual_W_shape=[516,50257],rng_sha=rng,source_authority="supplied_literal_grammar_both_participants_no_teacher_badge"))
        allarms={}
        for mode in ARMS:
            mapping="M0";arm=mode
            guard();restore();log=lambda r:emit(dict(r,arm=arm,mapping=mapping,native_mode=mode))
            data=A[mapping];rows=[r for r in data if r["response"]is not None];neg=[r for r in data if r["response"]is None]
            req(len(rows)==32 and len(neg)==2,"exact split")
            gate=g11.Gate(core,S,"keyed",log,capacity=32,key_fn=sh.source_key,parse_fn=sh.literal)
            pre=g11.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"pre",mode,gate,S,log,guard)
            doses=[]
            try:
                for wave in (1,2,3):
                    schedule=ph.schedule(data,wave);scope=g11.rn.ar.PositionScope(core.spiking_language_loop,"stock_observe")
                    with gate.scope([r["key"]for r in schedule]),g11.source_scope(core,gate,S,mode,log,True),g11.rn.a2917.observe_training(core,Flat,"stock",schedule,wave,log,nr,guard):
                        t=g11.rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
                    req(t["physical_ticks"]==240,"fixed actual native teacher clock")
                    doses.append(dict(physical_ticks=t["physical_ticks"],scored=t["scored"],eventless=t["eventless"],actual_W_applied_norm_sum=sum(float(r["w_applied"])for r in scope.rows),
                                     actual_mesh_vector_encoder_applied_norm_sum=sum(float(r["actual_applied_norm"])for r in scope.rows),actual_temporal_applied_norm_sum=sum(float(r["temporal_applied"])for r in scope.rows),actual_mesh_applied_norm_sum=sum(float(r["mesh_applied"])for r in scope.rows)))
                post=g11.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"post",mode,gate,S,log,guard)
                unknown=unknown_panel(core,neg,ids,nr,observe,GenerationCase,score_raw,mode,gate,S,log,guard)
                sm=summary(rows,pre,post);total=sum(d["actual_W_applied_norm_sum"]for d in doses)
                allarms[arm]=dict(summary=sm,total_W_path=total,unknown=[dict(key=k,actual=r["actual"]["decision_ids"],learned_eos=r["actual"]["learned_eos"])for k,r in unknown.items()])
                ro=core.dendritic_plateau_readout
                log(dict(stage="arm_terminal",status="COMPLETE",summary=sm,doses=doses,total_W_path=total,rows=len(gate.rows),row_keys=[sorted(map(repr,r))for r in gate.rows],
                         row_poles=[g11.rn.cap.tensor(q)for q in ro.w_ca3_attractors],trace_statuses=[ro.episode_trace_status(i)for i in range(len(gate.rows))],owner=nr.digest(core)))
            finally:
                restore();log(dict(stage="arm_restored",owner=owner,W=W,clock=tick,rng_sha=rng_sha()))
        dose={};c=allarms["skew_fixed"]["total_W_path"]
        for mode in ARMS:
            if mode=="skew_fixed":continue
            s=allarms[mode]["total_W_path"];dose[mode]=dict(matched=max(c,s)>0 and abs(c-s)<=.05*max(c,s),relative_difference=abs(c-s)/max(c,s)if max(c,s)>0 else None)
        emit(dict(stage="terminal",status="COMPLETE",arms=allarms,actual_W_path_matched=dose,same_owner=nr.digest(core)==owner and rng_sha()==rng,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
    finally:
        core.close();g11.transport=old_transport

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--seed",type=int,choices=[ph.SEED],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    verify_donor();req(g11.rn.ar.available()>=5033165,"donor pre-owner MemAvailable floor")
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            line=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n";written+=len(line.encode());req(written<=768*1024**2,"bounded log");f.write(line);f.flush()
        try:run(a,emit)
        except BaseException as e:emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
