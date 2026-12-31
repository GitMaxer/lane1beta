"""P120: actual source-qualified role encoding and isometric causal control."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit,read,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from ..global_merge.native_memory_response import unit
from ..blue_distributed_tangent.gram_sham import compile_sham,interact
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer

SEEDS=(10361,10363)
PAIRS=(("Zara","Otto"),("Ari","Cora"))
FORMS=(("helped",0),("certainly helped",0),("was helped by",1),("was certainly helped by",1))
ARMS=("stock","direct_role","bound75","sham75")
LAYERS=("router","gate","spikes","mesh","l5")
GAIN=.75

def trial(core,seed,torch):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    codec=ThetaGammaSpikingPhaseMultiplexer(d_vec=64,n_gamma_slots=6,bins_per_gamma=20)
    names=codec.ROLE_SLOT_NAMES
    fitrows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","greeted"),("Carol","David","noticed"),
                                  ("Erin","Frank","noticed"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,v2,s2,h2=capture(core,b,a,"was "+verb+" by",".")
        fitrows.append(Pair("grammar-"+str(i),h,h2,segments(v,s)[1],segments(v2,s2)[1],0,1))
    G=fit(fitrows)
    M=Memory();source_rows=[]
    def anchor(a,b,mid,suffix,kind,label,group):
        nonlocal M
        _,v,s,h=capture(core,a,b,mid,suffix)
        _,midspan,post=segments(v,s)
        e=Observation(h,group,kind,midspan if kind=="predicate" else post,label)
        source_rows.append(e);M=M.write(e,expected_digest=M.digest)
    for i,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
        anchor(a,b,"helped",".","predicate","helped","predicate-"+str(i))
    for i,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
        anchor(a,b,"certainly helped",".","predicate","helped","modified-"+str(i))
    for i,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
        anchor(a,b,"met",".","scope","plain","scope-"+str(i))
    def qualified(c,m=M,context="plain",wrongpin=False):
        text,v,s,h=c
        rec=ContextReceipt.from_observation(context,h,v,s)
        q=read(G,m,v,s,rec,expected_grammar=G.digest,expected_memory=m.digest,expected_source=("0"*64 if wrongpin else h))
        assert not q.execution_permitted and not q.fact_authority
        if q.status!="candidate_only":return q,None
        raw=arrange_slots(v,s,q.role)
        assert q.vector_sha==sha256(np.asarray(raw,dtype="<f8").tobytes()).hexdigest()
        _,mid,_=segments(v,s);matched=set()
        for rule in G.rules:
            if rule.actor!=q.role or len(mid)<=len(rule.before)+len(rule.after):continue
            if mid[:len(rule.before)]!=rule.before:continue
            if rule.after and mid[-len(rule.after):]!=rule.after:continue
            span=mid[len(rule.before):len(mid)-len(rule.after)]
            if m.read("predicate",span)==q.predicate:matched.add(span)
        assert len(matched)==1
        span=next(iter(matched))
        av,pv=unit(raw[:64]),unit(raw[64:128]);verb=unit(np.mean(span,axis=0))
        data={names[0]:torch.as_tensor(av),names[1]:torch.as_tensor(verb),names[2]:torch.as_tensor(pv)}
        raster,_=codec.encode_roles_into_theta_spike_train(data)
        decoded,report=codec.decode_roles_from_theta_spike_train(raster,return_report=True)
        assert int(raster.count_nonzero())==192 and all(report["roles"][k]["available_neurons"]==64 for k in data)
        A,V,P=(unit(decoded[n].detach().float().cpu().numpy().astype(float)) for n in names[:3])
        return q,unit(np.roll(A,7)+np.roll(P,29)+np.roll(V,43))
    cues=[];codes=[];pins=[];qualified_count=0
    for pair in PAIRS:
        for mid,passive in FORMS:
            for direction in (0,1):
                agent=pair[direction];patient=pair[1-direction]
                a,b=(patient,agent) if passive else (agent,patient)
                c=capture(core,a,b,mid,".")
                q,z=qualified(c)
                assert q.status=="candidate_only" and q.role==passive and q.predicate=="helped" and q.scope=="plain"
                cues.append(stimulus(c[0]));codes.append(z);pins.append(c[3]);qualified_count+=1
    assert len(set(pins))==16
    assert not set(pins)&({e.source for e in source_rows}|{p.source_a for p in fitrows}|{p.source_b for p in fitrows})
    cues=np.array(cues);codes=np.array(codes)
    shaminfo=compile_sham(cues,seed+64111);assert shaminfo is not None
    rotation,rank,dim=shaminfo
    mixed=np.array([interact(x,z,GAIN) for x,z in zip(cues,codes)])
    sham=np.array([interact(x,rotation@z,GAIN) for x,z in zip(cues,codes)])
    gram=float(np.max(abs(mixed@mixed.T-sham@sham.T)))
    a,b=mixed.astype("<f4").astype(float),sham.astype("<f4").astype(float)
    gram32=float(np.max(abs(a@a.T-b@b.T)));assert gram<=1e-9 and gram32<=1e-6
    direct=codes*np.linalg.norm(cues,axis=1)[:,None]
    arrays=dict(stock=cues,direct_role=direct,bound75=mixed,sham75=sham)
    for v in arrays.values():np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.linalg.norm(cues,axis=1),atol=1e-7,rtol=0.)
    # For refusal controls, compute all cue vectors before physical owner pin.
    unknown=capture(core,"Zara","Otto","admired",".")
    known=capture(core,"Zara","Otto","helped",".")
    revoked=M.revoke(source_rows[0].source,source_rows[0].revision,expected_digest=M.digest)
    controls=[("unknown",unknown,qualified(unknown)),("foreign_scope",known,qualified(known,context="imagined")),
              ("stale_source",known,qualified(known,wrongpin=True)),("revoked",known,qualified(known,m=revoked))]
    control_cues={label:stimulus(c[0]) for label,c,(_,z) in controls}
    assert all(z is None and q.status!="candidate_only" for _,_,(q,z) in controls)
    base=core.export_runtime_state();pin=digest()
    tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
    clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
        assert digest()==pin
    def run(vec):
        nonlocal ticks
        restore();result={k:[] for k in LAYERS}
        x=torch.as_tensor(vec,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for _ in range(8):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            for k,v in (("router",f.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(v.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8)
        ticks+=8
        return {k:np.stack(v) for k,v in result.items()}
    def eval_rows(x):
        correct=wrong=refused=0
        for pair in x:
            centres=pair[:2].mean(0)
            for form in pair[2:]:
                for j,v in enumerate(form):
                    dr=((centres-v)**2).sum(-1)
                    if abs(dr[0]-dr[1])<=1e-12:refused+=1
                    elif int(np.argmin(dr))==j:correct+=1
                    else:wrong+=1
        return dict(correct=correct,wrong=wrong,refused=refused)
    result={}
    for mode in ARMS:
        outputs={k:[] for k in LAYERS}
        for v in arrays[mode]:
            o=run(v)
            for k,a in o.items():outputs[k].append(a)
        met={}
        for k,r in outputs.items():
            a=np.asarray(r);x=a.reshape(2,4,2,-1);summed=a.sum(1).reshape(2,4,2,-1)
            met[k]=dict(trajectory=eval_rows(x),integrated=eval_rows(summed),
                        distinct_trajectory=sum(not np.array_equal(v[0],v[1]) for row in x for v in row),
                        sha256=sha256(a.astype("<f4").tobytes()).hexdigest())
        result[mode]=met
        print(seed,mode,{k:v["trajectory"]["correct"] for k,v in met.items()},flush=True)
    refused={}
    for label,_,(q,z) in controls:
        v=control_cues[label];a=run(v);b=run(v if z is None else interact(v,z,GAIN))
        assert all(np.array_equal(a[k],b[k]) for k in LAYERS)
        refused[label]=q.status
    restore()
    def score(m,k):return result[m][k]["trajectory"]
    d,b,s=score("direct_role","mesh"),score("bound75","mesh"),score("sham75","mesh")
    gate=(d["correct"]>=6 and b["correct"]>=6 and b["correct"]>=s["correct"]+2 and b["wrong"]<=s["wrong"]
          and score("bound75","spikes")["correct"]>=6)
    return dict(seed=seed,ticks=ticks,owner_pin=pin,grammar=G.digest,memory=M.digest,source_count=qualified_count,
                source_sha256=sha256("".join(pins).encode()).hexdigest(),gram_delta=gram,native_gram_delta=gram32,
                sham_rank=rank,sham_complement=dim,rollback_exact=True,refused_exact_stock=refused,metrics=result,gate=bool(gate))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=trial(core,seed,torch);out[str(seed)]=r
            a.out.write_text(json.dumps(dict(scope="P120_native_qualified_role_whole_gram",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
