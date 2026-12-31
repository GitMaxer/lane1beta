"""Actual sense-qualified HKB M fact -> early physical carrier with matched sham."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from .fixture import fixture
from ..purple_vsa2_sense_hkb_query_p127.native import ACTORS,PREDS
from ..purple_vsa2_sense_hkb_query_p127.bridge import Reader
from ..purple_vsa2_context_consensus_p125.multi import read_multi
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_residual.role_block_bridge import arrange_slots
from ..global_merge.native_memory_response import unit
from ..blue_distributed_tangent.gram_sham import compile_sham,interact
from ..hkb.contract import decode,encode,INDEX
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

SEEDS=(10461,10463)
STATES=((0,0),(0,2),(2,0),(2,2))
WORDS=({"0":("falling","declining"),"2":("rising","growing")},
       {"0":("low","minor"),"2":("high","major")})
AXES=(INDEX["trend"],INDEX["warning"])
LAYERS=("router","gate","spikes","mesh","l5")
ARMS=("stock","role_only","direct","learned","sham")
GAIN=.5

def trial(core,seed,torch):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    owner,reader,_,apply,fact,lanes=fixture(core,seed);G,L,D,S,J,C,N=lanes
    # Four independently observed source surface variants, same typed
    # sense/actor address; no target or fact value in source query.
    sources=[]
    for mid,passive in (("called",0),("was called by",1)):
        for marker in (" by phone"," over the telephone"):
            a,b=(ACTORS[0],"Witness") if not passive else ("Witness",ACTORS[0])
            sources.append(capture(core,a,b,mid,marker+"."))
    # order is active forms (cal), passive forms (held)
    qv=[];rv=[]
    for text,v,s,h in sources:
        rec=ContextReceipt.from_observation("plain",h,v,s)
        cand=read_multi(G,L,D,S,J,C,v,s,rec,expected_source=h,
                       expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,C.pin))
        assert cand.status=="candidate_only" and cand.sense=="call-contact"
        raw=arrange_slots(v,s,cand.role)
        _,mid,_=segments(v,s);matches=set()
        for rule in G.rules:
            if rule.actor!=cand.role or len(mid)<=len(rule.before)+len(rule.after) or mid[:len(rule.before)]!=rule.before or rule.after and mid[-len(rule.after):]!=rule.after:continue
            span=mid[len(rule.before):len(mid)-len(rule.after)]
            if L.read("predicate",span)==cand.lexical:matches.add(span)
        assert len(matches)==1
        action=unit(np.mean(next(iter(matches)),axis=0))
        role=unit(np.roll(unit(raw[:64]),7)+np.roll(unit(raw[64:128]),29)+np.roll(action,43))
        qv.append(stimulus(text));rv.append(role)
    qv=np.array(qv);rv=np.array(rv)
    # Learned only from independent observed value spans (two lexical
    # witnesses per endpoint). Same vocabulary, different source families.
    def span_vec(text,word):
        ids=tuple(core.encode_text(text));w=tuple(core.encode_text(word))
        hit=[i for i in range(len(ids)-len(w)+1) if ids[i:i+len(w)]==w];assert len(hit)==1
        a=hit[0]
        return unit(np.mean([core.get_vec64(t).detach().float().cpu().numpy() for t in ids[a:a+len(w)]],axis=0,dtype=float))
    V=[];fitpins=[]
    for axis,ws in enumerate(WORDS):
        prot={}
        for val,terms in ws.items():
            rows=[]
            for j,word in enumerate(terms):
                text=("Recorded "+("trend" if axis==0 else "warning")+" is " if j==0 else "Observed "+("tendency" if axis==0 else "alert")+" was ")+word+"."
                rows.append(span_vec(text,word));fitpins.append(sha256(text.encode()).hexdigest())
            prot[int(val)]=unit(np.mean(rows,axis=0))
        V.append(prot)
    theta=sha256(np.stack([V[i][j] for i in (0,1) for j in (0,2)]).astype("<f8").tobytes()).hexdigest()
    assert len(set(fitpins))==8
    def field_code(rows):
        d={i:p for i,_,p in rows};assert set(d)==set(AXES)
        vals=[]
        for i,k in enumerate(AXES):
            p=d[k];assert p[1]==0.
            vals.append(p[0]*V[i][0]+p[2]*V[i][2])
        return unit(np.roll(vals[0],11)+np.roll(vals[1],37))
    memory_codes=[];memory_receipts=[];partial_refusals=0;direction_key=None
    for epoch,state in enumerate(STATES):
        if epoch:
            def revision(w):
                x=decode(fact(0,0,0,w,epoch))
                x["after"]={"trend":vertex(state[0]),"warning":vertex(state[1])}
                x["after_levels"]={"trend":5,"warning":12}
                return encode(x)
            owner.revise((revision(0),),expected_digest=owner.digest())
            assert apply(reader,sources[0],"plain").status=="stale_owner"
            partial=Reader.compile(owner,PREDS,expected_owner=owner.digest())
            r=apply(partial,sources[0],"plain")
            # A graph identity may still be observed while a facet is
            # disputed; never create a complete field code from partial M.
            if r.status=="observed_in_scope":
                status,p=partial.m256.recover(r.key)
                assert status!="recovered" or set(i for i,_,_ in p.rows)!=set(AXES)
            partial_refusals+=1
            owner.revise((revision(1),),expected_digest=owner.digest())
            reader=Reader.compile(owner,PREDS,expected_owner=owner.digest())
        codes=[]
        for c in sources:
            res=apply(reader,c,"plain")
            assert res.status=="observed_in_scope" and res.identity=="target-0-0-0" and not res.execution_permitted
            if direction_key is None:direction_key=res.key
            assert res.key==direction_key
            a,b=reader.m256.recover(res.key),reader.m512.recover(res.key)
            assert a[0]==b[0]=="recovered"
            da={i:p for i,_,p in a[1].rows};db={i:p for i,_,p in b[1].rows}
            for axis,ix in enumerate(AXES):
                np.testing.assert_allclose(da[ix],vertex(state[axis]),rtol=0.,atol=1e-8)
                np.testing.assert_allclose(da[ix],db[ix],rtol=0.,atol=1e-8)
            codes.append(field_code(a[1].rows))
        assert all(np.array_equal(c,codes[0]) for c in codes)
        memory_codes.append(codes[0]);memory_receipts.append(dict(owner=owner.digest(),m256=reader.m256.generation,m512=reader.m512.generation))
    memory_codes=np.array(memory_codes)
    assert len(set(x["owner"] for x in memory_receipts))==4
    direct_codes=[]
    for i in range(4):
        row=[]
        for d,e in STATES:
            w1,w2=WORDS[0][str(d)][i%2],WORDS[1][str(e)][i%2]
            text=("Calibration reading" if i<2 else "Held measurement")+" is "+w1+" with "+w2+" warning."
            row.append(unit(np.roll(span_vec(text,w1),11)+np.roll(span_vec(text,w2),37)))
        direct_codes.append(row)
    shaminfo=compile_sham(np.concatenate((qv,rv)),seed+68001);assert shaminfo is not None
    rotation,rank,dim=shaminfo
    arrays={k:[] for k in ARMS}
    for i,q in enumerate(qv):
        rows={k:[] for k in ARMS};r=rv[i]*np.linalg.norm(q)
        for j in range(4):
            codes={"stock":q,"role_only":r,
                   "direct":interact(r,direct_codes[i][j],GAIN),
                   "learned":interact(r,memory_codes[j],GAIN),
                   "sham":interact(r,rotation@memory_codes[j],GAIN)}
            for mode,z in codes.items():rows[mode].append(np.stack([z]*2+[q]*6))
        for mode,k in rows.items():arrays[mode].append(k)
    arrays={m:np.asarray(v) for m,v in arrays.items()}
    for x in arrays.values():np.testing.assert_allclose(np.linalg.norm(x,axis=-1),np.broadcast_to(np.linalg.norm(qv,axis=1)[:,None,None],(4,4,8)),atol=1e-7,rtol=0.)
    a,b=(arrays[m].reshape(-1,64) for m in ("learned","sham"))
    gram=float(np.max(abs(a@a.T-b@b.T)));fa,fb=a.astype("<f4").astype(float),b.astype("<f4").astype(float)
    gram32=float(np.max(abs(fa@fa.T-fb@fb.T)));assert gram<=1e-9 and gram32<=1e-6
    base=core.export_runtime_state();pin=digest()
    tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
    clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
        assert digest()==pin
    def run(seq):
        nonlocal ticks
        restore();result={k:[] for k in LAYERS}
        for v in seq:
            x=torch.as_tensor(v,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            for k,v in (("router",f.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(v.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8)
        ticks+=8
        return {k:np.stack(v) for k,v in result.items()}
    response={}
    for mode in ARMS:
        outputs={k:[] for k in LAYERS}
        for row in arrays[mode]:
            group={k:[] for k in LAYERS}
            for seq in row:
                o=run(seq)
                for k,v in o.items():group[k].append(v)
            if mode in ("stock","role_only"):
                assert all(all(np.array_equal(x,row[0]) for x in row) for row in group.values())
            for k,v in group.items():outputs[k].append(v)
        response[mode]={k:np.asarray(v) for k,v in outputs.items()}
        print(seed,mode,ticks,flush=True)
    stats={}
    for mode,out in response.items():
        stats[mode]={}
        for k,r in out.items():
            z=r.reshape(4,4,-1);dp=response["direct"][k].reshape(4,4,-1)
            centres=dp[:2].mean(0);correct=wrong=refused=0;corr=[]
            for row,ref in zip(z[2:],dp[2:]):
                for j,v in enumerate(row):
                    dr=((centres-v)**2).sum(-1)
                    if np.sort(dr)[1]-np.sort(dr)[0]<=1e-12:refused+=1
                    elif int(np.argmin(dr))==j:correct+=1
                    else:wrong+=1
                for a in range(4):
                    for b in range(a+1,4):
                        d=row[a]-row[b];e=ref[a]-ref[b]
                        if np.linalg.norm(d)>1e-12 and np.linalg.norm(e)>1e-12:corr.append(float(unit(d)@unit(e)))
            stats[mode][k]=dict(correct=correct,wrong=wrong,refused=refused,signed_median=float(np.median(corr)) if corr else None,
                                 differing_pairs=len(corr),sha256=sha256(r.astype("<f4").tobytes()).hexdigest())
    restore()
    def s(m,k):return stats[m][k]
    gate=(s("direct","mesh")["correct"]>=6 and all(s("learned",k)["correct"]>=6 and s("learned",k)["correct"]>=s("sham",k)["correct"]+2 and s("learned",k)["wrong"]<=s("sham",k)["wrong"] for k in ("mesh","spikes")))
    return dict(seed=seed,ticks=ticks,owner_pin=pin,theta=theta,source_fit_sha256=sha256("".join(fitpins).encode()).hexdigest(),
                memory_receipts=memory_receipts,partial_field_refusals=partial_refusals,gram=gram,native_gram=gram32,
                sham_rank=rank,sham_complement=dim,rollback_exact=True,metrics=stats,gate=bool(gate))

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
            a.out.write_text(json.dumps(dict(scope="P129_actual_source_sense_M_early_fact_delivery",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
