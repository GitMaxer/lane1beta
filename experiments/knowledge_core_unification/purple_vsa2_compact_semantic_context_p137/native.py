"""Actual P136 source qualification, compact vs full-hash exact coordinate."""
import argparse,json,random,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from .compact import Registry
from ..purple_vsa2_semantic_coordinates_p136.address import Registry as HashRegistry
from ..purple_vsa2_semantic_coordinates_p136.native import source_panel,CONTEXT,MISSING,CHANGE,WORDS,DOMAINS
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..hkb.superposition import Memory,_probe,values
from ..hkb.joint import factual
from ..purple_vsa2_sense_batch_p128.batch import BatchMemory
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10517,10519)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    rows,refused,pin=source_panel(core,seed)
    senses=tuple(sorted(f"sense-{i}-{d}" for i in range(48) for d in DOMAINS))
    regs={"hash":HashRegistry("sense-coords","semantic-rel",senses),"compact":Registry("sense-coords","semantic-rel",(CONTEXT,),senses)}
    assert Registry.restore(regs["compact"].snapshot())==regs["compact"]
    r=regs["compact"];p=r.digest()
    old={s:r.coordinate(CONTEXT,s,expected_schema=p) for s in senses}
    new=r.extend(contexts=("future-context",),senses=("future-sense",),expected_schema=p)
    assert all(new.coordinate(CONTEXT,s,expected_schema=new.digest())==v for s,v in old.items())
    gone=new.retire(CHANGE,expected_schema=new.digest())
    try:gone.coordinate(CONTEXT,CHANGE,expected_schema=gone.digest())
    except ValueError:pass
    else:raise AssertionError("retired address accessible")
    assert len(set(old.values()))==len(senses)
    ids=["actor","replacement"]+[f"target-{x}" for x in senses]
    owners={m:ExperienceCore(KnowledgeBody(m,ids,{"semantic-rel":("agent","patient")}),m,scope="plain") for m in regs}
    def packet(s,g,mode,rev=0,replacement=False):
        r=regs[mode];i=senses.index(s)
        return event("fact-"+s,"group-"+s+"-"+str(g),"actor",r.family,"replacement" if replacement else "target-"+s,
                     partition="fit",revision=rev,scope="plain",context=r.coordinate(CONTEXT,s,expected_schema=r.digest()),time=0,
                     after={"trend":vertex((i+rev)%3)},after_levels={"trend":i%63})
    for mode,o in owners.items():
        packets=[packet(s,g,mode) for s in senses if s!=MISSING for g in (0,1)]
        for i in range(0,len(packets),256):o.revise(tuple(packets[i:i+256]),expected_digest=o.digest())
    def evaluate(mode,width,reps=3):
        o=owners[mode];r=regs[mode];gen=o.digest();_,body,_,_,_=o._active()
        ts=time.perf_counter();m=Memory.acquire(body,(r.family,),width=width);compile_s=time.perf_counter()-ts
        out=None;times=[]
        for _ in range(reps):
            b=BatchMemory(m,"bulk_svd");q=[];t0=time.perf_counter()
            try:
                for h,sense,actor in rows:
                    key=r.key("plain",CONTEXT,0,sense,actor,expected_schema=r.digest())
                    f=factual(body,_probe(key))
                    if f.evidence.status!="observed":q.append((h,sense,f.evidence.status,None,None));continue
                    status,v=b.recover(key);assert status=="recovered"
                    a=values(v);np.testing.assert_allclose(a,values(f.paired),rtol=0.,atol=1e-8)
                    q.append((h,sense,"observed",f.evidence.identity,tuple(map(float,a))))
            finally:b.close()
            times.append(time.perf_counter()-t0)
            if out is not None:assert out==q
            out=q
        assert o.digest()==gen
        return out,dict(compile_s=compile_s,median_read_s=statistics.median(times),allocation=m.allocation(),owner_bytes=len(o.snapshot()))
    def parity(a,b):
        for x,y in zip(a,b):
            assert x[:4]==y[:4]
            if x[4] is not None:np.testing.assert_allclose(x[4],y[4],rtol=0.,atol=1e-8)
    base={};report=[]
    for width in (256,512):
        x,a=evaluate("hash",width);y,b=evaluate("compact",width);parity(x,y)
        assert all(z[2]=="unknown" if z[1]==MISSING else z[2]=="observed" and z[3]=="target-"+z[1] for z in y)
        base[width]=y;report.append(dict(width=width,before={"hash":a,"compact":b}))
    for mode,o in owners.items():
        o.revise((packet(CHANGE,0,mode,1,True),packet(CHANGE,1,mode,1,True)),expected_digest=o.digest())
    for i,width in enumerate((256,512)):
        x,a=evaluate("hash",width);y,b=evaluate("compact",width);parity(x,y)
        for oldrow,newrow in zip(base[width],y):
            if newrow[1]==CHANGE:assert newrow[3]=="replacement" and newrow[4]!=oldrow[4]
            else:parity([oldrow],[newrow])
        report[i]["after"]={"hash":a,"compact":b}
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    gate=not refused and all(z[stage]["compact"]["allocation"]["directory"]<=.8*z[stage]["hash"]["allocation"]["directory"] and
                            z[stage]["compact"]["allocation"]["payload"]<=1.1*z[stage]["hash"]["allocation"]["payload"]
                            for z in report for stage in ("before","after"))
    return dict(seed=seed,physical_ticks=0,source_qualified=len(rows),source_refused=refused,sense_pin=pin,
                schema_bytes=len(r.snapshot()),address_example_length=len(next(iter(old.values()))),
                reports=report,exact=True,stable_append=True,retired_refused=True,gate=bool(gate))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed)
        a.out.write_text(json.dumps(dict(scope="P137_actual_compact_semantic_coordinate",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()
