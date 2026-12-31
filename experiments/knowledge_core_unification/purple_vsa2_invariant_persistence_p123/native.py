"""Actual BPE structural sidecar lifecycle, exact reference and lifecycle timing."""
import argparse,json,random,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from .persist import PersistentBinding
from ..purple_vsa2_witnessed_invariants_p115.bridge import InvariantBinding
from ..purple_vsa2_witnessed_invariants_p115.native import vector,SCOPE,CONTEXT,SENSOR
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from ..global_merge.experience_core import ExperienceCore,Experience
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import decode,encode
from ..hkb.relation_example import event
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10397,10403)
NAMES=(("Alice","Bob"),("Carol","David"),("Erin","Frank"),("Grace","Henry"))
VERBS=("helped","greeted","noticed","admired","reassured","examined","welcomed","applauded",
       "remembered","understood","supported","visited","thanked","recognized","confirmed","encouraged")

def trial(core,seed,n):
    owner=ExperienceCore(KnowledgeBody("persist-lab",["subject","sensor"],{"sense":("agent","patient")}),"persist-lab",scope=SCOPE)
    binding=InvariantBinding(InvariantAtlas("persist-lab",CONTEXT,SENSOR))
    F=[];C=[];points=[]
    def src(a,b,verb,scope,point_override=None):
        text,v,s,h=capture(core,a,b,verb,SCOPES[scope])
        packet=event("input-"+h,"group-"+h,"subject","sense","sensor",source="raw-"+h,
                     scope=SCOPE,context=CONTEXT,time=0)
        return Experience(packet,SENSOR,vector(v,s) if point_override is None else point_override)
    cells=tuple((verb,scope) for verb in VERBS[:n//3] for scope in SCOPES)
    for verb,scope in cells:
        for i,(a,b) in enumerate(NAMES):
            e=src(a,b,verb,scope);(F if i<2 else C).append(e)
            if i==0:points.append(e.point)
            else:assert points[-1]==e.point
    assert len(set(points))==n
    owner.revise(tuple(e.packet for e in F+C),expected_digest=owner.digest())
    binding=binding.acquire(owner,F,C,(),expected_owner=owner.digest(),expected_atlas=binding.atlas.digest())
    original=PersistentBinding.seal(owner,binding,expected_owner=owner.digest())
    snap=original.snapshot()
    def compare(p,b):
        old=[];new=[];q=None
        for _ in range(3):
            start=time.perf_counter();a=b.refresh(owner,expected_owner=owner.digest());old.append(time.perf_counter()-start)
            start=time.perf_counter();q=p.refresh(owner,expected_owner=owner.digest());new.append(time.perf_counter()-start)
            assert a.atlas.snapshot()==q.atlas.snapshot()
            for point in points:
                assert a.read(owner,point,SCOPE,CONTEXT,SENSOR)==q.read(owner,point,SCOPE,CONTEXT,SENSOR)
                assert q.read(owner,point,"foreign",CONTEXT,SENSOR).status=="wrong_scope"
        return q,dict(reference_s=statistics.median(old),optimized_s=statistics.median(new),cells=n)
    s,before=compare(original,binding);old_ids=[s.read(owner,x,SCOPE,CONTEXT,SENSOR).space for x in points]
    assert len(set(old_ids))==n and None not in old_ids
    # Select every other cell and one fit receipt. Add unrelated admitted
    # external source, revise one surviving cell's source packet independently.
    _,body=owner.views()
    pins=tuple(_receipt(body._active[decode(F[2*i].packet)["source"]][0]) for i in range(0,n,2))
    rev=decode(F[2].packet);rev["revision"]=1;rev["present"]=False
    unrelated=src("Kara","Lukas","met","plain")
    owner.revise((encode(rev),unrelated.packet),revocations=pins,expected_digest=owner.digest())
    assert s.read(owner,points[0],SCOPE,CONTEXT,SENSOR).status=="stale_owner"
    restored=PersistentBinding.restore(snap,owner,expected_owner=owner.digest())
    q,after=compare(restored,binding)
    affected=set(range(0,n,2))|{1}
    for i,x in enumerate(points):
        r=q.read(owner,x,SCOPE,CONTEXT,SENSOR)
        if i in affected:assert r.status=="insufficient_support"
        else:assert r.space==old_ids[i]
    # An independently admitted contrast attestation targets existing
    # numeric cell; only that cell blocks, then revoke restores.
    idx=3
    contrast=src("Lara","Maksim","kept","plain",point_override=points[idx])
    owner.revise((contrast.packet,),expected_digest=owner.digest())
    binding=InvariantBinding(q.atlas,binding.pins).acquire(owner,(),(),(contrast,),
                      expected_owner=owner.digest(),expected_atlas=q.atlas.digest())
    attached=PersistentBinding.seal(owner,binding,expected_owner=owner.digest())
    t,_=compare(attached,binding)
    assert t.read(owner,points[idx],SCOPE,CONTEXT,SENSOR).status=="contrast_conflict"
    _,body=owner.views();pin=_receipt(body._active[decode(contrast.packet)["source"]][0])
    owner.revise(revocations=(pin,),expected_digest=owner.digest())
    t,_=compare(attached,binding)
    assert t.read(owner,points[idx],SCOPE,CONTEXT,SENSOR).space==old_ids[idx]
    cold=ExperienceCore.restore(owner.snapshot())
    p=PersistentBinding.restore(attached.snapshot(),cold,expected_owner=cold.digest())
    assert p.refresh(cold,expected_owner=cold.digest()).atlas.snapshot()==t.atlas.snapshot()
    return dict(seed=seed,cells=n,sources=4*n,physical_ticks=0,batch_revocations=len(pins),revision=1,
                retained=n-len(affected),affected=len(affected),before=before,after=after,
                snapshot_bytes=len(snap),owner_bytes=len(owner.snapshot()),exact=True,cold_restore=True,contrast_lifecycle=True,
                gate=before["optimized_s"]<before["reference_s"] and after["optimized_s"]<after["reference_s"])

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out=[]
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            for n in (12,48):
                r=trial(core,seed,n);assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
                out.append(r);print(r,flush=True)
                a.out.write_text(json.dumps(dict(scope="P123_actual_input_invariant_persistence",runtime=runtime,assets=ASSETS,rows=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
