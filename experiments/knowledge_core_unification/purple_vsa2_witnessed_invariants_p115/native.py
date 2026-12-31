"""Actual Flat input-only lifecycle experiment; no physical ticks."""
import argparse,json,random
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np
from .bridge import InvariantBinding
from ..global_merge.experience_core import ExperienceCore,Experience
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import decode
from ..hkb.relation_example import event
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..purple_vsa2_compositional_source_p113.native import capture,HELD_PAIRS,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import segments,point
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10279,10283,10289)
SCOPE="laboratory";CONTEXT="mention-layout";SENSOR="ordered-spans-v1"
FORMS=("helped","was helped by","greeted","was greeted by")
NAMES=(("Alice","Bob"),("Carol","David"),("Erin","Frank"),("Grace","Henry"))
CELLS=tuple((f,s) for f in FORMS for s in SCOPES)

def vector(tokens,spans):
    _,mid,post=segments(tokens,spans)
    # Position-sensitive isometric component rotations + explicit distinct
    # channel offsets. No supplied label, relation ID, scope ID or name.
    a=sum(np.roll(v, (7*i+11)%64) for i,v in enumerate(mid))
    b=sum(np.roll(v, (13*i+37)%64) for i,v in enumerate(post))
    return point(a+b)

def raw(tokens):
    return point(np.asarray(tokens,dtype=float).mean(0))

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    body=KnowledgeBody("invariant-test",["subject","sensor"],{"sense":("agent","patient")})
    owner=ExperienceCore(body,"invariant-test",scope=SCOPE)
    binding=InvariantBinding(InvariantAtlas("invariant-test",CONTEXT,SENSOR))
    seq=0
    def observed(a,b,form,scope,point_override=None):
        nonlocal seq
        text,v,s,h=capture(core,a,b,form,SCOPES[scope]);seq+=1
        p=event("input-"+h,"group-"+str(seq),"subject","sense","sensor",
                source="raw-"+h,scope=SCOPE,context=CONTEXT,time=0)
        return Experience(p,SENSOR,vector(v,s) if point_override is None else point_override),raw(v),segments(v,s)[1:]
    def admit(rows):
        owner.revise(tuple(e.packet for e in rows),expected_digest=owner.digest())
    def add(b,fit=(),cal=(),contrast=()):
        return b.acquire(owner,fit,cal,contrast,expected_owner=owner.digest(),expected_atlas=b.atlas.digest())
    def refresh(b):return b.refresh(owner,expected_owner=owner.digest())
    def read(q,x,scope=SCOPE,context=CONTEXT):
        o=q.read(owner,x,scope,context,SENSOR)
        assert not o.execution_permitted
        return o
    F=[];C=[];raw_lookup={};span_lookup={};canonical={}
    for f,s in CELLS:
        for i,(a,b) in enumerate(NAMES):
            e,r,exact=observed(a,b,f,s)
            (F if i<2 else C).append(e)
            raw_lookup[r]=(f,s)
            span_lookup[exact]=(f,s)
            if (f,s) in canonical:assert canonical[f,s]==e.point
            canonical[f,s]=e.point
    # No facts/geometry created by mere attempted candidate attachment.
    initial=owner.digest()
    try:add(binding,F,C)
    except ValueError:pass
    else:raise AssertionError("unadmitted packet accepted")
    assert owner.digest()==initial
    # Exact repeated vectors cannot manufacture continuous rank.
    try:owner.acquire(CONTEXT,SENSOR,F,C,(),expected_digest=initial)
    except ValueError:pass
    else:raise AssertionError("duplicate exact vectors accepted as continuous")
    assert owner.digest()==initial
    admit(F+C);binding=add(binding,F,C);snap=refresh(binding)
    ids={cell:read(snap,x).space for cell,x in canonical.items()}
    assert len(set(ids.values()))==len(CELLS) and None not in ids.values()
    counts=Counter()
    for a,b in HELD_PAIRS:
        for f,s in CELLS:
            e,r,exact=observed(a,b,f,s)
            o=read(snap,e.point)
            counts["known"]+=1
            counts["correct" if o.space==ids[f,s] and o.status=="candidate_only" else "wrong"]+=1
            counts["raw_exact_correct"]+=raw_lookup.get(r)==(f,s)
            counts["span_exact_correct"]+=span_lookup.get(exact)==(f,s)
            counts["foreign_scope_refused"]+=read(snap,e.point,"foreign").status=="wrong_scope"
            counts["foreign_context_refused"]+=read(snap,e.point,context="foreign").status=="wrong_context"
        for f in ("helped was by","by helped was","greeted had","admired","was admired by"):
            e,_,_=observed(a,b,f,"plain")
            counts["negative"]+=1
            counts["negative_refused"]+=read(snap,e.point).status=="unknown"
    first=CELLS[0];target=F[0]
    def revoke(e):
        _,bb=owner.views();pin=_receipt(bb._active[decode(e.packet)["source"]][0])
        owner.revise(revocations=(pin,),expected_digest=owner.digest())
    historical=snap
    revoke(target)
    assert read(snap,canonical[first]).status=="stale_owner"
    snap=refresh(binding)
    assert read(snap,canonical[first]).status=="insufficient_support"
    for other in CELLS[1:]:assert read(snap,canonical[other]).space==ids[other]
    # The original historical packet is no longer an admissible source.
    try:add(binding,(target,))
    except ValueError:pass
    else:raise AssertionError("stale packet accepted")
    # Keep updated tombstones; no new evidence from the revoked group.
    binding=InvariantBinding(snap.atlas,binding.pins)
    e,_,_=observed("Kara","Lukas",*first);admit((e,));binding=add(binding,(e,));snap=refresh(binding)
    assert read(snap,canonical[first]).space==ids[first]
    # Distinct external contrast attestation with same point (ambiguous
    # sensor, explicitly sourced; not invented as positive evidence).
    e,_,_=observed("Lara","Maksim","admired","plain",point_override=canonical[first])
    admit((e,));binding=add(binding,contrast=(e,));snap=refresh(binding)
    assert read(snap,canonical[first]).status=="contrast_conflict"
    for other in CELLS[1:]:assert read(snap,canonical[other]).space==ids[other]
    revoke(e);snap=refresh(binding)
    assert all(read(snap,canonical[x]).space==ids[x] for x in CELLS)
    restored=ExperienceCore.restore(owner.snapshot())
    assert restored.digest()==owner.digest()
    assert all(snap.read(restored,canonical[x],SCOPE,CONTEXT,SENSOR).space==ids[x] for x in CELLS)
    assert read(historical,canonical[first]).status=="stale_owner"
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    assert counts["wrong"]==0 and counts["correct"]==counts["known"]==counts["span_exact_correct"]==counts["foreign_scope_refused"]==counts["foreign_context_refused"]
    assert counts["negative_refused"]==counts["negative"]
    return dict(seed=seed,physical_ticks=0,counts=dict(counts),cells=len(ids),independent_fit=len(F),independent_cal=len(C),
                geometric_rank_per_exact_cell=0,source_lifecycle="all_pass",owner=owner.digest(),atlas=snap.atlas.digest())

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
            r=trial(core,seed);out[str(seed)]=r;print(r,flush=True)
            a.out.write_text(json.dumps(dict(scope="P115_actual_input_only_invariant_lifecycle",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
