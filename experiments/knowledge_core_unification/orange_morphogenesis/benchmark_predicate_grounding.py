"""Paired source-qualification benchmark on actual native BPE/64D views.

Independently authored external affordance observations for held predicate
surface forms are acquired into HKB M; they are not sentence-derived
pseudo-labels. This is a declared synthetic environment, not natural world
semantic learning. Frozen/flat/conflict/revoke controls are mandatory.
"""
import argparse,json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import numpy as np
from ..hkb.bound_world import paired
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_scope_polarity import corpus,VERBS,HARD,SEEDS
from .scope_operator import fit
from .predicate_grounding import Owner,grounded_predict,predicate_cues,FACET

POS=(0.,0.,1.);NEG=(1.,0.,0.)

def packet(identity,group,allowed,revision=0):
    return paired("obs-"+identity,group,"fit",identity,"affordance","sensor",{},
                  {FACET:POS if allowed else NEG},revision=revision)


def run(seed,width,assets):
    n=Native(assets,seed)
    rows,truth,stats=corpus(n,seed);assert n.initial==n.pins()
    model=fit(rows["fit"],rows["cal"],mode="slots")
    # Separate external observational inventory: lexical surface forms only.
    forms=sorted({x for row in VERBS["test"] for x in row})
    nonforms=("equaled","sitting","equal")
    assert not set(forms)&set(nonforms)
    names=forms+list(nonforms)
    ids={word:f"predicate-{i:03d}" for i,word in enumerate(names)}
    owner=Owner(tuple(ids.values()),width=width,seed=seed)
    cues={w:n.views(n.ids(w)) for w in names}
    queries=rows["test"]+rows["hard_test"]
    # Fixed grammar and query streams, no lexical evidence acquired yet.
    def assess(frozen=False):
        result=dict(known=0,unknown=0,correct=0,wrong=0,refused_known=0,
                    accepted_unknown=0,refused_unknown=0,flat_parity=0,
                    actual_M_recovered=0,lexical_unknown=0)
        t=perf_counter()
        for r in queries:
            status,q,e=grounded_predict(model,owner,r.views)
            flat,qf,ef=grounded_predict(model,owner,r.views,flat=True)
            assert status==flat and q==qf
            assert [(x.status,x.identity,x.witnesses) for x in e]==[(x.status,x.identity,x.witnesses) for x in ef]
            result["flat_parity"]+=1
            result["actual_M_recovered"]+=sum(x.status in ("qualified","unsupported") for x in e)
            result["lexical_unknown"]+=sum(x.status=="unknown" for x in e)
            known=-1 not in r.orientations
            result["known" if known else "unknown"]+=1
            if known and status=="candidate":
                expected=tuple(tuple(reversed(p)) if o%2 else p for p,o in zip(
                    (truth[r.source][:2],truth[r.source][2:]),r.orientations,strict=True))
                result["correct" if q.role_indices==expected and q.orientations==r.orientations else "wrong"]+=1
            elif known:result["refused_known"]+=1
            else:result["accepted_unknown" if status=="candidate" else "refused_unknown"]+=1
        result["paired_wall_ms"]=(perf_counter()-t)*1000
        return result
    cold=assess()
    pin0=owner.memory.generation
    for word in names:
        for g in ("external-a","external-b"):
            owner.write(packet(ids[word],g,word in forms),cues[word])
    qualified=assess();pin1=owner.memory.generation
    assert pin0!=pin1
    # Fixed cue and grammar, actual two-witness correction of one predicate
    # changes M only; no role or lexical-index remapping.
    chosen=forms[0];identity=ids[chosen];cue=cues[chosen]
    old=owner.read(cue);assert old.status=="qualified"
    code0=owner.entries[identity].code
    owner.write(packet(identity,"external-a",False,1),cue,expected_prior=0)
    conflict=owner.read(cue);assert conflict.status=="disputed"
    owner.write(packet(identity,"external-b",False,1),cue,expected_prior=0)
    corrected=owner.read(cue);assert corrected.status=="unsupported"
    assert code0==owner.entries[identity].code
    revised=assess()
    # Revocation cannot promote an unsupported or unqualified item.
    owner.revoke(owner.entries[identity].pins[0])
    revoked=owner.read(cue);assert revoked.status=="insufficient_evidence"
    unknown=n.views(n.ids("unobserved"))
    assert owner.read(unknown).status=="unknown"
    assert n.initial==n.pins()
    return dict(seed=seed,width=width,input=stats,lexical_forms=len(names),
        observed_action_forms=len(forms),observed_unsupported_forms=len(nonforms),
        external_writes=2*len(names)+2,initial=cold,qualified=qualified,
        corrected=revised,same_cue_status=[old.status,conflict.status,corrected.status,revoked.status],
        lexical_payload_bytes=sum(len(e.code)+len(e.lexical) for e in owner.entries.values()),
        distributed_allocation=owner.memory.allocation(),encoder_pins=n.pins())

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS);a=cli.parse_args()
    output=dict(scope="synthetic_external_affordance_actual_native_input_HKB_distributed_M",
                assets=ASSETS,panels=[])
    for seed in a.seeds:
        for width in (256,512):
            d=run(seed,width,a.assets);output["panels"].append(d)
            print(seed,width,d["qualified"],d["same_cue_status"],flush=True)
    a.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
