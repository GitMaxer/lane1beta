"""Input-only native role/affordance + actual shared ExperienceCore trajectory.

Independent authored observation witnesses supply grounded query identity.
Do not infer identity or grant fact writes from the grammar.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,ROLES,PATHS,calibration,read_packet,report,target
from ..hkb.contract import decode,LABELS
from ..hkb.trajectory import freeze
from ..global_merge.experience_core import ExperienceCore,Experience
from .test_experience_owner import fixture
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_scope_polarity import corpus,VERBS
from .scope_operator import fit
from .benchmark_predicate_grounding import packet
from .core_role_gate import CoreGrounding,MentionWitness,read
from .predicate_grounding import predicate_cues,fingerprint

def run(seed,assets):
    n=Native(assets,seed)
    data,truth,_=corpus(n,seed);grammar=fit(data["fit"],data["cal"],mode="slots")
    forms=sorted({x for row in VERBS["test"] for x in row})
    ids={word:f"predicate-{i:03d}" for i,word in enumerate(forms)}
    # Independently declared geometry and HKB observation source views.
    legacy,parts,s,state=fixture(2046 if seed==17759 else 2048)
    b=KnowledgeBody("joint-role",[f"sample-{i}" for i in range(160)]+["sensor","held",*ids.values()],
                    {"sense":ROLES,"affordance":ROLES})
    core=ExperienceCore(b,"joint-role-geometry",scope=HOME[0])
    rows=tuple(tuple(Experience(e.packet,e.sensor,e.view64) for e in part) for part in parts)
    birth=core.acquire(HOME[1],"sensor",*rows,expected_digest=core.digest())
    assert birth["geometry_changed"]
    p1,p2=core.revise(tuple(report("held-obs",g,"held",state) for g in ("r","b")),
                      expected_digest=core.digest())
    width=256 if seed==17759 else 512
    grounding=CoreGrounding(core,seed=seed,width=width)
    cal,maps,_=calibration(seed);p=freeze(cal,HOME,("a","b"));path=PATHS[0]
    q=read_packet("held");view=s.samples(0,1)[0].point
    row=next(r for r in data["test"] if r.orientations==(0,0))
    syntax,cues=predicate_cues(grammar,row.views)
    assert syntax.status=="candidate"
    witness=MentionWitness(syntax.role_indices[0][0],"held",p1.receipt)
    before=read(core,grounding,grammar,row.views,q,view,p,path,clause=0,witness=witness)
    assert before.status=="predicate_unqualified"
    for word in forms:
        cue=n.views(n.ids(word))
        for g in ("a","b"):grounding.write(packet(ids[word],g,True),cue)
    live=read(core,grounding,grammar,row.views,q,view,p,path,clause=0,witness=witness)
    assert live.status=="inferred",live.status
    observed=dict(decode(live.trajectory.trajectory)["inferred"])
    for i,weights in target(state,path,maps).items():
        np.testing.assert_allclose(observed[LABELS[i]],weights,atol=1e-10)
    swapped=MentionWitness(syntax.role_indices[0][1],"held",p1.receipt)
    assert read(core,grounding,grammar,row.views,q,view,p,path,clause=0,witness=swapped).status=="role_witness_mismatch"
    forged=MentionWitness(syntax.role_indices[0][0],"held",("bad",0,"g","r","c"))
    assert read(core,grounding,grammar,row.views,q,view,p,path,clause=0,witness=forged).status=="unqualified_witness"
    neg=next(r for r in data["test"] if r.orientations==(2,0))
    nq,_=predicate_cues(grammar,neg.views)
    nw=MentionWitness(nq.role_indices[0][0],"held",p1.receipt)
    assert read(core,grounding,grammar,neg.views,q,view,p,path,clause=0,witness=nw).status=="polarity_witness_mismatch"
    # Same text/query/grammar, semantic source correction affects only shared M.
    chosen=next(word for word in forms if fingerprint(n.views(n.ids(word)))==fingerprint(cues[0]))
    cue=n.views(n.ids(chosen))
    grounding.write(packet(ids[chosen],"a",False,1),cue,expected_prior=0)
    conflict=read(core,grounding,grammar,row.views,q,view,p,path,clause=0,witness=witness)
    assert conflict.status=="predicate_unqualified"
    grounding.write(packet(ids[chosen],"b",False,1),cue,expected_prior=0)
    after=read(core,grounding,grammar,row.views,q,view,p,path,clause=0,witness=witness)
    assert after.status=="predicate_unqualified" and after.trajectory is None
    # Fact/trajectory remains accessible through the original independent
    # grounded reader; lexical qualification is not its factual authority.
    direct=core.read(q,view,p,path,predicates=("affordance","sense"),seed=seed,width=width)
    assert direct.status=="inferred"
    x=dict(decode(direct.trajectory)["inferred"]);y=dict(decode(live.trajectory.trajectory)["inferred"])
    assert x.keys()==y.keys()
    for k in x:np.testing.assert_allclose(x[k],y[k],atol=1e-10,rtol=0)
    c,b=core.views()
    assert n.initial==n.pins()
    return dict(seed=seed,width=width,shared_active_sources=len(b._active),geometry=birth["geometry_changed"],
        states=[before.status,live.status,conflict.status,after.status],wrong_witness_refusals=3,
        direct_fact_retained=True,encoder_pins=n.pins(),shared_owner_sha=core.digest(),
        no_separate_factual_owner=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    a=cli.parse_args()
    output=dict(scope="actual_native_input_only_shared_ExperienceCore_external_role_witness",
                assets=ASSETS,panels=[])
    for seed in (17759,17761):
        r=run(seed,a.assets);output["panels"].append(r);print(r,flush=True)
    a.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
