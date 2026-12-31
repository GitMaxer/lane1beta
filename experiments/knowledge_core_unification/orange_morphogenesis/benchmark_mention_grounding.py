"""Shared ExperienceCore, actual native BPE multi-token mentions, M13."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,ROLES,PATHS,calibration,read_packet,report,target
from ..hkb.contract import decode,encode,LABELS
from ..hkb.trajectory import freeze
from ..global_merge.experience_core import ExperienceCore,Experience
from .test_experience_owner import fixture
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_scope_polarity import corpus,VERBS
from .scope_operator import fit
from .benchmark_predicate_grounding import packet
from .benchmark_predicate_span import build
from .predicate_span import SpanGrammar
from .core_role_gate import CoreGrounding
from .mention_grounding import Ledger,ObservedMention,read


def run(seed,width,assets):
    n=Native(assets,seed)
    data,_,_=corpus(n,seed);grammar=fit(data["fit"],data["cal"],mode="slots")
    parser=SpanGrammar.learn(grammar,data["fit"])
    lines,_=build(n,seed)
    text,wit,orient,kind,_=next(r for r in lines if r[3]=="one_shot_multi" and r[2]==(0,0))
    assert kind=="one_shot_multi"
    forms=sorted({x for row in VERBS["test"] for x in row})
    ids={word:f"predicate-{i:03d}" for i,word in enumerate(forms)}
    _,parts,s,state=fixture(2046 if width==256 else 2048)
    b=KnowledgeBody("mention-core",[f"sample-{i}" for i in range(160)]+["sensor","held",*ids.values()],
                    {"sense":ROLES,"affordance":ROLES})
    core=ExperienceCore(b,"mention-core-geometry",scope=HOME[0])
    rows=tuple(tuple(Experience(e.packet,e.sensor,e.view64) for e in part) for part in parts)
    assert core.acquire(HOME[1],"sensor",*rows,expected_digest=core.digest())["geometry_changed"]
    p1,p2=core.revise(tuple(report("held-obs",g,"held",state) for g in ("r","b")),
                      expected_digest=core.digest())
    predicates=CoreGrounding(core,width=width,seed=seed)
    for word in forms:
        cue=n.views(n.ids(word))
        for g in ("a","b"):predicates.write(packet(ids[word],g,True),cue)
    ledger=Ledger(core,width=width,seed=seed)
    cal,maps,_=calibration(seed);program=freeze(cal,HOME,("a","b"));path=PATHS[0]
    q=read_packet("held");view=s.samples(0,1)[0].point
    before=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert before.status=="mention_unqualified"
    # Both role span envelopes independently declared by two current sources.
    # No identity supplied; Ledger obtains the actual role identity from pin.
    a,b0=(w.span for w in wit[0]);left=text[a[0]:a[1]];right=text[b0[0]:b0[1]]
    def obs(pin):
        return (ObservedMention(pin,0,left),ObservedMention(pin,1,right))
    ledger.observe(obs(p1.receipt),expected_digest=ledger.digest(),expected_generation=core.digest())
    one=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert one.status=="mention_unqualified"
    ledger.observe(obs(p2.receipt),expected_digest=ledger.digest(),expected_generation=core.digest())
    yes=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert yes.status=="inferred",yes.status
    assert tuple(w.identity for w in yes.mentions)==("held","sensor")
    numeric=dict(decode(yes.trajectory.trajectory)["inferred"])
    for i,v in target(state,path,maps).items():
        np.testing.assert_allclose(numeric[LABELS[i]],v,atol=1e-10)
    archive_digest=ledger.digest()
    archived=Ledger.restore(core,ledger.snapshot(),expected_digest=archive_digest)
    assert read(core,parser,predicates,archived,text,q,view,program,path)==yes
    assert ledger.resolve(left)==ledger.resolve(left,flat=True)
    # Exact same identity spelling source cannot be repurposed as different span.
    old=ledger.snapshot()
    try:ledger.observe((ObservedMention(p1.receipt,0,right),),
                       expected_digest=ledger.digest(),expected_generation=core.digest())
    except ValueError:pass
    else:raise AssertionError("role receipt reused")
    assert ledger.snapshot()==old
    # Manifest that claims another identity is rejected even with outer SHA.
    doc=decode(ledger.snapshot(),4<<20);doc["payload"]["rows"][0][2]="sample-159"
    doc["sha256"]=sha256(encode(doc["payload"])).hexdigest()
    try:Ledger.restore(core,encode(doc),expected_digest=archive_digest)
    except ValueError:pass
    else:raise AssertionError("forged role identity")
    # Prefix/trailing filler from same authored group produces inflated
    # candidate spans, but the learned mention ledger refuses them.
    filler=[]
    for kind in ("prefix","trailing"):
        line=next(r for r in lines if r[3]==kind)
        f=read(core,parser,predicates,ledger,line[0],q,view,program,path)
        assert f.status=="mention_unqualified",f.status
        filler.append(f.status)
    # Separate unrelated facts may publish with all previous mention pins active.
    u1,u2=core.revise(tuple(report("unrelated",g,"sample-159",state) for g in ("u1","u2")),
                      expected_digest=core.digest())
    retained=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert retained.status=="inferred"
    assert tuple(w.identity for w in retained.mentions)==("held","sensor")
    # Same numeric lexical mention, now conflicting identity from another
    # registered source. It may not silently buy a new identity.
    ledger.observe((ObservedMention(u1.receipt,0,left),ObservedMention(u2.receipt,0,left)),
                   expected_digest=ledger.digest(),expected_generation=core.digest())
    conflict=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert conflict.status=="mention_unqualified" and conflict.mentions[0].status=="conflict"
    core.revise(revocations=(u1.receipt,u2.receipt),expected_digest=core.digest())
    resolved=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert resolved.status=="inferred"
    # One original source revoked: incomplete identity evidence.
    core.revise(revocations=(p1.receipt,),expected_digest=core.digest())
    revoked=read(core,parser,predicates,ledger,text,q,view,program,path)
    assert revoked.status=="mention_unqualified"
    assert revoked.mentions[0].status=="insufficient_evidence"
    assert n.initial==n.pins()
    return dict(seed=seed,width=width,states=[before.status,one.status,yes.status,retained.status,
        conflict.status,resolved.status,revoked.status],bound_identities=[w.identity for w in yes.mentions],
        filler_refusals=filler,archive_exact=True,foreign_identity_refused=True,
        duplicate_source_role_refused=True,flat_identity_parity=True,encoder_pins=n.pins())

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    a=cli.parse_args()
    output=dict(scope="actual_native_input_shared_ExperienceCore_declared_identity_span_receipts",assets=ASSETS,panels=[])
    for seed,width in ((17759,256),(17761,512)):
        r=run(seed,width,a.assets);output["panels"].append(r);print(r,flush=True)
    a.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
