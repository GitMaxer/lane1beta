"""Controlled native text -> qualified role/identity -> current M -> actual spikes.

Uses same actual native BPE input and M12/M13 source-backed span gates.
Separate mention observations stay current while two independent fact
sources correct/restore the semantic content. No native Flat activation.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,ROLES,PATHS,calibration,paired,read_packet,report
from ..hkb.contract import encode
from ..hkb.trajectory import freeze
from ..global_merge.experience_core import ExperienceCore,Experience
from .test_experience_owner import fixture
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_scope_polarity import corpus,VERBS
from .scope_operator import fit
from .benchmark_predicate_span import build
from .predicate_span import SpanGrammar
from .benchmark_predicate_grounding import packet
from .core_role_gate import CoreGrounding
from .mention_grounding import Ledger,ObservedMention,read
from .native_m_read import latent
from .benchmark_native_m_read import panel


def source_world(seed,width,assets):
    n=Native(assets,seed)
    data,_,_=corpus(n,seed);grammar=fit(data["fit"],data["cal"],mode="slots")
    parser=SpanGrammar.learn(grammar,data["fit"])
    lines,_=build(n,seed)
    text,wit,_,_,text_sha=next(r for r in lines if r[3]=="one_shot_multi" and r[2]==(0,0))
    forms=sorted({x for row in VERBS["test"] for x in row})
    ids={word:f"predicate-{i:03d}" for i,word in enumerate(forms)}
    _,parts,s,state=fixture(2046 if width==256 else 2048)
    body=KnowledgeBody("grounded-physical",[f"sample-{i}" for i in range(160)]+
        ["sensor","held","protected",*ids.values()],{"sense":ROLES,"affordance":ROLES,"mention":ROLES})
    c=ExperienceCore(body,"grounded-physical-geometry",scope=HOME[0])
    rows=tuple(tuple(Experience(e.packet,e.sensor,e.view64) for e in part) for part in parts)
    assert c.acquire(HOME[1],"sensor",*rows,expected_digest=c.digest())["geometry_changed"]
    other={17:(.5,.5,0.),27:(0.,.5,.5)}
    c.revise(tuple(report("held-obs",g,"held",state) for g in ("r","b"))+
             tuple(report("protected-obs",g,"protected",other) for g in ("r","b")),
             expected_digest=c.digest())
    # Mention/identity sources are independent of the later corrected sense
    # fact sources. They contain no goal value or generated answer.
    p1,p2=c.revise(tuple(paired("identity-observation",g,"fit","held","mention",
        "sensor",{}, {}) for g in ("id-a","id-b")),expected_digest=c.digest())
    predicates=CoreGrounding(c,width=width,seed=seed)
    for word in forms:
        cue=n.views(n.ids(word))
        for g in ("a","b"):predicates.write(packet(ids[word],g,True),cue)
    mentions=Ledger(c,width=width,seed=seed)
    a,b0=(w.span for w in wit[0]);left=text[a[0]:a[1]];right=text[b0[0]:b0[1]]
    observations=tuple(ObservedMention(pin,i,x) for pin in (p1.receipt,p2.receipt)
                       for i,x in enumerate((left,right)))
    mentions.observe(observations,expected_digest=mentions.digest(),expected_generation=c.digest())
    cal,_,_=calibration(seed);p=freeze(cal,HOME,("a","b"));path=PATHS[0]
    q=read_packet("held");pq=read_packet("protected");view=s.samples(0,1)[0].point
    theta0=sha256(encode([sorted(grammar.common),sorted(grammar.separators),grammar.signatures])).hexdigest()
    lex0=sha256(encode([(e.identity,e.lexical,e.code.hex(),e.pins) for e in predicates.entries.values()])).hexdigest()
    identity0=mentions.digest()
    def actual():
        g=c.digest();f=read(c,parser,predicates,mentions,text,q,view,p,path)
        assert f.generation==g==c.digest()
        z,flat=latent(predicates.memory,p,q,path,f.trajectory)
        assert c.digest()==g
        return z,flat,f.status
    def protected():
        f=c.read(pq,view,p,path,predicates=predicates.predicates,width=width,seed=seed)
        z,_=latent(predicates.memory,p,pq,path,f)
        assert f.status=="inferred"
        return z
    a,fa,status=actual();assert status=="inferred"
    pa=protected();frozen=a.copy()
    new={8:(0.,0.,1.),9:(1.,0.,0.)}
    c.revise((report("held-obs","r","held",new,1),),expected_digest=c.digest())
    blocked,_,status=actual();assert status in ("unqualified_event","disputed_field") and not np.any(blocked),status
    blocked_status=status
    c.revise((report("held-obs","b","held",new,1),),expected_digest=c.digest())
    b,fb,status=actual();assert status=="inferred" and not np.allclose(a,b)
    pb=protected()
    c.revise(tuple(report("held-obs",g,"held",state,2) for g in ("r","b")),
             expected_digest=c.digest())
    restored,_,status=actual();assert status=="inferred"
    assert np.allclose(a,restored,atol=1e-10) and np.allclose(pa,pb,atol=1e-10)
    assert theta0==sha256(encode([sorted(grammar.common),sorted(grammar.separators),grammar.signatures])).hexdigest()
    assert lex0==sha256(encode([(e.identity,e.lexical,e.code.hex(),e.pins) for e in predicates.entries.values()])).hexdigest()
    assert identity0==mentions.digest() and n.initial==n.pins()
    return view,dict(A=a,B=b,flat_A=fa,flat_B=fb,frozen=frozen,blocked=blocked,
        cue_only=np.zeros(width),restored=restored,protected_A=pa,protected_B=pb),p.digest,dict(
        actual_input_sha=text_sha,grammar_sha=theta0,lexical_sha=lex0,mention_sha=identity0,
        encoder_pins=n.pins(),shared_core=True,semantic_states=["inferred",blocked_status,"inferred","inferred"])

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    a=cli.parse_args()
    import torch
    torch.set_num_threads(1)
    panels=[]
    for seed,width in ((17759,256),(17761,512)):
        view,latents,theta,context=source_world(seed,width,a.assets)
        for receiver in (18151,18169):
            for amp in (6.,12.):
                d=panel(view,latents,theta,receiver,width,seed,amp,False)|context
                panels.append(d)
                print(seed,width,receiver,amp,d["zone_spike_counts"]["A"],
                      d["zone_A_vs_B_changed"],d["pairs"]["A_vs_B"]["mesh"]["changed"],flush=True)
    a.out.write_text(json.dumps(dict(scope="native_BPE_source_qualified_role_span_actual_spike_only_MESH_isolated_no_Flat",
                          assets=ASSETS,panels=panels),indent=2,sort_keys=True)+"\n")
