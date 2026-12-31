"""P127 independent witness fixture for genuine M fact revisions."""
from ..purple_vsa2_sense_hkb_query_p127.native import *
from ..purple_vsa2_sense_hkb_query_p127.bridge import Reader,LocationReceipt
from ..purple_vsa2_context_consensus_p125.training import training
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments,point
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex

def fixture(core,seed):
    G,L,D,S,M,plain=training(core);J=Memory();N=Memory()
    for i,(a,b) in enumerate((("Sol","Rita"),("Yara","Uma"))):
        c=capture(core,a,b,"met"," by phone and over the telephone.")
        _,v,s,h=c;post=segments(v,s)[2][:-len(plain)]
        pairs=set()
        for r in D.rows:
            if r.label!="contact" or post[:len(r.view)]!=r.view:continue
            for other in D.rows:
                if other.label=="contact" and post[-len(other.view):]==other.view and len(post)>len(r.view)+len(other.view):
                    pairs.add(post[len(r.view):-len(other.view)])
        assert len(pairs)==1
        J=J.write(Observation(h,f"connector-{i}","predicate",next(iter(pairs)),"and"),expected_digest=J.digest)
    for i,actor in enumerate(ACTORS):
        for j,other in enumerate(("Mila","Hector")):
            _,v,s,h=capture(core,actor,other,"met",".")
            x,y=s[0];view=tuple(point(t) for t in v[x:y])
            N=N.write(Observation(h,f"identity-{i}-{j}","predicate",view,f"actor-{i}"),expected_digest=N.digest)
    C=Compiled(M,256,seed)
    names=[f"actor-{i}" for i in range(2)]+["replacement"]+[f"target-{i}-{j}-{k}" for i in range(2) for j in range(8) for k in range(3)]
    owner=ExperienceCore(KnowledgeBody("sense-facts",names,{p:("agent","patient") for p in PREDS}),"sense-facts",scope="plain")
    def fact(i,j,k,w,revision=0,target=None):
        d=(i+2*j+k+revision)%3;e=(2*i+j+2*k+revision)%3
        target=f"target-{i}-{j}-{k}" if target is None else target
        key=f"fact-{i}-{j}-{k}"
        return event(key,f"group-{i}-{j}-{k}-{w}",f"actor-{i}",PREDS[j],target,partition="fit",revision=revision,
                     scope=SCOPES_LIST[k],context=LOCATION,time=0,
                     after={"trend":vertex(d),"warning":vertex(e)},after_levels={"trend":5+j+k+revision,"warning":12+i+j+revision})
    packets=tuple(fact(i,j,k,w) for i in range(2) for j in range(8) for k in range(3) if (i,j,k)!=MISSING for w in (0,1))
    owner.revise(packets,expected_digest=owner.digest())
    reader=Reader.compile(owner,PREDS,expected_owner=owner.digest())
    def apply(reader,c,ctx,location_scope=None,location_context=LOCATION,wrong_source=False):
        _,v,s,h=c;r=ContextReceipt.from_observation(ctx,h,v,s)
        loc=LocationReceipt.from_observation(ctx if location_scope is None else location_scope,location_context,0,h,v,s)
        return reader.read(owner,G,L,D,S,J,C,N,v,s,r,loc,expected_source=("0"*64 if wrong_source else h),
                    expected_pins=(G.digest,L.digest,D.digest,S.digest,J.digest,C.pin),expected_names=N.digest)
    def source(i,j,k,passive):
        lex,dom,sense=CELLS[j];a,b=(ACTORS[i],"Witness") if not passive else ("Witness",ACTORS[i])
        mid=lex if not passive else "was "+lex+" by"
        m0,m1=DOMAINS[dom]
        return capture(core,a,b,mid,m0+" and"+m1+SCOPES[SCOPES_LIST[k]])
    queries={(i,j,k,p):source(i,j,k,p) for i in range(2) for j in range(8) for k in range(3) for p in (0,1)}
    return owner,reader,queries,apply,fact,(G,L,D,S,J,C,N)
