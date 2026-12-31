"""Actual P139 source/alias acquisition fixture."""
from ..purple_vsa2_domain_alias_p139.native import *
from ..purple_vsa2_domain_alias_p139.alias import Evidence,AliasMemory
from ..purple_vsa2_context_consensus_p125.training import training
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments
from ..purple_vsa2_compositional_source_p113.native import capture

def fixture(core):
    G,L,D,S,M,plain=training(core);J=Memory();globalL=L;A=AliasMemory()
    for i,(a,b) in enumerate((("Sol","Rita"),("Yara","Uma"))):
        c=capture(core,a,b,"met"," by phone and over the telephone.");_,v,s,h=c
        post=segments(v,s)[2][:-len(plain)]
        pairs=set()
        for r in D.rows:
            if r.label!="contact" or post[:len(r.view)]!=r.view:continue
            for other in D.rows:
                if other.label=="contact" and post[-len(other.view):]==other.view and len(post)>len(r.view)+len(other.view):
                    pairs.add(post[len(r.view):-len(other.view)])
        assert len(pairs)==1
        J=J.write(Observation(h,f"connector-{i}","predicate",next(iter(pairs)),"and"),expected_digest=J.digest)
    for i,(surface,canonical,domain,sense,wrong_domain) in enumerate(ALIASES):
        for j,(a,b) in enumerate((("Elsa","Pavel"),("Mina","Oskar"))):
            _,v,s,h=capture(core,a,b,surface,".")
            r=Observation(h,f"surface-{i}-{j}","predicate",segments(v,s)[1],surface)
            L=L.write(r,expected_digest=L.digest)
            globalL=globalL.write(replace(r,label=canonical),expected_digest=globalL.digest)
        for j,(a,b) in enumerate((("Lina","Marek"),("Nora","Owen"))):
            c=capture(core,a,b,surface,DOMAINS[domain][0]+".")
            q=capture(core,a,b,canonical,DOMAINS[domain][0]+".")
            for row,lex in ((c,surface),(q,canonical)):
                _,v,s,h=row;_,mid,post=segments(v,s)
                assert L.read("predicate",mid)==lex and D.read("predicate",post[:-len(plain)])==domain
            A=A.write(Evidence(c[-1],q[-1],f"alias-{i}-{j}",surface,domain,canonical),expected_digest=A.digest)
    return G,L,D,S,M,J,A
