"""P136 actual source memory fixture, without held read result."""
from ..purple_vsa2_semantic_coordinates_p136.native import *
from ..purple_vsa2_domain_alias_p139.alias import Aware,AliasMemory

def high_fixture(core,seed):
    rows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","helped"),("Carol","David","greeted"),
                                  ("Erin","Frank","helped"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,w,t,j=capture(core,b,a,"was "+verb+" by",".")
        rows.append(Pair("grammar-"+str(i),h,j,segments(v,s)[1],segments(w,t)[1],0,1))
    G=fit(rows);L=AnchorMemory();D=AnchorMemory();S=AnchorMemory();N=AnchorMemory();M=SenseMemory()
    for i,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
        _,v,s,h=capture(core,a,b,"met",".")
        S=S.write(Observation(h,f"scope-{i}","scope",segments(v,s)[2],"plain"),expected_digest=S.digest)
    plain=next(r.view for r in S.rows)
    for i,(d,mark) in enumerate(DOMAINS.items()):
        for j,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
            _,v,s,h=capture(core,a,b,"met",mark+".")
            post=segments(v,s)[2];assert post[-len(plain):]==plain
            D=D.write(Observation(h,f"domain-{i}-{j}","predicate",post[:-len(plain)],d),expected_digest=D.digest)
    for j,b in enumerate(("Mila","Hector")):
        _,v,s,h=capture(core,"Talia",b,"met",".");a,b=s[0]
        N=N.write(Observation(h,f"actor-{j}","predicate",tuple(point(x) for x in v[a:b]),"actor"),expected_digest=N.digest)
    P=None;last=0
    for load in (8,24,48):
        for i in range(last,load):
            lex=WORDS[i]
            for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
                _,v,s,h=capture(core,a,b,lex,".")
                L=L.write(Observation(h,f"lex-{i}-{j}","predicate",segments(v,s)[1],lex),expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                sense=f"sense-{i}-{d}"
                for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
                    c=capture(core,a,b,lex,mark+".");_,v,s,h=c;_,mid,post=segments(v,s)
                    assert L.read("predicate",mid)==lex and D.read("predicate",post[:-len(plain)])==d
                    M=M.write(Evidence(h,f"sense-{i}-{d}-{j}",lex,d,sense),expected_digest=M.digest)
        P=Stable.compile(M,512,seed,False,P);last=load
    validate_lanes(G,L,D,S,M)
    seen={r.source for x in (L,D,S,M) for r in x.rows}|set(G.sources)
    assert not {r.source for r in N.rows}&seen
    return G,L,D,S,AnchorMemory(),Aware(P,AliasMemory())
