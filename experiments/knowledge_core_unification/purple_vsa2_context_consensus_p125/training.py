"""Reusable independently observed training panel, P124-equivalent."""
from ..purple_vsa2_context_sense_p124.native import DOMAINS,CELLS,LEX
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Evidence,validate_lanes
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Pair,Observation,Memory,fit,segments

def training(core):
    rows=[]
    for i,(a,b,verb) in enumerate((("Alice","Bob","helped"),("Carol","David","greeted"),
                                  ("Erin","Frank","helped"),("Grace","Henry","greeted"))):
        _,v,s,h=capture(core,a,b,verb,".")
        _,w,t,j=capture(core,b,a,"was "+verb+" by",".")
        rows.append(Pair("grammar-"+str(i),h,j,segments(v,s)[1],segments(w,t)[1],0,1))
    G=fit(rows);L=Memory();D=Memory();S=Memory();M=SenseMemory()
    for i,verb in enumerate(LEX):
        for j,(a,b) in enumerate((("Mara","Ellis"),("Niko","Jules"))):
            _,v,s,h=capture(core,a,b,verb,".")
            L=L.write(Observation(h,f"lex-{i}-{j}","predicate",segments(v,s)[1],verb),expected_digest=L.digest)
    for i,(scope,suff) in enumerate(SCOPES.items()):
        for j,(a,b) in enumerate((("Ada","Hana"),("Dara","Miro"))):
            _,v,s,h=capture(core,a,b,"met",suff)
            S=S.write(Observation(h,f"scope-{i}-{j}","scope",segments(v,s)[2],scope),expected_digest=S.digest)
    plain=next(r.view for r in S.rows if r.label=="plain")
    def domain_write(D,idx):
        for i,(label,markers) in enumerate(DOMAINS.items()):
            for j,(a,b) in enumerate((("Kara","Lukas"),("Lara","Maksim"))):
                _,v,s,h=capture(core,a,b,"met",markers[idx]+".")
                post=segments(v,s)[2];assert post[-len(plain):]==plain
                D=D.write(Observation(h,f"domain-{idx}-{i}-{j}","predicate",post[:-len(plain)],label),expected_digest=D.digest)
        return D
    D=domain_write(D,0);oldD=D
    for i,(lex,domain,sense) in enumerate(CELLS):
        for j,(a,b) in enumerate((("Zara","Otto"),("Ari","Cora"))):
            c=capture(core,a,b,lex,DOMAINS[domain][0]+".");_,v,s,h=c
            _,mid,post=segments(v,s)
            assert L.read("predicate",mid)==lex and D.read("predicate",post[:-len(plain)])==domain
            M=M.write(Evidence(h,f"sense-{i}-{j}",lex,domain,sense),expected_digest=M.digest)
    D=domain_write(D,1)
    validate_lanes(G,L,D,S,M)
    return G,L,D,S,M,plain
