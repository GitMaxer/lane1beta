"""Actual BPE conditional lexical alias acquisition and no cross-sense bleed."""
import argparse,json,random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import numpy as np
from .alias import Evidence,AliasMemory,Aware,read_alias
from ..purple_vsa2_context_consensus_p125.training import training
from ..purple_vsa2_context_consensus_p125.multi import read_multi
from ..purple_vsa2_context_sense_p124.native import DOMAINS,CELLS
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.native import capture,HELD_PAIRS,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10523,10529)
ALIASES=(("phoned","called","contact","call-contact","naming"),
         ("named","called","naming","call-name","contact"),
         ("billed","charged","billing","charge-bill","legal"),
         ("accused","charged","legal","charge-accuse","billing"),
         ("fed","served","food","serve-meal","legal"),
         ("summoned","served","legal","serve-legal","food"),
         ("reserved","booked","reservation","book-reserve","legal"),
         ("arrested","booked","legal","book-custody","reservation"))
class ExactFactor:
    def __init__(self,m):self.memory=m;self.pin="flat-"+m.digest
    def read(self,lex,d):
        status,label=self.memory.support(lex,d)
        return ("candidate_only",label) if status=="qualified" else (status,None)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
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
    stats={}
    for width in (256,512):
        B=Compiled(M,width,seed);aware=Aware(B,A);before=Aware(B,AliasMemory());flat=Aware(ExactFactor(M),A)
        counts=Counter()
        def apply(c,ctx,model=aware,lex=L,foreign=False):
            _,v,s,h=c;r=ContextReceipt.from_observation(ctx,h,v,s)
            return read_alias(G,lex,D,S,J,model,v,s,r,expected_source=("0"*64 if foreign else h),
                    expected_pins=(G.digest,lex.digest,D.digest,S.digest,J.digest,model.pin))
        for a,b in HELD_PAIRS:
            for surface,canonical,domain,sense,wrong_domain in ALIASES:
                for actor,mid in ((0,surface),(1,"was "+surface+" by")):
                    for scope,suff in SCOPES.items():
                        pos=capture(core,a,b,mid,DOMAINS[domain][1]+suff)
                        q=apply(pos,scope);f=apply(pos,scope,model=flat)
                        assert q==f and not q.fact_authority and not q.execution_permitted
                        counts["flat_parity"]+=1
                        counts["after_correct"]+=(q.status,q.role,q.lexical,q.domains,q.scope,q.sense)==("candidate_only",actor,surface,(domain,),scope,sense)
                        n=apply(pos,scope,model=before)
                        counts["before_refused"]+=n.status!="candidate_only"
                        neg=capture(core,a,b,mid,DOMAINS[wrong_domain][1]+suff)
                        r=apply(neg,scope)
                        counts["cross_domain_refused"]+=r.status!="candidate_only"
                        # Intentionally unsafe old global identity aliasing
                        # would silently inherit the other canonical sense.
                        _,v,s,h=neg;rec=ContextReceipt.from_observation(scope,h,v,s)
                        g=read_multi(G,globalL,D,S,J,B,v,s,rec,expected_source=h,
                                     expected_pins=(G.digest,globalL.digest,D.digest,S.digest,J.digest,B.pin))
                        counts["global_alias_false_accept"]+=g.status=="candidate_only"
                        counts["foreign_refused"]+=apply(pos,scope,foreign=True).status!="candidate_only"
                        counts["scope_refused"]+=apply(pos,"imagined" if scope!="imagined" else "plain").status!="candidate_only"
            q=apply(capture(core,a,b,"phoned"," by phone and by name."),"plain")
            counts["mixed_context_refused"]+=q.status!="candidate_only"
        c=capture(core,"Una","Viktor","phoned"," by phone.")
        q=capture(core,"Una","Viktor","charged"," by phone.")
        bad=Evidence(c[-1],q[-1],"conflicting-alias","phoned","contact","charged")
        conflict=A.write(bad,expected_digest=A.digest);rev=conflict.revoke(bad.group,bad.revision,expected_digest=conflict.digest)
        for surface,canonical,domain,sense,wrong_domain in ALIASES:
            c=capture(core,"Maximilian","Annalise",surface,DOMAINS[domain][1]+".")
            q=apply(c,"plain",model=Aware(B,conflict))
            if surface=="phoned":counts["local_conflict"]+=q.status=="alias_conflict"
            else:counts["protected"]+=q.status=="candidate_only" and q.sense==sense
            q=apply(c,"plain",model=Aware(B,rev));counts["restored"]+=q.status=="candidate_only" and q.sense==sense
        assert B.pin==aware.base.pin
        stats[str(width)]=dict(theta=B.theta,sense_memory=B.pin,alias=A.digest,counts=dict(counts),
                              gate=all(counts[k]==288 for k in ("after_correct","flat_parity","before_refused","cross_domain_refused","global_alias_false_accept","foreign_refused","scope_refused"))
                              and counts["mixed_context_refused"]==6 and (counts["local_conflict"],counts["protected"],counts["restored"])==(1,7,8))
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,widths=stats,lexical_pin=L.digest,sense_memory=M.digest)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=trial(core,seed)
        a.out.write_text(json.dumps(dict(scope="P139_actual_conditional_lexical_alias",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2)+"\n")
    finally:core.close()
if __name__=="__main__":main()
