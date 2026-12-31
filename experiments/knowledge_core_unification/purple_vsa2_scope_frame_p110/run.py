"""Exposed P108 scope repair and fresh context candidate controls."""
import argparse,json
from collections import Counter
from pathlib import Path
from ..purple_vsa2_scope_role_p108 import run as source
from ..purple_vsa2_scope_role_p108.bpe import BPE
from ..purple_vsa2_scope_memory_p109.scope_memory import Theta,Memory,Witness
from ..purple_vsa2_scope_memory_p109.run import tok
from .source_frame import RoleProgram,read


def main():
    cli=argparse.ArgumentParser();cli.add_argument("assets");a=cli.parse_args()
    codec=BPE(a.assets)
    # Pin P108 exact calibrated policy, never select on its held outputs here.
    config=json.loads((Path(source.__file__).parent/"results.json").read_text())
    rows={s:source.rows(codec,s) for s in source.NAMES}
    names=source.Names().acquire(codec,source.NAMES["fit"]+source.NAMES["cal"]+source.NAMES["test"])
    result=[]
    for panel in config["panels"]:
        if panel["width"]!=512 or panel["kind"]!="hv":continue
        d,seed=panel["width"],panel["seed"]
        x,y,_=source.panel(codec,names,rows["fit"],d,seed,"hv")
        role=RoleProgram.fit(x,y,d,seed,"hv",panel["params"])
        theta=Theta(d,seed,("fiction","imagined","reported"))
        old=Memory(theta);m=old
        # Independent paired source evidence, no held sentence, role answer,
        # test entity, or target label in name-anchor acquisition.
        for j,(phrase,label) in enumerate((("in a dream","imagined"),("in a novel","fiction"),("according to a rumor","reported"))):
            for k,base in enumerate(("Mara remembered Ellis","Niko heard Jules")):
                m=m.acquire(Witness(f"scope-{j}-{k}",f"independent-{j}-{k}",tok(codec,base),tok(codec,base,phrase),label))
        counters=Counter()
        for i,(_,tokens,target) in enumerate(rows["test"]):
            before=read(tokens,role,names,old);after=read(tokens,role,names,m)
            assert before.role==after.role and before.role_scores==after.role_scores
            assert before.role_theta==after.role_theta and before.scope_theta==after.scope_theta
            assert not before.fact_authority and not after.fact_authority
            if i%17==15:
                counters["dream_cases"]+=1
                counters["dream_role_candidate"]+=before.role is not None
                counters["dream_scope_unknown_before"]+=before.scope_status=="unknown"
                counters["dream_scope_recognized_after"]+=after.scope_candidate=="imagined"
            else:
                counters["other_roles_protected"]+=before.role_status==after.role_status
        fresh=Counter()
        # Different clauses and scopes, with same fixed role/source memory;
        # scope result not contingent on generic role classifier success.
        for phrase,label in (("in a novel","fiction"),("according to a rumor","reported")):
            for n in range(0,len(source.NAMES["test"]),2):
                x,y=source.NAMES["test"][n:n+2]
                for text in (f"{x} admired {y}",f"{y} was admired by {x}"):
                    tokens=tok(codec,text,phrase)
                    before=read(tokens,role,names,old);after=read(tokens,role,names,m)
                    fresh["scope_recognized"]+=after.scope_candidate==label
                    fresh["scope_unknown_before"]+=before.scope_status=="unknown"
                    fresh["role_unchanged"]+=before.role==after.role
                    assert not after.fact_authority
        result.append(dict(seed=seed,exposed=dict(counters),fresh=dict(fresh),
                           scope_M_changed=old.digest!=m.digest,theta_unchanged=old.theta.digest==m.theta.digest))
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":main()
