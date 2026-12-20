"""Offline causal audit on archived physical events. Gold interventions are diagnostics only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_partner_fit import expanded_bank
from voice_selective_fit import read
from voice_relation_axis import margin,fit_basis
from rescore_population_credit import load,require,select


def probe(d,n):
    import torch
    from ziwago.cognition.language.role_product import role_product
    old=d.parent/"voice_partner_trace"
    base=read(old,"retimed",n)
    bank=list(expanded_bank(old,n))
    x=torch.stack([r[0] for r,*_ in bank])
    s=torch.tensor([1.,-1.]).repeat(len(bank)//2)
    for i in range(0,len(bank),2):
        a,b=bank[i:i+2]
        require(a[3]==b[3] and a[1][0]==b[2] and a[2]==b[1][0],"Mispaired observations")
    basis=base["role_basis"]
    sign=torch.sign(margin(x[:,:64],basis)@s.double())
    fresh,flip=fit_basis(x[:,:64],base["statistics"]["ridge"])
    voice.record(stage="prior",seed=n,train=len(bank),ridge=base["statistics"]["ridge"],
                 correct=int((sign*margin(x[:,:64],basis)*s>0).sum()),
                 average_scale=float(margin(x[:,:64],basis).abs().mean()),
                 sensory_rms=base["phase_map"]["rms"].tolist())
    for arm,group in (("retimed","longer"),("sendtrace","names"),("sendtrace","independent")):
        source=read(old,arm,n)
        tape=read(old,"trajectory_"+group+"_"+arm,n)
        records=select(load(old,group+"_"+arm+str(n)),"free")
        require(len(tape)==len(records)==32,"Missing transfer observations")
        cols=source["ids"]
        for z,r in zip(tape,records,strict=True):
            require(r["x_hash"]==voice.fingerprint(z),"Tape mismatch")
            if not r["detail"][0]["active"]:
                voice.record(stage="silent",seed=n,task=group,query=r["prompt"])
                continue
            x=z[0].clone()
            true=r["gold"][0]
            other=r["gold"][-3]
            direction=1 if r["expected"].split()[1] in ("sent","gave","lent") else -1
            q=float(margin(x[:64],basis)*sign*direction)
            c=x[384:448]
            torch.testing.assert_close(x[384:512],role_product(x[:64],basis))
            choose={}
            for name,change in (("native",x[448:512]),("reverse",-x[448:512]),
                                ("remove",torch.zeros_like(c)),("oracle",direction*sign*c)):
                trial=x.clone()
                trial[384:512]=torch.nn.functional.normalize(torch.cat((c,change)),dim=0)
                scores=trial@source["W"]
                choose[name]=cols[int(scores.argmax())]
            require(choose["native"]==r["ids"][0],"Reconstruction mismatch")
            voice.record(stage="audit",seed=n,task=group,query=r["prompt"],order=r["group"],
                         target=true,other=other,direction=direction,margin=q,
                         refresh_margin=float(margin(x[:64],fresh)*flip*direction),**choose)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for seed in (42,43):
        probe(Path(sys.argv[1]),seed)
