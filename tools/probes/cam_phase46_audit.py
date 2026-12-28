"""Reconstruct actual gap sequence matrix, source manifest and exact search."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_native_phase45 import plan

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    totals={};samples=[]
    for r in rows:
        codes,events=plan(r["seed"],width=r["width"]);rng=np.random.default_rng(r["seed"]+10000)
        q=[(x+.25*rng.normal(size=r["width"])).astype(np.float32) for x in codes.reshape(-1,r["width"])]
        q.extend(rng.normal(size=(8,r["width"])).astype(np.float32))
        sample={}
        for name,a in r["arms"].items():
            rec=a["receipts"];writer=[v for v in rec if v["learn"]]
            assert len(rec)==len(events)==a["physical_training_ticks"]
            width=len(writer[0]["actual_writer_code"]);W=torch.zeros(width,width,dtype=torch.float32)
            actual={};outgoing=set()
            for i,(v,event) in enumerate(zip(rec,events,strict=True)):
                learn,t,o,x=event
                assert v["tick"]==i+1 and v["learn"]==learn and v["trajectory"]==t and v["ordinal"]==o
                assert v["input_sha256"]==data_sha256(torch.from_numpy(x)) and data_sha256(W)==v["before_seq_sha256"]
                if learn:
                    cur=torch.tensor(v["actual_writer_code"],dtype=torch.float32)
                    assert data_sha256(cur)==v["code_sha256"]
                    if v["sequence_write"]:
                        s=v["source"];p=actual[s["tick"]]
                        assert s["trajectory"]==p["trajectory"] and s["ordinal"]==p["ordinal"]==v["ordinal"]-1
                        assert s["input_sha256"]==p["input_sha256"] and s["code_sha256"]==p["code_sha256"]
                        assert (s["trajectory"]!=v["trajectory"])==(name=="sham")
                        gain=1. if name=="fixed" else math.exp(-v["actual_gap_ticks"]/12.)
                        assert gain==v["scale"]
                        prior=torch.tensor(p["actual_writer_code"],dtype=torch.float32)
                        dw=(torch.outer(cur,prior)-.30*torch.outer(prior,cur))/max(1.,float(cur.sum()));dw.fill_diagonal_(0.)
                        W=(.995*W+max(r["eta_ca3"]*12.,.12)*gain*dw).clamp(-1.,1.)
                        if name!="sham":outgoing.add(s["tick"])
                    actual[v["tick"]]=v
                assert data_sha256(W)==v["after_seq_sha256"]
            assert data_sha256(W)==a["seq_after_sha256"]
            entries=[]
            for e in a["entries"]:
                p=actual[e["tick"]]
                e={**e,"input":torch.tensor(e["input"],dtype=torch.float32),"code":torch.tensor(e["code"],dtype=torch.float32)}
                assert e["input_sha256"]==p["input_sha256"]==data_sha256(e["input"])
                assert e["code_sha256"]==p["code_sha256"]==data_sha256(e["code"])
                assert e["outgoing"]==(e["tick"] in outgoing)
                assert e["trajectory"]==p["trajectory"] and e["ordinal"]==p["ordinal"]
                entries.append(e)
            assert data_sha256([r["source_sha256"],a["matrix_sha256"],tuple(entries)])==a["source_manifest_sha256"]
            bank=torch.stack([e["code"] for e in entries]);inputs=torch.stack([e["input"] for e in entries]).double()
            by={e["tick"]:e for e in entries}
            assert len(q)==len(a["reads"])==len(a["outcomes"])==a["physical_reads"]
            stats=dict(eligible=0,native_top1=0,source_top1=0,source_admitted=0,outside=0,outside_admitted=0,
                       novel=0,novel_source_match=0,source_identity_correct=0,dots=0,bounds=0)
            for i,(x,read,outcome) in enumerate(zip(q,a["reads"],a["outcomes"],strict=True)):
                assert read["tick"]==len(rec)+i+1 and read["input_sha256"]==data_sha256(torch.from_numpy(x))
                vector=torch.from_numpy(x).double()
                cos=(inputs@vector)/(inputs.norm(dim=1)*vector.norm())
                order=sorted(range(len(entries)),key=lambda j:(-float(cos[j]),entries[j]["tick"]))
                score=float(cos[order[0]]);margin=score-float(cos[order[1]])
                chosen=entries[order[0]]["tick"] if score>=.75 and margin>=.2 else None
                assert read["chosen_tick"]==chosen
                stats["dots"]+=read["certificate"]["exact_evaluations"];stats["bounds"]+=read["certificate"]["bound_evaluations"]
                assert not read["certificate"].get("bound_violation",False)
                def pred(cue):
                    drive=cue@W.T;return (drive>drive.mean()).float().flatten()
                native=pred(torch.tensor(read["native_cue"],dtype=torch.float32))
                assert native.int().tolist()==read["native_prediction"]
                def top(bits):
                    scores=(bank==bits).float().mean(-1);return int(torch.argsort(scores,descending=True,stable=True)[0])
                assert top(native)==outcome["native_score"]["top1"]
                if chosen is None:
                    assert read["source"] is None and read["predicted_bits"] is None and read["reason"]=="no_certified_source"
                else:
                    e=by[chosen];assert read["source"]=={k:e[k] for k in ("trajectory","ordinal","tick","input_sha256","code_sha256","outgoing")}
                    if e["outgoing"]:
                        result=pred(e["code"]);assert result.int().tolist()==read["predicted_bits"] and read["reason"]=="attested_source_code"
                        assert top(result)==outcome["source_score"]["top1"]
                    else:assert read["predicted_bits"] is None and read["reason"]=="no_attested_outgoing_link"
                if i<len(writer):stats["source_identity_correct"]+=int(chosen==writer[i]["tick"])
                else:stats["novel"]+=1;stats["novel_source_match"]+=int(chosen is not None)
                if outcome["eligible"]:
                    stats["eligible"]+=1;stats["native_top1"]+=int(outcome["native_score"]["top1"]==outcome["target"])
                    stats["source_admitted"]+=int(outcome["source_score"] is not None)
                    stats["source_top1"]+=int(outcome["source_score"] is not None and outcome["source_score"]["top1"]==outcome["target"])
                else:
                    stats["outside"]+=1;stats["outside_admitted"]+=int(outcome["source_score"] is not None)
            sample[name]=stats
            for k,v in stats.items():totals.setdefault(name,{})[k]=totals.setdefault(name,{}).get(k,0)+v
        assert len({data_sha256(a["source_identity"]) for a in r["arms"].values()})==1
        samples.append(dict(seed=r["seed"],arms=sample))
    return dict(status="AUDITED_NATIVE_EXACT_GAP_SOURCE_CUE",source_sha256=rows[0]["source_sha256"],samples=samples,totals=totals,
                G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
