"""Audit actual CA3 gap sequence weights and raw/live prediction decisions."""
import argparse,json,math
from pathlib import Path
import torch

from ziwago.organism.trainer_handoff import data_sha256


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[]
    for r in rows:
        result={}
        for name,a in r["arms"].items():
            rec=a["receipts"];writer=[v for v in rec if v["learn"]]
            width=len(writer[0]["actual_writer_code"]);W=torch.zeros(width,width,dtype=torch.float32)
            seen={};actual={};writes=0;skips=0
            for i,v in enumerate(rec):
                assert v["tick"]==i+1 and data_sha256(W)==v["before_seq_sha256"]
                if v["learn"]:
                    cur=torch.tensor(v["actual_writer_code"],dtype=torch.float32)
                    assert data_sha256(cur)==v["code_sha256"] and v["ordinal"]==seen.get(v["trajectory"],(-1,None))[0]+1
                    prev=seen.get(v["trajectory"])
                    if prev is not None:
                        dt=v["tick"]-prev[1];assert dt==v["actual_gap_ticks"] and prev[1]==v["actual_predecessor_tick"]
                        expected=name!="none" and dt<=r["policy"]["max_gap"]
                        assert v["sequence_write"]==expected
                        if not expected:skips+=1
                    else:assert not v["sequence_write"]
                    if v["sequence_write"]:
                        s=v["source"];p=actual[s["tick"]]
                        assert s["trajectory"]==p["trajectory"] and s["ordinal"]==p["ordinal"]==v["ordinal"]-1
                        assert s["input_sha256"]==p["input_sha256"] and s["code_sha256"]==p["code_sha256"]
                        assert (s["trajectory"]!=v["trajectory"])==(name=="sham")
                        gain=1. if name=="fixed" else math.exp(-v["actual_gap_ticks"]/r["policy"]["tau"])
                        assert gain==v["scale"]
                        prior=torch.tensor(p["actual_writer_code"],dtype=torch.float32)
                        dw=(torch.outer(cur,prior)-.30*torch.outer(prior,cur))/max(1.,float(cur.sum()));dw.fill_diagonal_(0.)
                        before=W.clone();W=(.995*W+max(r["eta_ca3"]*12.,.12)*gain*dw).clamp(-1.,1.)
                        assert math.isclose(float((W-before).norm()),v["delta_norm"],abs_tol=1e-8,rel_tol=0.)
                        writes+=1
                    seen[v["trajectory"]]=(v["ordinal"],v["tick"]);actual[v["tick"]]=v
                else:assert not v["sequence_write"]
                assert data_sha256(W)==v["after_seq_sha256"]
            assert writes==a["sequence_writes"] and data_sha256(W)==a["seq_after_sha256"]
            bank=torch.tensor([v["actual_writer_code"] for v in writer],dtype=torch.float32)
            stats={}
            for arm,queries in [("direct",a["direct"]),("actual_queries",a["actual_queries"])]:
                result_rows=[]
                for i,q in enumerate(queries):
                    cue=bank[i] if arm=="direct" else torch.tensor(q["actual_cue"],dtype=torch.float32)
                    if arm!="direct":assert q["actual_query_tick"]==len(rec)+i+1
                    drive=cue@W.T;bits=(drive>drive.mean(dim=-1,keepdim=True)).float().flatten()
                    assert bits.int().tolist()==q["predicted_bits"] and math.isclose(float(drive.norm()),q["drive_norm"],abs_tol=1e-8)
                    score=(bank==bits).float().mean(-1);top=torch.argsort(score,descending=True,stable=True)
                    assert int(top[0])==q["top1"] and float(score[top[0]])==q["top1_score"] and float(score[top[0]]-score[top[1]])==q["margin"]
                    target=q["target"]
                    if target is not None:
                        assert writer[target]["ordinal"]==writer[i]["ordinal"]+1 and writer[target]["trajectory"]==writer[i]["trajectory"]
                        assert q["eligible"]==(writer[target]["tick"]-writer[i]["tick"]<=r["policy"]["max_gap"])
                    result_rows.append(dict(eligible=q["eligible"],top1=target is not None and int(top[0])==target,
                        bit_acc=None if target is None else float((bank[target]==bits).float().mean()),target=target,drive=q["drive_norm"]))
                known=[v for v in result_rows if v["eligible"]];not_known=[v for v in result_rows if not v["eligible"]]
                stats[arm]=dict(known_count=len(known),known_top1=sum(v["top1"] for v in known),known_bit_accuracy=sum(v["bit_acc"] for v in known)/len(known),
                    outside_or_terminal=len(not_known),nonzero_drive_outside=sum(v["drive"]>0 for v in not_known))
            result[name]=dict(actual_training_ticks=a["actual_training_ticks"],actual_read_ticks=a["actual_read_ticks"],sequence_writes=writes,skips=skips,stats=stats)
        assert len({data_sha256(a["source_identity"]) for a in r["arms"].values()})==1
        samples.append(dict(seed=r["seed"],arms=result))
    return dict(status="AUDITED_NATIVE_EXACT_CA3_GAP",source_sha256=rows[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
