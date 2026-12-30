"""Local physical join guard tests; not a reconstructed observer receipt.
Uses actual published Blue physical/decoder rows, constructing only a
test fixture of expected linkage fields. Missing historical pre-codec
vectors and codec calls are not fabricated or asserted.
"""
import argparse,gzip,json,copy
from pathlib import Path
from source_residual_harness import local_join
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def reject(rows,events,scope,owner,base,tag):
    try:local_join(rows,events,scope,owner,base,tag)
    except RuntimeError:return
    raise AssertionError("incorrect join accepted")
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);a=p.parse_args()
    count=0;ticks=0;sample=None
    for mode in ("scope_only","event_geometry"):
        with gzip.open(a.directory/(mode+".jsonl.gz"),"rt")as f:
            for ln in f:
                r=json.loads(ln)
                if r["stage"]!="panel"or r["tag"]!="post-A":continue
                dc=[x for x in r["events"]if x["stage"]=="decoder_component"and x["pos"]==0]
                phys=[x for x in r["events"]if x["stage"]=="physical"and x["position"]==0]
                allphys=[x for x in r["events"]if x["stage"]=="physical"]
                need(len(dc)==1 and phys and allphys,"actual physical observation")
                base=allphys[0]["before"];scope=r["tag"]+":"+mode+":"+r["key"];owner=r["owner_after"]
                # This is deliberately a minimal join TEST FIXTURE, not an
                # actual historical pre-codec measurement or codec tape.
                row=dict(scope_id=scope,owner_anchor_claim=owner,episode_base_tick=base,source_current="UNASSESSED",execution_permitted=False,
                    q=dc[0]["q"],token_input=dc[0]["presented"],tick_before=phys[0]["before"],tick_after=phys[0]["before"])
                local_join([row],r["events"],scope,owner,base,r["tag"])
                count+=1;ticks+=len(phys);sample=([row],r["events"],scope,owner,base,r["tag"])
    need(count==96 and ticks==297,"exact historical physical fixture")
    rows,events,scope,owner,base,tag=sample
    reject([],events,scope,owner,base,tag);reject(rows+rows,events,scope,owner,base,tag)
    reject(rows,events,scope+"-wrong",owner,base,tag)
    reject(rows,events,scope,"f"*64,base,tag)
    bad=copy.deepcopy(rows);bad[0]["q"]["sha256"]="0"*64;reject(bad,events,scope,owner,base,tag)
    bad=copy.deepcopy(rows);bad[0]["tick_before"]-=1;reject(bad,events,scope,owner,base,tag)
    bad=copy.deepcopy(events);next(x for x in bad if x["stage"]=="physical"and x["position"]==0)["input"]["sha256"]="0"*64;reject(rows,bad,scope,owner,base,tag)
    bad=copy.deepcopy(events);next(x for x in bad if x["stage"]=="physical"and x["position"]==0)["tick"]+=1;reject(rows,bad,scope,owner,base,tag)
    reject(rows,events,scope,owner,base,"stock-initial");local_join([],events,scope,owner,base,"stock-initial")
    print("actual historical physical linkage fixtures",count,"frames",ticks,"negative guards",9,"PASS; historical pre-codec data missing")
if __name__=="__main__":main()
