"""Replayed original strict/native gate-aware owner prefix exactness."""
import argparse,hashlib,json
from pathlib import Path
def read(p):
 H=hashlib.sha256();blocks=[];panels={};cb=[];gate=None;terminal=None
 for l in p.open("rb"):
  H.update(l);r=json.loads(l)
  if r["stage"]=="physical_receipt":blocks.append((r["start"],r["end"],r["values"]["sha256"]))
  elif r["stage"]=="panel":panels[r["tag"],r["key"]]=([v["score_f32_sha256"]for v in r["ranks"]],r["actual"],r["events"],r["receipts"],r["sidecar_after"])
  elif r["stage"]=="actual_swr_callback":cb.append(r)
  elif r["stage"]=="postwake_gate":gate=r
  elif r["stage"]=="terminal":terminal=r
 return H.hexdigest(),blocks,panels,cb,gate,terminal
def main():
 p=argparse.ArgumentParser();p.add_argument("strict",type=Path);p.add_argument("corrected",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 x,y=read(a.strict),read(a.corrected)
 assert len(x[1])==144 and x[1]==y[1] and len(x[2])==36 and x[2]==y[2] and len(x[3])==4 and x[3]==y[3]
 assert x[5]["status"]=="FAIL"and y[5]["status"]=="COMPLETE"and y[5]["debt_status"]=="DEFERRED_GATE"and y[4]["f_mod"]==0 and y[4]["phase"]=="awake"and y[4]["process_s"]>=y[4]["sleep_threshold"]
 out=dict(original_sha=x[0],corrected_sha=y[0],physical_blocks_exact=144,held_panels_exact=36,callbacks_exact=4,actual_gate=y[4],original_strict_attempt_failed=True,execution_permitted=False)
 with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 print(out)
if __name__=="__main__":main()
