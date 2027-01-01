"""Actual native observer-only sensory vs source-qualified apical outcome.
Read prior exact archive selected rows; no joined ZIP or raw restore.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def want(q):
 return q["stage"]in("terminal","physiology","physical_receipt","phase_transition","native_window_selection","actual_swr_callback","wake_ready")or(q["stage"]=="panel"and q["tag"]in("pre","post","debt"))
def parse(rows):
 P={};B={};t=None;windows=[];cb=[];phys=[];blocks=[];changes=[];wake=None
 for d in rows:
  st=d["stage"]
  if st=="panel"and d["tag"]in("pre","post","debt"):
   k=d["tag"],d["key"];assert k not in P
   P[k]=dict(exact=d["exact"],fields={f:sha(d[f])for f in FIELDS})
  elif st=="native_window_selection":windows.append(d)
  elif st=="actual_swr_callback":cb.append(d)
  elif st=="physiology":phys.append(d)
  elif st=="physical_receipt":blocks.append(d)
  elif st=="phase_transition":changes.append(d)
  elif st=="wake_ready":wake=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and len(P)==54 and len(windows)==1 and len(cb)==4 and wake
 return dict(P=P,window=windows[0],cb=cb,phys=phys,blocks=blocks,changes=changes,wake=wake,t=t)
def compare(raw,manifest,receipt):
 r=json.loads(receipt.read_text());a=parse(selected(manifest,receipt,want));H=hashlib.sha256()
 def lines():
  for l in raw.open("rb"):
   H.update(l);d=json.loads(l)
   if want(d):yield d
 b=parse(lines());x=a["t"];y=b["t"]
 assert x["arm"]=="sensory"and y["arm"]=="sensory"and x["seed"]==y["seed"]and x["train_ticks"]==y["train_ticks"]==180 and x["postwake_train_ticks"]==y["postwake_train_ticks"]==0 and x["postwake_physical_ticks"]==y["postwake_physical_ticks"]==40
 keys=set(a["P"]);assert len(keys)==54 and keys==set(b["P"])
 parity={f:sum(a["P"][k]["fields"][f]==b["P"][k]["fields"][f]for k in keys)for f in FIELDS};assert all(x==54 for x in parity.values())
 tick=a["window"]["tick"];assert tick==b["window"]["tick"]
 assert a["window"]==b["window"],"exact same actual pre-window and RNG/source choice"
 for i,j in zip(a["cb"],b["cb"]):assert all(i[k]==j[k]for k in ("tick","phase","source","row","status","actual_error","query_sha","trace_payload","trace_before","trace_after","native_resolved"))
 p=[q for q in a["phys"]if q["tick"]<tick];q=[v for v in b["phys"]if v["tick"]<tick]
 B=[q for q in a["blocks"]if q["end"]<tick];C=[q for q in b["blocks"]if q["end"]<tick];assert p==q and B==C
 assert a["phys"]==b["phys"] and a["blocks"]==b["blocks"] and a["changes"]==b["changes"] and a["wake"]==b["wake"] and a["cb"]==b["cb"],"exact whole original native physiology, callbacks and wake"
 def metrics(z):
  t=z["t"];P=z["P"];K=sorted(k for tag,k in P if tag=="pre");pre={k for k in K if P["pre",k]["exact"]};wake={k for k in K if P["post",k]["exact"]};final={k for k in K if P["debt",k]["exact"]};assert len(pre)==t["pre_exact"]and len(wake)==t["post_exact"]and len(final)==t["debt_exact"]
  return dict(pre=len(pre),wake=len(wake),final=len(final),pre_retained=len(pre&final),wake_retained=len(wake&final),wake_recovered=sorted(final-wake),physical_ticks=t["physical_ticks"],wake_tick=t["wake_ready_tick"],phase_ticks=t["phase_ticks"],apical_updates=t["apical_updates"])
 L=metrics(a);R=metrics(b)
 return dict(status="EXACT_Y144_FULL_NATIVE_SENSORY_CONTROL_PARITY",seed=x["seed"],observer_raw_sha=r["raw_sha256"],raw_sha256=H.hexdigest(),all_held_fields=parity,pre_callback_physiology=len(p),pre_callback_blocks=len(B),actual_window_exact=True,actual_callback_sources=x["debt"],equal_natural_physical_dose=L["physical_ticks"]==R["physical_ticks"]and L["phase_ticks"]==R["phase_ticks"]and L["wake_tick"]==R["wake_tick"],observer=L,actual=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=compare(a.raw,a.manifest,a.receipt)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d)
if __name__=="__main__":main()
