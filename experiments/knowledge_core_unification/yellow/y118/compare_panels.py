"""Selective exact archived panel access, no joined ZIP or restored raw."""
import argparse,base64,hashlib,json,struct,zipfile
from pathlib import Path
import numpy as np
from segmented_zip import VerifiedParts
import cohort_archive as c
FIELDS=("actual","ranks","receipts","events","scoped","sidecar_after")
def run(manifest,name,raw):
 H=hashlib.sha256();P={};reconstructed=0;verified_refs=0;raw_panels=0;rows=0
 with VerifiedParts(manifest)as parts,zipfile.ZipFile(parts,"r")as z:
  names=z.namelist();c.req(len(names)==len(set(names))and len(names)<=c.MAX_RUNS*c.MAX_REFS+c.MAX_RUNS+2,"bounded archive inventory")
  c.req(z.getinfo("manifest.json").file_size<=32768,"bounded cohort manifest")
  m=json.loads(z.read("manifest.json"));c.req(m["format"]==c.FORMAT and 0<len(m["runs"])<=c.MAX_RUNS,"exact archive format")
  found=[(i,r)for i,r in enumerate(m["runs"])if r["name"]==name];c.req(len(found)==1,"one selected original run");i,r=found[0]
  c.req(c.valid_sha(r["raw_sha256"])and r["rows"]<=c.MAX_ROWS and z.getinfo(f"runs/{i}.index").file_size==4*r["rows"],"bounded selected index")
  idx=[a[0]for a in struct.iter_unpack("<I",z.read(f"runs/{i}.index"))];needed=set(idx);c.req(max(needed)<m["catalog_rows"],"exact index bounds")
  with z.open("catalog.jsonl")as f:
   for j,l in enumerate(c.lines(f)):
    c.req(j<m["catalog_rows"],"bounded row scan");rows+=1
    if j not in needed:continue
    q=json.loads(l);c.req(c.canon(q)==l,"canonical archived row")
    if q["stage"]=="panel":
     k=q["tag"],q["key"];c.req(k not in P,"unique archived panel");P[k]=q
  c.req(rows==m["catalog_rows"],"exact catalog inventory")
  def decode(v):
   nonlocal verified_refs
   if type(v)is list:return [decode(x)for x in v]
   if type(v)is not dict:return v
   c.req(c.MARK not in v,"marker outside typed binary key")
   out={}
   for k,x in v.items():
    if k in c.KEYS and type(x)is dict and set(x)=={c.MARK,"size"}:
     h=x[c.MARK];n=x["size"];c.req(c.valid_sha(h)and type(n)is int and 0<=n<=c.MAX_BLOB,"bounded selected blob")
     member="blobs/"+h;c.req(z.getinfo(member).file_size==n,"exact selected blob size")
     b=z.read(member);c.req(c.sha(b)==h,"exact selected blob identity");verified_refs+=1
     out[k]=base64.b64encode(b).decode()
    else:out[k]=decode(x)
   return out
  R=[]
  for line in raw.open("rb"):
   H.update(line);q=json.loads(line)
   if q["stage"]!="panel":continue
   raw_panels+=1;k=q["tag"],q["key"];c.req(k in P,"matched actual archived panel")
   a=decode(P.pop(k));reconstructed+=len(c.canon(a))
   x=a["actual"];y=q["actual"]
   ds=[]
   if len(a["ranks"])==len(q["ranks"]):
    for aa,bb in zip(a["ranks"],q["ranks"]):
     if aa["position"]==bb["position"]and aa["eventful"]and bb["eventful"]:
      va=base64.b64decode(aa["score_f32_b64"],validate=True);vb=base64.b64decode(bb["score_f32_b64"],validate=True)
      c.req(c.sha(va)==aa["score_f32_sha256"]and c.sha(vb)==bb["score_f32_sha256"],"actual score identities")
      ds.append(dict(pos=aa["position"],same_score_sha=aa["score_f32_sha256"]==bb["score_f32_sha256"],max_abs=float(np.max(np.abs(np.frombuffer(va,np.float32).astype(np.float64)-np.frombuffer(vb,np.float32).astype(np.float64))))))
   R.append(dict(tag=k[0],key=k[1],same_fields={f:a[f]==q[f]for f in FIELDS},same_decision=(x["decision_ids"]==y["decision_ids"]and x["learned_eos"]==y["learned_eos"]and x["observed_output"]==y["observed_output"]and x["physical_ticks"]==y["physical_ticks"]),same_exact=a["exact"]==q["exact"],archived_exact=a["exact"],comparison_exact=q["exact"],archived_blank_EOS=bool(x["decision_ids"]==[50256]and x["learned_eos"]and not x["observed_output"].strip()),comparison_blank_EOS=bool(y["decision_ids"]==[50256]and y["learned_eos"]and not y["observed_output"].strip()),scores=ds))
  c.req(not P,"all archived panels matched")
 return dict(status="EXACT_SELECTED_ARCHIVE_PANEL_COMPARISON",archive_run=name,archived_raw_sha=r["raw_sha256"],comparison_raw_sha=H.hexdigest(),raw_panels=raw_panels,catalog_rows=rows,reconstructed_panel_bytes=reconstructed,verified_selected_blob_refs=verified_refs,full_archive_revalidated=False,joined_zip_materialized=False,restored_raw_materialized=False,records=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("name");p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.manifest,a.name,a.raw)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 R=d["records"];scores=[s for r in R for s in r["scores"]];print(dict(panels=len(R),same_decisions=sum(r["same_decision"]for r in R),same_exact=sum(r["same_exact"]for r in R),same_fields={k:sum(r["same_fields"][k]for r in R)for k in FIELDS},score_count=len(scores),score_equal=sum(s["same_score_sha"]for s in scores),max_score_delta=max(s["max_abs"]for s in scores),reconstructed_panel_bytes=d["reconstructed_panel_bytes"],verified_selected_blob_refs=d["verified_selected_blob_refs"]))
if __name__=="__main__":main()
