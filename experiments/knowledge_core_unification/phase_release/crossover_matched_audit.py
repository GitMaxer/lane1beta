import gzip,json,pathlib,collections,statistics,math
import sys
root=pathlib.Path(sys.argv[1])
out={};all_depletion=[]
for p in sorted(root.glob("crossover-*-*/raw.jsonl.gz")):
 r=[json.loads(l)for l in gzip.open(p,"rt")];g=collections.defaultdict(dict)
 for x in r:
  if x["stage"]=="speech":g[x["block"]][x["key"]]=x
 eq={"ids":0,"finish":0,"ticks":0,"source":0,"first_path":0,"first_mixture":0,"first_feature":0,"all_feature":0,"all_frames":0}
 ds=[]
 for k,x in g["live"].items():
  y=g["clock"][k]
  for a in ("ids","finish","ticks"):eq[a]+=x[a]==y[a]
  eq["source"]+=x["sources"]==y["sources"]
  a=x["paths"];b=y["paths"]
  if a and b:
   eq["first_path"]+=a[0]==b[0];eq["first_mixture"]+=a[0]["mixture"]==b[0]["mixture"];eq["first_feature"]+=a[0].get("feature")==b[0].get("feature")
  eq["all_feature"]+=[z.get("feature")for z in a]==[z.get("feature")for z in b]
  eq["all_frames"]+=[z.get("frames")for z in a]==[z.get("frames")for z in b]
  for i,(l,q) in enumerate(zip(a,b)):
   if l["event"]and q["event"]:
    ds.append(abs(l["gain"]-q["gain"]))
 for w in [x for x in r if x["stage"]=="wave"]:
  rr=w["records"]
  for i,p0 in enumerate(rr):
   if i and rr[i-1]["task"]==p0["task"]and not rr[i-1]["event"]:
    a=rr[i-1];all_depletion.append(dict(owner=p.parent.name,wave=w["wave"],task=w["tasks"][p0["task"]],pos=p0["pos"],credit=p0["credit"],peak_before=a["peak"],peak_after=p0["peak"],gain_before=a["gain"],gain_after=p0["gain"]))
 out[p.parent.name]={"equal":eq,"matched_eventful_gain_max":max(ds,default=0),"n":len(g["live"])}
print(json.dumps({"per_owner":out,"all_depletion":all_depletion,"depletion_count":len(all_depletion),"peak_drop_gt1e-10":sum(x["peak_after"]<x["peak_before"]-1e-10 for x in all_depletion),"max_peak_drop":max(x["peak_before"]-x["peak_after"]for x in all_depletion)},sort_keys=True))
