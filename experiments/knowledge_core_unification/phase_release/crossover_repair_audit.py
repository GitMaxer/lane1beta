import gzip,json,hashlib,collections, pathlib,statistics
import sys
root=pathlib.Path(sys.argv[1])
def req(x,m):
 if not x:raise ValueError(m)
def decode(s):
 def pairs(items):
  d={}
  for k,v in items:
   req(k not in d,"duplicate JSON key");d[k]=v
  return d
 return json.loads(s,object_pairs_hook=pairs,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
def exact(x):return x["finish"]=="learned_eos" and x["ids"]==x["expected"]
def sha(x):return hashlib.sha256(x).hexdigest()
jobs={};out={}
for d in sorted(root.glob("crossover-*-*")):
 if d.name not in ("crossover-3701-forward","crossover-3701-inverse","crossover-3709-repair","crossover-3709-inverse","crossover-3719-forward","crossover-3719-repair"):continue
 if not d.is_dir():continue
 rawz=(d/"raw.jsonl.gz").read_bytes();raw=gzip.decompress(rawz)
 log=(d/"phase.log").read_bytes()
 replay=b"".join(l[len(b"PHASE338 "):]+b"\n" for l in log.splitlines() if l.startswith(b"PHASE338 "))
 req(raw==replay,"exact log/raw")
 rows=[decode(x)for x in raw.splitlines()];st=rows[0];seed=st["seed"];mode=st["mode"]
 req(st["source"]["source_checkout_sha"]==("64904a1fccb87899890e9a919afb9408943aebc6" if d.name.endswith("-repair") else "201b43ec6e4c9fa6006ed3900ac489a609d1765d") and st["source"]["runtime_source_sha256"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71" and st["vocab"]==50257,"exact source")
 req(collections.Counter(x["stage"]for x in rows)=={"start":1,"init":1,"wave":24,"speech":94,"block":6,"end":1},"complete stages")
 init=rows[1];end=rows[-1]
 req(end["restored"]and not end["installed"]and end["total"]==94,"terminal")
 wave=[x for x in rows if x["stage"]=="wave"];speech=[x for x in rows if x["stage"]=="speech"];blocks=[x for x in rows if x["stage"]=="block"]
 req([w["wave"]for w in wave]==list(range(1,25)),"chronological waves")
 prev_missing=[];eventful=0;allrows=0;teacher_tasks=0
 for w in wave:
  rr=w["records"];req(len(w["tasks"])==len(w["sources"])==len(w["traces"])==8,"teacher task/count");teacher_tasks+=8
  by=collections.defaultdict(list)
  for r in rr:by[r["task"]].append(r)
  req(set(by)==set(range(8)),"teacher index")
  for i,t in by.items():
   req([r["pos"]for r in t]==list(range(len(t)))and len(t)in(2,3)and [r["target"]for r in t][-1]==50256,"teacher positions")
   req(len(w["sources"][i])==1 and w["sources"][i][0]["status"]=="QUALIFIED","single factual source")
   for j,r in enumerate(t):
    allrows+=1;eventful+=int(r["event"])
    req(r["prefix"]==[z["target"]for z in t[:j]],"teacher prefix")
    req((r["event"]and r["ticks"]>0 and r["skip"]is None and r["pre"] is not None)or (not r["event"]and r["ticks"]==0 and r["skip"]=="no_mesh_winner_event"and r["pre"]is None),"teacher event admission")
    if j>0 and not t[j-1]["event"]:
     req("credit"in r,"prior encoded credit carried")
     prev_missing.append(dict(wave=w["wave"],task=w["tasks"][i],pos=j,credit=r["credit"],before=t[j-1]["gain"],after=r["gain"],peak_before=t[j-1]["peak"],peak_after=r["peak"]))
 req(teacher_tasks==192 and allrows==480 and eventful==sum(w["writes"]for w in wave),"actual writes")
 groups=collections.defaultdict(dict)
 for x in speech:
  req(x["key"]not in groups[x["block"]],"duplicate query");groups[x["block"]][x["key"]]=x
  for j,p in enumerate(x["paths"]):
   req(p["pos"]==j and p["prefix"]==x["ids"][:j],"free actual prefix")
   if p["event"]:req(p["winner"]==x["ids"][j] and bool(p["frames"]),"native score/decision")
  req((x["finish"]=="learned_eos")==bool(x["ids"]and x["ids"][-1]==50256),"learned eos")
 req(set(groups)=={"mid","live","clock","hold","sham","stock"},"complete modes")
 req(len(groups["mid"])==9 and all(len(groups[b])==17 for b in ("live","clock","hold","sham","stock")),"complete panel")
 req(all(b["restored"]and b["count"]==len(groups[b["block"]])for b in blocks) and end["owner"]==blocks[-1]["owner"],"owner restored")
 stats={}
 for b,gr in groups.items():
  fact=[x for x in gr.values()if x["expected"] and len(x["expected"])>1]
  cs=collections.Counter()
  for x in fact:
   cs["n"]+=1;cs["exact"]+=int(exact(x));cs["first"]+=int(bool(x["ids"])and x["ids"][0]==x["expected"][0])
   k="single"if len(x["expected"])==2 else"double"
   cs[k]+=1;cs[k+"_exact"]+=int(exact(x))
   if len(x["ids"])==0:cs["missing_onset"]+=1
   elif x["ids"][0]==50256:cs["immediate_eos"]+=1
   elif len(x["paths"])>1 and x["paths"][0]["event"]and x["ids"][0]==x["expected"][0]:
    if len(x["ids"])>1 and x["ids"][1]==x["expected"][1]:cs["correct_second"]+=1
   if x["finish"]!="learned_eos":cs[x["finish"]]+=1
  cs["silence"]=int(exact(gr["silence"]));stats[b]=dict(cs)
 jobs[(seed,mode)]=(st,init,groups,wave)
 out[d.name]=dict(raw_sha=sha(raw),gzip_sha=sha(rawz),log_sha=sha(log),zip_sha=sha((root/(d.name+".zip")).read_bytes()),eventful=eventful,eventless=480-eventful,
  eventless_advances=len(prev_missing),missing_credit_positive=sum(z["credit"]>0 for z in prev_missing),missing_peak_drop=sum(z["peak_after"]<z["peak_before"]-1e-10 for z in prev_missing),missing_credit=statistics.median(z["credit"]for z in prev_missing)if prev_missing else None,stats=stats,init_owner=init["owner"],training_ticks=sum(w["ticks"]for w in wave))
paired={}
for seed in (3701,3709,3719):
 sa,ia,a,wa=jobs[(seed,"forward")];sb,ib,b,wb=jobs[(seed,"inverse")]
 req(ia["labels"]==ib["labels"]and ia["axes"]==ib["axes"]and ia["owner"]==ib["owner"],"same source dictionary AND actual post-exec initial owner")
 req(len(wa)==len(wb)==24 and all(x["tasks"]==y["tasks"] and x["sources"]==y["sources"] for x,y in zip(wa,wb)), "exact same actual teacher source witnesses and order")
 result={}
 for m in ("live","clock","hold","sham","stock"):
  n=0;both=0;first=0;inverse=0;paired_directions=0;paired_upstream=0;first_mix=0;first_physical=0;both_content=0
  for k,x in a[m].items():
   if k=="silence":continue
   y=b[m][k]
   req(x["prompt"]==y["prompt"] and x["expected"][0]==y["expected"][0] and len(x["expected"])+len(y["expected"])==5,"same-prompt opposite length")
   n+=1;both+=int(exact(x)and exact(y))
   ok=bool(x["ids"] and y["ids"] and x["ids"][0]==x["expected"][0]==y["ids"][0])
   first+=int(ok)
   if ok and len(x["ids"])>=2 and len(y["ids"])>=2:
    inverse+=int(x["ids"][1]==x["expected"][1] and y["ids"][1]==y["expected"][1])
   if x["sources"] and y["sources"]:paired_directions+=int(x["sources"][0].get("direction")==y["sources"][0].get("direction"))
   paired_upstream+=int(x["upstream"]==y["upstream"])
   if x["paths"] and y["paths"]:
    first_mix+=int(x["paths"][0].get("mixture") is not None and x["paths"][0]["mixture"]==y["paths"][0].get("mixture"))
    first_physical+=int(x["paths"][0].get("feature")is not None and x["paths"][0]["feature"]==y["paths"][0].get("feature"))
  result[m]=dict(n=n,joint_exact=both,shared_correct_first=first,correct_opposite_second=inverse,paired_direction=paired_directions,upstream_equal=paired_upstream,first_mix_equal=first_mix,first_feature_equal=first_physical)
 paired[str(seed)]=dict(initial_owner_equal=ia["owner"]==ib["owner"],modes=result)
print(json.dumps(dict(jobs=out,paired=paired),indent=2,sort_keys=True))