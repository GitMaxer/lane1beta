#!/usr/bin/env python3
"""Independent Frontier 03.3.8 primary recorded native audit, no owner."""
import gzip,json,hashlib,collections,pathlib,statistics,math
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
def sha(x):return hashlib.sha256(x).hexdigest()
def exact(x):return x["expected"] is not None and x["finish"]=="learned_eos" and x["ids"]==x["expected"]
def early(x):return x["expected"] is not None and x["finish"]=="learned_eos"and len(x["ids"])<len(x["expected"])
def pairset(gr):
 return {f"{i}.{w}"for i in range(4)for w in (2,3)if all(exact(gr[f"{o}{i}.{w}"])for o in ("AB","BA"))}
def inventory(gr):
 return dict(n=len(gr),exact=sum(exact(x)for x in gr.values()),single=sum(exact(x)for k,x in gr.items()if k!="silence"and len(x["expected"]or [])==2),double=sum(exact(x)for k,x in gr.items()if k.startswith(("AB","BA"))and len(x["expected"]or [])==3),repeat=sum(exact(x)for k,x in gr.items()if k.startswith(("self.","equal."))),silence=int("silence"in gr and exact(gr["silence"])),early=sum(early(x)for x in gr.values()),finish=dict(collections.Counter(x["finish"]for x in gr.values())))
jobs={};out={}
for d in sorted(root.glob("phase-*-*")):
 if not d.is_dir():continue
 rawz=(d/"raw.jsonl.gz").read_bytes();raw=gzip.decompress(rawz);log=(d/"phase.log").read_bytes()
 replay=b"".join(l[len(b"PHASE338 "):]+b"\n"for l in log.splitlines()if l.startswith(b"PHASE338 "))
 req(raw==replay,"exact log/raw")
 rows=[decode(x)for x in raw.splitlines()];st=rows[0];seed=st["seed"];mode=st["mode"];field=mode=="field"
 req(st["source"]["source_checkout_sha"]=="230821d10c50a5f9e26f502f4a79354e2f96d8f4"and st["source"]["runtime_source_sha256"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"and st["vocab"]==50257,"exact source")
 n=318 if field else 141;nb=13 if field else 5
 req(collections.Counter(x["stage"]for x in rows)=={"start":1,"init":1,"wave":24,"speech":n,"block":nb,"end":1},"complete stages")
 init=rows[1];end=rows[-1];req(end["restored"]and not end["installed"]and end["total"]==n,"terminal")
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
   req(len(w["sources"][i])==len(t)-1 and all(s["status"]=="QUALIFIED"for s in w["sources"][i]),"actual factual source count")
   for j,r in enumerate(t):
    allrows+=1;eventful+=int(r["event"])
    req(r["prefix"]==[z["target"]for z in t[:j]],"teacher prefix")
    req((r["event"]and r["ticks"]>0 and r["skip"]is None and r["pre"]is not None)or (not r["event"]and r["ticks"]==0 and r["skip"]=="no_mesh_winner_event"and r["pre"]is None),"teacher event admission")
    if j>0 and not t[j-1]["event"] and field:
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
 arms=("live","hold","sham","attenuate","clock","global","raw","external","stock")if field else("release","hold","unforced","stock")
 req(set(groups)==({"mid",*arms,"revoke","denied","fallback"}if field else{"mid",*arms}),"complete modes")
 req(len(groups["mid"])==9 and all(len(groups[b])==33 for b in arms),"complete panel")
 req(all(b["restored"]and b["count"]==len(groups[b["block"]])for b in blocks)and end["owner"]==blocks[-1]["owner"],"owner restored")
 stats={b:inventory(gr)for b,gr in groups.items()}
 for b in arms:stats[b]["pairs"]=len(pairset(groups[b]));stats[b]["pair_keys"]=sorted(pairset(groups[b]))
 primary=None;compare=None
 if field:
  gr=groups["live"];primary={}
  for b in ("stock","sham"):
   q=groups[b]
   preserve=[k for k,x in q.items()if exact(x)and(k=="silence"or len(x["expected"]or [])==2 or k.startswith(("self.","equal.")))]
   lost=[k for k in preserve if not exact(gr[k])]
   primary[b]=dict(live_pairs=len(pairset(gr)),base_pairs=len(pairset(q)),strict_gain=len(pairset(gr))>len(pairset(q)),no_decrease=len(pairset(gr))>=len(pairset(q)),preserve_total=len(preserve),lost=lost,live_early=sum(early(x)for x in gr.values()),base_early=sum(early(x)for x in q.values()),pass_retention=(not lost and sum(early(x)for x in gr.values())<=sum(early(x)for x in q.values())))
  compare={}
  for b in ("clock","global","hold","sham","raw","external","attenuate","stock"):
   q=groups[b];eq=collections.Counter()
   for k,x in gr.items():
    y=q[k];req(x["prompt"]==y["prompt"]and x["expected"]==y["expected"],"same held inventory")
    for a in ("ids","finish","ticks","sources"):eq[a]+=x[a]==y[a]
    a=x["paths"];z=y["paths"]
    if a and z:
     eq["first_path"]+=a[0]==z[0];eq["first_feature"]+=a[0].get("feature")==z[0].get("feature");eq["first_mixture"]+=a[0].get("mixture")is not None and a[0]["mixture"]==z[0].get("mixture")
    eq["all_feature"]+=[t.get("feature")for t in a]==[t.get("feature")for t in z];eq["all_frames"]+=[t.get("frames")for t in a]==[t.get("frames")for t in z]
   compare[b]=dict(eq)
  rg=groups["revoke"];dend={}
  for k,x in rg.items():
   if k.startswith("AB"):req(len(x["sources"])==2 and x["sources"][0]["status"]=="QUALIFIED"and x["sources"][1]["status"]=="UNKNOWN"and "direction"not in x["sources"][1],"revoked B source")
   else:req(len(x["sources"])==1 and x["sources"][0]["status"]=="QUALIFIED","unaffected A source")
   dend[k]=dict(exact=exact(x),ids=x["ids"],expected=x["expected"])
  for k,x in groups["denied"].items():
   req(x["sources"][0]["status"]in("UNKNOWN","CONFLICT")and "direction"not in x["sources"][0],"denied source authority")
  compare["denied"]=dict(ids_equal=sum(x["ids"]==groups["fallback"][k]["ids"]for k,x in groups["denied"].items()),n=2)
  compare["revoke"]=dend
 oldlost=[k for k,x in groups["mid"].items()if exact(x)and not exact(groups["live"if field else"release"][k])]
 jobs[(seed,mode)]=(st,init,groups)
 out[d.name]=dict(raw_sha=sha(raw),gzip_sha=sha(rawz),log_sha=sha(log),zip_sha=sha((root/(d.name+".zip")).read_bytes()),eventful=eventful,eventless=480-eventful,training_ticks=sum(w["ticks"]for w in wave),init_owner=init["owner"],stats=stats,primary=primary,compare=compare,oldlost=oldlost,
  eventless_advances=len(prev_missing),missing_credit_positive=sum(z["credit"]>0 for z in prev_missing),missing_peak_drop=sum(z["peak_after"]<z["peak_before"]-1e-10 for z in prev_missing),max_missing_peak_drop=max((z["peak_before"]-z["peak_after"]for z in prev_missing),default=0),missing_rows=prev_missing)
primary=[o["primary"]for o in out.values()if o["primary"]is not None]
decision=dict(strict_both_seeds=sum(all(p[b]["strict_gain"]for b in ("stock","sham"))for p in primary),no_decrease_all=all(all(p[b]["no_decrease"]for b in ("stock","sham"))for p in primary),preservation_all=all(all(p[b]["pass_retention"]for b in ("stock","sham"))for p in primary))
decision["passed"]=decision["strict_both_seeds"]>=2 and decision["no_decrease_all"]and decision["preservation_all"]
matched={}
for s in (3701,3709,3719):
 a,ia,g=jobs[(s,"field")];b,ib,h=jobs[(s,"legacy")]
 matched[str(s)]={"initial_owner_equal":ia["owner"]==ib["owner"],"source_axes_equal":ia["axes"]==ib["axes"],"labels_equal":ia["labels"]==ib["labels"],"field_live_pairs":len(pairset(g["live"])),"legacy_release_pairs":len(pairset(h["release"]))}
print(json.dumps(dict(jobs=out,primary_decision=decision,matched_initial=matched),sort_keys=True,allow_nan=False))
