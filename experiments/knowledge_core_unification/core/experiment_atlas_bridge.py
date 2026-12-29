"""Fresh cross-branch RFC13 compact faceting of current qualified occurrence rows.
Typed role assignment is observed scaffold, not inferred natural language.
"""
from knowledge_core import *
from experiment_core import row,c
from semantic_atlas import AnchorStore, RoleBinding, PairSchema, ReversibleAtlasIndex, observation, fit_atlas
from pathlib import Path
import gzip,time,json,hashlib
SEEDS=((17011,"structured"),(17021,"structured"),(17027,"random"))
ROLES=tuple(f"r{i}"for i in range(8))
PAIRS=(1,7,13,22)
COEF=(2.0,-3.0,1.5,2.5)

def run(seed,kind):
 rng=np.random.default_rng(seed);core=KnowledgeCore(roles=ROLES);schema=PairSchema(ROLES,step=.025)
 records=[];rows={"train":[],"selection":[],"calibration":[],"test":[]};worlds={};raw=[]
 stages=("train",)*4+("selection",)*3+("calibration",)*3+("test",)*3
 # Entirely distinct anchor namespaces per independent world.
 for w,stage in enumerate(stages):
  scope=f"{seed}:world:{w}";ids=[f"{scope}:e{i}"for i in range(72)]
  for i in ids:core.add_anchor(i,rng.normal(size=64))
  # A distinct opaque source deliberately shares one represented anchor.
  aid=scope+":alias";orig=rng.normal(size=64);same=scope+":same"
  core.add_anchor(aid,orig);core.add_anchor(same,orig)
  local=ids+[aid,same]
  bindings={}
  for i in range(48):
   # no hidden role parser: independent source fixture supplies ordered roles.
   b=tuple(map(str,rng.choice(ids,size=8,replace=False)));o=f"obs{i}"
   row(core,scope,o,b,raw);bindings[o]=b
  b=(same,*ids[:7]);alias=(aid,*ids[:7])
  row(core,scope,"alias-a",b,raw);row(core,scope,"alias-b",alias,raw)
  bindings["alias-a"]=b;bindings["alias-b"]=alias
  # Multi-role same entity is valid in core but RFC13 descriptor must refuse
  # the unsupported one-to-one shape rather than erase the typed event.
  rep=(same,same,*ids[:6]);row(core,scope,"repeat",rep,raw)
  _,_,_,auth,_=core._scope(scope)
  store=AnchorStore(scope,{i:core.anchors.code(i)for i in local})
  accepted={}
  for o,b in bindings.items():
   assert o in auth
   binding=RoleBinding(scope+":"+o,scope,schema.roles,b)
   z=schema.encode(store,binding)
   y=float(sum(z[j]*schema.step*v for j,v in zip(PAIRS,COEF)))+rng.normal(0,.02)if kind=="structured"else float(rng.normal())
   # Actual synthetic future observation, external to learned feature selection.
   obs=observation(schema,store,binding,(y,));rows[stage].append(obs);accepted[o]=(binding,y)
   records.append(dict(scope=scope,stage=stage,occurrence=o,binding=list(b),full_code=z,observed_scalar=y,source_receipts=auth[o][2]))
  try:RoleBinding(scope+":repeat",scope,schema.roles,rep)
  except ValueError:pass
  else:raise AssertionError("unsupported multiplicity accepted")
  # Core still represents the repeated source occurrence exactly.
  a=core.query(scope,(c(core,scope,ROLES[0],same,"repeat-query"+scope),c(core,scope,ROLES[1],same,"repeat-query"+scope)),ROLES[2])
  assert a.identity==ids[0]
  worlds[scope]=(stage,store,accepted)
 fitted=fit_atlas(schema,f"role-schema:{seed}",rows["train"],rows["selection"],rows["calibration"],max_facets=6)
 pred=[];nq=0;exact=0;dot_compact=0;dot_dense=0;alias_checks=0;revocations=0
 for scope,(stage,store,accepted) in worlds.items():
  if stage!="test":continue
  index=ReversibleAtlasIndex(fitted.model,store)
  full={}
  for o,(binding,y) in accepted.items():
   index.add(binding);full.setdefault(schema.encode(store,binding),set()).add(binding.event)
  for o,(binding,y) in accepted.items():
   q=index.exact(binding);expected=full[schema.encode(store,binding)]
   nq+=1;exact+=int(q.complete and set(q.matches)==expected);dot_compact+=q.dot_products;dot_dense+=schema.count
   pred.append(dict(scope=scope,occurrence=o,target=y,dense=float(fitted.full.predict(store,binding)[0]),sparse=float(fitted.model.predict(store,binding)[0]),authority=False,lookup=list(q.matches),expected=sorted(expected),complete=q.complete))
  aa=accepted["alias-a"][0];bb=accepted["alias-b"][0];sameq=index.exact(aa)
  assert aa.event in sameq.matches and bb.event in sameq.matches
  # Full quantized Gram equality remains collision, not same opaque identity.
  assert aa.anchors[0]!=bb.anchors[0] and schema.encode(store,aa)==schema.encode(store,bb)
  alias_checks+=1
  o="alias-a";s=core.witnesses.latest[scope,o,"w0"]
  e=Evidence(scope,"alias-a:retract",o,"w0",s.group,s.rev,"retract")
  core.observe(e);raw.append(e.__dict__)
  # Recompute current authority; historical atlas index is stale until removal.
  assert o not in core._scope(scope)[3]
  index.remove(aa.event)
  assert aa.event not in index.exact(bb).matches and bb.event in index.exact(bb).matches
  revocations+=1
 assert exact==nq
 m=fitted.model
 return dict(seed=seed,kind=kind,promoted=m.promoted,facets=m.facets,train=len(rows["train"]),selection=len(rows["selection"]),calibration=len(rows["calibration"]),held=len(pred),MSE=float(np.mean([(r["sparse"]-r["target"])**2 for r in pred])),denseMSE=float(np.mean([(r["dense"]-r["target"])**2 for r in pred])),exact_queries=exact,n_queries=nq,compact_query_dots=dot_compact,dense_query_dots=dot_dense,alias_distinct=alias_checks,retractions=revocations,raw=dict(observations=raw,records=records,predictions=pred,anchors={i:v.tolist()for i,v in core.anchors.mapping().items()}))
def main():
 t=time.monotonic();xs=[run(*s)for s in SEEDS];raw=Path("core/atlas_bridge.raw.json.gz")
 with raw.open("wb")as f,gzip.GzipFile(filename="",fileobj=f,mtime=0,compresslevel=5)as z:z.write(json.dumps(xs,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
 summary=dict(rows=[{k:v for k,v in x.items()if k!="raw"}for x in xs],wall_s=time.monotonic()-t,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest());Path("core/atlas_bridge.results.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
