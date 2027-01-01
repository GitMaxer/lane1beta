"""Research comparison only. Never substitute for exact runtime restoration."""
from datetime import datetime,timezone
from ziwago.organism.trainer_handoff import data_sha256
def require(v,m):
 if not v:raise ValueError(m)
def comparison(v):
 require(isinstance(v,dict)and isinstance(v.get("core"),dict),"actual data-only owner tree")
 records=v["core"].get("language_memory_records")
 require(type(records)is list and len(records)<=100000,"bounded native language memory record inventory")
 paths=[];stamps=[]
 for i,r in enumerate(records):
  require(isinstance(r,dict)and type(r.get("observed_at"))is str,"actual timestamp field required")
  s=r["observed_at"]
  try:dt=datetime.fromisoformat(s)
  except (TypeError,ValueError)as e:raise ValueError("invalid native observed_at")from e
  require(dt.tzinfo is not None and dt.utcoffset()==timezone.utc.utcoffset(dt),"native observed_at must be explicit UTC")
  paths.append(("core","language_memory_records",i,"observed_at"));stamps.append((i,s))
 full=data_sha256(v)
 # Production omit_paths deliberately accepts tensors only. Keep its
 # contract untouched. Copy just the record dictionaries and replace
 # the explicit wall-time field with a typed constant in this separate
 # comparison tree, never changing any actual runtime state/tensor.
 projected=dict(v);projected["core"]=dict(v["core"])
 projected["core"]["language_memory_records"]=[dict(r,observed_at="Y152_COMPARISON_WALL_CLOCK_IGNORED")for r in records]
 return dict(schema="Y152_EXPLICIT_WALL_CLOCK_COMPARISON_ONLY",full_sha=full,comparison_sha=data_sha256(projected),timestamp_count=len(stamps),timestamp_sha=data_sha256(tuple(stamps)),omitted_path_sha=data_sha256(tuple(paths)),execution_permitted=False)
def owner_comparison(core):
 v=core.export_runtime_state(reuse_tensors=True,versions={});return comparison(v)
