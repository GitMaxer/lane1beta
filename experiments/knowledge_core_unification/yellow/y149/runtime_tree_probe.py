"""Bounded typed runtime-tree snapshot for localization, no normalization."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
ROOT=Path(__file__).resolve().parents[1]
PINS={
 "stock":("y108/native_pair.py","12f53dca0efea9514d3aa14f4f5cbed01090176b8fd3ea99c1909201f5300302"),
 "quarter":("y136/native_quarter.py","78a276c97295241e52fa7fca8ef6ce925a270692d8e0fbc0f4abaa299bd3b59f")}
def tree_probe(core,phase):
 v=core.export_runtime_state(reuse_tensors=True,versions={})
 top={k:data_sha256(x)for k,x in v.items()};leaves={};node_count=[0]
 def path_key(k):
  # Human-readable code field names; hash other/long program data keys.
  return k if type(k)is str and len(k)<=100 and k.isidentifier()else f"#{data_sha256(k)}"
 def visit(x,path,depth):
  node_count[0]+=1
  if node_count[0]>100000:raise RuntimeError("runtime tree exceeds diagnostic bounds")
  key=json.dumps(path,ensure_ascii=True,separators=(",",":"))
  if key in leaves:raise RuntimeError("nonunique runtime diagnostic path")
  if isinstance(x,(dict,list,tuple)) and (depth>=4 or (depth>=2 and len(x)>64)):
   # Complete typed subtree digest at deterministic partition boundary.
   # This retains all actual state while avoiding an unbounded leaf catalog.
   leaves[key]=dict(type="bounded_subtree",container=type(x).__name__,count=len(x),sha=data_sha256(x));return
  if isinstance(x,dict):
   # Leaf aggregate large flat token maps instead of exposing arbitrary keys.
   if len(x)>128 and all(type(y)in (bool,int,float,str,bytes,type(None))for y in x.values()):
    leaves[key]=dict(type="scalar_dict",count=len(x),sha=data_sha256(x));return
   leaves[key]=dict(type="dict",count=len(x),keys_sha=data_sha256(tuple(sorted(data_sha256(k)for k in x))))
   for k,y in sorted(x.items(),key=lambda kv:data_sha256(kv[0])):visit(y,path+[path_key(k)],depth+1)
  elif isinstance(x,(tuple,list)):
   if len(x)>64 and all(type(y)in (bool,int,float,str,bytes,type(None))for y in x):
    leaves[key]=dict(type="scalar_sequence",count=len(x),sha=data_sha256(x));return
   leaves[key]=dict(type=type(x).__name__,count=len(x))
   for j,y in enumerate(x):visit(y,path+[j],depth+1)
  else:
   r=dict(type=type(x).__name__,sha=data_sha256(x))
   if isinstance(x,torch.Tensor):r.update(shape=list(x.shape),dtype=str(x.dtype),bytes=x.numel()*x.element_size())
   if type(x)in (bool,int,float)and (type(x)is not float or abs(x)<float("inf")):r["value"]=x
   leaves[key]=r
 visit(v,[],0)
 return dict(stage="owner_tree_probe",phase=phase,whole=data_sha256(v),top=top,leaves=leaves,leaf_count=node_count[0],execution_permitted=False)
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument("--variant",choices=PINS,required=True);a,rest=p.parse_known_args()
 name,h=PINS[a.variant];src=ROOT/name;raw=src.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=h:raise RuntimeError("pinned original diagnostic runner differs")
 s=raw.decode();anchor="        original_scope=orig.ar.PositionScope;original_update=sl._update_projector";loop='            for wave in range(1+3*phase,4+3*phase):train(wave,[mapping[e.source_id]for e in op.schedule(events,wave)],guard)'
 if s.count(anchor)!=1 or s.count(loop)!=1:raise RuntimeError("pinned runner modification seam")
 s=s.replace(anchor,'        emit(runtime_tree_probe(core,"initial"))\n'+anchor)
 s=s.replace(loop,'''            for wave in range(1+3*phase,4+3*phase):
                train(wave,[mapping[e.source_id]for e in op.schedule(events,wave)],guard)
                if wave==1:
                    emit(runtime_tree_probe(core,"wave1"))
                    emit(dict(stage="terminal",status="COMPLETE_LOCALIZATION",seed=a.seed,arm=a.arm,ticks=core.chemistry.tick,owner=nr.digest(core),release_permitted=False))
                    return''')
 sys.argv=[str(src),*rest]
 exec(compile(s,str(src),"exec"),dict(__name__="__main__",__file__=str(src),runtime_tree_probe=tree_probe))
if __name__=="__main__":main()
