import runner,sys,json,subprocess
from pathlib import Path
from source_pins import sha,SHARED,ZIWAGO_TREE,TRAIN_TREE
base=Path(__file__).resolve().parents[2];blue=base/'lane1-multidimensional-blue';shared=base/'lane1-shared-md4'
mod={}
for k,m in list(sys.modules.items()):
 if not getattr(m,'__file__',None):continue
 try:p=Path(m.__file__).resolve().relative_to(blue)
 except ValueError:continue
 if p.suffix=='.py':mod[k]=str(p)
helpers={p:sha(blue/p)for p in sorted(set(mod.values()))}
observer='tools/probes/native_full_vocab_retention.py';helpers[observer]=sha(blue/observer)
tree={}
for tr,expected in [('ziwago',ZIWAGO_TREE),('training',TRAIN_TREE)]:
 actual=subprocess.check_output(['git','-C',str(blue),'rev-parse',SHARED+':'+tr],text=True).strip();assert actual==expected
 entries=subprocess.check_output(['git','-C',str(blue),'ls-tree','-r',SHARED,tr],text=True).splitlines()
 for entry in entries:
  meta,p=entry.split('\t',1);typ,blob=meta.split()[1:]
  if typ!='blob':continue
  q=shared/p
  raw=q.read_bytes();git_blob=__import__('hashlib').sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest();assert git_blob==blob,p
  tree[p]=sha(q)
print(json.dumps(dict(commit=SHARED,ziwago_tree=ZIWAGO_TREE,training_tree=TRAIN_TREE,blue_helpers=helpers,shared_native=tree,modules=mod),sort_keys=True,indent=2))
