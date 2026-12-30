# Detached exact native method test on tiny synthetic tensors, NOT a Flat owner.
from pathlib import Path
import ast,operator,torch,resource,time
from typing import List
torch.set_num_threads(1);torch.set_num_interop_threads(1)
p=Path("source/main/ziwago/cognition/language/readout.py");src=p.read_bytes()
assert sha(src)=="0ce3bfb9329bd5feabb18dc34f519962e99d7b8c4bcfe74d6d64c27b85a9c519"
tree=ast.parse(src)
c=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=="DendriticPlateauMatrixReadout")
names={"_checked_trace_index","_checked_trace_ids","upsert_episode_trace","episode_trace","episode_trace_status","register_episode_trace"}
methods=[n for n in c.body if isinstance(n,ast.FunctionDef)and n.name in names];assert len(methods)==len(names)
scope={"torch":torch,"operator":operator,"List":List};exec(compile(ast.Module(body=methods,type_ignores=[]),str(p),"exec"),scope)
Trace=type("ExactMethodsDetachedTensorFixture",(),{n:scope[n]for n in names})
o=Trace();o.w_ca3_attractors=torch.zeros((8,64));o.w_episode_trace=torch.full((8,8),-1,dtype=torch.int32);o.w_episode_trace_len=torch.zeros(8,dtype=torch.int32);o.max_pos=8
queries=source_panel();truth=teacher_inventory(queries,observed_facts());keys=sorted({q.key for q in queries if q.split=="train"});assert len(keys)==8
ids={"Mia":32189,"Ada":47395,"Eve":12882,"Ivy":27386};history=[]
for q in queries:
    if q.split!="train":continue
    ix=keys.index(q.key);token=ids[truth[q.source_id]["response"]]
    history.append(dict(source=q.source_id,key=q.key,row=ix,response=token,status=o.register_episode_trace(ix,[token])))
final={str(k):dict(status=o.episode_trace_status(i),trace=o.episode_trace(i))for i,k in enumerate(keys)}
for i,k in enumerate(keys):
    assert o.episode_trace_status(i)==("ambiguous"if k[1]=="giver"else"unique")
    if k[1]=="giver":assert o.episode_trace(i)==[] and int(o.w_episode_trace_len[i])==-1
# Exact stock method preserves ambiguity even repeating either context response.
for i,k in enumerate(keys):
    if k[1]=="giver":
        for q in queries:
            if q.split=="train"and q.key==k:assert o.register_episode_trace(i,[ids[truth[q.source_id]["response"]]])=="ambiguous"
print(json.dumps(dict(actual_method_sha256=sha(src),history=history,final=final,ambiguous=4,unique=4,V="detached tensor fixture, not native owner",peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True,separators=(",",":")))
