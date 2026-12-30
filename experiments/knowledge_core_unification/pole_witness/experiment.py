"""Actual source-grounded UKC fixture and native read-only pole resolver control."""
import argparse,json,hashlib,time,resource
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from knowledge_core import KnowledgeCore,Evidence,Cue
from experiment_core import row,c
from pole_witness import PoleLedger,sim
from ziwago.cognition.language.parts.readout_math import ReadoutMath
import ziwago.cognition.language.parts.readout_math as native_math
PIN="a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f"
assert hashlib.sha256(Path(native_math.__file__).read_bytes()).hexdigest()==PIN
SEEDS=(3119,3121,3137)
def run(seed):
 rng=np.random.default_rng(seed);core=KnowledgeCore();ids=['subject-a','subject-b','attribute-x','object-a','object-b','object-c'];v=np.linalg.qr(rng.normal(size=(64,8)))[0].T
 for i,x in enumerate(ids):core.add_anchor(x,v[i])
 src=[];requests={}
 def fixture(name,scope,sub,obj,groups=None,polarity=1):
  row(core,scope,name,(sub,'attribute-x',obj),src,groups=groups,polarity=polarity);q=(c(core,scope,'agent',sub,name),c(core,scope,'attribute','attribute-x',name));requests[name]=(scope,q,'object')
 fixture('a','s','subject-a','object-a');fixture('b','s','subject-b','object-b');fixture('other-scope','t','subject-a','object-a');fixture('weak','u','subject-a','object-c',groups=('same','same'));fixture('amb-a','v','subject-a','object-a');fixture('amb-b','v','subject-a','object-b');fixture('conf-a','w','subject-a','object-a');fixture('conf-neg','w','subject-a','object-a',polarity=-1)
 q0=v[6].astype(np.float32);q1=(.998*v[6]+np.sqrt(1-.998**2)*v[7]).astype(np.float32);qpara=(.997*v[6]-np.sqrt(1-.997**2)*v[7]).astype(np.float32);qs=q0.copy();qfar=v[7].astype(np.float32)
 def native(bank,q):
  mat=torch.from_numpy(np.stack(bank)if bank else np.empty((0,64),np.float32));return ReadoutMath.resolve_episode_pole(SimpleNamespace(w_ca3_attractors=mat,apical_min_resonance=.985),torch.from_numpy(q.copy()))
 ledger=PoleLedger(4);rows=[]
 def act(name,q):
  nonlocal ledger
  before=ledger;d0=native([e.query for e in ledger.entries],q);ledger,d=ledger.observe(core,*requests[name],q);assert not d.execution_permitted;assert all(a is b for a,b in zip(before.entries,ledger.entries));rows.append(dict(name=name,native=list(d0),decision=d.__dict__,rows=len(ledger.entries),q=q.tolist()));return d
 assert act('a',q0).status=='APPEND_CANDIDATE';assert act('b',q1).status=='APPEND_CANDIDATE' # stock would merge
 assert rows[-1]['native'][0]==0
 fixture('para','s','subject-a','object-a')
 assert act('para',qpara).status=='MERGE_CANDIDATE';assert rows[-1]['decision']['row']==0
 assert act('other-scope',qs).status=='APPEND_CANDIDATE';assert rows[-1]['native'][0]==0
 row(core,'s','role-swap',('object-a','attribute-x','subject-a'),src);requests['role-swap']=('s',(c(core,'s','object','subject-a','role-swap'),c(core,'s','attribute','attribute-x','role-swap')),'agent');assert act('role-swap',qs).status=='APPEND_CANDIDATE';assert rows[-1]['native'][0]==0
 for name in ('weak','amb-a','conf-a'):assert act(name,qs).status=='REFUSE'
 # Capacity cannot replace a row, even valid same key far direction.
 assert act('para',qfar).reason=='capacity_no_overwrite'
 # Revoke all old qualifying evidence for first stored source, while retaining paraphrase.
 ev=core.witnesses.latest['s','a','w0'];e=Evidence('s','revoke-a','a','w0',ev.group,ev.rev,'retract');core.observe(e);src.append(e.__dict__)
 assert act('para',qs).reason=='capacity_no_overwrite' # historical old proof no longer current, no repin
 # A completely unknown cue is not promoted by perfect geometry.
 req=('missing',(c(core,'missing','agent','subject-a','unknown'),c(core,'missing','attribute','attribute-x','unknown')),'object');requests['unknown']=req;assert act('unknown',qs).status=='REFUSE'
 return dict(seed=seed,rows=rows,source=src,anchor_codes={i:x.tolist()for i,x in core.anchors.mapping().items()},cue_receipts=[[k,list(v)]for k,v in core._cue_receipts.items()],pair_cos=sim(q0,q1),paraphrase_cos=sim(q0,qpara))
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1);t=time.monotonic();z=[run(s)for s in SEEDS];a.out.write_text(json.dumps(dict(rows=z,wall_s=time.monotonic()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
