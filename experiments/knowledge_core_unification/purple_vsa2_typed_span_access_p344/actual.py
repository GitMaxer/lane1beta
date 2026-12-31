import argparse,json,random
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ..purple_vsa2_provenanced_receiver_p303.plan import Evidence
from ..purple_vsa2_scoped_source_alias_p304.alias import Memory,Observation
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from .access import compile_access,project
def H(x):return sha256(x.encode()).hexdigest()
def run(core,torch,checkpoint):
 from ziwago.app import tokenizer
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True);owner=obj['pin'];core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==owner;del obj
 v,m,_=tokenizer._worker_bpe_state();scratch={};split=tokenizer._GPT2_PAT.findall;enc=lambda p:tuple(tokenizer._bpe_encode_piece(p,v,m,scratch));tok=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();observer=H('independent typed fixture source observer');scope='material';roles=('temperature','moisture');stop=core.CONTENT_STOP
 space=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));proj=lambda i:core.get_vec64(i).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
 lex=({'warm','cold'},{'dry','wet'})
 def plan(t):return make_plan(t,tok,split,enc,core.encode_text(t),stop)
 def spans(p,values):return tuple(tuple(i for i,s in enumerate(p.spans)if s.raw.decode().strip().casefold()in allowed)for allowed in values)
 def evidence(p,occ,status=('observed_in_scope','observed_in_scope'),scope0=scope):return Evidence(p.input_digest,p.digest,observer,scope0,status,occ)
 train=[(t.format(a,b),[i//2,i%2])for i,(a,b,_)in enumerate(STATES2)for t in TRAIN2]
 held=[(HELD2[0].format(a,b),[i//2,i%2])for i,(a,b,_)in enumerate(STATES2)]+[(HELD2[1].format(b,a),[i//2,i%2])for i,(a,b,_)in enumerate(STATES2)]
 fresh=[(t.format(a,b),[i//2,i%2])for i,(a,b,_)in enumerate(STATES2)for t in ('A specimen has {} temperature paired with {} moisture. What label fits?','For this {} and {} material, report the classification.','Assign a code when the temperature is {} while the moisture is {}.')]
 fresh2=[(t,[i//2,i%2])for i,(a,b,_)in enumerate(STATES2)for t in (f'For the sample, note a {a} thermal state and a {b} surface. Return the label.',f'Moisture reading {b}; thermal reading {a}. Identify the assigned class.',f'Classification request: specimen temperature {a}, recorded moisture {b}.')]
 rows=[];theta=[];mean=[]
 for j in range(2):
  X=[]
  for t,_ in train:
   p=plan(t);occ=spans(p,lex);assert len(occ[j])==1
   X.append(np.stack([proj(i)for i in p.spans[occ[j][0]].ids]).mean(0))
  X=np.stack(X).astype(float);mu=X.mean(0);Z=X-mu;y=2*np.array([bits[j]for _,bits in train])-1
  theta.append(np.linalg.solve(Z.T@Z+.01*np.eye(64),Z.T@y));mean.append(mu)
 access=compile_access(owner,space,tok,roles,theta,mean)
 mem=Memory();mem=mem.revise(tuple(Observation(H('independently observed '+scope+' '+r+' '+word),scope,r,word,word)for r,vs in zip(roles,lex)for word in sorted(vs)),expected=mem.sha)
 def apply(t,p,e,memory,**overrides):
  kwargs=dict(text=t,ids=core.encode_text(t),expected_access=access.sha,expected_source=p.input_digest,expected_evidence=e.sha,expected_evidence_owner=observer,expected_receiver_owner=owner,expected_space=space,expected_memory=memory.sha,expected_scope=scope,stop=stop);kwargs.update(overrides)
  return project(access,p,e,memory,proj,enc,split,**kwargs)
 for group,cs in [('fit',train),('held',held),('fresh',fresh),('fresh2',fresh2)]:
  for t,bits in cs:
   p=plan(t);e=evidence(p,spans(p,lex));res=apply(t,p,e,mem);assert all(x['qualified']for x in res['axes']);got=[int(x['coordinate']>0)for x in res['axes']];assert got==bits;rows.append(dict(group=group,expected=bits,result=res))
 # M alone changes: novel independently observed role aliases, same frozen operator
 t='The material is tepid and clammy. Give its assigned label.';p=plan(t);e=evidence(p,spans(p,({'tepid'},{'clammy'})));before=apply(t,p,e,mem);assert [x['qualified']for x in before['axes']]==[False,False]
 new=mem.revise((Observation(H('observed tepid source'),scope,roles[0],'tepid','warm'),Observation(H('observed clammy source'),scope,roles[1],'clammy','wet')),expected=mem.sha)
 after=apply(t,p,e,new);assert [int(x['coordinate']>0)for x in after['axes']]==[0,1] and after['access_sha']==before['access_sha']
 conflict=new.revise((Observation(H('conflicting tepid source'),scope,roles[0],'tepid','cold'),),expected=new.sha);co=apply(t,p,e,conflict);assert co['axes'][0]['status']=='conflict' and co['axes'][1]['qualified']
 # Same canonical meaning repeated does not multiply gained feature.
 t2='The material is tepid and tepid, also clammy.';p2=plan(t2);e2=evidence(p2,spans(p2,({'tepid'},{'clammy'})));rep=apply(t2,p2,e2,new);assert rep['axes'][0]['coordinate']==after['axes'][0]['coordinate']
 negatives=[]
 for st in ('hypothesis','out_of_scope','absent','conflict'):
  e3=evidence(p,e.spans,(st,'observed_in_scope'));r=apply(t,p,e3,new);assert not r['axes'][0]['qualified'] and r['axes'][1]['qualified'];negatives.append(r)
 rejections=[]
 for name,kw in [('stale M',{'expected_memory':mem.sha}),('foreign scope',{'expected_scope':'other'}),('foreign source',{'expected_source':H('other')}),('wrong owner',{'expected_receiver_owner':H('other')}),('stale operator',{'expected_access':H('other')}),('wrong space',{'expected_space':H('other')}),('stale evidence',{'expected_evidence':H('other')}),('wrong ids',{'ids':(1,2,3)})]:
  try:apply(t,p,e,new,**kw)
  except ValueError:rejections.append(name)
  else:raise AssertionError(name)
 eo=evidence(p,(e.spans[0],e.spans[0]))
 try:apply(t,p,eo,new)
 except ValueError:rejections.append('overlap')
 else:raise AssertionError('overlap')
 assert len(rejections)==9 and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==space
 return dict(physical_ticks=0,source_owner=owner,space=space,operator=access.sha,source_rows=rows,alias_before=before,alias_after=after,alias_conflict=co,repeated=rep,negative=negatives,rejections=rejections)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for a in ('assets','checkpoint','candidate-root','out'):p.add_argument('--'+a,type=Path,required=True)
 a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('82d00931823563dfea470699babade0b234ea4fac18f81ea13c90697cecfd1f8',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);c=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(c,torch,a.checkpoint);a.out.write_text(json.dumps(dict(scope='P344_typed_span_access',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n');print('actual source rows',len(r['source_rows']),'reject',len(r['rejections']))
 finally:c.close()
if __name__=='__main__':main()
