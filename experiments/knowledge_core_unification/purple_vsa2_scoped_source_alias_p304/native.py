"""Actual frozen source vectors, independently supplied lexical equivalence M."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from .alias import Memory,Observation,coordinate,digest
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app import tokenizer
O='observed_in_scope';A='absent';H='hypothesis';C='conflict';X='out_of_scope'
# These observed equivalence phrases are independent of held templates,
# explicitly represent synthetic instrument-domain conventions.
ALIAS=(('temperature','cool','cold'),('temperature','chilly','cold'),('temperature','hot','warm'),('temperature','low','cold'),('temperature','high','warm'),('moisture','humid','wet'),('moisture','damp','wet'),('moisture','little','dry'),('moisture','low','dry'),('moisture','high','wet'))
ROWS=(
 ('canonical','The sample is cold and wet.',(O,O),('cold',),('wet',),(1,1),'material'),
 ('canonical','The sample is warm and dry.',(O,O),('warm',),('dry',),(-1,-1),'material'),
 ('canonical','The temperature is warm, moisture is wet.',(O,O),('warm',),('wet',),(-1,1),'material'),
 ('canonical','Moisture is dry and temperature is cold.',(O,O),('cold',),('dry',),(1,-1),'material'),
 ('alias','The report says cool and humid.',(O,O),('cool',),('humid',),(1,1),'material'),
 ('alias','A hot sample has little moisture.',(O,O),('hot',),('little',),(-1,-1),'material'),
 ('alias','The material was chilly and damp.',(O,O),('chilly',),('damp',),(1,1),'material'),
 ('alias','Temperature is low, moisture is high.',(O,O),('low',),('high',),(1,1),'material'),
 ('alias','Temperature is high, moisture is low.',(O,O),('high',),('low',),(-1,-1),'material'),
 ('alias','The sample shows high temperature and high moisture.',(O,O),('high#0',),('high#1',),(-1,1),'material'),
 ('alias','The sample shows low temperature and low moisture.',(O,O),('low#0',),('low#1',),(1,-1),'material'),
 ('alias','Moisture is low, while temperature is high.',(O,O),('high',),('low',),(-1,-1),'material'),
 ('alias','Moisture is high, temperature is low.',(O,O),('low',),('high',),(1,1),'material'),
 ('alias','The temperature reads cool; moisture is wet.',(O,O),('cool',),('wet',),(1,1),'material'),
 ('alias','The moisture reads damp; temperature is warm.',(O,O),('warm',),('damp',),(-1,1),'material'),
 ('alias','Temperature is hot and moisture is dry.',(O,O),('hot',),('dry',),(-1,-1),'material'),
 ('partial','Temperature low; moisture unmeasured.',(O,A),('low',),(),(1,None),'material'),
 ('partial','Moisture high; temperature unmeasured.',(A,O),(),('high',),(None,1),'material'),
 ('negative','A cool fashion trend and a high price.',(X,X),('cool',),('high',),(None,None),'fashion'),
 ('negative','If the sample is low temperature and high moisture.',(H,H),('low',),('high',),(None,None),'material'),
 ('negative','Temperature is both low and high; moisture unknown.',(C,A),('low','high'),(),(None,None),'material'),
 ('negative','The artist is cool and describes little things.',(X,X),('cool',),('little',),(None,None),'figurative'),
)
def run(core,torch,checkpoint,sourceplan,runtime):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(sourceplan.read_text())['result'];assert sp['pin']==pin;theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);tp=sha256(theta.astype('<f8').tobytes()+mu.astype('<f8').tobytes()).hexdigest()
 op=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();vocab,merges,cache=tokenizer._worker_bpe_state();split=tokenizer._GPT2_PAT.findall;enc=lambda x:tokenizer._bpe_encode_piece(x,vocab,merges,cache)
 project=lambda i:core.get_vec64(i).detach().float().cpu().contiguous().numpy()
 old=Memory();obs=tuple(Observation(sha256(f"In our material instrument convention, {role} {a} means {b}.".encode()).hexdigest(),"material",role,a,b)for role,a,b in ALIAS);new=old.revise(obs,expected=old.sha);conflicted=new.revise((Observation(sha256(b"Independent conflicting convention: temperature low means warm.").hexdigest(),"material","temperature","low","warm"),),expected=new.sha)
 clock=int(core.chemistry.tick);rows=[];counts={}
 def make_idx(plan,words):
  out=[]
  for w in words:
   pre,_,n=w.partition('#');matches=[i for i,s in enumerate(plan.spans)if s.raw.decode().strip().casefold()==pre]
   if n:out.append(matches[int(n)])
   else:assert len(matches)==1,(w,matches);out.extend(matches)
  return tuple(out)
 for group,text,sts,ws0,ws1,expected,scope in ROWS:
  ids=core.encode_text(text);plan=make_plan(text,tokpin,split,enc,ids,core.CONTENT_STOP);evidence=((sts[0],make_idx(plan,ws0)),(sts[1],make_idx(plan,ws1)));ep=digest([plan.input_digest,plan.digest,scope,evidence])
  results={}
  for mode,mem in [('raw',old),('axis',new),('joint',new),('global',new),('conflict',conflicted)]:
   result=[coordinate(mem,plan,evidence,scope,i,theta,mu,project,enc,expected_memory=mem.sha,expected_source=plan.input_digest,expected_plan=plan.digest,expected_evidence=ep,mode='axis' if mode=='conflict' else mode)for i in range(2)]
   results[mode]=dict(scores=[x[0]for x in result],substitution=[x[1]for x in result])
   for i,x in enumerate(result):
    key=(mode,group);state=counts.setdefault(key,[0,0,0]);state[0]+=int(expected[i] is not None);state[1]+=int(expected[i] is not None and x[0] is not None and np.sign(x[0])==expected[i]);state[2]+=int(expected[i] is None and x[0] is not None)
  assert all(results[k]['scores'][i] is None for i in range(2)if expected[i] is None for k in results)
  if group=='canonical':assert all(results[k]['scores']==results['raw']['scores']for k in results)
  # Scoped conflicting temperature alias only: another coordinate identical.
  assert results['conflict']['scores'][1]==results['axis']['scores'][1]
  rows.append(dict(group=group,source=plan.input_digest,evidence=ep,scope=scope,expected=expected,**results))
 assert int(core.chemistry.tick)==clock and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==op and sha256(theta.astype('<f8').tobytes()+mu.astype('<f8').tobytes()).hexdigest()==tp
 core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 return dict(pin=pin,physical_ticks=0,theta=tp,memory_initial=old.sha,memory_aliases=new.sha,memory_conflict=conflicted.sha,counts={m:{g:counts[(m,g)]for g in sorted(set(k[1]for k in counts))}for m in sorted(set(k[0]for k in counts))},rows=rows)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,runtime);a.out.write_text(json.dumps(dict(scope='P304_scoped_source_alias',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
