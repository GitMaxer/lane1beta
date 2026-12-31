import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from .plan import Evidence,compile_access,view_hash,apply,digest
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app import tokenizer
O='observed_in_scope';A='absent';C='conflict';H='hypothesis';X='out_of_scope'
# Authored external-attestation fixtures, not a learned parser; signs exclusively evaluation.
ROWS=(
 ("The object is warm and dry.",(O,O),("warm",),("dry",),(-1,-1)),
 ("The object is cold and wet.",(O,O),("cold",),("wet",),(1,1)),
 ("Moisture is wet, temperature is warm.",(O,O),("warm",),("wet",),(-1,1)),
 ("The reading is cold, and the surface is dry.",(O,O),("cold",),("dry",),(1,-1)),
 ("The material is cool and humid.",(O,O),("cool",),("humid",),(1,1)),
 ("A hot sample has little moisture.",(O,O),("hot",),("little",),(-1,-1)),
 ("The material seems chilly and damp.",(H,H),("chilly",),("damp",),(None,None)),
 ("The panel is warm.",(O,A),("warm",),(),(-1,None)),
 ("The panel is wet.",(A,O),(),("wet",),(None,1)),
 ("A warm and cold report arrived.",(C,A),("warm","cold"),(),(None,None)),
 ("The vessel is dry and wet according to two reports.",(A,C),(),("dry","wet"),(None,None)),
 ("If it is warm and dry, classify it.",(H,H),("warm",),("dry",),(None,None)),
 ("Is the material cold or wet?",(H,H),("cold",),("wet",),(None,None)),
 ("The old sample was warm and the new one is wet.",(X,O),("warm",),("wet",),(None,1)),
 ("A label says dry, but the object is cold.",(O,X),("cold",),("dry",),(1,None)),
 ("The material is not warm.",(H,A),("warm",),(),(None,None)),
 ("The record states neither dry nor wet.",(A,H),(),("dry","wet"),(None,None)),
 ("The old data were cold and wet, not this sample.",(X,X),("cold",),("wet",),(None,None)),
 ("An unidentified object was measured.",(A,A),(),(),(None,None)),
 ("A cup and a spoon were observed.",(A,A),(),(),(None,None)),
 ("Warm is a word, not a measurement.",(X,A),("warm",),(),(None,None)),
 ("The reading is dry, temperature unmeasured.",(A,O),(),("dry",),(None,-1)),
 ("Two sources disagree: cold and warm; the sample is wet.",(C,O),("cold","warm"),("wet",),(None,1)),
 ("The material is warm; moisture could be wet.",(O,H),("warm",),("wet",),(-1,None))
)
def run(core,torch,checkpoint,sourceplan,calibration,runtime):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(sourceplan.read_text())['result'];cp=json.loads(calibration.read_text())['result'];assert sp['pin']==cp['pin']==pin and cp['gate'] and sha256(sourceplan.read_bytes()).hexdigest()==cp['source_plan_sha']
 op=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));calpin=sha256(calibration.read_bytes()).hexdigest();p=cp['plan'];access=compile_access(owner_sha=pin,source_operator_sha=op,receiver_calibration_sha=calpin,runtime_sha=runtime[0],theta=sp['source_theta'],mean=sp['source_mu'],drive=p['drive'],cells=p['cells'],offsets=p['offsets'])
 tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();vocab,merges,cache=tokenizer._worker_bpe_state();split=tokenizer._GPT2_PAT.findall;enc=lambda x:tokenizer._bpe_encode_piece(x,vocab,merges,cache)
 owner=digest(["authored-source-evidence-fixtures-v1",[(x[0],x[1],x[2],x[3])for x in ROWS]]);raw_nonasserted=raw_false_conf=observed=correct=denied=0;rows=[];clock=int(core.chemistry.tick)
 for t,status,tokens0,tokens1,expected in ROWS:
  ids=core.encode_text(t);src=make_plan(t,tokpin,split,enc,ids,core.CONTENT_STOP);v=torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in ids]).sum(0),dim=0).detach().float().cpu().contiguous().numpy()
  idx=lambda ws:tuple(i for i,s in enumerate(src.spans) if s.raw.decode().strip().casefold() in ws)
  spans=(idx(tokens0),idx(tokens1));assert all(len(a)==len(b)for a,b in zip(spans,(tokens0,tokens1)))
  e=Evidence(src.input_digest,src.digest,owner,'material-observation',status,spans)
  kw=dict(expected_access=access.sha,expected_source=src.input_digest,expected_evidence=e.sha,expected_evidence_owner=owner,expected_receiver_owner=pin,expected_operator=op,expected_runtime=runtime[0],expected_calibration=calpin,expected_scope='material-observation',expected_vector=view_hash(v),tokenizer_pin=tokpin,text=t,ids=ids,split=split,encode=enc,stop=core.CONTENT_STOP)
  r=apply(access,src,e,v,**kw);assert not r['fact_authority'] and not r['execution_permitted']
  for i,s in enumerate(status):
   if s!=O:
    raw_nonasserted+=1;raw_false_conf+=int(abs(r['raw_coordinate'][i])>=.5);assert r['qualified_coordinate'][i]==r['offsets'][i]==r['gains'][i]==r['gains'][i+2]==0;denied+=1
   else:
    observed+=1;correct+=int(np.sign(r['qualified_coordinate'][i])==expected[i])
  rows.append(dict(source=src.input_digest,source_plan=src.digest,evidence=e.sha,status=status,expected=expected,spans=spans,vector=view_hash(v),**r))
 assert int(core.chemistry.tick)==clock and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==op
 core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 return dict(pin=pin,physical_ticks=0,access=access.sha,authored_evidence_owner=owner,observed=observed,qualified_sign_correct=correct,raw_nonasserted=raw_nonasserted,raw_nonasserted_confident=raw_false_conf,zero_unqualified=denied,rows=rows)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.calibration,runtime);a.out.write_text(json.dumps(dict(scope='P303_provenanced_receiver',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
