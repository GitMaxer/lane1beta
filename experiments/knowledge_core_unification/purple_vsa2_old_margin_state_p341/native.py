"""Actual old-only full-vocabulary margin diagnostic, no local A and no learning."""
import argparse,functools,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_wave_resume_p278.journal import WaveJournal
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
OLDFRESH=[(t.format(name),label)for name,label in (('quartz','white'),('obsidian','black'))for t in ('For the lamp called {}, provide the stored colour.','Which color was registered for {}?','Look up the {} lamp recorded color.')]
def h(x):return sha256(x.detach().float().cpu().contiguous().numpy().astype('<f4',copy=False).tobytes()).hexdigest()
def run(core,torch,args,runtime):
 from ziwago.app import tokenizer
 import ziwago.cortex.spiking_language as sl
 assert sl._EXPERIMENTAL_RECEIVER_HOOK is None and sl._EXPERIMENTAL_RECEIVER_STAMP is None
 def dg():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 obj=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True);basepin=obj['pin']
 def restore_payload(p,pin):
  core.load_runtime_state(p['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(p['torch']);np.random.set_state(p['numpy']);random.setstate(p['random']);assert dg()==pin
 restore_payload(obj,basepin);del obj
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 w0=data_sha256(loop.w_projector);events=[];target=None;cls=type(loop);predict0=cls.predict
 @functools.wraps(predict0)
 def predict(self,out,*aa,**kw):
  score=predict0(self,out,*aa,**kw)
  if self is not core.spiking_language_loop or target is None:return score
  assert score.numel()==50257 and torch.isfinite(score).all()
  a=score.detach().float().reshape(-1);eos=int(core.eos_token_id);targetv=float(a[target]);eosv=float(a[eos]);rival=a.clone();rival[target]=-torch.inf;top=int(a.argmax());topother=int(rival.argmax())
  events.append(dict(logit_sha=h(a),target=target,target_rank=int((a>a[target]).sum())+1,target_logit=targetv,eos_logit=eosv,margin_eos=targetv-eosv,margin_rival=targetv-float(rival[topother]),top=top,top_other=topother,event=bool(self.last_spike_nonzero),native_sources=[int((f.mesh_final_source>=0).sum())for f in out.zone_event_frames],zone1_sources=[int((f.mesh_final_source==1).sum())for f in out.zone_event_frames],feature=h(self.last_features)))
  return score
 cls.predict=predict
 def evaluate(tag):
  nonlocal target
  state=core.export_runtime_state();pin=dg();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();v,m,_=tokenizer._worker_bpe_state();scratch={};rows=[];ticks=0
  def restore():core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert dg()==pin
  for group,qs in [('old',OLD+OLD_HELD),('oldfresh',OLDFRESH)]:
   for text,label in qs:
    restore();ids=[]
    for piece in tokenizer._GPT2_PAT.findall(' '+label):ids.extend(tokenizer._bpe_encode_piece(piece,v,m,scratch))
    assert len(ids)==1;target=ids[0];events.clear();clock=int(core.chemistry.tick)
    with core.evaluation_context():
     r=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-clock
    actual=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));rows.append(dict(group=group,source=sha256(text.encode()).hexdigest(),target=ids,actual=actual,eos=eos,correct=ids==actual and eos,events=events.copy(),finish=r.get('generation_finish_reason')));target=None
  restore();assert data_sha256(loop.w_projector)==w0
  print(tag,{g:sum(x['correct']for x in rows if x['group']==g)for g in ('old','oldfresh')},flush=True);return dict(rows=rows,physical_ticks=ticks,state=pin)
 try:
  results={'initial':evaluate('initial')}
  for tag,path,source in (('wave4',args.wave4,'purple_vsa2_fit_stopped_online_p334'),('wave8',args.wave8,'purple_vsa2_local_credit_gain_p332')):
   script=Path(__file__).parents[1]/source/'native.py';identity=dict(base=basepin,runtime=list(runtime),arm='adaptive-structured',source=sha256(args.source_plan.read_bytes()).hexdigest(),cal=sha256(args.receiver.read_bytes()).hexdigest(),script=sha256(script.read_bytes()).hexdigest())
   wave,p=WaveJournal(path,identity).load(torch);assert wave==int(tag[-1]);restore_payload(p,p['pin']);del p
   assert data_sha256(loop.w_projector)==w0
   results[tag]=evaluate(tag)
  return dict(base_pin=basepin,frozen_w=w0,physical_ticks=sum(x['physical_ticks']for x in results.values()),results=results)
 finally:target=None;cls.predict=predict0

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for a in ('assets','checkpoint','wave4','wave8','source-plan','receiver','candidate-root','out'):p.add_argument('--'+a,type=Path,required=True)
 a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('82d00931823563dfea470699babade0b234ea4fac18f81ea13c90697cecfd1f8',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);c=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(c,torch,a,runtime);a.out.write_text(json.dumps(dict(scope='P341_old_margin_state',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:c.close()
if __name__=='__main__':main()
