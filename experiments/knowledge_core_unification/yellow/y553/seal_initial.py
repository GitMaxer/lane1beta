"""Fresh FIT-only Y459 D seal before duration-robust FIT and all held evaluation."""
import argparse,json,gc
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import arr,set_projector
from experiments.knowledge_core_unification.yellow.y459.evaluate import materialize
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y553.capture import fixture,make_core,route,observation,norm_delta

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);a=p.parse_args();cap=json.loads(a.capture.read_text());seed=cap['seed'];assert seed in (28331,28333,28337) and cap['arm']=='source_chart';w,m,sources,fits,_=fixture(seed);result=dict(seed=seed,scope='FIT only fresh source-owner A/B→D original margin, no held native calls',status='running',fit={},transport=[],solves=[])
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 if cap['status']!='ready_fit_solver':result.update(status='complete',seal=None,refused='capture_fit_gate');save();return
 core,lex,chart=make_core(seed,a.assets,w,m)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(a.capture.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(a.capture.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];assert data_sha256(A)==cap['A_sha'] and data_sha256(B)==cap['B_sha'] and state_hash(core)==cap['B_rest_sha'];bpin=state_hash(core);rp=rng_pin();clock=clocks(core)
  X=np.stack([arr(r['x']) for r in cap['old_rows']]);rows=[dict(id=r['id'],position=0,x=r['x'],target=r['teacher_token'],eventful=True,earned_eos=False) for r in cap['new_rows']]
  D=None
  with route(core,lex,chart,m,'source_chart',result['transport']):
   for i in range(2):
    Z=np.stack([arr(r['x']) for r in rows]);D,info=materialize(A,B,X,Z,[r['target'] for r in rows],[r['eventful'] for r in rows],[r.get('qualified_eos_row',r['earned_eos']) for r in rows]);result['solves'].append(dict(rows=rows,**info));save()
    if D is None:break
    set_projector(core,D);pin=state_hash(core);f=observation(core,fits,True,result['transport']);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock;result['fit'][str(i)]=f;save();print(seed,'initial_D FIT',i,[r['completed_correct'] for r in f['report']['rows']],flush=True)
    if all(r['completed_correct'] for r in f['report']['rows']):
     cols=info['columns'];result['seal']=dict(fit_only=True,held_candidates_not_tuned=True,direct_sha=data_sha256(D));torch.save(dict(columns=cols,candidate_columns=D[:,cols],base_sha=data_sha256(A),candidate_sha=data_sha256(D),fit_only=True,cap=norm_delta(B,A)),a.candidate);break
    # Actual eventful next row after correct prefix: explicit teacher, not already-earned EOS.
    seen={(r['id'],r['position']) for r in rows};add=[]
    for r in rows:
     if r['position']!=0:continue
     z=[u for u in f['rows'] if u['id']==r['id']];r0=next((u for u in z if u['position']==0 and u['event'] and u['native_eventful']),None);r1=next((u for u in z if u['position']==1 and u['event'] and u['native_eventful']),None)
     if r0 and r1 and r0['selected']==r['target'] and (r['id'],1) not in seen:add.append(dict(id=r['id'],position=1,x=r1['x'],target=core.eos_token_id,eventful=True,qualified_eos_row=True,earned_eos=(r1['selected']==core.eos_token_id),actual_native_eos=(r1['selected']==core.eos_token_id),corrective_teacher=(r1['selected']!=core.eos_token_id),actual_selected=r1['selected'],actual_prefix=r0['selected']))
    if not add:break
    rows=rows+add
  if not result.get('seal'):result.update(seal=None,refused='no_complete_initial_D_FIT')
  set_projector(core,B);assert state_hash(core)==bpin;result['status']='complete';save()
 finally:core.close()
if __name__=='__main__':main()
