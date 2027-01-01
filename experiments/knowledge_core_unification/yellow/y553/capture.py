"""Native source-chart/consistent matched A→B capture. Explicit FIT/held wording
families fixed before training. Save exact disposable B rest + A/B/P matrices
locally for detached solver and later native evaluation; no huge repo artifacts.
"""
import argparse,json,random,gc
from contextlib import contextmanager,ExitStack
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read,arr,set_projector
from experiments.knowledge_core_unification.yellow.y450.protect import basis,project,errors

from experiments.knowledge_core_unification.yellow.y458.chart import fit,transmit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
ARMS=('source_chart','consistent')

def norm_delta(a,b,block=1024):
 return sum(float(((a[:,i:i+block].double()-b[:,i:i+block].double())**2).sum()) for i in range(0,a.shape[1],block))**.5

def fixture(seed):
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();sources=[];fits=[];held=[]
 for i,(n,ans) in enumerate(zip(names,answers,strict=True)):
  phase='A' if not i else 'B';fp=(f'Record the measurement of source {n}.',f'Store the measurement of source {n}.');hp=(f'Report the measurement of source {n}.',f'What measurement was recorded for source {n}?');sources.append(dict(id=n,phase=phase,fit=fp,held=hp,answer=ans))
  for j,p in enumerate(fp):fits.append(dict(id=n+'-fit'+str(j),source=n,phase=phase,train=p,test=p,answer=ans))
  for j,p in enumerate(hp):held.append(dict(id=n+'-test'+str(j),source=n,phase=phase,train=fp[0],test=p,answer=ans))
 return w,m,sources,fits,held

def make_core(seed,assets,w,m):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 lex,chart=fit(core,m,tuple(w.states),(ASSETS['vocab.json'],ASSETS['merges.txt']))
 return core,lex,chart

@contextmanager
def route(core,lex,chart,m,arm,receipts):
 C=type(core);poles=C.compute_clause_attractor_poles;generate=C.pure_neural_generate_response;mode='consistent' if arm=='consistent' else 'native'
 @wraps(poles)
 def pw(self,prompt,*a,**kw):
  r=poles(self,prompt,*a,**kw)
  if self is not core or arm!='source_chart':return r
  if len(r)!=1:receipts.append(dict(prompt=prompt,status='refused_multipole'));return r
  y,meta=transmit(core,lex,chart,m,prompt,r[0]);receipts.append(dict(prompt=prompt,stock_pole=packed(r[0]),mixed=packed(y),native_poles=list(core.last_selected_ca3_pole_indices),**meta));return [y]
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is core:kw=dict(kw,query_preparation_mode=mode)
  return generate(self,*a,**kw)
 with ExitStack() as st:
  st.enter_context(scoped(C,'compute_clause_attractor_poles',pw));st.enter_context(scoped(C,'pure_neural_generate_response',gw));yield mode

def observation(core,cases,fit=False,receipts=None):
 n=len(receipts) if receipts is not None else 0;res=read(core,cases,fit=fit)
 if receipts is not None:res['transport_span']=[n,len(receipts)]
 return res

def run(seed,arm,assets,outpath):
 if arm not in ARMS:raise ValueError('arm')
 assert seed in (28331,28333,28337) and arm=='source_chart';w,m,sources,fits,held=fixture(seed);result=dict(seed=seed,arm=arm,sources=sources,fits=fits,held=held,status='running',scope='actual source-stable lexical chart or consistent arm; independent FIT/held wording; current HKB source pin, no answer/fact values in route',training=[],fit={},transport=[])
 def save():outpath.write_text(json.dumps(result,allow_nan=False))
 core,lex,chart=make_core(seed,assets,w,m);result['chart_sha']=chart.map_sha;result['memory_generation']=m.generation;result['source_pins']={n:pin.qualified.packet.source_pin for n,pin in zip(chart.names,chart.pins,strict=True) if n in [x['id'] for x in sources]}
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with route(core,lex,chart,m,arm,result['transport']) as mode:
   for s in sources:
    assert len(core.encode_text(s['answer']))==1 and all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for p in (*s['fit'],*s['held']))
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']];t=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if s['phase']=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode=mode);result['training'].append(dict(phase=s['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),pole_sha=packed(core.dendritic_plateau_readout.w_ca3_attractors)['sha']))
    if s['phase']=='A':A=loop.w_projector.detach().clone();result['A_fit']=observation(core,[c for c in fits if c['phase']=='A'],True,result['transport']);save();print(seed,arm,'A',[(r['observed_output'],r['completed_correct']) for r in result['A_fit']['report']['rows']],flush=True)
    else:B=loop.w_projector.detach().clone();result['fit']['B_stock']=observation(core,fits,True,result['transport']);save()
   bpin=state_hash(core);result['B_rest_sha']=bpin;result['B_clock']=clocks(core);result['B_rng_sha']=rng_pin();result['A_sha']=data_sha256(A);result['B_sha']=data_sha256(B);result['stock_update_norm']=norm_delta(B,A);set_projector(core,A)
   af=observation(core,fits,True,result['transport']);result['fit']['A_projector']=af;save()
   oldids={c['id'] for c in fits if c['phase']=='A'};newids={c['id'] for c in fits if c['phase']=='B'}
   old=[r for r in af['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']];new=[r for r in af['rows'] if r['id'] in newids and r['position']==0 and r['event'] and r['native_eventful']]
   oldok=[r for r in af['report']['rows'] if r['case_id'] in oldids and r['completed_correct']];old_complete=len(oldok)==len(oldids)==2 and len(old)==4;new_complete=len(new)==len(newids)==2
   result['fit_gate']=dict(old_complete=old_complete,new_first_eventful_all=new_complete,old_rows=len(old),new_first_rows=len(new))
   P=None
   if old_complete and new_complete:
    X=np.stack([arr(r['x']) for r in old]);Z=np.stack([arr(r['x']) for r in new]);U,s=basis(X);P,stats=project(A,B,U);result['old_rank']=int(U.shape[1]);result['old_singular']=s.tolist();result['new_first_teacher_tokens']=[core.encode_text(next(c['answer'] for c in fits if c['id']==r['id']))[0] for r in new];result['old_rows']=[dict(id=r['id'],position=r['position'],x=r['x'],selected=r['selected']) for r in old];result['new_rows']=[dict(id=r['id'],position=r['position'],x=r['x'],teacher_token=t,selected=r['selected']) for r,t in zip(new,result['new_first_teacher_tokens'],strict=True)];result['protected_projection']=stats;result['protected_fit_logits']=errors(X,A,P);result['P_sha']=data_sha256(P)
    set_projector(core,P);result['fit']['protected_P']=observation(core,fits,True,result['transport']);save();print(seed,arm,'FIT',[(r['observed_output'],r['completed_correct']) for r in result['fit']['protected_P']['report']['rows']],flush=True)
   else:result['status']='fit_gate_refused'
   set_projector(core,B);assert state_hash(core)==bpin
   # Local only, exact reloaded snapshot makes solver/held pass same B receiver.
   torch.save(core.export_runtime_state(),outpath.with_suffix('.B_rest_local.pt'));torch.save(dict(A=A,B=B,P=P,token_ids=list(loop.token_ids),architecture=loop.architecture_id,A_sha=result['A_sha'],B_sha=result['B_sha'],P_sha=result.get('P_sha')),outpath.with_suffix('.ABP_local.pt'))
   if result['status']=='running':result['status']='ready_fit_solver'
   save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();run(a.seed,a.arm,a.assets,a.out)
