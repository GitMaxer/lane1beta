"""Repeated A-only initial native FIT repair under exact original training norm."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575.run import fixture
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified,conflict_bound
from experiments.knowledge_core_unification.yellow.y466.capture import make_core,route,observe,norm_delta
from experiments.knowledge_core_unification.yellow.y464.append_chart import start as chart_start,encoder_pin
from experiments.knowledge_core_unification.yellow.y495.append_bridge import start as bridge_start,extend as bridge_extend
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y443.state import _masked
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from .gate import classify,candidate_preserves,incremental
SEEDS=(28731,28733,28737);MARGIN=.02;MAX_ROUNDS=3

def run(SEED,assets,out):
 assert SEED in SEEDS;body,m,states,sources,fits,held=fixture(SEED);old=fits[:2];hold=[z for z in held if z['phase']=='A'];core,lex,chart=make_core(SEED,assets,m,sources);session=dict(chart=chart,memory=m,reserved=[s['id'] for s in sources]);ec=chart_start(core,lex,m);b0=bridge_start(ec,core,lex,m);bA,ma=bridge_extend(b0,chart,core,lex,m);d=dict(seed=SEED,status='running',scope='fresh A-only stock W0 cap protected true-prefix repair; baseline FIT ceiling no-op; no B/physical',sources=sources[:1],training=[],transport=[],fit={},rounds=[],A_bridge_sha=bA.identity)
 def save():out.write_text(json.dumps(d,allow_nan=False))
 def comp():return data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),[('spiking_language_loop','w_projector')]))
 def getrows(r,c):return [z for z in r['rows'] if z['id']==c['id']]
 def witness(r,W,scope,ev):
  results=[];ok=True
  for i,c in enumerate(old):
   rr=getrows(r,c)
   for z in rr:
    v=torch.from_numpy(unpack(z['x']).copy()).to(W)@W;assert data_sha256(v)==z['scores_sha'] and int(v.argmax())==z['winner']
   q=qualified(rr,tuple(core.encode_text(c['answer'])),eos=core.eos_token_id);report=next(v for v in r['report']['rows'] if v['case_id']==c['id']);completed=q['completed'] and report['completed_correct'] and report['learned_eos'];results.append(dict(case=c['id'],completed=bool(completed),reason=q['status'],prefix=q['observed_prefix']))
   if c['id'] in protected and not completed:ok=False
   if not q['observations']:ok=False
   for z in q['observations']:
    key=(c['id'],z['position'],z['x']['sha'],z['target']);ev.setdefault(key,dict(scope=scope,**z))
  return ok,all(z['completed'] for z in results),results
 def arrays(ev):return np.stack([unpack(z['x']).reshape(-1) for z in ev.values()]),np.asarray([z['target'] for z in ev.values()],dtype='i8')
 def margins(W,ev):
  X,Y=arrays(ev);out=[]
  for xx,y in zip(X,Y,strict=True):
   score=torch.from_numpy(xx.copy()).to(W)@W;own=float(score[y]);score[y]=-torch.inf;out.append(own-float(score.max()))
  return out
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);enc=encoder_pin(core);target=core.encode_text(sources[0]['answer']);assert len(target)==2 and all(not set(target)&set(core.encode_text(q)) for q in (*sources[0]['fit'],*sources[0]['held']));d['chart_sha']=chart.map_sha;d['encoder_pin']=enc;d['target_ids']=target;d['W0_pre_sha']=state_hash(core);W0=loop.w_projector.detach().clone();d['W0_sha']=data_sha256(W0);save()
  with route(core,lex,session,d['transport']):
   t=clocks(core);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(q),target) for q in sources[0]['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native');assert encoder_pin(core)==enc;d['training'].append(dict(phase='A',ticks=clocks(core)[0]-t[0],encoder_pin=enc));A=loop.w_projector.detach().clone();d['A_sha']=data_sha256(A);cap=norm_delta(A,W0);d['stock_cap']=cap;assert cap>0;torch.save(dict(W0=W0,A=A,W0_sha=d['W0_sha'],A_sha=d['A_sha']),out.with_suffix('.weights_local.pt'))
   r=observe(core,old,True,d['transport']);d['fit']['A']=r;rest=state_hash(core);cp=comp();rp=rng_pin();bc=clocks(core);d['A_rest_sha']=rest;d['A_complement_sha']=cp;d['A_rng_sha']=rp;d['A_clock']=bc;gate=classify(r['rows'],old,target,r['report']['rows']);d['baseline_gate']=gate;protected=set(gate['protected_ids']);ev={};save()
   if gate['mode']=='baseline_noop':
    d['noop_seal']=dict(fit_only=True,held_candidates_not_tuned=True,baseline_FIT_complete=True,incremental_success=False);save();d['held']={'A':observe(core,hold,False,d['transport'])};assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==bc;d['incremental']=dict(incremental_success=False,reason='baseline_FIT_noop');d['A_restored_exact']=True;d['status']='baseline_noop';save();return
   if gate['mode']!='fit_replacement_candidate':d['status']='admission_refused';d['refused']=gate['mode'];d['A_restored_exact']=True;save();return
   ok,done,_=witness(r,A,'actual_A_FIT',ev);assert ok and not done;d['initial_evidence']=len(ev);save()
   C=None;final=None
   for i in range(MAX_ROUNDS):
    X,Y=arrays(ev);b=conflict_bound(W0.numpy(),X,Y.tolist(),MARGIN);rr=dict(round=i,evidence_count=len(ev),bound=b);d['rounds'].append(rr);save()
    if b['exact_conflicts']:d['refused']='exact_prefix_collision';break
    z=solve(W0.numpy(),X,Y,cap=cap,qualified=True,margin=MARGIN,audit_mode='cached',seed=SEED+i);rr['solver']={k:v for k,v in vars(z).items() if k!='candidate'};save()
    if z.status!='fit_only_candidate':d['refused']=z.reason;break
    c=W0.clone();cols=list(z.columns)
    if cols:c[:,cols]=torch.from_numpy(z.candidate.copy())
    n=norm_delta(c,W0);mm=min(margins(c,ev));rr.update(columns=cols,candidate_sha=data_sha256(c),candidate_columns_bytes=packed(c[:,cols].contiguous()),norm_from_W0=n,norm_from_A=norm_delta(c,A),min_margin=mm)
    if n>cap+1e-8 or mm<MARGIN:d['refused']='represented_full_vocab_margin_or_cap';break
    rec=set_projector(core,c);assert rec['complement']==cp and comp()==cp and rng_pin()==rp and clocks(core)==bc;r=observe(core,old,True,d['transport']);rr['read']=r;n0=len(ev);ok,done,stats=witness(r,c,'candidate_'+str(i),ev);rr.update(old_full_preserved=ok,all_complete=done,new_rows=len(ev)-n0,post_min_margin=min(margins(c,ev)),cases=stats);d['observations']=list(ev.values());set_projector(core,A);assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==bc;save();print(SEED,'round',i,done,ok,rr['new_rows'],rr['post_min_margin'],flush=True)
    if not ok:d['refused']='protected_correct_A_sequence_or_actual_row_refused';break
    if done and rr['post_min_margin']>=MARGIN:C=c;final=i;break
    if len(ev)==n0:d['refused']='no_new_actual_prefix_rows';break
   if C is None:d.setdefault('refused','bounded_actual_FIT_rounds');d['status']='native_FIT_refused';d['A_restored_exact']=True;save();return
   rr=d['rounds'][final];cols=rr['columns'];delta=norm_delta(C,W0)
   if delta<=0 or not cols:d['status']='zero_norm_sham_refused';d['A_restored_exact']=True;save();return
   u=np.random.default_rng(SEED+63517).normal(size=tuple(C[:,cols].shape));u*=delta/np.linalg.norm(u);S=W0.clone();S[:,cols]=(W0[:,cols].double()+torch.from_numpy(u.copy())).float();sham=norm_delta(S,W0)
   if abs(sham-delta)>1e-6 or sham>cap+1e-8:d['status']='norm_sham_refused';d['A_restored_exact']=True;save();return
   d['seal']=dict(fit_only=True,held_candidates_not_tuned=True,round=final,C_sha=data_sha256(C),S_sha=data_sha256(S),stock_cap=cap,norm_from_W0=delta,norm_from_A=norm_delta(C,A),sham_norm_from_W0=sham,retained_min_margin=min(margins(C,ev)),columns=cols,seed=SEED+63517);torch.save(dict(columns=cols,C=C[:,cols],S=S[:,cols],W0_sha=data_sha256(W0),C_sha=data_sha256(C),S_sha=data_sha256(S)),out.with_suffix('.candidate_local.pt'));save()
   d['held']={};d['sham_fit']=None
   for name,W in [('A',A),('C',C),('S',S)]:
    rec=set_projector(core,W);assert rec['complement']==cp and comp()==cp and rng_pin()==rp and clocks(core)==bc
    if name=='S':d['sham_fit']=observe(core,old,True,d['transport'])
    d['held'][name]=observe(core,hold,False,d['transport']);set_projector(core,A);assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==bc;save()
   d['incremental']=incremental(*(d['held'][k]['report']['rows'] for k in ('A','C','S')));d['A_restored_exact']=True;d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=SEEDS);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
