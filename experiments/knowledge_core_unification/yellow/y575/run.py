"""Fresh lexical-source-chart two-token native FIT prefix pilot.
No physical HKB sidecar, no held selection, no answer-token injection."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture as base_fixture
from experiments.knowledge_core_unification.yellow.y466.capture import make_core,route,observe,key,extend,refusal,norm_delta,literal_key
from experiments.knowledge_core_unification.yellow.y464.append_chart import encoder_pin
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import arr,set_projector
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified,conflict_bound
from experiments.knowledge_core_unification.yellow.y485.online import digest
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28461,28463,28467);MARGIN=.02;MAX_ROUNDS=3
def fixture(seed):
 body,m,states,sources,fits,held=base_fixture(seed)
 tails=np.random.default_rng(seed+57500).permutation(['amber','marble','velvet'])[:2]
 ans={s['id']:'copper '+v for s,v in zip(sources,tails,strict=True)}
 for s in sources:s['answer']=ans[s['id']]
 for s in fits+held:s['answer']=ans[s['source']]
 return body,m,states,sources,fits,held
def witnesses(core,result,cases,*,old_only=False):
 W=core.spiking_language_loop.w_projector;rows=[];complete=True;counts=[]
 for c in cases:
  rr=[r for r in result['rows'] if r['id']==c['id']]
  for r in rr:
   z=torch.from_numpy(arr(r['x'])).to(W)@W;assert data_sha256(z)==r['scores_sha'] and int(z.argmax())==r['winner']
  q=qualified(rr,tuple(core.encode_text(c['answer'])),eos=core.eos_token_id)
  report=next(v for v in result['report']['rows'] if v['case_id']==c['id'])
  ok=q['completed'] and report['completed_correct'] and report['learned_eos']
  counts.append(dict(id=c['id'],phase=c['phase'],completed=bool(ok),prefix=q['observed_prefix'],reason=q['status'],rows=len(q['observations'])))
  complete=complete and bool(ok)
  if old_only and not ok:return [],False,counts
  for v in q['observations']:
   sc=torch.from_numpy(arr(v['x'])).to(W)@W;own=float(sc[v['target']]);sc[v['target']]=-torch.inf;v['native_margin']=own-float(sc.max())
  rows.extend(q['observations'])
 return rows,complete,counts
def run(seed,assets,directory):
 body,m,states,sources,fits,held=fixture(seed);out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='actual same first token two-token lexical chart native prefix solver; no HKB physical sidecar',training=[],fit={},transport=[],rounds=[],observations=[],weights={})
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 core,lex,chart=make_core(seed,assets,m,sources);session=dict(memory=m,chart=chart,reserved=[s['id'] for s in sources]);old=[v for v in fits if v['phase']=='A'];new=[v for v in fits if v['phase']=='B'];weights={}
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  tok=[core.encode_text(s['answer']) for s in sources];assert len(tok[0])==len(tok[1])==2 and tok[0][0]==tok[1][0] and tok[0][1]!=tok[1][1]
  assert all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for s in sources for p in (*s['fit'],*s['held']))
  d['target_length']=2;d['shared_first']=True;d['initial_chart_sha']=chart.map_sha;d['encoder_pin']=encoder_pin(core);d['before_B_refusal']=refusal(core,'literal_B_unobserved_before_teaching',lambda:literal_key(core,lex,session,sources[1]['held'][0]))
  with route(core,lex,session,d['transport']):
   def train(s):
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']];t=clocks(core);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if s['phase']=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native');assert encoder_pin(core)==d['encoder_pin'];d['training'].append(dict(phase=s['phase'],ticks=clocks(core)[0]-t[0],chart=session['chart'].map_sha))
   def measure(name,cases,fit=True):
    r=observe(core,cases,fit,d['transport']);ww=loop.w_projector.detach().clone();pin=data_sha256(ww);weights.setdefault(pin,ww);d['weights'][name]=pin;d['fit'][name]=r;save();return r
   train(sources[0]);A=loop.w_projector.detach().clone();d['A_sha']=data_sha256(A);r=measure('A_before_append',old);rows,ok,stats=witnesses(core,r,old,old_only=True);d['A_gate']=dict(qualified=ok,cases=stats);save()
   if not ok:d['status']='initial_A_two_token_fit_refusal';save();return
   pp=next(r for r in reversed(d['transport']) if r['address'][5]==sources[0]['id'])['stock_pole'];pole=arr(pp);m2,c2,ext=extend(core,lex,body,session['memory'],session['chart'],states,sources,pole);session.update(memory=m2,chart=c2);d['extension']=ext
   train(sources[1]);B=loop.w_projector.detach().clone();cap=norm_delta(B,A);d['B_sha']=data_sha256(B);d['stock_cap']=cap;bp=state_hash(core);rp=rng_pin();bc=clocks(core)
   measure('B_stock',fits);set_projector(core,A);r=measure('A_projector_B_rest',fits);old_rows,ok,stats=witnesses(core,r,old,old_only=True);d['old_at_B']=dict(qualified=ok,cases=stats);save()
   if not ok:d['status']='old_at_B_prefix_refusal';set_projector(core,B);save();return
   rows={};candidate=None;cols=()
   for v in old_rows:rows[(v['id'],v['position'],v['x']['sha'],v['target'])]=v
   for i in range(MAX_ROUNDS):
    nr,done,stats=witnesses(core,r,new);old_current,old_ok,old_stats=witnesses(core,r,old,old_only=True)
    if not old_ok:d['status']='candidate_old_prefix_refusal';break
    for v in old_current+nr:rows.setdefault((v['id'],v['position'],v['x']['sha'],v['target']),v)
    d['rounds'].append(dict(index=i,new=stats,old=old_stats,observations=len(rows)))
    if done and candidate is None:d['status']='baseline_fit_ceiling_no_update';break
    if done and min(v['native_margin'] for v in old_current+nr)>=MARGIN:
     d['fit_gate']=True;d['final_margin']=min(v['native_margin'] for v in old_current+nr);d['status']='sealed_fit';break
    if not nr or any(not any(v['id']==c['id'] for v in nr) for c in new):d['status']='missing_actual_prefix_refusal';break
    ev=list(rows.values());X=np.stack([arr(v['x']) for v in ev]);yy=[v['target'] for v in ev];b=conflict_bound(A.numpy(),X,yy,MARGIN);d['rounds'][-1]['lower']=b
    if b['exact_conflicts']:d['status']='exact_prefix_collision_refusal';break
    z=solve(A.numpy(),X,yy,cap=cap,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed+i);d['rounds'][-1]['solver']={k:v for k,v in vars(z).items() if k!='candidate'}
    if z.status!='fit_only_candidate':d['status']='solver_refusal';break
    cols=z.columns;candidate=A.clone()
    if cols:candidate[:,cols]=torch.from_numpy(z.candidate).to(A)
    sc=torch.from_numpy(X).to(candidate)@candidate;ii=torch.arange(len(yy));own=sc[ii,yy].clone();sc[ii,yy]=-torch.inf;minmargin=float((own-sc.max(1).values).min());actual=norm_delta(candidate,A)
    d['rounds'][-1].update(actual_norm=actual,actual_min_margin=minmargin,candidate_sha=data_sha256(candidate))
    if actual>cap+1e-8 or minmargin<MARGIN:d['status']='represented_full_vocab_margin_refusal';break
    set_projector(core,candidate);r=measure(f'candidate_{i}',fits);save()
   # Last candidate may have completed after third solve. No extra solve.
   if candidate is not None and d['status']=='running':
    aa,a,_=witnesses(core,r,old,old_only=True);bb,b,_=witnesses(core,r,new);d['final_margin']=min((v['native_margin'] for v in aa+bb),default=-1.);d['fit_gate']=bool(a and b and d['final_margin']>=MARGIN);d['status']='sealed_fit' if d['fit_gate'] else 'final_fit_refusal'
   d['observations']=list(rows.values());save()
   if d['status']=='sealed_fit' and cols:
    rg=np.random.default_rng(seed+57501);u=rg.normal(size=tuple(candidate[:,cols].shape));nu=np.linalg.norm(u);u*=norm_delta(candidate,A)/nu;S=A.clone();S[:,cols]=(A[:,cols].double()+torch.from_numpy(u.copy())).float();n=norm_delta(S,A);target=norm_delta(candidate,A)
    if abs(n-target)>1e-6 or n>cap+1e-8:d['status']='norm_sham_refusal'
    else:
     d['seal']=dict(fit_only=True,held_candidates_not_tuned=True,C_sha=data_sha256(candidate),S_sha=data_sha256(S),B_sha=data_sha256(B),A_sha=data_sha256(A),norm=target,sham_norm=n);save()
     d['held']={}
     for k,W in [('A',A),('B',B),('C',candidate),('S',S)]:
      set_projector(core,W);rr=observe(core,held,False,d['transport']);pin=data_sha256(W);weights.setdefault(pin,W.detach().clone());d['weights']['held_'+k]=pin
      _,ok,st=witnesses(core,rr,held);d['held'][k]=dict(raw=rr,cases=st,all_complete=ok);save()
     d['status']='complete'
   set_projector(core,B);assert state_hash(core)==bp and rng_pin()==rp and clocks(core)==bc
   save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if weights:torch.save(weights,out.with_suffix('.weights_local.pt'))
  core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
