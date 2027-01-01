"""Fresh lexical-source-chart two-token native FIT prefix pilot.
Same fixed Y575 fixture/protocol, receipt/guard hardening only."""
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
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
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
  # Receipt fix: all actually evaluated attempts retained even when the
  # first old case failed. No incomplete old protection row authorized.
  for v in q['observations']:
   sc=torch.from_numpy(arr(v['x'])).to(W)@W;own=float(sc[v['target']]);sc[v['target']]=-torch.inf;v['native_margin']=own-float(sc.max())
  rows.extend(q['observations'])
 return ([] if old_only and not complete else rows),complete,counts
def retain(rows,observations):
 for v in observations:rows.setdefault((v['id'],v['position'],v['x']['sha'],v['target']),v)
def full_margin(W,observations):
 if not observations:return -1.
 values=[]
 for v in observations:
  sc=torch.from_numpy(arr(v['x'])).to(W)@W;y=v['target'];own=float(sc[y]);sc[y]=-torch.inf;values.append(own-float(sc.max()))
 return min(values)
def batch_margin(W,observations):
 if not observations:return -1.
 X=np.stack([arr(v['x']) for v in observations]);yy=[v['target'] for v in observations]
 sc=torch.from_numpy(X).to(W)@W;ii=torch.arange(len(yy));own=sc[ii,yy].clone();sc[ii,yy]=-torch.inf
 return float((own-sc.max(1).values).min())
def changed_mask(A,C):return torch.any(C!=A,dim=0)
def counted_observe(core,cases,fit,receipts,ledger):
 """Actual physical tick/attempt counters even if native report fails.
 Read-only wrappers; native Y450 evaluation/receipt guard unchanged."""
 orig_tick=core.life.tick;orig_generate=core.pure_neural_generate_response
 def count_tick(*a,**kw):
  t=clocks(core)
  try:return orig_tick(*a,**kw)
  finally:
   after=clocks(core);assert after[0]-t[0]==after[1]-t[1] and after[0]>=t[0]
   ledger['ticks']+=after[0]-t[0]
 def count_attempt(*a,**kw):
  ledger['actual_attempts']+=1;return orig_generate(*a,**kw)
 with scoped(core.life,'tick',count_tick),scoped(core,'pure_neural_generate_response',count_attempt):
  r=observe(core,cases,fit,receipts)
 assert ledger['ticks']==r['report']['physical_ticks'] and ledger['actual_attempts']==len(r['report']['rows'])==len(cases)
 ledger['report_complete']=True
 return r
def run(seed,assets,directory):
 out=directory/f'{seed}.json';assert not out.exists(),'no retry/overwrite owner attempt'
 d=dict(seed=seed,status='running',scope='actual same first token two-token lexical chart native prefix solver; no HKB physical sidecar',training=[],fit={},transport=[],rounds=[],observations=[],weights={},read_ledger=[],physical_ticks=0,speech_attempts=0)
 def save():
  t=out.with_suffix('.partial');t.write_text(json.dumps(d,allow_nan=False,separators=(',',':')));t.replace(out)
 save();core=None;B=None;bp=rp=bc=None;weights={}
 try:
  body,m,states,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,assets,m,sources);session=dict(memory=m,chart=chart,reserved=[s['id'] for s in sources]);old=[v for v in fits if v['phase']=='A'];new=[v for v in fits if v['phase']=='B']
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  tok=[core.encode_text(s['answer']) for s in sources];assert len(tok[0])==len(tok[1])==2 and tok[0][0]==tok[1][0] and tok[0][1]!=tok[1][1]
  assert all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for s in sources for p in (*s['fit'],*s['held']))
  d['target_length']=2;d['shared_first']=True;d['initial_chart_sha']=chart.map_sha;d['encoder_pin']=encoder_pin(core);d['before_B_refusal']=refusal(core,'literal_B_unobserved_before_teaching',lambda:literal_key(core,lex,session,sources[1]['held'][0]));save()
  def record_weight(W):
   pin=data_sha256(W)
   if pin not in weights:weights[pin]=W.detach().clone()
   return pin
  def read_capture(name,cases,fit=True):
   l=dict(name=name,fit=fit,requested=len(cases),ticks=0,actual_attempts=0,report_complete=False)
   try:r=counted_observe(core,cases,fit,d['transport'],l)
   finally:
    d['read_ledger'].append(l);d['physical_ticks']+=l['ticks'];d['speech_attempts']+=l['actual_attempts'];save()
   return r
  def restore_B():
   set_projector(core,B);ok=state_hash(core)==bp and rng_pin()==rp and clocks(core)==bc;d['B_rest_rollback_exact']=ok;save();assert ok
  with route(core,lex,session,d['transport']):
   def train(s):
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']];t=clocks(core)
    try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if s['phase']=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
    finally:
     used=clocks(core)[0]-t[0];d['training'].append(dict(phase=s['phase'],ticks=used,chart=session['chart'].map_sha));d['physical_ticks']+=used;save()
    assert encoder_pin(core)==d['encoder_pin']
   def measure(name,cases,fit=True):
    r=read_capture(name,cases,fit);pin=record_weight(loop.w_projector);d['weights'][name]=pin;d['fit'][name]=r;save();return r
   train(sources[0]);A=loop.w_projector.detach().clone();d['A_sha']=data_sha256(A);weights[d['A_sha']]=A
   r=measure('A_before_append',old);obs,ok,stats=witnesses(core,r,old,old_only=True);d['A_gate']=dict(qualified=ok,cases=stats);save()
   if not ok:d['status']='initial_A_two_token_fit_refusal';save();return
   pp=next(r for r in reversed(d['transport']) if r['address'][5]==sources[0]['id'])['stock_pole'];pole=arr(pp);m2,c2,ext=extend(core,lex,body,session['memory'],session['chart'],states,sources,pole);session.update(memory=m2,chart=c2);d['extension']=ext
   train(sources[1]);B=loop.w_projector.detach().clone();cap=norm_delta(B,A);d['B_sha']=data_sha256(B);weights[d['B_sha']]=B;d['stock_cap']=cap;bp=state_hash(core);rp=rng_pin();bc=clocks(core)
   measure('B_stock',fits);set_projector(core,A);r=measure('A_projector_B_rest',fits);old_rows,ok,stats=witnesses(core,r,old,old_only=True);d['old_at_B']=dict(qualified=ok,cases=stats);save()
   if not ok:d['status']='old_at_B_prefix_refusal';restore_B();save();return
   rows={};candidate=None;cols=()
   retain(rows,old_rows)
   for i in range(MAX_ROUNDS):
    nr,done,stats=witnesses(core,r,new);old_current,old_ok,old_stats=witnesses(core,r,old,old_only=True)
    retain(rows,old_current+nr);d['rounds'].append(dict(index=i,new=stats,old=old_stats,observations=len(rows)))
    if not old_ok:d['status']='candidate_old_prefix_refusal';break
    if done and candidate is None:d['status']='baseline_fit_ceiling_no_update';break
    if done:
     current=full_margin(loop.w_projector,old_current+nr);allm=full_margin(loop.w_projector,list(rows.values()))
     if current>=MARGIN and allm>=MARGIN:
      d['fit_gate']=True;d['final_margin']=current;d['preserved_margin']=allm;d['status']='sealed_fit';break
    if not nr or any(not any(v['id']==c['id'] for v in nr) for c in new):d['status']='missing_actual_prefix_refusal';break
    ev=list(rows.values());X=np.stack([arr(v['x']) for v in ev]);yy=[v['target'] for v in ev];b=conflict_bound(A.numpy(),X,yy,MARGIN);d['rounds'][-1]['lower']=b
    if b['exact_conflicts']:d['status']='exact_prefix_collision_refusal';break
    z=solve(A.numpy(),X,yy,cap=cap,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed+i);d['rounds'][-1]['solver']={k:v for k,v in vars(z).items() if k!='candidate'}
    if z.status!='fit_only_candidate':d['status']='solver_refusal';break
    cols=z.columns;candidate=A.clone()
    if cols:candidate[:,cols]=torch.from_numpy(z.candidate).to(A)
    rowmargin=full_margin(candidate,ev);batchmargin=batch_margin(candidate,ev);minmargin=min(rowmargin,batchmargin);actual=norm_delta(candidate,A)
    d['rounds'][-1].update(actual_norm=actual,actual_min_margin=minmargin,actual_row_margin=rowmargin,original_batch_margin=batchmargin,candidate_sha=data_sha256(candidate))
    if actual>cap+1e-8 or minmargin<MARGIN:d['status']='represented_full_vocab_margin_refusal';break
    set_projector(core,candidate);weights.setdefault(data_sha256(candidate),candidate);r=measure(f'candidate_{i}',fits);save()
   # Third solve may now have earned additional authentic content or EOS.
   # Retain those exact actual rows and prove both current and accumulated
   # margin without a fourth solver round. Old incomplete never authorizes.
   if candidate is not None and d['status']=='running':
    aa,a,ast=witnesses(core,r,old,old_only=True);bb,b,bst=witnesses(core,r,new);retain(rows,aa+bb)
    d['final_observation']=dict(old=ast,new=bst,observations=len(rows));d['final_margin']=full_margin(loop.w_projector,aa+bb);d['preserved_margin']=full_margin(loop.w_projector,list(rows.values()));d['fit_gate']=bool(a and b and d['final_margin']>=MARGIN and d['preserved_margin']>=MARGIN);d['status']='sealed_fit' if d['fit_gate'] else 'final_fit_refusal'
   d['observations']=list(rows.values());save()
   if d['status']=='sealed_fit' and cols:
    # Independent final actual earned native sequence and all accumulated
    # actual-input logits must still be valid before sealing any HELD.
    aa,a,_=witnesses(core,r,old,old_only=True);bb,b,_=witnesses(core,r,new);retain(rows,aa+bb);d['observations']=list(rows.values())
    assert a and b and full_margin(candidate,aa+bb)>=MARGIN and full_margin(candidate,d['observations'])>=MARGIN
    rg=np.random.default_rng(seed+57501);u=rg.normal(size=tuple(candidate[:,cols].shape));nu=np.linalg.norm(u);u*=norm_delta(candidate,A)/nu;S=A.clone();S[:,cols]=(A[:,cols].double()+torch.from_numpy(u.copy())).float();n=norm_delta(S,A);target=norm_delta(candidate,A)
    cm=changed_mask(A,candidate);sm=changed_mask(A,S);same=bool(torch.equal(cm,sm));d['represented_sham_mask']=dict(equal=same,candidate_columns=int(cm.sum()),sham_columns=int(sm.sum()),touched_columns=len(cols))
    if not same:d['status']='norm_sham_refusal_changed_mask'
    elif abs(n-target)>1e-6 or n>cap+1e-8:d['status']='norm_sham_refusal'
    else:
     d['seal']=dict(fit_only=True,held_candidates_not_tuned=True,C_sha=data_sha256(candidate),S_sha=data_sha256(S),B_sha=data_sha256(B),A_sha=data_sha256(A),norm=target,sham_norm=n);weights[d['seal']['S_sha']]=S;save()
     d['held']={}
     for k,W in [('A',A),('B',B),('C',candidate),('S',S)]:
      set_projector(core,W);rr=read_capture('held_'+k,held,False);pin=record_weight(W);d['weights']['held_'+k]=pin
      _,ok,st=witnesses(core,rr,held);d['held'][k]=dict(raw=rr,cases=st,all_complete=ok);save()
     d['status']='complete'
   restore_B();save()
 except BaseException as ex:
  d.update(status='failed',error=type(ex).__name__+': '+str(ex));save()
  if B is not None and bp is not None:
   try:restore_B()
   except BaseException as rex:d['B_rest_rollback_error']=type(rex).__name__+': '+str(rex);save()
  raise
 finally:
  if weights:
   temp=out.with_suffix('.weights_local.partial');torch.save(weights,temp);temp.replace(out.with_suffix('.weights_local.pt'))
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
