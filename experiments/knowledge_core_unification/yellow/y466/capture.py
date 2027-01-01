"""Genuine reserved-but-unobserved B HKB identity, actual additive acquisition.
Append-only immutable source geometry, no old-code rotation or native guard bypass.
Stock native teaching A→B with current typed chart, actual multi-template FIT capture.
"""
import argparse,json,random,gc
from contextlib import contextmanager,ExitStack
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import draws,record,HOME,ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y452.lexical_spans import LexicalTokenizer
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y450.run import read,arr,set_projector
from experiments.knowledge_core_unification.yellow.y450.protect import basis,project,errors
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y464.append_chart import start,append,requalify,transmit,encoder_pin

def norm_delta(a,b,block=1024):return sum(float(((a[:,i:i+block].double()-b[:,i:i+block].double())**2).sum()) for i in range(0,a.shape[1],block))**.5

def key(n):return (*HOME,'sense','agent',n,'patient')

def fixture(seed):
 states=draws(seed+20000,12);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(states))[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();sources=[];fits=[];held=[]
 body=KnowledgeBody('measurement',[*names,'sensor'],{'sense':ROLES});record(body,'obs-'+names[0],names[0],states[names[0]]);m=Memory.acquire(body,('sense',),width=256,seed=seed)
 for i,(n,ans) in enumerate(zip(names,answers,strict=True)):
  phase='A' if not i else 'B';fp=(f'Record the measurement of source {n}.',f'Store the measurement of source {n}.');hp=(f'Report the measurement of source {n}.',f'What measurement was recorded for source {n}?');sources.append(dict(id=n,phase=phase,fit=fp,held=hp,answer=ans))
  for j,p in enumerate(fp):fits.append(dict(id=n+'-fit'+str(j),source=n,phase=phase,train=p,test=p,answer=ans))
  for j,p in enumerate(hp):held.append(dict(id=n+'-test'+str(j),source=n,phase=phase,train=fp[0],test=p,answer=ans))
 return body,m,states,sources,fits,held

def make_core(seed,assets,m,sources):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 lex=LexicalTokenizer(core._id_to_token_raw,_GPT2_BYTE_DECODER,core.CONTENT_STOP,asset_sha=(ASSETS['vocab.json'],ASSETS['merges.txt']));chart=append(start(core,lex,m),core,lex,m,key(sources[0]['id']))
 return core,lex,chart

def literal_key(core,lex,session,prompt):
 p=lex.plan(core.encode_text(prompt),expected_bytes=(' '+prompt.strip()).encode(),expected_tokenizer_sha=lex.tokenizer_sha)
 matches=[l for l in p.lexemes if l.text in session['reserved']]
 if len(matches)!=1:raise ValueError('unknown or ambiguous reserved literal source span')
 k=key(matches[0].text);c=session['chart'];m=session['memory'];q=QualifiedPacket.issue(m,k);e=c.entry(k)
 if c.generation!=m.generation or c.epoch!=m.epoch or q!=e.qualified:raise ValueError('stale or unregistered typed source')
 return k

@contextmanager
def route(core,lex,session,receipts):
 C=type(core);poles=C.compute_clause_attractor_poles;generate=C.pure_neural_generate_response
 @wraps(poles)
 def pw(self,prompt,*a,**kw):
  if self is not core:return poles(self,prompt,*a,**kw)
  k=literal_key(core,lex,session,prompt);r=poles(self,prompt,*a,**kw)
  if len(r)!=1:raise ValueError('typed source route requires single native context pole')
  y,meta=transmit(session['chart'],core,lex,session['memory'],prompt,k,r[0].detach().cpu().numpy());mixed=torch.from_numpy(y.copy()).to(r[0]);receipts.append(dict(prompt=prompt,stock_pole=packed(r[0]),mixed=packed(mixed),native_poles=list(core.last_selected_ca3_pole_indices),generation=session['memory'].generation,**meta));return [mixed]
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is core:
   prompt=a[0] if a else kw.get('user_utterance');literal_key(core,lex,session,prompt);kw=dict(kw,query_preparation_mode='native')
  return generate(self,*a,**kw)
 with ExitStack() as st:
  st.enter_context(scoped(C,'compute_clause_attractor_poles',pw));st.enter_context(scoped(C,'pure_neural_generate_response',gw));yield

def observe(core,cases,fit=False,receipts=None):
 n=len(receipts) if receipts is not None else 0;r=read(core,cases,fit=fit)
 if receipts is not None:r['transport_span']=[n,len(receipts)]
 return r

def refusal(core,label,fn):
 pin=state_hash(core);rp=rng_pin();t=clocks(core);reason=None
 with core.evaluation_context():
  try:fn()
  except ValueError as exc:reason=str(exc)
 if reason is None:raise RuntimeError('invalid route unexpectedly admitted '+label)
 assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==t
 return dict(test=label,refused=True,reason=reason,zero_physical_ticks=True,owner_rollback_exact=True)

def extend(core,lex,body,m,chart,states,sources,pole):
 A,B=[s['id'] for s in sources];ap=sources[0]['fit'][0];bp=sources[1]['fit'][0];a=key(A);b=key(B);old=chart.entry(a);oldcode=old.code64;oldlatent=old.latent;part=chart.partition.digest;pin=encoder_pin(core);old_ctx=chart.partition.project_context(pole);y0,meta0=transmit(chart,core,lex,m,ap,a,pole);checks=[]
 # B identity genuinely unobserved, not merely an unknown teacher answer.
 checks.append(refusal(core,'before_B_append_unobserved',lambda:append(chart,core,lex,m,b)))
 checks.append(refusal(core,'before_B_transmit_unobserved',lambda:transmit(chart,core,lex,m,bp,b,pole)))
 before_epoch=m.epoch;before_gen=m.generation;before_sha=chart.map_sha;rec=record(body,'obs-'+B,B,states[B]);assert rec and not m.current();m2=m.refresh()
 checks.append(refusal(core,'after_B_old_memory_stale',lambda:transmit(chart,core,lex,m,ap,a,pole)))
 checks.append(refusal(core,'after_B_old_chart_stale',lambda:transmit(chart,core,lex,m2,ap,a,pole)))
 c1=requalify(chart,core,lex,m2);c2=append(c1,core,lex,m2,b);new=c2.entry(a);q=c2.entry(b);y1,meta1=transmit(c2,core,lex,m2,ap,a,pole);yb,metab=transmit(c2,core,lex,m2,bp,b,pole)
 assert oldcode==new.code64 and oldlatent==new.latent and c2.partition.digest==part and np.array_equal(old_ctx,c2.partition.project_context(pole)) and np.array_equal(y0,y1) and encoder_pin(core)==pin
 checks.append(refusal(core,'after_B_unknown_literal',lambda:transmit(c2,core,lex,m2,'Read source unknown-999',a,pole)))
 checks.append(refusal(core,'after_B_ambiguous_literal',lambda:transmit(c2,core,lex,m2,f'Read source {A} and {B}',a,pole)))
 checks.append(refusal(core,'after_B_mismatched_typed_key',lambda:transmit(c2,core,lex,m2,bp,a,pole)))
 receipt=dict(before_epoch=before_epoch,after_epoch=m2.epoch,before_generation=before_gen,after_generation=m2.generation,before_chart_sha=before_sha,requalified_chart_sha=c1.map_sha,after_chart_sha=c2.map_sha,partition_sha=part,encoder_pin=pin,old_code_sha=sha256(oldcode).hexdigest(),new_code_sha=sha256(q.code64).hexdigest(),old_latent_sha=sha256(oldlatent).hexdigest(),old_code_exact=True,old_latent_exact=True,fixed_context_bytes_exact=True,same_actual_A_pole_mixed_bytes_exact=True,A_mixed_sha=sha256(y0.tobytes()).hexdigest(),new_source_mixed_sha=sha256(yb.tobytes()).hexdigest(),cross_mixed_l2=float(np.linalg.norm(y1.astype(float)-yb.astype(float))),old_source_pin=new.qualified.packet.source_pin,new_source_pin=q.qualified.packet.source_pin,old_factual_sha=new.fact_sha,old_recovered_drift=new.recovery_drift,actual_B_record_count=len(rec),refusals=checks)
 return m2,c2,receipt

def run(seed,assets,outpath):
 body,m,states,sources,fits,held=fixture(seed);result=dict(seed=seed,arm='append_chart',sources=sources,fits=fits,held=held,status='running',scope='actual reserved-unobserved B HKB record acquisition, append-only chart with exact prior typed code/context pin, native two-stage lexical teaching and FIT-only solver',training=[],fit={},transport=[])
 def save():outpath.write_text(json.dumps(result,allow_nan=False))
 core,lex,chart=make_core(seed,assets,m,sources);session=dict(memory=m,chart=chart,reserved=[s['id'] for s in sources]);result['initial_chart_sha']=chart.map_sha;result['initial_generation']=m.generation;result['initial_encoder_pin']=encoder_pin(core);result['initial_entries']=[list(e.address) for e in chart.entries]
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  # Explicit literal admission refusal before B exists; no generation/forced EOS.
  result['unknown_before_B']=refusal(core,'literal_B_unobserved_before_teaching',lambda:literal_key(core,lex,session,sources[1]['held'][0]));save()
  with route(core,lex,session,result['transport']):
   for s in sources:
    if s['phase']=='B':
     assert encoder_pin(core)==result['initial_encoder_pin'],'native A training changed encoder pin; no chart bypass'
     # Actual stock CA3 pole captured on preceding admitted A native query.
     previous=next(r for r in reversed(result['transport']) if r['address'][5]==sources[0]['id']);p=previous['stock_pole'];pole=np.frombuffer(bytes.fromhex(p['data']),dtype=p['dtype']).copy().reshape(p['shape'])
     m2,c2,ext=extend(core,lex,body,session['memory'],session['chart'],states,sources,pole);session.update(memory=m2,chart=c2);result['extension']=ext;result['chart_sha']=c2.map_sha;result['memory_generation']=m2.generation;result['source_pins']={e.address[5]:e.qualified.packet.source_pin for e in c2.entries};save();print(seed,'EXTEND',ext['old_code_exact'],ext['same_actual_A_pole_mixed_bytes_exact'],ext['cross_mixed_l2'],flush=True)
    assert len(core.encode_text(s['answer']))==1 and all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for p in (*s['fit'],*s['held']))
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']];t=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if s['phase']=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native');result['training'].append(dict(phase=s['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),encoder_pin=encoder_pin(core),chart_sha=session['chart'].map_sha))
    assert encoder_pin(core)==result['initial_encoder_pin'],'native training changed encoder geometry; no chart bypass'
    if s['phase']=='A':
     A=loop.w_projector.detach().clone();result['A_native']=observe(core,[h for h in held if h['phase']=='A'],receipts=result['transport']);save();print(seed,'A',[(r['observed_output'],r['completed_correct']) for r in result['A_native']['report']['rows']],flush=True)
    else:B=loop.w_projector.detach().clone();result['fit']['B_stock']=observe(core,fits,True,result['transport']);save()
   bpin=state_hash(core);result['B_rest_sha']=bpin;result['B_clock']=clocks(core);result['B_rng_sha']=rng_pin();result['A_sha']=data_sha256(A);result['B_sha']=data_sha256(B);result['stock_update_norm']=norm_delta(B,A);set_projector(core,A);af=observe(core,fits,True,result['transport']);result['fit']['A_projector']=af;save()
   oldids={c['id'] for c in fits if c['phase']=='A'};newids={c['id'] for c in fits if c['phase']=='B'};old=[r for r in af['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']];new=[r for r in af['rows'] if r['id'] in newids and r['position']==0 and r['event'] and r['native_eventful']];oldok=[r for r in af['report']['rows'] if r['case_id'] in oldids and r['completed_correct']];old_complete=len(oldok)==2 and len(old)==4;new_complete=len(new)==2;result['fit_gate']=dict(old_complete=old_complete,new_first_eventful_all=new_complete,old_rows=len(old),new_first_rows=len(new));P=None
   if old_complete and new_complete:
    X=np.stack([arr(r['x']) for r in old]);U,s=basis(X);P,stats=project(A,B,U);result['old_rank']=int(U.shape[1]);result['old_singular']=s.tolist();result['new_first_teacher_tokens']=[core.encode_text(next(c['answer'] for c in fits if c['id']==r['id']))[0] for r in new];result['old_rows']=[dict(id=r['id'],position=r['position'],x=r['x'],selected=r['selected']) for r in old];result['new_rows']=[dict(id=r['id'],position=r['position'],x=r['x'],teacher_token=t,selected=r['selected']) for r,t in zip(new,result['new_first_teacher_tokens'],strict=True)];result['protected_projection']=stats;result['protected_fit_logits']=errors(X,A,P);result['P_sha']=data_sha256(P);set_projector(core,P);result['fit']['protected_P']=observe(core,fits,True,result['transport']);save()
   else:result['status']='fit_gate_refused'
   set_projector(core,B);assert state_hash(core)==bpin;torch.save(core.export_runtime_state(),outpath.with_suffix('.B_rest_local.pt'));torch.save(dict(A=A,B=B,P=P,token_ids=list(loop.token_ids),architecture=loop.architecture_id,A_sha=result['A_sha'],B_sha=result['B_sha'],P_sha=result.get('P_sha')),outpath.with_suffix('.ABP_local.pt'))
   if result['status']=='running':result['status']='ready_fit_solver'
   save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
