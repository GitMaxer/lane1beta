"""Three genuinely observed source stages, fixed append-only chart, native FIT only."""
import argparse,json,dataclasses
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y466.capture import make_core,route,observe,key,refusal,norm_delta
from experiments.knowledge_core_unification.yellow.y466.evaluate import materialize as exact_step,clean
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y450.run import arr,set_projector
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.hkb.bound_world import draws,record,HOME,ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y464.append_chart import append,requalify,transmit,encoder_pin
from experiments.knowledge_core_unification.yellow.y468.recovery_panel import Expected,Observation,prepare,fit_recovery
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
norm=norm_delta
MARGIN=.02;GUARD=2e-6;MAX_REPAIR_ROUNDS=2

def row_records(readout,session,manifest,core):
    exp={(r.source,r.wording):r for r in manifest};by={e.wording:e for e in manifest};report={r['case_id']:r for r in readout['report']['rows']};out=[]
    if not readout['fit'] or not readout['rollback_exact']:raise ValueError('actual native FIT receipt required')
    for r in readout['rows']:
        if r['id'] not in by:continue
        e=by[r['id']];target=e.teacher_token if r['position']==0 else core.eos_token_id
        if r['position'] not in (0,1):continue # explicit single-content task; extra generated rows not target evidence
        obs=Observation.capture(e.source,e.wording,e.source_pin,session,r['position'],target,r['selected'],bool(r['event'] and r['native_eventful']),bool(r['position']==1 and r['selected']==core.eos_token_id and report[r['id']]['learned_eos']),arr(r['x']))
        assert obs.read_sha==r['x']['sha'];out.append(obs)
    return out

def fit_info(r):
    s=r['solve'];out=dict(status=r['status'],reason=r['reason'])
    if s is not None:out.update({f.name:clean(getattr(s,f.name)) for f in dataclasses.fields(s) if f.name not in ('candidate_columns','delta_columns')})
    return out

def materialize(W,stock,panel,*,exact=False):
    cap=norm(stock,W);res=fit_recovery(W.numpy(),panel,eos_id=50256,cap=cap,margin=MARGIN,guard=GUARD,exact_historical_control=exact)
    info=fit_info(res);info['exact_cap']=cap;s=res['solve']
    if s is None or s.status!='fit_only_candidate':return None,info
    D=W.clone();cols=list(s.columns)
    if cols:D[:,cols]=torch.from_numpy(s.candidate_columns.copy())
    rows=panel.current if exact else panel.rows;mm=[];wins=[]
    for r in rows:
        scores=torch.from_numpy(r.array().astype('f4'))@D;t=r.expected_target;other=scores.clone();other[t]=-torch.inf;mm.append(float(scores[t]-other.max()));wins.append(int(scores.argmax()))
    # In exact-history control, old historical logits must remain qualified too.
    old=[]
    for r in panel.historical:
        z=torch.from_numpy(r.array().astype('f4'));sc=z@D;o=sc.clone();o[r.expected_target]=-torch.inf;old.append(float(sc[r.expected_target]-o.max()))
    n=norm(D,W);info.update(actual_norm=n,actual_margins=mm,actual_winners=wins,historical_margins=old,candidate_sha=data_sha256(D),native_materialization='admitted')
    if n>cap+1e-7 or min(mm)<MARGIN-1e-6 or (old and min(old)<MARGIN-1e-6) or wins!=[r.expected_target for r in rows]:info['native_materialization']='refused';return None,info
    return D,info

def sham(W,D,cols,panel,seed):
    """Same active columns/singular values/norm, randomized orientation in
    actual combined FIT row span (stronger than random outside observed span)."""
    if not cols:return None,dict(status='zero_update')
    extra=D[:,cols].double()-W[:,cols].double();_,s,v=torch.linalg.svd(extra,full_matrices=False);rank=int((s>s[0]*1e-12).sum());X=np.stack([r.array().astype('f8') for r in panel.rows]);_,sv,Vh=np.linalg.svd(X,full_matrices=False);rr=int(np.sum(sv>sv[0]*1e-12));Q=torch.from_numpy(Vh[:rr].T.copy());rng=np.random.default_rng(seed);q=torch.from_numpy(rng.normal(size=(rr,rank)));R,_=torch.linalg.qr(q,mode='reduced');S=W.clone();S[:,cols]=(W[:,cols].double()+(Q@R*s[:rank])@v[:rank]).float();target=norm(D,W);n=norm(S,W);S[:,cols]=(W[:,cols].double()+target/max(n,1e-30)*(S[:,cols].double()-W[:,cols].double())).float();n=norm(S,W)
    info=dict(status='matched_sham',rank=rank,fit_row_span_rank=rr,norm=n,target=target,columns=cols,projector_sha=data_sha256(S))
    if abs(n-target)>1e-6:info['status']='refused';return None,info
    return S,info

def panel_info(p):return dict(status=p.status,reason=p.reason,rows=[dict(source=r.source,wording=r.wording,session=r.session,position=r.position,target=r.expected_target,selected=r.actual_selected,eventful=r.eventful,earned_eos=r.position==1,read_sha=r.read_sha) for r in p.rows],historical=len(p.historical),current=len(p.current),missing_first=p.missing_current_first,missing_eos=p.missing_current_eos,wrong_prefix_excluded=p.ignored_wrong_prefix)

def same_rows(a,b):
 return [(r['id'],r['position'],r['x']['sha'],r['scores_sha'],r['selected']) for r in a['rows']]==[(r['id'],r['position'],r['x']['sha'],r['scores_sha'],r['selected']) for r in b['rows']]

def fixture(seed):
 states=draws(seed+20000,12);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(states))[:3].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:3].tolist();sources=[];fits=[];held=[]
 body=KnowledgeBody('measurement',[*names,'sensor'],{'sense':ROLES});record(body,'obs-'+names[0],names[0],states[names[0]]);m=Memory.acquire(body,('sense',),width=256,seed=seed)
 for phase,n,ans in zip('ABC',names,answers,strict=True):
  fp=(f'Record the measurement of source {n}.',f'Store the measurement of source {n}.');hp=(f'Report the measurement of source {n}.',f'What measurement was recorded for source {n}?');sources.append(dict(id=n,phase=phase,fit=fp,held=hp,answer=ans))
  for j,p in enumerate(fp):fits.append(dict(id=n+'-fit'+str(j),source=n,phase=phase,train=p,test=p,answer=ans))
  for j,p in enumerate(hp):held.append(dict(id=n+'-test'+str(j),source=n,phase=phase,train=fp[0],test=p,answer=ans))
 return body,m,states,sources,fits,held

def extend(core,lex,body,session,states,sources,i,pole):
 chart=session['chart'];m=session['memory'];new=sources[i];nk=key(new['id']);checks=[]
 for label,fn in [('unobserved_append',lambda:append(chart,core,lex,m,nk)),('unobserved_transmit',lambda:transmit(chart,core,lex,m,new['fit'][0],nk,pole))]:
  checks.append(refusal(core,label,fn))
 old=[(s,chart.entry(key(s['id'])),transmit(chart,core,lex,m,s['fit'][0],key(s['id']),pole)[0]) for s in sources[:i]]
 pin=encoder_pin(core);ctx=chart.partition.project_context(pole);rec=record(body,'obs-'+new['id'],new['id'],states[new['id']]);assert len(rec)==2 and not m.current();m2=m.refresh()
 s,e,y=old[0]
 checks.append(refusal(core,'stale_old_memory',lambda:transmit(chart,core,lex,m,s['fit'][0],e.address,pole)))
 checks.append(refusal(core,'stale_old_chart',lambda:transmit(chart,core,lex,m2,s['fit'][0],e.address,pole)))
 q=requalify(chart,core,lex,m2);c2=append(q,core,lex,m2,nk);olds=[]
 for s,e,y in old:
  x=c2.entry(e.address);y2,_=transmit(c2,core,lex,m2,s['fit'][0],e.address,pole)
  assert e.code64==x.code64 and e.latent==x.latent and e.fact_sha==x.fact_sha and e.qualified.packet.source_pin==x.qualified.packet.source_pin and np.array_equal(y,y2)
  olds.append(dict(source=s['id'],code_sha=sha256(x.code64).hexdigest(),latent_sha=sha256(x.latent).hexdigest(),mixed_sha=sha256(y2.tobytes()).hexdigest(),source_pin=x.qualified.packet.source_pin,factual_sha=x.fact_sha,recovery_drift=x.recovery_drift,exact=True))
 assert chart.partition.digest==c2.partition.digest and np.array_equal(ctx,c2.partition.project_context(pole)) and encoder_pin(core)==pin
 checks.append(refusal(core,'ambiguous_source',lambda:transmit(c2,core,lex,m2,f"Read source {s['id']} and {new['id']}",nk,pole)))
 checks.append(refusal(core,'mismatched_key',lambda:transmit(c2,core,lex,m2,new['fit'][0],e.address,pole)))
 session.update(chart=c2,memory=m2)
 return dict(phase=new['phase'],before_generation=m.generation,after_generation=m2.generation,before_epoch=m.epoch,after_epoch=m2.epoch,before_chart_sha=chart.map_sha,after_chart_sha=c2.map_sha,partition_sha=c2.partition.digest,encoder_pin=pin,new_source_pin=c2.entry(nk).qualified.packet.source_pin,old=olds,context_exact=True,record_count=len(rec),refusals=checks)

def run(seed,assets,outpath):
 body,m,states,sources,fits,held=fixture(seed);result=dict(seed=seed,sources=sources,fits=fits,held=held,status='running',training=[],extension=[],fit={},transport=[],solves=[],arms={},scope='three actual append-only HKB identities with exact old chart, native FIT-only A→B→C, full vocabulary natural EOS')
 def save():outpath.write_text(json.dumps(result,allow_nan=False))
 core,lex,chart=make_core(seed,assets,m,sources);session=dict(chart=chart,memory=m,reserved=[s['id'] for s in sources]);result['initial_chart_sha']=chart.map_sha;result['encoder_pin']=encoder_pin(core);result['initial_generation']=m.generation
 def teach(i):
  s=sources[i];assert len(core.encode_text(s['answer']))==1 and all(not set(core.encode_text(s['answer']))&set(core.encode_text(p)) for p in (*s['fit'],*s['held']))
  pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']];t=int(core.chemistry.tick)
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='native')
  assert encoder_pin(core)==result['encoder_pin'];result['training'].append(dict(phase=s['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),chart_sha=session['chart'].map_sha));save()
  return core.spiking_language_loop.w_projector.detach().clone()
 def append_next(i):
  p=result['transport'][-1]['stock_pole'];pole=arr(p)
  result['extension'].append(extend(core,lex,body,session,states,sources,i,pole));save();print(seed,'append',i,flush=True)
 def fit(name,cases):
  r=observe(core,cases,True,result['transport']);result['fit'][name]=r;save();print(seed,name,[(x['observed_output'],x['completed_correct']) for x in r['report']['rows']],flush=True);return r
 def fail(status,W,pin):
  set_projector(core,W);assert state_hash(core)==pin;result['status']=status;save()
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with route(core,lex,session,result['transport']):
   A=teach(0);initial=fit('A_initial',fits[:2]);append_next(1);B=teach(1);bpin=state_hash(core);set_projector(core,A);bf=fit('B_prior',fits[:4]);oldids={f['id'] for f in fits[:2]};newids={f['id'] for f in fits[2:4]};old=[r for r in bf['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']];new=[r for r in bf['rows'] if r['id'] in newids and r['position']==0 and r['event'] and r['native_eventful']]
   if len(old)!=4 or len(new)!=2 or not all(r['completed_correct'] for r in bf['report']['rows'] if r['case_id'] in oldids):return fail('B_exact_fit_gate_refused',B,bpin)
   X=np.stack([arr(r['x']) for r in old]);Z=np.stack([arr(r['x']) for r in new]);targets=[core.encode_text(sources[1]['answer'])[0]]*2;D,bi=exact_step(A,B,X,Z,targets,[True]*2,[False]*2);result['B_admission']=bi;save()
   if D is None:return fail('B_budget_refused',B,bpin)
   set_projector(core,D);fb=fit('B_committed',fits[:4])
   if not all(r['completed_correct'] for r in fb['report']['rows']):return fail('B_native_prefix_or_eos_refused',B,bpin)
   result['B_projector_sha']=data_sha256(D);del A,B
   append_next(2);Cstock=teach(2);cpin=state_hash(core);result['C_stock_cap']=norm(Cstock,D);result['C_stock_sha']=data_sha256(Cstock);result['C_owner_sha']=cpin
   torch.save(dict(B=D,Cstock=Cstock,B_sha=data_sha256(D),Cstock_sha=data_sha256(Cstock)),outpath.with_suffix('.BC_local.pt'))
   set_projector(core,D);fc=fit('C_prior',fits);manifest=[]
   for f in fits:
    q=QualifiedPacket.issue(session['memory'],key(f['source']));manifest.append(Expected(f['source'],f['id'],q.packet.source_pin,core.encode_text(f['answer'])[0],f['phase'] in 'AB'))
   hist=row_records(fb,'historical:B',manifest,core);hist+=row_records(initial,'historical:A',manifest,core) if all(r['completed_correct'] for r in initial['report']['rows']) else []
   cur=row_records(fc,'current:prior',manifest,core);panel=prepare(manifest,hist,cur,eos_id=50256,width=loop.w_projector.shape[0]);result['manifest']=[dataclasses.asdict(e) for e in manifest];result['panel']=panel_info(panel);save()
   if panel.status=='refused':return fail('C_observation_refused',Cstock,cpin)
   _,ic=materialize(D,Cstock,panel,exact=True);result['exact_historical_control']=ic;save()
   E=None;seal_panel=None;info=None
   for rnd in range(MAX_REPAIR_ROUNDS):
    E,info=materialize(D,Cstock,panel);result['solves'].append(dict(round=rnd,panel=panel_info(panel),**info));save();print(seed,'C solve',rnd,info['status'],info.get('actual_norm'),info.get('exact_cap'),flush=True)
    if E is None:break
    set_projector(core,E);fd=fit('C_repair'+str(rnd),fits);newcur=cur+row_records(fd,'current:repair'+str(rnd),manifest,core);p2=prepare(manifest,hist,newcur,eos_id=50256,width=loop.w_projector.shape[0])
    if p2.status=='refused':result['post_fit_refusal']=panel_info(p2);E=None;break
    margins=[]
    for r in p2.rows:
     sc=torch.from_numpy(r.array().astype('f4'))@E;o=sc.clone();o[r.expected_target]=-torch.inf;margins.append(float(sc[r.expected_target]-o.max()))
    result['solves'][-1]['observed_joint_margins']=margins;result['solves'][-1]['post_candidate_panel']=panel_info(p2);save()
    if all(r['completed_correct'] for r in fd['report']['rows']) and p2.status=='joint_current_rows_available' and min(margins)>=MARGIN-1e-6:seal_panel=p2;break
    cur=newcur;panel=p2;E=None
   if E is None or seal_panel is None:return fail('C_fit_or_budget_refused',Cstock,cpin)
   cols=list(info['columns']);S,si=sham(D,E,cols,seal_panel,seed+4741);result['sham']=si;result['seal']=dict(fit_only=True,held_candidates_not_tuned=True,candidate_sha=data_sha256(E),sham_sha=None if S is None else data_sha256(S),exact_cap=result['C_stock_cap'],represented_norm=norm(E,D));save()
   torch.save(dict(columns=cols,candidate_columns=E[:,cols].clone(),base_sha=data_sha256(D),candidate_sha=data_sha256(E)),outpath.with_suffix('.D_sparse_local.pt'))
   for name,W in [('prior_B',D),('stock_C',Cstock),('margin_repair',E)]+([('matched_sham',S)] if S is not None else []):
    set_projector(core,W);result['arms'][name]=observe(core,held,False,result['transport']);save();print(seed,name,[(r['observed_output'],r['completed_correct']) for r in result['arms'][name]['report']['rows']],flush=True)
   set_projector(core,Cstock);assert state_hash(core)==cpin;result['status']='complete';save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
