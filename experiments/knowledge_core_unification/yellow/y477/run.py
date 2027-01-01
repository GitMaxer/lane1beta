"""Y477 fresh known-registry replay, sparse-dual recurrent margin recovery.
No physical intervention, no held tuning, only actual FIT/past successful rows.
"""
import argparse,json,random,dataclasses,math
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y450.run import read,arr,set_projector
from experiments.knowledge_core_unification.yellow.y458.chart import fit,transmit
from experiments.knowledge_core_unification.yellow.y465.run import candidate as prior_candidate,clean,norm
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
# Y468 local independent wrapper; no root checkout edits.
from experiments.knowledge_core_unification.yellow.y468.recovery_panel import Expected,Observation,prepare,fit_recovery

from experiments.knowledge_core_unification.yellow.y477.local_margin import solve as local_solve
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
    cap=norm(stock,W)
    if exact:
        res=fit_recovery(W.numpy(),panel,eos_id=50256,cap=cap,margin=MARGIN,guard=GUARD,exact_historical_control=True);info=fit_info(res);s=res['solve']
        if s is None or s.status!='fit_only_candidate':return None,dict(info,exact_cap=cap)
        cols=list(s.columns);candidate=s.candidate_columns
    else:
        X=np.stack([r.array() for r in panel.rows]);y=[r.expected_target for r in panel.rows];s=local_solve(W.numpy(),X,y,cap=cap,qualified=panel.status!='refused',margin=MARGIN,guard=GUARD,order='forward')
        info={k:clean(v) for k,v in vars(s).items() if k!='candidate'}
        if s.status!='fit_only_candidate':return None,dict(info,exact_cap=cap)
        cols=list(s.columns);candidate=s.candidate
    info['exact_cap']=cap;D=W.clone()
    if cols:D[:,cols]=torch.from_numpy(candidate.copy())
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

def run(seed,assets,outpath,original=None):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:4].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:4].tolist();sources=[];fits=[];held=[]
 for i,(name,answer) in enumerate(zip(names,answers)):
    phase='ABCD'[i];src=dict(id=name,phase=phase,answer=answer,fit=(f'Record the measurement of source {name}.',f'Store the measurement of source {name}.'),held=(f'Report the measurement of source {name}.',f'What measurement was recorded for source {name}?'));sources.append(src)
    for j,p in enumerate(src['fit']):fits.append(dict(id=name+f'-fit{j}',phase=phase,train=p,test=p,answer=answer))
    for j,p in enumerate(src['held']):held.append(dict(id=name+f'-held{j}',phase=phase,train=src['fit'][j],test=p,answer=answer))
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);lex,chart=fit(core,m,tuple(w.states),(ASSETS['vocab.json'],ASSETS['merges.txt']));C=type(core);poles=C.compute_clause_attractor_poles;result=dict(seed=seed,scope='exact Y465 known registry replay, recurrent historical/current margin FIT only; no physical interventions or held tuning',chart_sha=chart.map_sha,sources=sources,training=[],replay={},fit={},solves=[],arms={},status='running')
 @wraps(poles)
 def pw(self,prompt,*a,**kw):
    p=poles(self,prompt,*a,**kw)
    if self is not core or len(p)!=1:return p
    q,meta=transmit(core,lex,chart,m,prompt,p[0]);return [q]
 def save():outpath.write_text(json.dumps(result,allow_nan=False))
 def teach(i):
    src=sources[i];t=int(core.chemistry.tick);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(src['answer'])) for p in src['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));result['training'].append(dict(phase=src['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0])));save();return core.spiking_language_loop.w_projector.detach().clone()
 try:
    loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
    if original is not None:
        assert original['seed']==seed and original['chart_sha']==chart.map_sha and [s['id'] for s in original['sources']]==names and [s['answer'] for s in original['sources']]==answers
    with scoped(C,'compute_clause_attractor_poles',pw):
      A=teach(0);B=teach(1);set_projector(core,A);fitB=read(core,fits[:4],fit=True);result['fit']['B_prior']=fitB
      if original is not None:assert same_rows(fitB,original['stages'][1]['fit_prior']);result['replay']['B_prior_fit_rows_exact']=True
      oldids={f['id'] for f in fits[:2]};X=np.stack([arr(r['x']) for r in fitB['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']]);newrows=[]
      assert all(r['completed_correct'] for r in fitB['report']['rows'] if r['case_id'] in oldids)
      for f in fits[2:4]:
        row=next(r for r in fitB['rows'] if r['id']==f['id'] and r['position']==0 and r['event'] and r['native_eventful']);newrows.append(dict(id=f['id'],x=row['x'],target=core.encode_text(f['answer'])[0],earned_eos=False))
      D_B,bi=prior_candidate(A,B,X,newrows);assert D_B is not None;result['B_admission']=bi;set_projector(core,D_B);fitDB=read(core,fits[:4],fit=True);result['fit']['B_committed']=fitDB
      assert all(r['completed_correct'] for r in fitDB['report']['rows'])
      if original is not None:
        assert same_rows(fitDB,original['stages'][1]['fit_candidate']) and data_sha256(D_B)==original['stages'][1]['seal']['candidate_sha'];result['replay']['B_committed_FIT_rows_and_projector_exact']=True
      result['B_projector_sha']=data_sha256(D_B);save();del A,B
      Cstock=teach(2);rest_sha=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));result['C_stock_projector_sha']=data_sha256(Cstock);result['C_stock_cap']=norm(Cstock,D_B);result['C_stock_owner_sha']=rest_sha
      torch.save(dict(B=D_B,Cstock=Cstock,B_sha=data_sha256(D_B),Cstock_sha=data_sha256(Cstock),cap=result['C_stock_cap'],token_ids=list(loop.token_ids)),outpath.with_suffix('.BC_local.pt'))
      set_projector(core,D_B);fitC=read(core,fits[:6],fit=True);result['fit']['C_prior']=fitC
      if original is not None:assert same_rows(fitC,original['stages'][2]['fit_prior']);result['replay']['C_prior_FIT_rows_exact']=True
      # Source receipt HKB known registry, exact current typed key, not unseen source.
      manifest=[]
      for f in fits[:6]:
        name=f['id'].rsplit('-fit',1)[0];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));token=core.encode_text(f['answer']);assert len(token)==1
        manifest.append(Expected(name,f['id'],q.packet.source_pin,token[0],f['phase'] in ('A','B')))
      hist=row_records(fitDB,'historical:B',manifest,core);cur=row_records(fitC,'current:prior',manifest,core);result['manifest']=[dataclasses.asdict(e) for e in manifest];panel=prepare(manifest,hist,cur,eos_id=50256,width=loop.w_projector.shape[0]);result['panel']=panel_info(panel);save()
      if panel.status=='refused':result['status']='observation_refused';set_projector(core,Cstock);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==rest_sha;save();return
      _,control=materialize(D_B,Cstock,panel,exact=True);result['exact_historical_control']=control;save()
      D=None;fitD=None;seal_panel=None;info=None
      for rnd in range(MAX_REPAIR_ROUNDS):
        D,info=materialize(D_B,Cstock,panel);result['solves'].append(dict(round=rnd,panel=panel_info(panel),**info));save();print(seed,'repair',rnd,info['status'],info.get('actual_norm'),info.get('exact_cap'),flush=True)
        if D is None:break
        set_projector(core,D);fitD=read(core,fits[:6],fit=True);result['fit'][f'C_repair{rnd}']=fitD;save();print(seed,'FIT',rnd,[(r['case_id'],r['observed_output'],r['completed_correct']) for r in fitD['report']['rows']],flush=True)
        # All actual current complete correct; verify newly earned terminal
        # margins on same sealed candidate. If first/EOS rows not yet in panel,
        # add actual FIT read observations and jointly re-solve from D_B.
        observed2=row_records(fitD,f'current:repair{rnd}',manifest,core);newcur=cur+observed2;p2=prepare(manifest,hist,newcur,eos_id=50256,width=loop.w_projector.shape[0])
        if p2.status=='refused':result['post_fit_refusal']=panel_info(p2);D=None;break
        complete=all(r['completed_correct'] for r in fitD['report']['rows']);margins=[]
        for r in p2.rows:
          scores=torch.from_numpy(r.array().astype('f4'))@D;other=scores.clone();other[r.expected_target]=-torch.inf;margins.append(float(scores[r.expected_target]-other.max()))
        result['solves'][-1]['observed_joint_margins']=margins;result['solves'][-1]['post_candidate_panel']=panel_info(p2);save()
        if complete and p2.status=='joint_current_rows_available' and min(margins)>=MARGIN-1e-6:seal_panel=p2;break
        cur=newcur;panel=p2;D=None
      if D is None or seal_panel is None:
        result['status']='fit_or_budget_refused';set_projector(core,Cstock);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==rest_sha;save();return
      cols=list(info['columns']);S,si=sham(D_B,D,cols,seal_panel,seed+4721);result['sham']=si;result['seal']=dict(fit_only=True,held_candidates_not_tuned=True,candidate_sha=data_sha256(D),sham_sha=None if S is None else data_sha256(S),exact_cap=result['C_stock_cap'],represented_norm=norm(D,D_B));save();torch.save(dict(columns=cols,candidate_columns=D[:,cols].clone(),base_sha=data_sha256(D_B),candidate_sha=data_sha256(D)),outpath.with_suffix('.D_sparse_local.pt'))
      # Only now observe held wording, for prior/stock/candidate/sham controls.
      for name,proj in [('prior_B',D_B),('stock_C',Cstock),('margin_repair',D)]+([('matched_sham',S)] if S is not None else []):
        set_projector(core,proj);result['arms'][name]=read(core,held[:6]);save();print(seed,name,[(r['observed_output'],r['completed_correct']) for r in result['arms'][name]['report']['rows']],flush=True)
      set_projector(core,Cstock);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==rest_sha;result['status']='complete';save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--original',type=Path);a=p.parse_args();orig=json.loads(a.original.read_text()) if a.original else None;run(a.seed,a.assets,a.out,orig)
