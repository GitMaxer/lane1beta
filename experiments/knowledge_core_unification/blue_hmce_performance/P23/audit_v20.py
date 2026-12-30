#!/usr/bin/env python3
"""Independent detached V20 scope fixture with actual pinned G11 Gate.source_event.
No native owner, no teacher/token answer read by chart. Review snapshots only.
"""
from __future__ import annotations
import argparse,contextlib,copy,hashlib,importlib.util,json,math,os,sys,threading,types
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent/'blue_hmce_engineering'))
import source_chart_v20 as c
import run_source_chart_v20 as rv

def use_reviewed():
 global c,rv
 def load(name,file):
  spec=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
 c=load('source_chart_v20','reviewed_chart.py');rv=load('run_source_chart_v20','reviewed_runner.py')

def require(v,m):
 if not v:raise RuntimeError(m)
def cap_tensor(q):return dict(dtype=str(q.numpy().dtype),shape=list(q.shape),sha256=hashlib.sha256(q.contiguous().numpy().tobytes()).hexdigest())
def source_event(s,training):return dict(stage='hmce_begin',source=s.source_id,raw_sha=s.digest,split=s.split,train=training,prompt_ids=[1,2])
def fixture(rh,sh,ph,mode):
 S,A,_=ph.inventory();sr={s.source_id:s for s in S};g11=rh.g11;Gate=g11.Gate;g=object.__new__(Gate);ro=types.SimpleNamespace(w_ca3_attractors=[]);g.core=types.SimpleNamespace(dendritic_plateau_readout=ro);g.ro=ro;g.sources=sr;g.mode='keyed';g.key_fn=sh.source_key;g.rows=[];g.thread=(os.getpid(),threading.get_ident());g.active=None;g.batch=None;g.train_sources=[]
 # Actual Gate.check and Gate.source_event methods, simulated original source_scope
 # and cap only. Real native writer/physical/teacher not invoked.
 @contextlib.contextmanager
 def oldscope(*a,**kw):yield
 fake=types.SimpleNamespace(source_scope=oldscope,qualified_cleanup=lambda *a,**kw:None,rn=types.SimpleNamespace(cap=types.SimpleNamespace(tensor=cap_tensor)));fr=types.SimpleNamespace(g11=fake,ARMS=rh.ARMS);rec=[];generator=torch.Generator().manual_seed(12311);training_q=[]
 with rv.scoped(fr,sh,ph)as charts:
  for wave in (1,2,3):
   sch=ph.schedule(A,wave);g.batch=tuple(x['key']for x in sch);g.train_sources=[]
   with fake.source_scope(g.core,g,S,mode,rec.append,True):
    for i,x in enumerate(sch,1):
     s=sr[x['key']];g.source_event(source_event(s,True));require(g.train_sources[-1]is g.active and len(g.train_sources)==i,'actual Gate source ordinal identity')
     q=torch.randn(64,generator=generator);training_q.append(q.clone());p=fake.qualified_cleanup(g,q,mode,rec.append);q2=torch.randn(64,generator=generator);p2=fake.qualified_cleanup(g,q2,mode,rec.append)
     require(abs(float(p.double().norm()/q.double().norm())-1)<2e-6 and abs(float(p2.double().norm()/q2.double().norm())-1)<2e-6,'represented fixture norm');g.source_event(dict(stage='hmce_selected',source=s.source_id))
  chart=charts[mode];before=chart.digest();train_summary=chart.summary();g.batch=None;g.train_sources=[]
  for s in S:
   if s.split=='train':continue
   with fake.source_scope(g.core,g,S,mode,rec.append,False):
    g.source_event(source_event(s,False));q=torch.randn(64,generator=generator);z=fake.qualified_cleanup(g,q,mode,rec.append);g.source_event(dict(stage='hmce_selected',source=s.source_id));require(chart.digest()==before,'held/unknown chart immutable')
    if s.split=='negative':require(z is q and rec[-1]['status']=='unknown_no_chart','unknown exact raw no chart')
  require(train_summary['observed']==72 and train_summary['counts']==[[9,9]]*4,'exact balanced observed counts');train=[r for r in rec if r['training_scope']];require(len(train)==144 and sum(r['chart_observation']for r in train)==72,'one actual first q per each simulated Gate prep despite second cleanup');require(all(x['chart_observation']==(i%2==0)for i,x in enumerate(train)),'first cleanup only');require(all(x['state_before']==x['state_after']for x in train if not x['chart_observation']),'later cleanup chart unchanged');return dict(summary=train_summary,train_q_sha=hashlib.sha256(torch.stack(training_q).numpy().tobytes()).hexdigest(),held_or_unknown=len(rec)-len(train),angle_max_error=max(abs(x['angle']-c.ANGLE)for x in rec if x['status']=='transported'),assigned_counts=train_summary['counts'],read_state_exact=chart.digest()==before,observed_first_72=True)

def terminal_counterexample():
 charts={m:c.Chart(('Alice','Daniel','James','Sophie'),m)for m in c.MODES};arms={}
 for a in rv.ARMS:
  z=2 if a=='factorized_adaptive'else 1;arms[a]=dict(total_W_path=1.,summary={s:dict(post_exact=2*z,both_acquired=z)for s in ('pair_only','grammar_only','both')})
 row=dict(arms=arms,same_owner='false',status='COMPLETE');
 try:out=rv.evaluate_terminal(row,charts)
 except RuntimeError as err:return dict(malformed_refused=True,error=str(err))
 return dict(malformed_same_owner=row['same_owner'],all_charts_untrained=all(x['observed']==0 for x in out['chart_summaries'].values()),descriptive_strict_gain=out['adaptive_strict_gain'],release_permitted=out['release_permitted'])

def detached_edges(rh,sh,ph):
 S,_,_=ph.inventory();train=[x for x in S if x.split=='train'];known=c.source_chart_keys(S,sh.source_key);
 try:duplicate=c.source_chart_keys(S+(train[0],),sh.source_key)==known
 except RuntimeError:duplicate=False
 chart=c.Chart(known,'factorized_fixed');key=sh.source_key(train[0]);q=torch.randn(64,generator=torch.Generator().manual_seed(13));before=chart.digest();# Deliberate simulated post-observe tangent fault; no native run.
 chart.direction=lambda k:c.unit(q.numpy())
 try:chart.transport(q,key,training=True);raise AssertionError('degenerate fixture expected')
 except RuntimeError as err:atomic=dict(error=str(err),state_changed=before!=chart.digest(),observed=chart.summary()['observed'])
 chart=c.Chart(known,'factorized_adaptive');before=chart.digest();basis=chart._basis.copy();basis[0,0]+=1.;chart._basis=basis;basis_undetected=chart.digest()==before
 return dict(duplicate_train_roster_accepted=duplicate,deliberate_degenerate_transport_refusal=atomic,basis_mutation_undetected=basis_undetected,terminal=terminal_counterexample())

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--donor',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--reviewed',action='store_true');a=p.parse_args();
 if a.reviewed:use_reviewed()
 torch.set_num_threads(1);rh,sh,ph=rv.imports(a.donor);ret={m:fixture(rh,sh,ph,m)for m in c.MODES};require(len({x['train_q_sha']for x in ret.values()})==1,'detached fixture exact common input stream');require(ret['factorized_fixed']['summary']['adapted_role_sha']==ret['factorized_adaptive']['summary']['adapted_role_sha'],'fixed/adaptive same statistic state under explicitly same detached input stream');result=dict(scope='detached actual Gate source_event + simulated cleanup; no native owner, no efficacy',fixture=ret,edges=detached_edges(rh,sh,ph));a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result['edges'],indent=2))
