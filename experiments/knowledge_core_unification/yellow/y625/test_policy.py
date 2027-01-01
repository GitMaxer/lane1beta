import unittest,json,copy,os
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest
from .policy import numeric_trigger,typed_nomination,compare,PHASES
ARCHIVE_DIR=Path(os.environ.get("Y625_ARCHIVE_DIR",str(Path(__file__).resolve().parents[5]/"zap_four_zone_raw"/"y611")))
CAL_DIR=Path(os.environ.get("Y625_CAL_ARCHIVE",str(ARCHIVE_DIR.parent/"y591")))
CAL_LOCK=Path(__file__).resolve().parents[1]/"y597"/"cal_lock.json"
class Test(unittest.TestCase):
 def test_exact_zero_numeric_only(self):
  nom=dict(selected=dict(zone=1));d=dict(status='numeric_refusal',mass=[0,1],realized=pack(np.zeros(4,'f4')));stock=dict(raw=dict(receipt=dict(deliveries=[None,d,None,None],qualified=[False]*4),actual_tonic_units=0));stage=dict(status='stock_branch_inverse_refusal',admitted_to_exact_preview=False);self.assertTrue(numeric_trigger(nom,stock,stage))
  for key,val in [('status','exact'),('mass',[1,4]),('realized',pack(np.ones(4,'f4')))]:
   x=copy.deepcopy(stock);x['raw']['receipt']['deliveries'][1][key]=val;self.assertFalse(numeric_trigger(nom,x,stage))
  x=copy.deepcopy(stock);x['raw']['receipt']['deliveries'][2]=dict(mass=[1,4]);self.assertFalse(numeric_trigger(nom,x,stage))
  x=copy.deepcopy(stock);x['raw']['actual_tonic_units']=1;self.assertFalse(numeric_trigger(nom,x,stage));self.assertFalse(numeric_trigger(nom,stock,dict(stage,status='conditional_local_or_cumulative_cap_refusal')))
 def test_no_other_nominee_or_nominal_budget_growth(self):
  cur=dict(owner_sha='A',root_sha='R');nom=dict(sha='N',owner_sha='A',root_sha='R',tick=3,selected=dict(zone=1,current_mass_units=11,full_mass_units=30));bundle=dict(typed=dict(sha='T',scope=dict(zone=1,owner_sha='A',root_sha='R',tick=3),old_current_units=11,new_current_units=10,old_full_pending_units=30,new_full_pending_units=29),proof=dict(sha='P'));p=typed_nomination(nom,bundle,cur);self.assertEqual(p['selected'],dict(zone=1,current_mass_units=10));self.assertFalse(p['physical_authority'])
  for k,v in [('zone',2),('root_sha','stale'),('tick',4)]:
   b=copy.deepcopy(bundle);b['typed']['scope'][k]=v
   with self.assertRaises(ValueError):typed_nomination(nom,b,cur)
  for k,v in [('new_current_units',12),('new_full_pending_units',31),('old_full_pending_units',31)]:
   b=copy.deepcopy(bundle);b['typed'][k]=v
   with self.assertRaises(ValueError):typed_nomination(nom,b,cur)
 def test_strict_whole_route_bar_and_noop_causal_invariant(self):
  def arm(status='qualified_complete_field',n=5,mass=(1,2),tonic=10,tcommit=0):return dict(status=status,counts={k:n if k=='committed' else 0 for k in PHASES},numeric_refusals=1,typed_nominal=tcommit,typed_commits=tcommit,final_ledger=dict(spent=mass),actual_tonic_spent=tonic,records=[dict(actual={'a':1},model_update={'m':1},post_ledger={'l':1})])
  a=arm();b=arm();self.assertFalse(compare(a,b)['strict_full_route_benefit']);self.assertTrue(compare(a,b)['no_typed_commit_exact_actual_route'])
  b['records'][0]['actual']['a']=2
  with self.assertRaises(ValueError):compare(a,b)
  self.assertTrue(compare(a,arm(n=4,mass=(1,3),tonic=9,tcommit=1))['strict_full_route_benefit']);self.assertFalse(compare(a,arm(n=4,mass=(2,3),tonic=9,tcommit=1))['strict_full_route_benefit']);self.assertFalse(compare(a,arm(n=4,mass=(1,3),tonic=11,tcommit=1))['strict_full_route_benefit']);self.assertFalse(compare(a,arm(n=5,mass=(1,3),tonic=9,tcommit=1))['strict_full_route_benefit']);self.assertTrue(compare(arm(status='global_absolute_horizon_refusal'),arm(n=4,tcommit=1))['strict_full_route_benefit']);r=compare(a,arm(status='global_absolute_horizon_refusal',tcommit=1));self.assertTrue(r['completion_regression']);self.assertNotIn('actual_branch_saving_units',r)
 def test_archive_actual_trigger_inventory_without_execution(self):
  root=ARCHIVE_DIR;ps=[root/f'{s}.json' for s in (28671,28673,28677)]
  if not all(p.exists() for p in ps):self.skipTest('raw archive local only')
  n=0;attempts=0
  for path in ps:
   a=json.loads(path.read_text())
   for arm in a['arms'].values():
    for r in arm['records']:
     if 'stock_probe' not in r:continue
     attempts+=1;n+=int(numeric_trigger(r['nomination'],r['stock_probe'],r['conditional_stage']))
  self.assertEqual((attempts,n),(29,5))

class DryReplay(unittest.TestCase):
 def test_no_numeric_route_ordinary_actual_archive_replay_fixture(self):
  from pathlib import Path
  from types import SimpleNamespace
  from unittest.mock import patch
  from dataclasses import asdict
  from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
  from experiments.knowledge_core_unification.hkb.superposition import Memory
  from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
  from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
  from experiments.knowledge_core_unification.yellow.y558.run import safety
  from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
  from experiments.knowledge_core_unification.yellow.y556.map import choose
  from experiments.knowledge_core_unification.yellow.y557.plan import build,start
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin
  from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
  from experiments.knowledge_core_unification.yellow.y611.prior import ModelTape
  from . import run as rr
  path=ARCHIVE_DIR/'28673.json'
  if not path.exists():self.skipTest('raw archive local only')
  a=json.loads(path.read_text());w=world(a['seed']+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=a['seed']);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source'],'patient'));tt=tuple(tree(t) for t in a['trees']);g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(a['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,a['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick)
  rl=json.loads(CAL_LOCK.read_text());_,rw,rb,ew,_=calibrate(CAL_DIR,rl);tape=ModelTape(rw,rb,ew,a['initial_clock'][0]);h0=q.validate(m).payload
  for raw in path.with_suffix('.history.jsonl').read_text().splitlines():
   h=json.loads(raw);pred=tape.prepare_history(h['pre']);self.assertTrue(eq(pred,h['history_pre']));tape.commit_history(pred,h['frame'])
  archived=a['arms']['event_marginal'];rows=archived['records'];arms=[];core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(dendrite=t) for t in tt]),spiking_language_loop=None)
  for mode in ('original_event','event_typed_rescue'):
   idx=[0];arm=dict(mode=mode,counts={k:0 for k in PHASES})
   def cur(*args):return rows[idx[0]]['current'] if idx[0]<len(rows) else archived['final_scope']
   def preview(*args,**kwargs):
    phase=args[9];arm['counts'][phase]+=1;return rows[idx[0]][phase]
   def actual(*args,**kwargs):
    raw=rows[idx[0]]['actual'];arm['counts']['committed']+=1;idx[0]+=1;return None,raw
   # Explicit archived-only fixture: neither arm here executes live native
   # or constitutes a new independent physical comparison. Tests common
   # control path/replay data and exact unchanged original route semantics.
   with patch.object(rr,'scope_state',cur),patch.object(rr,'chemistry',lambda *a:cur()['resource']),patch.object(rr,'learned',lambda *a:archived['final_scope']['weight']),patch.object(rr,'rollback_preview',preview),patch.object(rr,'execute_current',actual),patch.object(rr,'require_quiescent_prediction_credit',lambda *a:None),patch.object(rr,'prepare_typed',side_effect=AssertionError('no numeric trigger means never prepare typed')):
    rr.run_arm(core,q,m,h0,l,p,s,cc,mp,tt,a['trees'],None,a['shared_scope'],tape,mode,arm,lambda:None,lambda *a:None)
   self.assertEqual(idx[0],len(rows));self.assertTrue(eq(arm['final_ledger'],archived['final_ledger']));self.assertEqual(arm['typed_attempts'],0);self.assertEqual(arm['numeric_refusals'],0);self.assertEqual(arm['status'],'qualified_complete_field');arms.append(arm)
  self.assertTrue(compare(*arms)['no_typed_commit_exact_actual_route'])

 def test_explicit_synthetic_typed_terminal_control_path(self):
  # Prior archived actual original rows are reused *read-only*. The new
  # typed event/readback below is explicitly fabricated arithmetic fixture
  # for control-flow/custody only, never actual native qualification.
  from pathlib import Path
  from types import SimpleNamespace
  from unittest.mock import patch
  from dataclasses import asdict
  from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
  from experiments.knowledge_core_unification.hkb.superposition import Memory
  from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
  from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
  from experiments.knowledge_core_unification.yellow.y558.run import safety
  from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
  from experiments.knowledge_core_unification.yellow.y556.map import choose
  from experiments.knowledge_core_unification.yellow.y557.plan import build,start,transition
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin
  from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
  from experiments.knowledge_core_unification.yellow.y611.prior import ModelTape
  from experiments.knowledge_core_unification.yellow.y485.online import deliver,unpack
  from experiments.knowledge_core_unification.yellow.y440.exact import allocate
  from experiments.knowledge_core_unification.yellow.y561.staged import Scope
  from . import run as rr
  path=ARCHIVE_DIR/'28671.json'
  if not path.exists():self.skipTest('raw archive local only')
  a=json.loads(path.read_text());w=world(a['seed']+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=a['seed']);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source'],'patient'));tt=tuple(tree(t) for t in a['trees']);g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(a['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,a['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick)
  rl=json.loads(CAL_LOCK.read_text());_,rw,rb,ew,_=calibrate(CAL_DIR,rl);tape=ModelTape(rw,rb,ew,a['initial_clock'][0]);h0=q.validate(m).payload
  for raw in path.with_suffix('.history.jsonl').read_text().splitlines():
   h=json.loads(raw);pred=tape.prepare_history(h['pre']);tape.commit_history(pred,h['frame'])
  archived=a['arms']['event_marginal'];rows=archived['records'];core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(dendrite=t) for t in tt]),spiking_language_loop=None);idx=[0];arm=dict(mode='event_typed_rescue',counts={k:0 for k in PHASES});fixture={};original_stock_stage=rr.stock_stage;original_qualify=rr.qualify
  def cur(*args):return rows[idx[0]]['current']
  def preview(*args,**kwargs):
   phase=args[9];arm['counts'][phase]+=1;return rows[idx[0]][phase]
  def actual(*args,**kwargs):
   raw=rows[idx[0]]['actual'];arm['counts']['committed']+=1;idx[0]+=1;return None,raw
  def typedpreview(core,q,m,p,s,cs,x,d,current,phase,counter,checkpoint,proof,prepared=None,probe=False):
   self.assertEqual(phase,'typed_stock_probe');z=proof['typed_scope']['zone'];base=unpack(rows[idx[0]]['stock_probe']['raw']['receipt']['deliveries'][z]['base']);de=deliver(d['targets'][z],base,adjust=allocate,radius=16);self.assertEqual(de['status'],'exact');f=copy.deepcopy(rows[idx[0]]['shadow']['raw']['receipt']['frame']);sp=unpack(f['spikes']).copy();source=unpack(f['source']).copy();sp[z,0,0]=1;source[0,0]=z;f.update(spikes=pack(sp),source=pack(source));rb=[None]*4;rb[z]=(unpack(de['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z])).tolist();dels=[None]*4;dels[z]=de;_,receipt=transition(p,s,d,dels,f,rb);br=[None]*4;br[z]=dict(typed_current_map_sha=proof['typed_map_sha'],typed_base_exact=True,raw_input=pack(base));sc=asdict(Scope(current['owner_sha'],current['root_sha'],d['sha'],d['tick'],4,'observed_current'));raw=dict(receipt=receipt,branch_rows=br,actual_tonic_units=0,resource=dict(scope=sc),synthetic_arithmetic_only=True);fixture['raw']=raw;counter[phase]+=1;return dict(scope=sc,raw=raw,sha=digest(raw),restored=dict(root_sha=current['root_sha'],rng=current['rng'],clock=current['clock'],resource_sha=current['resource']['sha'],same_life=True),physical_authority=False)
  def stage(n,stock,*a,**kw):
   if 'kind' in n and n['kind']=='same_original_numeric_refusal_typed_candidate_only':return dict(status='conditional_preview_only',admitted_to_exact_preview=True,local_minimum_units=0,prepared={})
   return original_stock_stage(n,stock,*a,**kw)
  def qual(n,stock,*a,**kw):
   if 'kind' in n and n['kind']=='same_original_numeric_refusal_typed_candidate_only':return stock,dict(qualified=True,status='actual_nominated_preview_qualified',execution_kind='stock',actual_preview_mass=stock['raw']['receipt']['deliveries'][n['selected']['zone']]['mass'],synthetic_only=True)
   return original_qualify(n,stock,*a,**kw)
  def typedactual(*args,**kwargs):
   arm['counts']['committed']+=1;idx[0]+=1;return None,fixture['raw']
  # Native simulator/comparator are mocked only for the explicit typed
  # fixture. Original numeric refusal and geometry are actual archived data.
  with patch.object(rr,'scope_state',cur),patch.object(rr,'chemistry',lambda *a:cur()['resource']),patch.object(rr,'learned',lambda *a:archived['final_scope']['weight']),patch.object(rr,'rollback_preview',preview),patch.object(rr,'execute_current',actual),patch.object(rr,'require_quiescent_prediction_credit',lambda *a:None),patch.object(rr,'typed_preview',typedpreview),patch.object(rr,'execute_typed',typedactual),patch.object(rr,'stock_stage',stage),patch.object(rr,'qualify',qual):
   rr.run_arm(core,q,m,h0,l,p,s,cc,mp,tt,a['trees'],None,a['shared_scope'],tape,'event_typed_rescue',arm,lambda:None,lambda *a:None)
  self.assertEqual(arm['typed_commits'],1);self.assertEqual(arm['numeric_refusals'],1);self.assertEqual(arm['status'],'qualified_complete_field');self.assertEqual(arm['observed'],arm['required']);self.assertEqual(arm['records'][-1]['post_state_kind'],'terminal_no_standard_state_advance');self.assertIsNone(arm['records'][-1]['post_state']);self.assertTrue(arm['records'][-1]['custody']['actual_old_prefix_bitwise']);self.assertTrue(fixture['raw']['synthetic_arithmetic_only'])
if __name__=='__main__':unittest.main()
