import copy,itertools,json,unittest
from pathlib import Path
from types import SimpleNamespace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from .screen import check_stock,seal_selection
from .run import prior_exact,old_current_exact
LOCK=json.loads(Path(__file__).with_name('panel_lock.json').read_text())

def synthetic_rows(mask):
 c=dict(owner_sha='a'*64,root_sha=LOCK['archive_current_root_sha']);rr=[]
 for i,(cand,ok) in enumerate(zip(LOCK['candidates'],mask)):
  sc=dict(owner_sha=c['owner_sha'],root_sha=c['root_sha'],action_sha=cand['action_sha'],tick=LOCK['tick']);u=100*i
  r=stamp(dict(candidate_id=cand['id'],signature_sha=cand['signature_sha'],**sc,admitted_to_exact_active_preview=ok,local_cost_units=u,status='conditional_available_only' if ok else 'actual_local_or_shared_cap_refusal'))
  p=stamp(dict(status='qualified' if ok else 'refused',scope=sc,source_pin=LOCK['source_pin'],h_sha=LOCK['h_sha'],cost_tonic=u if ok else 0,cost_branch=[cand['current_mass_units'],2**22],coordinates=LOCK['requested_coordinates'] if ok else 0,facets=len(LOCK['requested']) if ok else 0))
  rr.append(dict(id=cand['id'],screen=r,proof=p))
 return c,rr
class TestScreen(unittest.TestCase):
 def test_locked_first_region(self):
  self.assertEqual((LOCK['seed'],LOCK['tick'],LOCK['prefix_coordinates'],LOCK['requested_coordinates']),(28513,31,4,7));self.assertEqual(len({x['signature_sha'] for x in LOCK['candidates']}),3);self.assertEqual([x['subset'] for x in LOCK['candidates']],[[2],[2,3],[2,3]])
 def test_selection_exhaustive(self):
  for mask in itertools.product((False,True),repeat=3):
   c,rows=synthetic_rows(mask)
   eligible=[s for s,q in zip(LOCK['candidates'],mask) if q];want=min(eligible,key=lambda z:(z['current_mass_units'],z['signature_sha']))['id'] if eligible else None
   for order in itertools.permutations(rows):
    p=seal_selection(LOCK,c,list(order));self.assertEqual(p['selected'],want);self.assertFalse(p['physical_authority']);self.assertTrue(p['actual_commit_required'])
 def test_partial_or_duplicate_refuse(self):
  c,r=synthetic_rows([True]*3)
  for rr in (r[:2],[r[0],r[0],r[2]]):
   with self.assertRaises(ValueError):seal_selection(LOCK,c,rr)
 def test_cross_action_and_owner_even_resealed(self):
  c,r=synthetic_rows([True]*3)
  for field,val in [('action_sha',r[1]['screen']['action_sha']),('owner_sha','b'*64),('root_sha','c'*64)]:
   q=copy.deepcopy(r);v={k:x for k,x in q[0]['screen'].items() if k!='sha'};v[field]=val;q[0]['screen']=stamp(v)
   with self.assertRaises(ValueError):seal_selection(LOCK,c,q)
 def test_factual_counts_or_nominal_tamper(self):
  c,r=synthetic_rows([True]*3)
  for field,val in [('coordinates',6),('facets',1),('cost_tonic',22),('cost_branch',[1,1]),('h_sha','f'*64)]:
   q=copy.deepcopy(r);v={k:x for k,x in q[0]['proof'].items() if k!='sha'};v[field]=val;q[0]['proof']=stamp(v)
   with self.assertRaises(ValueError):seal_selection(LOCK,c,q)
 def test_branch_gain_inverse_without_events(self):
  u=np.array([.125,0,.25],dtype='f4');p=SimpleNamespace(electrodes=[(0,2),(),(),()],gains=[(.5,.75),(),(),()],batches=[[SimpleNamespace(mass=(3,8))],[],[],[]],branch_tol=2e-5);st=SimpleNamespace(cursor=(0,0,0,0));raw=dict(receipt=dict(decision=dict(subset=[0]),deliveries=[dict(status='exact',mass=[3,8],realized=pack(u)),None,None,None]),measured_branch=[[.0625,.1875],None,None,None],actual_tonic_units=0)
  out=check_stock(raw,p,st,[0]);self.assertTrue(out['all_exact']);self.assertFalse(out['physical_authority'])
  for bad in ([.0625,.2],None):
   q=copy.deepcopy(raw);q['measured_branch'][0]=bad;self.assertFalse(check_stock(q,p,st,[0])['all_exact'])
  q=copy.deepcopy(raw);q['receipt']['deliveries'][1]=dict(mass=[1,8]);
  with self.assertRaises(ValueError):check_stock(q,p,st,[0])
 def test_old_archive_projection_detects_changed_tensor(self):
  local=dict(tick=[31,31],stock_tonic={'sha':'a'},native_s={'sha':'b'},native_v_s_pre_reset={'sha':'c'},native_theta_eff={'sha':'d'});old=dict(receipt={'frame':'exact'},branch_rows=[{'raw_input':'a'},None,None,None],local_rows=[local,None,None,None],measured_branch=[None]*4)
  new=copy.deepcopy(old);new['branch_rows'][0]['tree_sha']='new-observed-pin';new['local_rows'][0]['actual_tonic']=new['local_rows'][0]['stock_tonic'];new['actual_tonic_units']=0;new['resource']={'new':'actual only'}
  self.assertTrue(old_current_exact(new,old));new['local_rows'][0]['native_s']={'sha':'x'}
  with self.assertRaises(ValueError):old_current_exact(new,old)
if __name__=='__main__':unittest.main()
