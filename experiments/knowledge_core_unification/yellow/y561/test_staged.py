"""Small detached staged native-contract controls, no native ticks."""
import copy,itertools,random,unittest
import numpy as np
from experiments.knowledge_core_unification.yellow.y561.staged import *
from fractions import Fraction as F

def sc(action='c'*64):return Scope('a'*64,'b'*64,action,17,4,'synthetic')
def current(scope,z,cost=2,*,input='d'*64,pool='e'*64,stock=False,unsafe=False):
 g=np.full(CELLS,-1.,dtype='f8');k=np.ones(CELLS);e=np.zeros(CELLS,bool);e[0]=True;g[0]=.01 if stock else GUARD-(cost-.5)/Q
 ch=dict(tick=scope.tick,phase='awake',atp=[.1 if unsafe and j==z else .8 for j in range(4)],ado=[.1]*4,global_ado=.1)
 return pre_receipt(scope,z,input,pool,ch,g,k,e,e&(g>0))
def probe(p,positive=True):return stock_receipt(p,np.full(CELLS,BASE,dtype='f4'),unpack(p['stock']),unpack(p['gap']),positive_branch_witness=positive)
def prep(costs=(2,2),budget=4,**kw):
 s=sc();r=[None]*4
 for z,c in zip((1,3),costs):r[z]=probe(current(s,z,c,**kw))
 return s,prepare(s,r,(1,3),[LocalLimits()]*4,SharedLimits(budget,12,0))
def actu(p,a,wrong_mask=False,non_dyadic=False):
 z=a['zone'];pre=p['rows'][z]['pre'];u=unpack(a['tonic']).copy()
 if non_dyadic:u[0]+=np.float32(.0001)
 g=unpack(pre['gap'])+unpack(pre['slope'])*(u.astype('f8')-BASE);s=unpack(pre['eligible'])&(g>0)
 if wrong_mask:s[0]=False
 return after_apply(p,a,u,s,g)

class Test(unittest.TestCase):
 def test_full_four_zone_top2(self):
  s,p=prep();self.assertEqual(p['joint']['selected'],[1,3]);self.assertEqual(p['joint']['selected_units'],4)
  a=[None]*4
  for z in (1,3):
   q=before_apply(p,s,z,p['rows'][z]['pre']);self.assertEqual(q['status'],'conditional_tonic_for_current_native_preview');a[z]=actu(p,q)
  g=actual_local_group(p,a);self.assertTrue(g['verified']);self.assertEqual(g['actual_units'],4);self.assertFalse(g['physical_authority'])
 def test_partial_refuses_entire_action(self):
  s,p=prep(costs=(3,2),budget=3);self.assertEqual(p['joint']['selected'],[3]);self.assertEqual(p['status'],'partial_or_missing_refusal')
  a=before_apply(p,s,3,p['rows'][3]['pre']);self.assertIsNone(a['tonic']);self.assertEqual(a['status'],'refused_stage_scope')
 def test_peer_induced_comparator_drift(self):
  s,p=prep();a=before_apply(p,s,1,p['rows'][1]['pre']);good=actu(p,a)
  changed=current(s,3,cost=3);no=before_apply(p,s,3,changed);self.assertEqual(no['status'],'changed_current_comparator_or_input');self.assertIsNone(no['tonic'])
  r=actual_local_group(p,[None,good,None,None]);self.assertFalse(r['verified']);self.assertIsNone(r['actual_units']);self.assertEqual(r['known_units'],2)
 def test_input_pool_and_chem_drift(self):
  s,p=prep()
  for q in (current(s,3,input='f'*64),current(s,3,pool='f'*64),current(s,3,unsafe=True)):
   self.assertEqual(before_apply(p,s,3,q)['status'],'changed_current_comparator_or_input')
 def test_no_positive_delivery_no_observation(self):
  s=sc();rows=[None,probe(current(s,1),positive=False),None,probe(current(s,3))]
  p=prepare(s,rows,(1,3),[LocalLimits()]*4,SharedLimits(4,8,0));self.assertIsNone(p['observations'][1]);self.assertEqual(p['status'],'partial_or_missing_refusal')
 def test_cross_action_missing_no_join(self):
  s,p=prep();x=sc('f'*64);self.assertIsNone(before_apply(p,x,1,current(x,1))['tonic'])
  rows=list(p['rows']);rows[3]=probe(current(x,3))
  with self.assertRaises(ValueError):prepare(s,rows,(1,3),[LocalLimits()]*4,SharedLimits(4,8,0))
 def test_stock_existing_zero(self):
  s=sc();r=[None,probe(current(s,1,stock=True)),None,probe(current(s,3,stock=True))];p=prepare(s,r,(1,3),[LocalLimits()]*4,SharedLimits(0,8,8));self.assertEqual(p['joint']['selected_units'],0)
  rr=[None]*4
  for z in (1,3):rr[z]=actu(p,before_apply(p,s,z,p['rows'][z]['pre']))
  self.assertTrue(actual_local_group(p,rr)['verified'])
 def test_actual_mismatch_charge_and_refusal(self):
  s,p=prep();a=before_apply(p,s,1,p['rows'][1]['pre']);bad=actu(p,a,wrong_mask=True);self.assertEqual(bad['actual_units'],2);self.assertEqual(bad['status'],'actual_local_refusal')
  b=actu(p,before_apply(p,s,3,p['rows'][3]['pre']));r=actual_local_group(p,[None,bad,None,b]);self.assertEqual(r['actual_units'],4);self.assertFalse(r['verified'])
 def test_non_dyadic_actuation(self):
  s,p=prep();a=before_apply(p,s,1,p['rows'][1]['pre']);bad=actu(p,a,non_dyadic=True);self.assertIsNone(bad['actual_units']);self.assertFalse(bad['safe'])
  b=actu(p,before_apply(p,s,3,p['rows'][3]['pre']));r=actual_local_group(p,[None,bad,None,b]);self.assertIsNone(r['actual_units']);self.assertEqual(r['known_units'],2);self.assertFalse(r['verified'])
 def test_tamper_prepared(self):
  s,p=prep();p['joint']['selected']=[1];p['sha']=digest({k:v for k,v in p.items() if k!='sha'})
  with self.assertRaises(ValueError):verify_prepared(p)
 def test_lazy_n4_exhaustive(self):
  rng=random.Random(561);subsets=[ss for k in (1,2) for ss in itertools.combinations(range(4),k)]
  for i in range(100):
   specs=[dict(subset=ss,mass=(rng.randrange(1,7),8)) for ss in subsets];rows={x['subset']:dict(subset=x['subset'],status=rng.choice(['qualified','refused']),cost_branch=x['mass'],cost_tonic=rng.randrange(0,10)) for x in specs}
   good=[r for r in rows.values() if r['status']=='qualified'];expected=min(good,key=lambda r:(-len(r['subset']),F(*r['cost_branch']),r['cost_tonic'],r['subset'])) if good else None
   winner,proof=exact_lazy(specs,lambda x:rows[x['subset']]);self.assertEqual(winner,expected);self.assertEqual(len(proof['tested'])+len(proof['skipped']),len(specs))

if __name__=='__main__':unittest.main()
