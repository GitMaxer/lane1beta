"""Archived owner risk and independently checked exact demand bound."""
import gzip,json,unittest,os,math
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from dataclasses import replace
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
try:
    from benchmark_u16_tight_reach_voi import (upper_cp,lower_cp,fit_table,scores,gate,GRANT,check_receipt,demand_signature)
    from benchmark_u16_voi import bind_hkb_read,read,Query
finally:
    _sys.path.pop(0)
from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
HERE=Path(__file__).parent
class Tight(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(HERE/'U16_TIGHT_REACH_VOI_RESULTS.json.gz','rt') as f:cls.d=json.load(f)
 def test_archived_first_divergence_and_bounds(self):
  seeds=set();n=unaffected=affected=new=0
  for rs in self.d['parts'].values():
   self.assertEqual(len(rs),64)
   for r in rs:
    self.assertNotIn(r['seed'],seeds);seeds.add(r['seed'])
    if not r['eligible']:continue
    self.assertFalse(r['bound_errors'])
    for a in r['actions']:
     f=a['features'];n+=1
     self.assertLessEqual(f['guaranteed'],a['gain']);self.assertLessEqual(a['gain'],f['upper']);self.assertLessEqual(f['upper'],f['reach'])
     self.assertEqual(a['unaffected']+a['affected'],3)
     unaffected+=a['unaffected'];affected+=a['affected'];new+=a['new_slots_affected']
     self.assertLessEqual(a['external']+a['post_work']+r['cheap_fee']+r['rich_fee']+r['bound_fee']+r['model_fee'],GRANT)
  self.assertEqual((len(seeds),n,unaffected,affected,new),(256,765,1530,765,852))
 def test_exact_cp_rounding_and_owner_denominators(self):
  x=upper_cp(30,0,F(1,200));self.assertGreaterEqual(float(x),1-.005**(1/30));self.assertLess(float(x)-(1-.005**(1/30)),1.1e-6)
  self.assertEqual(lower_cp(8,0,F(1,200)),0)
  t,tests=fit_table(self.d['parts']['fit']);self.assertEqual(tests,10);self.assertEqual(t,{tuple(k):v for k,v in self.d['learned_table']})
  # Every bucket denominator is distinct owner, not correlated action count.
  self.assertTrue(all(v['n']>=8 and all(0<=a['all_success']<=a['any_success']<=v['n'] for a in v['tails']) for v in t.values()))
 def test_real_diagnostic_switches_but_cal_veto(self):
  d=self.d;self.assertTrue(d['bound_ok'] and d['headroom_gate']);self.assertFalse(d['cal_pass'] or d['gate_pass'])
  tab={tuple(k):v for k,v in d['learned_table']}
  ok,z=gate(d['parts']['cal'],d['champion'],tab);self.assertFalse(ok);self.assertEqual(z,d['cal_diagnostic'])
  self.assertEqual(z['metrics']['switches'],4);self.assertEqual(z['risk']['switched_loss_owners'],0)
  self.assertEqual(z['comparisons'][d['champion']]['gain'],2);self.assertGreater(z['risk']['loss_upper'],.20)
 def test_actual_scope_first_difference_and_tampered_receipt_refused(self):
  path=os.environ.get('GOA_HKB_CORE_PATH')
  if not path:self.skipTest('authorized pinned actual HKB core required')
  h=load_core(path);b=bind_hkb_read(h.read);scope='C'
  ents={'s':'T','u':'T','m':'T','t':'T','day':'F','night':'F'}
  roles=tuple(h.Role(p,'T','T',True) for p in ('a','b','h'))+(h.Role('mode','T','F',True),)
  facts=(h.Fact('g1',scope,'s','mode','day','sg'),h.Fact('g2',scope,'u','mode','day','ug'),h.Fact('a2',scope,'u','a','m','ua'),h.Fact('b1',scope,'m','b','t','mb'))
  w=h.Map(ents,roles,facts);laws=(h.Law('daylaw',('a','b'),'h',guard=('mode','day')),h.Law('nightlaw',('b','a'),'h',guard=('mode','night')))
  s,p,c=read(b,w,laws,scope,Query('s','h'));u,p,c=read(b,w,laws,scope,Query('u','h'));stats=Counter()
  ss,sv,ok=check_receipt(w,scope,'s',laws,s,stats);self.assertTrue(ok)
  us,uv,ok=check_receipt(w,scope,'u',laws,u,stats);self.assertTrue(ok)
  self.assertIn(('s','a'),ss);self.assertNotIn(('s','a'),us)
  fake=replace(s,primary=replace(s.primary,verification=replace(s.primary.verification,required_slots=tuple(k for k in s.primary.verification.required_slots if k!=('s','a')))))
  self.assertFalse(check_receipt(w,scope,'s',laws,fake,stats)[2])
  nw=w.revise(add=(h.Fact('a1',scope,'s','a','m','sa'),))
  ns,vs,c=demand_signature(nw,scope,'s',laws);nu,vu,c=demand_signature(nw,scope,'u',laws)
  self.assertEqual((nu,vu),(us,uv));self.assertEqual(vs,('t',));self.assertEqual(sv,())
  self.assertIn(('m','b'),ns);self.assertNotIn(('m','b'),ss)
if __name__=='__main__':unittest.main()
