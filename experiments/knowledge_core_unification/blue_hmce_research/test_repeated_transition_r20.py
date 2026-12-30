"""Detached source packet and actual pinned native-method fixture; no Flat owner."""
import copy,json,unittest
from pathlib import Path
import numpy as np,torch
from repeated_transition_source_r20 import inventory
from repeated_transition_scope_r20 import ARMS,TransitionMotorScope,arm_plan,bytes64
from repeated_transition_evidence_r20 import pair_receipt,calibration_receipt
from ordered_transition_motor_r19 import PairEvidence,calibrate,geometry,sha,vec
from synthetic_transition_motor_r19 import fixture
from chronology_motor_factorial import native_motor
from source_qualified_dedup import source_keys
from source_qualified_dedup_v2 import G13cV2Scope,v2_source_receipt
from test_source_qualified_dedup import ActualMethodFixture,ledger
D=Path(__file__).parent;PACKET=json.loads((D/'R20_REPEATED_TRANSITION_SOURCE.json').read_text());ROWS=PACKET['rows']

class Fixture(ActualMethodFixture):
 def __init__(self,s,pair,bad=False):
  super().__init__(s);self.learning_enabled=False;self._evaluation_depth=1;keys=tuple(sha(k.encode())for k in source_keys(s));ix=(0,1)if keys==pair.keys else(1,0);r=self.dendritic_plateau_readout;ordered_rows=[pair.rows[i]for i in ix];v={pair.rows[i]:torch.from_numpy(np.frombuffer(pair.poles[i],dtype='<f4').copy())for i in (0,1)};r.w_ca3_attractors=torch.stack([v[0],v[1],torch.eye(64)[63]])
  if bad:r.w_ca3_attractors[ordered_rows[1]]=torch.eye(64)[55]
  def cleanup(q,q_sdr2048,recent_poles):
   i=int(q.argmax());j=ordered_rows[i]if i<2 else 2;z=r.w_ca3_attractors[j];r.last_top_pole_idx=j;return z,[(.9,z)]if i<2 else []
  r.clean_up_stimulus_in_ca3_attractor=cleanup;self.ledger=ledger(s);self.ledger.rows={ordered_rows[i]:{source_keys(s)[i]}for i in (0,1)}

def favorable():
 # Simulated positive observed transition vector fixture, actual R20 byte
 # sources only for native method authority plumbing. Not live native data.
 synthetic=fixture(6201,True);groups=(0,1,4,5,8,9);out=[]
 for i,g in enumerate(groups):
  views=[r for r in ROWS if r['group']==g];a,c=views[0],views[2];keys=tuple(sha(k.encode())for k in source_keys(a));stable=tuple(sorted(keys));raws=(a['raw_sha'],c['raw_sha'])if keys==stable else(c['raw_sha'],a['raw_sha']);p=synthetic[i];poles=p.poles;motors=tuple(bytes64(native_motor(torch.from_numpy(np.frombuffer(x,dtype='<f4').copy())))for x in poles);row=(0,1)if g==8 and keys==stable else(1,0)if g==8 else(2+2*i,3+2*i);out.append(PairEvidence(f'g{g:02d}',a['split'],p.owner_sha,p.ledger_sha,stable,raws,poles,motors,row,p.observation_receipts))
 cal=calibrate(tuple(out[:2]),tuple(out[2:4]));return cal,out[4],tuple(out)

class Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_source_full_balance_and_tamper(self):
  g,e=inventory(PACKET);self.assertEqual(g,PACKET['groups']);self.assertEqual(e,PACKET['event_sources']);self.assertEqual((len(ROWS),len(g),len(e)),(48,12,24));self.assertEqual(len({x['ref_set'][0]for x in ROWS}),12);self.assertEqual(len({v2_source_receipt(x)['receipt_sha']for x in ROWS}),48)
  bad=copy.deepcopy(ROWS[0]);bad['events'][0]['participants']['sender']['mass']['sites'][0]+=1
  with self.assertRaises((ValueError,RuntimeError)):v2_source_receipt(bad)
  bad=copy.deepcopy(PACKET);bad['rows'][2]['ordered_events']=bad['rows'][0]['ordered_events']
  with self.assertRaises((ValueError,RuntimeError)):inventory(bad)
 def test_native_scope_actual_method_fixture(self):
  cal,p,allp=favorable();self.assertTrue(cal.accepted);self.assertTrue(geometry(cal,p)['adaptive_activated']);self.assertEqual(calibration_receipt(cal)['pin'],cal.pin);self.assertEqual(pair_receipt(p)['digest'],p.digest);s=next(x for x in ROWS if x['group']==8 and x['bits']==[0,0,0]);base=Fixture(s,p);lb=base.ledger;logs=[]
  with G13cV2Scope(base,s,lb,logs.append,'source_qualified').scope():pb,db=base.run()
  out={}
  for arm in ARMS:
   c=Fixture(s,p);l=c.ledger;sc=[];mo=[]
   with G13cV2Scope(c,s,l,sc.append,'source_qualified').scope()as ch:
    with TransitionMotorScope(c,s,ch,p,cal,arm,mo.append).scope()as m:poles,dec=c.run()
   self.assertTrue(m.qualified);self.assertTrue(torch.equal(db,dec));self.assertEqual([bytes64(x)for x in c.steps[:2]],[bytes64(x)for x in base.steps[:2]]);self.assertEqual(bytes64(c.steps[-1]),arm_plan(s,p,cal,arm)[2]);self.assertEqual(len([x for x in mo if x['stage']=='r20_actual_forwarded_step']),3);self.assertTrue(any(x['stage']=='r20_motor_receipt'and not x['writer']for x in mo));out[arm]=bytes64(c.steps[-1])
  self.assertNotEqual(out['adaptive'],out['strong_sham']);self.assertNotEqual(out['adaptive'],bytes64(base.steps[-1]))
 def test_opposite_literal_order_and_paraphrase_physical_plan(self):
  cal,p,_=favorable();views=[s for s in ROWS if s['group']==8];arms={}
  for arm in ('adaptive','strong_sham'):
   out=[]
   for s in views:
    c=Fixture(s,p);logs=[]
    with G13cV2Scope(c,s,c.ledger,logs.append,'source_qualified').scope()as ch:
     with TransitionMotorScope(c,s,ch,p,cal,arm,logs.append).scope()as m:poles,dec=c.run()
    self.assertTrue(m.qualified);out.append(tuple(bytes64(x)for x in c.steps));self.assertEqual(out[-1][-1],arm_plan(s,p,cal,arm)[2])
   self.assertEqual(out[0],out[1]);self.assertEqual(out[2],out[3]);self.assertEqual(out[0][:2],out[2][:2][::-1]);self.assertNotEqual(out[0][2],out[2][2]);arms[arm]=out
  self.assertNotEqual(arms['adaptive'][0][2],arms['strong_sham'][0][2])
 def test_exact_authority_and_held_refusal(self):
  cal,p,_=favorable();s=next(x for x in ROWS if x['group']==8 and x['bits']==[0,0,0]);foreign=next(x for x in ROWS if x['group']==9);self.assertTrue(cal.accepted)
  with self.assertRaises((RuntimeError,ValueError)):arm_plan(foreign,p,cal,'adaptive')
  for bad in (True,False):
   c=Fixture(s,p,bad=bad);l=c.ledger;sc=[];mo=[]
   if not bad:l.rows[0].add('foreign')
   with G13cV2Scope(c,s,l,sc.append,'source_qualified').scope()as ch:
    with TransitionMotorScope(c,s,ch,p,cal,'adaptive',mo.append).scope()as m:
     with self.assertRaises((RuntimeError,ValueError)):c.run()
   self.assertFalse(m.qualified);self.assertFalse(any(x['stage']=='r20_actual_forwarded_step'for x in mo))
if __name__=='__main__':unittest.main()
