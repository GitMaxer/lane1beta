import base64,dataclasses,json,unittest
import numpy as np
from run_bridge_lifecycle_v21 import *
Q=np.random.default_rng(21601).normal(size=64).astype(np.float32)
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.result=run()
 def test_dynamic_law_and_stable_bridge(self):
  z=self.result['windows'];want=['PENDING','ACTIVE','SUSPENDED','DROPPED','DROPPED','ACTIVE']
  for d in DIRECTIONS:
   k='kind:'+d;t='texture:'+d
   self.assertEqual([x['states'][k]['status']for x in z],want)
   self.assertEqual([x['states'][k]['strength']for x in z],[0,1,0,0,0,1]);self.assertEqual(z[1]['states'][k]['bundle'],z[2]['states'][k]['bundle']);self.assertIsNone(z[3]['states'][k]['bundle']);self.assertNotEqual(z[1]['states'][k]['bundle'],z[5]['states'][k]['bundle'])
   self.assertEqual(len({x['states'][t]['bundle']for x in z[1:]}),1);self.assertEqual([x['states'][t]['status']for x in z[1:]],['ACTIVE']*5)
   self.assertEqual(z[2]['diagnostic'][k]['adaptive_model_coverage'],0);self.assertLess(z[2]['diagnostic'][k]['adaptive_error_with_fit_fallback'],z[2]['diagnostic'][k]['fixed_error_with_fit_fallback'])
   self.assertLess(z[1]['diagnostic'][k]['adaptive_error_with_fit_fallback'],z[1]['diagnostic'][k]['blind_error']);self.assertLess(z[5]['diagnostic'][k]['adaptive_error_with_fit_fallback'],z[5]['diagnostic'][k]['fixed_error_with_fit_fallback'])
  self.assertTrue(all(x['capacity']['max_policy_coefficients']==28 and x['capacity']['adaptive_allocated_coefficients']<=28 and x['capacity']['fixed_allocated_coefficients']<=28 for x in z));self.assertEqual(z[-1]['capacity']['archive_bundles'],6);self.assertEqual(z[-1]['capacity']['archive_bytes'],224)
 def test_actual_two_windows_and_fit_only_map_provenance(self):
  snap=self.result['model_snapshot'];ledger={x['source_id']:x for x in snap['sources']};self.assertEqual(len(ledger),384);self.assertEqual(len({x['source_sha']for x in snap['sources']}),384);self.assertEqual(len(self.result['held_source_receipts']),192)
  for key,b in snap['archive'].items():
   self.assertEqual(key,b['sha256']);self.assertEqual(b['windows'][1],b['windows'][0]+1)
   eligible=set()
   for s in ledger.values():
    if s['window']not in b['windows'] or s['split']!='fit':continue
    raw=base64.b64decode(s['raw_b64']);source=Source(s['source_id'],s['revision'],raw,s['split'],s['category'],s['window'],s['task']);eligible.update(m.digest for m in BridgeLifecycleV21._field(measurements(source),b['family']))
   for q in b['maps'].values():self.assertTrue(set(q['source_receipts'])<=eligible);self.assertTrue(q['source_receipts'])
  for w in snap['decisions']:
   for d in w['decisions'].values():
    if 'activate_after_two_independent_cal_windows'in d['actions']:self.assertTrue(d['candidate']['qualified']);self.assertTrue(all(x['qualified']for x in d['candidate']['independent_cal']))
 def test_transactional_replay_wrong_revision_and_held(self):
  model=BridgeLifecycleV21(registry());rows,held=panel(model.registry,0,'contextual');before=model.snapshot()['sha256']
  bad_cases=[rows+(rows[0],),rows[:-1]+(dataclasses.replace(rows[-1],revision=1),),rows+(dataclasses.replace(held[0],split='fit'),),tuple(s for s in rows if not(s.split=='cal'and pair_group(s.raw)==('R04','R05')))]
  for bad in bad_cases:
   with self.assertRaises((ValueError,RuntimeError)):model.observe_window(bad,0)
   self.assertEqual(before,model.snapshot()['sha256'])
  model.observe_window(rows,0);before=model.snapshot()['sha256'];r,_=panel(model.registry,1,'contextual')
  with self.assertRaises((ValueError,RuntimeError)):model.observe_window(r+(dataclasses.replace(rows[0],window=1),),1)
  self.assertEqual(before,model.snapshot()['sha256'])
 def test_cal_labels_cannot_change_schema(self):
  model=BridgeLifecycleV21(registry());rows,_=panel(model.registry,0,'contextual');z=next(s for s in rows if s.split=='cal' and b'metal'in s.raw);raw=z.raw.replace(b'metal',b'glass');bad=dataclasses.replace(z,raw=raw,source_id='v21-'+sha(raw)[:32]);before=model.snapshot()['sha256']
  with self.assertRaises((ValueError,RuntimeError)):model.observe_window(tuple(bad if s==z else s for s in rows),0)
  self.assertEqual(before,model.snapshot()['sha256'])
 def test_identity_passthrough_held_and_immutable_snapshot(self):
  model=BridgeLifecycleV21(registry());rows,held=panel(model.registry,0,'contextual');model.observe_window(rows,0);before=model.snapshot()['sha256'];d=model.diagnostic(held,Q);self.assertEqual(base64.b64decode(d['native_vector_b64']),Q.tobytes());self.assertEqual(before,model.snapshot()['sha256']);self.assertFalse(d['source_identity_authority'])
  with self.assertRaises((ValueError,RuntimeError)):model.diagnostic(rows,Q)
  self.assertEqual(before,model.snapshot()['sha256']);snap=model.snapshot();self.assertTrue(model.verify_snapshot(json.loads(canon(snap))));snap['vocab'].clear();snap['decisions'].clear();self.assertEqual(before,model.snapshot()['sha256']);self.assertFalse(model.verify_snapshot(snap))
  rows,_=panel(model.registry,1,'contextual');model.observe_window(rows,1);q=next(iter(model._archive.values())).maps[0][1].weight
  with self.assertRaises(ValueError):q[0,0]=99
 def test_calibration_weaken_actual_raw(self):
  r=self.result['weakening_stress'];z=r['decision'];self.assertEqual(z['after']['status'],'WEAKENED');self.assertEqual(z['after']['strength'],.5);self.assertEqual(r['held_consumed'],0);self.assertEqual(len(r['changed_cal_sources']),8);self.assertGreater(z['incumbent_cal']['routes']['Dawn']['cal_gains']['matched_shared'],0);self.assertLess(z['incumbent_cal']['routes']['Dawn']['cal_gains']['matched_shared'],.08);self.assertTrue(all(x['after']['status']=='ACTIVE'for k,x in r['snapshot']['decisions'][-1]['decisions'].items()if k.startswith('texture')))
 def test_frozen_registry_and_name_conflict(self):
  model=BridgeLifecycleV21(registry());rows,_=panel(model.registry,0,'contextual');before=model.snapshot()['sha256'];z=rows[0];raw=z.raw.replace(name(pair_group(z.raw)[0]).encode(),b'Othername');bad=dataclasses.replace(z,raw=raw,source_id='v21-'+sha(raw)[:32]);
  with self.assertRaises((ValueError,RuntimeError)):model.observe_window((bad,)+rows[1:],0)
  self.assertEqual(before,model.snapshot()['sha256']);old=model.registry;groups=list(old.groups);g0,g1=groups[0],groups[1];groups[0]=(g0[0],g0[1],g1[2]);groups[1]=(g1[0],g1[1],g0[2]);model.registry=Registry(tuple(groups),old.windows)
  with self.assertRaises((ValueError,RuntimeError)):model.observe_window(rows,0)
  model.registry=old;self.assertEqual(before,model.snapshot()['sha256'])
 def test_unrelated_label_dedup(self):
  reg=registry();rows,_=panel(reg,0,'contextual');m=measurements(rows[0])[0];raw=rows[0].raw.replace(b'smooth',b'rough')if b'smooth'in rows[0].raw else rows[0].raw.replace(b'rough',b'smooth');s=dataclasses.replace(rows[0],raw=raw,source_id='v21-'+sha(raw)[:32]);m2=measurements(s)[0]
  self.assertNotEqual(m.labels,m2.labels);self.assertEqual(len(BridgeLifecycleV21._field([m,m2],'kind')),1);self.assertEqual(len(BridgeLifecycleV21._field([m,m2],'texture')),2)
if __name__=='__main__':unittest.main()
