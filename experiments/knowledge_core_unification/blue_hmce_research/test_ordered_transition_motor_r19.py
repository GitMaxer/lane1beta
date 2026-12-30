"""Detached source-only predictor/carrier controls, no native owner and no target API."""
import argparse,copy,dataclasses,sys,unittest
from pathlib import Path
import numpy as np
from ordered_transition_motor_r19 import *
from synthetic_transition_motor_r19 import fixture,SEEDS
from actual_pair_evidence_r19 import extract
ARCH=None
class T(unittest.TestCase):
 def test_favorable_sparse_law_and_exact_matched_sham(self):
  for seed in SEEDS[:2]:
   p=fixture(seed,True);cal=calibrate(p[:2],p[2:4]);self.assertTrue(cal.accepted);self.assertEqual(cal.rank,1);before=cal.pin
   for q in p:
    g=geometry(cal,q);self.assertTrue(g['adaptive_activated']);self.assertEqual(g['pole_sha'],[sha(x)for x in q.poles]);self.assertEqual(g['native_base_sha'],[sha(x)for x in q.motors[::-1]]);self.assertAlmostEqual(g['adaptive']['pair_cosine'],g['strong_sham']['pair_cosine'],places=6);self.assertNotEqual(g['adaptive']['motors'],g['strong_sham']['motors'])
    for k in ('fixed','adaptive','deranged','strong_sham'):
     for m in g[k]['represented']:self.assertAlmostEqual(m['angle'],cal.theta,places=6);self.assertLessEqual(m['norm_error'],TOL)
   self.assertEqual(cal.pin,before);cal.verify()
 def test_adverse_source_law_abstains_exact_base(self):
  for seed in SEEDS[2:]:
   p=fixture(seed,False);c=calibrate(p[:2],p[2:4]);self.assertFalse(c.accepted)
   for q in p:
    r=geometry(c,q);self.assertFalse(r['adaptive_activated']);self.assertTrue(r['adaptive_fallback_exact_native']);self.assertIsNone(r['strong_sham'])
 def test_strict_source_inventory_and_pin_tamper(self):
  p=fixture(SEEDS[0],True);c=calibrate(p[:2],p[2:4]);self.assertTrue(c.accepted)
  for f,h in ((p[:1],p[2:4]),(p[:2],(p[2],p[4])),((p[0],dataclasses.replace(p[1],rows=p[0].rows)),p[2:4])):
   with self.assertRaises(ValueError):calibrate(f,h)
  for q in (dataclasses.replace(p[4],owner_sha='a'*64),dataclasses.replace(p[4],rows=p[0].rows),dataclasses.replace(p[4],raw_sources=p[0].raw_sources),dataclasses.replace(p[0],poles=p[1].poles,motors=p[1].motors)):
   with self.assertRaises(ValueError):geometry(c,q)
  d=copy.deepcopy(c);d.report[0]['accepted']=not d.report[0]['accepted']
  with self.assertRaises(ValueError):geometry(d,p[4])
 def test_exact_actual_archive_source_extraction_only(self):
  p=extract(ARCH);self.assertEqual(len(p),6);self.assertEqual([x.split for x in p],['fit','fit','cal','cal','heldout','heldout']);self.assertEqual(len({r for x in p for r in x.rows}),12);self.assertEqual(len({x.owner_sha for x in p}),1);self.assertEqual(len({x.ledger_sha for x in p}),1)
  # This is evidence extraction only; do not fit actual data in unit test.
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);a=p.parse_args();ARCH=a.archive;unittest.main(argv=[sys.argv[0]])
