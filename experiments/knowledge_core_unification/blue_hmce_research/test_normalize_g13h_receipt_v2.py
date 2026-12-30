"""Live receipt normalization and exact adversarial replay, no native owner."""
import argparse,copy,hashlib,json,sys,unittest
from pathlib import Path
import torch
from source_protocol_common import canonical,sha
from normalize_g13h_receipt_v2 import normalize_receipt,normalized_motor_sink,MARKER
from run_g13h_factorial_native_v2 import patched_source,ORIGINAL_SHA
from chronology_motor_factorial import CELLS,assignment,OrderMotorFactorialScope
from source_qualified_dedup_v2 import G13cV2Scope
from test_chronology_motor_factorial import Fixture,PACKET,paired_inventory
from test_source_qualified_dedup import ledger
from event_only_admission import EventLedger
from audit_g13h_factorial_native import qualify_panel
ARCH=None
class Tests(unittest.TestCase):
 def test_live_normalizer_actual_pinned_methods(self):
  torch.set_num_threads(1);s=paired_inventory(PACKET)[0][0]
  for cell in CELLS:
   c=Fixture(s);l=ledger(s);raw=[];a=assignment(s,cell)
   def capture(r):raw.append(r)
   with G13cV2Scope(c,s,l,capture,a['dedup_mode']).scope()as ch:
    before=[];after=[];sink=normalized_motor_sink(after.append)
    def observe(r):before.append(r);sink(r)
    with OrderMotorFactorialScope(c,s,ch,cell,observe,read_only=True).scope()as m:p,dec=c.run()
    self.assertTrue(m.qualified)
   x=before[-1];y=after[-1];self.assertTrue(all(type(z)is tuple for z in x['original_and_forwarded']));self.assertTrue(all(type(z)is list for z in y['original_and_forwarded']));self.assertEqual(canonical(x),canonical(y));self.assertEqual(len(c.steps),3)
 def test_mechanical_original_clone_and_invalid_container(self):
  path,s=patched_source();self.assertEqual(sha(path.read_bytes()),ORIGINAL_SHA);old=path.read_text();self.assertEqual(s.replace('G13H_V2_SOURCE_PINS.json','G13H_SOURCE_PINS.json').replace('normalized_motor_sink(motor.append)','motor.append').replace('mechanical_v2=MARKER,',''),old)
  r=dict(stage='G13H_factorial_receipt',original_and_forwarded=[('a'*64,'b'*64)]*3);self.assertEqual(canonical(normalize_receipt(r)),canonical(r));bad=copy.deepcopy(r);bad['original_and_forwarded'][0]=('a'*63,'b'*64)
  with self.assertRaises((RuntimeError,ValueError)):normalize_receipt(bad)
  bad=copy.deepcopy(r);bad['original_and_forwarded'][0]=('a'*64,'b'*64,'c'*64)
  with self.assertRaises((RuntimeError,ValueError)):normalize_receipt(bad)
 def test_real_archived_live_tuple_only_fix_and_adversarial_content(self):
  sources={r['source_id']:r for r in PACKET['rows']};l=EventLedger();row={};pan=[];h=hashlib.sha256()
  with ARCH.open('rb')as f:
   for line in f:
    h.update(line);r=json.loads(line)
    if r['stage']=='event_admission_write':l.rows.setdefault(r['row'],set()).add(r['event_key']);l.exposures.append((r['source'],r['row'],r['observation_sha']));row[r['row']]=r['actual_pole_after']
    if r['stage']=='panel' and not r['bare']:pan.append(r)
  self.assertEqual(h.hexdigest(),'1c68280eb73ad79824ec1ec372a1684167c4b5ccc312c7461be0bcdf1ad6357d');self.assertEqual(len(pan),12)
  for r in pan:
   live=copy.deepcopy(r);mr=next(x for x in live['motor']if x['stage']=='G13H_factorial_receipt');mr['original_and_forwarded']=[tuple(z)for z in mr['original_and_forwarded']];s=sources[r['key']];self.assertEqual(qualify_panel(live,s,l,row),r['proof']);live['motor']=[normalize_receipt(x)for x in live['motor']];self.assertEqual(canonical(r),canonical(live));self.assertTrue(qualify_panel(live,s,l,row)['qualified'])
   bad=copy.deepcopy(live);m=next(x for x in bad['motor']if x['stage']=='G13H_factorial_receipt');m['original_and_forwarded'][2][1]='a'*64;bad['motor']=[normalize_receipt(x)for x in bad['motor']];self.assertFalse(qualify_panel(bad,s,l,row)['qualified']);bad=copy.deepcopy(live);next(x for x in bad['events']if x['stage']=='physical'and x['prep'])['input']['shape']=[1,64];self.assertFalse(qualify_panel(bad,s,l,row)['qualified'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);a=p.parse_args();ARCH=a.archive;unittest.main(argv=[sys.argv[0]])
