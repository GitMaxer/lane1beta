import unittest,json
from safe import legacy_issue,lineage_records
from panel import create,SPLITS
from bench17 import lock
from compact import CompactCapability,QueryDirectory,safe_query
from factor import sha
class LegacyPositive(unittest.TestCase):
 def test_valid_and_revoked(self):
  tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];x=lock();a=lineage_records(tr);c=lineage_records(ca);w=create(68913,'held');r=next(r for r in w['rows'] if r['factor']=='context' and r['kind']=='clean');d=QueryDirectory(w['interface'],w['registry'],w['registry'][0],7,('content','content2'));cap=CompactCapability(tr,ca,x);v=legacy_issue(tr,ca,a,c,x['locked'],w,r,x['sha256']);self.assertEqual(sha(v),sha(safe_query(cap,d,r)));from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
  rr=next(r for r in tr[0]['rows'] if r['factor']=='context' and r['label'] is not None);cap.update(f'train-{tr[0]["seed"]}',(Revoke(rr['supervision_pins'][0]),));self.assertEqual(legacy_issue(tr,ca,a,c,x['locked'],w,r,x['sha256'])['status'],'unqualified_policy_or_source');self.assertEqual(safe_query(cap,d,r)['status'],'support_invalidated')
if __name__=='__main__':unittest.main()
