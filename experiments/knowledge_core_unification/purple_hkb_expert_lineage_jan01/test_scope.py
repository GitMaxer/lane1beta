import unittest
from bench import lock
from lineage import Capability
from expert_scope import issue_scopes,scoped_status
from panel import create
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
class ScopeTest(unittest.TestCase):
 def test_no_single_expert_fallback(self):
  t=create(67923,'unit');q=create(67927,'unit');x=lock();cap=Capability((('train',t['interface'],t['registry']),('cal',q['interface'],q['registry'])),x['locked'],x['sha256']);s=issue_scopes([t],[q],cap);before=scoped_status(s,cap);self.assertTrue(before['context']['old']['unchanged']);self.assertTrue(before['context']['drift']['unchanged']);r=next(r for r in t['rows'] if r['factor']=='context' and r['domain']=='drift' and r['label'] is not None);cap.update('train',(Revoke(r['supervision_pins'][0]),));a=scoped_status(s,cap);self.assertTrue(a['context']['old']['unchanged']);self.assertFalse(a['context']['drift']['unchanged']);self.assertFalse(a['context']['common_policy']['unchanged']);self.assertFalse(a['context']['admission_current']);self.assertTrue(a['role']['admission_current'])
if __name__=='__main__':unittest.main()
