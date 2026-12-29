import unittest
import numpy as np
from pole_witness import PoleLedger,vector,THRESHOLD
from knowledge_core import KnowledgeCore,Evidence
from experiment_core import row,c
from experiment import run
class Tests(unittest.TestCase):
 def test_actual_resolver_and_sources(self):
  x=run(3149);self.assertEqual(len(x['rows']),11);self.assertEqual(sum(r['decision']['status']=='REFUSE'for r in x['rows']),6)
 def test_boundary_and_immutable(self):
  core=KnowledgeCore();d=np.eye(64,dtype=np.float32)
  for i,name in enumerate(('s','a','o')):core.add_anchor(name,d[i])
  row(core,'w','e',('s','a','o'),[]);cues=(c(core,'w','agent','s','q'),c(core,'w','attribute','a','q'));p=PoleLedger(2);p1,r=p.observe(core,'w',cues,'object',d[0]);self.assertEqual(r.status,'APPEND_CANDIDATE');self.assertEqual(len(p.entries),0)
  with self.assertRaises(ValueError):p1.entries[0].query.setflags(write=True)
  near=(THRESHOLD*d[0]+np.sqrt(1-THRESHOLD**2)*d[1]).astype(np.float32);p2,r=p1.observe(core,'w',cues,'object',near);self.assertIs(p2,p1);self.assertEqual(r.reason,'numeric_boundary')
  with self.assertRaises(ValueError):p1.observe(core,'w',cues,'object',d[0].astype(float))
  with self.assertRaises(ValueError):PoleLedger(4097)
  with self.assertRaises(ValueError):PoleLedger(True)
 def test_revoked_no_repin_new_append_only(self):
  core=KnowledgeCore();d=np.eye(64,dtype=np.float32)
  for i,name in enumerate(('s','a','o')):core.add_anchor(name,d[i])
  row(core,'w','e',('s','a','o'),[]);cues=(c(core,'w','agent','s','q'),c(core,'w','attribute','a','q'));p,r=PoleLedger(2).observe(core,'w',cues,'object',d[0]);row(core,'w','para',('s','a','o'),[]);e=core.witnesses.latest['w','e','w0'];core.observe(Evidence('w','rev','e','w0',e.group,e.rev,'retract'));p2,r=p.observe(core,'w',cues,'object',d[0]);self.assertEqual(r.status,'APPEND_CANDIDATE');self.assertEqual(r.row,1);self.assertIs(p2.entries[0],p.entries[0]);self.assertEqual(len(p.entries),1)
if __name__=='__main__':unittest.main()
