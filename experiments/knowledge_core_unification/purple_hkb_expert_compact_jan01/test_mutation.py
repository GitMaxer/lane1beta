import unittest
from compact import QueryDirectory
from bench17 import lock
from panel import create
from lineage import query
from world import random_field
from experiments.knowledge_core_unification.hkb.contract import decode,encode,LABELS
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from factor import sha
import numpy as np
class QueryMutation(unittest.TestCase):
 def test_actual_proof_rotation_conflict_rollback(self):
  w=create(68911,'held');b=w['interface'];reg=w['registry'];d=QueryDirectory(b,reg,reg[0],7,('content','content2'));p=lock()['locked'];valid={'context':True,'role':True};r=next(r for r in w['rows'] if r['factor']=='context' and r['kind']=='clean');ident=r['label'];v,pins=w['banks']['context'][ident];before=d.query(r,p,valid);pin=pins[0];obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;delta=d.update((Write(encode(obj),0),));self.assertEqual(delta['changes']['context']['refreshed'],[ident]);cur=d.query(r,p,valid);self.assertEqual(sha(cur),sha(query(b,reg,reg[0],7,('content','content2'),r,p,valid)));self.assertNotEqual(before['descriptor_proof'],cur['descriptor_proof']);# actual conflict revision
  from experiments.knowledge_core_unification.hkb.body import _receipt
  new=_receipt(b.owner._active[pin[0]][0]);obj['revision']=2;different=random_field(np.random.default_rng(42));obj['after']={LABELS[i]:list(v) for i,l,v in different.rows};obj['after_levels']={LABELS[i]:l for i,l,v in different.rows};st=b._state();d.update((Write(encode(obj),1),));a=d.query(r,p,valid);self.assertEqual(a['status'],'unbounded_descriptor_competitor');self.assertEqual(sha(a),sha(query(b,reg,reg[0],7,('content','content2'),r,p,valid)));st=b._state();
  with self.assertRaises(ValueError):d.update((Revoke(new),))
  self.assertEqual(st,b._state());self.assertEqual(sha(a),sha(d.query(r,p,valid)))
if __name__=='__main__':unittest.main()
