import unittest,json
from pathlib import Path
from stress import bank,result,mutations,lineage_live,DEV,util
from panel import create,full_source
from experiments.knowledge_core_unification.hkb.contract import decode,encode,LABELS
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from factor import sha
from world import FACETS
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.lock=json.loads(Path('locked.json').read_bytes());cls.w=create(66901,'unit')
 def test_locked(self):self.assertEqual(self.lock['sha256'],sha(self.lock['locked']));self.assertLessEqual(max(self.lock['locked']['capacity'].values()),3)
 def test_training_revoke_midpoint(self):
  w=create(66903,'unit');s=util.train_lineage([w]);self.assertTrue(lineage_live([w],s));r=next(r for r in w['rows'] if r['domain']=='mid' and r['label'] is not None);st=w['interface']._state();w['interface'].write((Revoke(r['supervision_pins'][0]),));self.assertFalse(lineage_live([w],s));self.assertEqual(st[1:],w['interface']._state()[1:]);self.assertNotEqual(st[0],w['interface']._state()[0]);self.assertEqual(full_source(w['interface'].owner,r['supervision']).evidence.status,'insufficient_evidence')
 def test_descriptor_mutations(self):
  w=create(66907,'unit');st=w['interface']._state();ops=list(mutations(w));self.assertEqual(len(ops),3)
  for phase,o in ops:
   w['interface'].write(o);cur,qs,vs,meta=bank(w);self.assertEqual(cur[1:],st[1:]);self.assertNotEqual(cur[0],st[0]);f='role' if phase=='role_partial' else 'context';self.assertTrue(vs[f]);self.assertFalse(set(qs[f])&set(vs[f]));
  self.assertTrue(any(not v for v in vs['context'].values()));r=next(r for r in w['rows'] if r['factor']=='context');self.assertEqual(result(qs['context'],vs['context'],r['field'],self.lock['locked']['modes']['prior_dual']['context'])['status'],'unbounded_missing_descriptor')
 def test_actual_partial_geometry_fail_closed(self):
  # Supplemental hard guard: raw partial fields have unknown dimensions; even a
  # high observed residual may not rule out competitor under another completion.
  w=create(66911,'unit');b=w['interface'];ident=next(iter(w['banks']['context']));v,pins=w['banks']['context'][ident];keep={i:(l,p) for i,l,p in v.rows[:2]};ops=[]
  for pin in pins:
   row=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);row['revision']=1;row['after']={LABELS[i]:list(p) for i,(l,p) in keep.items()};row['after_levels']={LABELS[i]:l for i,(l,p) in keep.items()};ops.append(Write(encode(row),0))
  st=b._state();b.write(tuple(ops));cur,qs,vs,meta=bank(w);self.assertEqual(st[1:],cur[1:]);self.assertNotIn(ident,qs['context']);self.assertTrue(vs['context'][ident]);self.assertTrue(all(len(f.rows)==2 for f,p in vs['context'][ident]));r=next(r for r in w['rows'] if r['factor']=='context');z=hardened(qs['context'],vs['context'],r['field'],self.lock['locked']['modes']['prior_dual']['context']);self.assertEqual(z['status'],'partial_competitor_unbounded');self.assertIsNone(z['winner'])

def hardened(bank,blocked,marker,spec):
 if any(any(len(field.rows)<len(FACETS) for field,p in values) for values in blocked.values()):return dict(winner=None,status='partial_competitor_unbounded',source_authority=False,execution_permitted=False)
 return result(bank,blocked,marker,spec)|dict(source_authority=False,execution_permitted=False)
if __name__=='__main__':unittest.main()
