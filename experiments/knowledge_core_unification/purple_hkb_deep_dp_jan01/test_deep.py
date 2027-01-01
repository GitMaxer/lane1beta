import unittest,json
from panel import create,mutations,PRED,ROLES
from deep import Index,graph,dp,enumerate_paths,wire,verify,safe_dp,MAX_WIRE
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode
from factor import sha
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w=create(71901)
 def test_parallel_same_endpoint(self):
  w=self.w;ix=Index(w['body'],w['scope']);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='two_parallel_same_endpoint' and q['contexts']==(w['contexts'][0],));g=graph(ix,q);r,c,m=dp(g);self.assertEqual(r['status'],'ambiguous_paths');self.assertEqual(r['count'],256);self.assertEqual(len([s for s,e in g['terminals'].items() if e['eligible']]),1);self.assertEqual(r,enumerate_paths(g)[0]);self.assertEqual(r,enumerate_paths(g,True)[0]);self.assertIsNone(r['path']);self.assertEqual(enumerate_paths(g,cap=10)[0]['status'],'budget_refused')
 def test_forged_and_oversized_proof(self):
  w=self.w;ix=Index(w['body'],w['scope']);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='both_contexts');g=graph(ix,q);r,c,m=dp(g);raw=wire(ix,q,g,r,c);self.assertEqual(verify(w['body'],w['scope'],q,raw),r);x=decode(raw,limit=MAX_WIRE);x['edges'][0][1].pop();x['counts'][0]=1;x['result']['count']=1
  with self.assertRaises(ValueError):verify(w['body'],w['scope'],q,encode(x))
  with self.assertRaises(ValueError):verify(w['body'],w['scope'],q,b'x'*(MAX_WIRE+1))
 def test_actual_edge_cas_revision(self):
  w=create(71903);b=w['body'];ix=Index(b,w['scope']);q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][1],));g=graph(ix,q);r,c,m=dp(g);self.assertEqual(r['status'],'candidate_only');old_wire=wire(ix,q,g,r,c);st=b._state();pins=w['edgepins'][1,4,4,0];ops=[]
  for pin in pins:
   obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['right']=w['nodes'][5][5];ops.append(Write(encode(obj),0))
  b.write(tuple(ops));self.assertEqual(st[1:],b._state()[1:]);self.assertNotEqual(st[0],b._state()[0]);
  with self.assertRaises(ValueError):verify(b,w['scope'],q,old_wire)
  with self.assertRaises(ValueError):graph(ix,q)
  cur=Index(b,w['scope']);a,c,m=dp(graph(cur,q));self.assertEqual(a['status'],'no_eligible_path');newq=q|{'cue':w['fields'][1,8,2]};gg=graph(cur,newq);z,counts,m=dp(gg);self.assertEqual(z['status'],'candidate_only');self.assertEqual(z['count'],1);self.assertEqual([s[1] for s,e in gg['terminals'].items() if e['eligible']],[w['nodes'][8][2]]);self.assertEqual(z,enumerate_paths(gg,True)[0]);self.assertEqual(verify(b,w['scope'],newq,wire(cur,newq,gg,z,counts)),z)
 def test_actual_weak_missing_cycle_conflict(self):
  w=create(71907);b=w['body'];q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='all_four' and q['contexts']==(w['contexts'][0],));qb=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='unique' and q['contexts']==(w['contexts'][1],));st=b._state();
  for name,ops in list(mutations(w)):
   b.write(ops);self.assertEqual(st[1:],b._state()[1:]);ix=Index(b,w['scope']);gg=graph(ix,q);r,c,m=dp(gg);self.assertEqual(r,enumerate_paths(gg,True)[0]);self.assertEqual(r['status'],'cyclic_refusal' if name in ('cyclic_branch','conflicting_branch') else 'unresolved_refusal');self.assertIsNone(r['path'])
  z,_,_=dp(graph(ix,qb));self.assertEqual(z['status'],'unresolved_refusal');self.assertTrue(any(x[3] in ('ambiguous','unqualified_competitor','epistemic_conflict') for x in graph(ix,qb)['unresolved']))
 def test_invalid_query(self):
  w=self.w;q=w['queries'][0]|{'depth':9};z=safe_dp(w['body'],w['scope'],q);self.assertEqual(z['status'],'unqualified_source_or_query');self.assertFalse(z['source_authority']);self.assertFalse(z['execution_permitted'])
if __name__=='__main__':unittest.main()
