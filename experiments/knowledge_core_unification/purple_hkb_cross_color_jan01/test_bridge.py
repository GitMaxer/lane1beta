import json,unittest,copy
import numpy as np
from bridge import *
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.test_interface import boot,key,add
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.bound_world import HOME,report
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.w,cls.b=boot('stock',18701);cls.q=_probe(key('held-0')).wire();cls.cue=factual(cls.w.body,_probe(key('held-0'))).paired;cls.r=(Route(HOME,'sense','agent','patient',cls.cue),);cls.readraw=issue_read(cls.b,cls.q);cls.propraw=issue_proposal(cls.b,cls.r)
 def test_all_actual_codecs_reconstruction_and_blue(self):
  for kind in ('stock','hybrid','budget'):
   w,b=boot(kind,18701);q=_probe(key('held-0')).wire();raw=issue_read(b,q);comp=pack_snapshot(raw);self.assertEqual(unpack_snapshot(comp),raw);x=parse(raw);self.assertEqual(encode(x['body']),b.read(q).wire());v=receive_read(comp,b,q);self.assertEqual(v.status,'verified_source_receipt');self.assertFalse(v.source_authority or v.proposal_authority or v.execution_permitted)
   lane=x['lanes']['blue'];self.assertIsNone(lane['reliability']);self.assertEqual(x['lanes']['source']['source_path'],['body','factual']);self.assertEqual(hexmask(lane['paired_mask']),sum(1<<r[0] for r in lane['rows']));rel={r[0]:.4 for r in lane['rows']}
   for width in (256,512):
    p=blue_projection(v,rel,b,q,width=width);self.assertTrue(p['exact_basis']);self.assertLess(p['max_occupancy_error'],1e-6);self.assertFalse(p['execution_permitted'] or p['source_authority'])
   with self.assertRaises(ValueError):blue_projection(v,{},b,q)
 def test_single_candidate_only_not_answer(self):
  x=parse(self.propraw);self.assertEqual(x['body']['status'],'candidate_only');self.assertEqual(encode(x['body']),self.b.propose(self.r).wire());y=x['lanes']['yellow'];self.assertIsNotNone(y['global_candidate_hint']);self.assertIsNone(y['answer']);self.assertIsNone(y['token_id']);self.assertIsNone(y['logit']);self.assertIsNone(x['lanes']['source']['source_path']);self.assertIsNone(x['lanes']['uncertainty']['confidence']);self.assertEqual(receive_proposal(self.propraw,self.b,self.r).status,'verified_resonance_only')
 def test_multi_role_context_partial_and_truncation(self):
  partial=Field(self.cue.rows[:2]);routes=(self.r[0],Route(HOME,'sense','agent','patient',partial),Route(HOME,'sense','patient','agent',partial),Route(('lab','south',7),'sense','agent','patient',self.cue))
  raw=issue_proposal(self.b,routes,top_k=1);x=parse(raw);self.assertEqual(len(x['lanes']['blue']),4);self.assertEqual(x['lanes']['blue'][1]['paired_mask'],hex(partial.mask));self.assertEqual(x['lanes']['blue'][2]['from_role'],'patient');self.assertEqual(x['lanes']['yellow']['routes'][3]['location'][1],'south');self.assertEqual(encode(x['body']),self.b.propose(routes,top_k=1).wire());self.assertEqual(unpack_snapshot(pack_snapshot(raw)),raw)
  for u in x['lanes']['uncertainty']['routes']:self.assertIsNone(u['confidence']);self.assertIsNone(u['entropy']);self.assertIsNone(u['displayed_margin']);self.assertEqual(u['truncated'],u['eligible']>u['displayed'])
  self.assertEqual(receive_proposal(pack_snapshot(raw),self.b,routes,top_k=1).canonical,raw)
 def test_uncertain_multiorientation_read(self):
  o=decode(self.q);o['uncertain']=True;o['orientations'].append(dict(o['orientations'][0],identity='held-1'));q=encode(o);raw=issue_read(self.b,q);x=parse(raw);self.assertEqual(len(x['lanes']['yellow']['routes']),2);self.assertTrue(x['lanes']['yellow']['uncertain']);self.assertEqual(x['lanes']['blue']['rows'],[]);self.assertNotEqual(x['body']['geometry']['status'],'recovered');self.assertIsNotNone(receive_read(raw,self.b,q).canonical)
 def test_conflict_partial_factual_masks(self):
  w,b=boot('stock',18707);q=_probe(key('held-0')).wire();old=w.states['held-0'];changed=dict(old);i=next(iter(changed));v=changed[i];changed[i]=(0.,0.,1.) if tuple(v)!=(0.,0.,1.) else (1.,0.,0.);c=b.write((Write(report('obs-held-0','red','held-0',changed,revision=1),0),));self.assertEqual(c.status,'source_and_memory_current');raw=issue_read(b,q);x=parse(raw);f=x['body']['factual'];lane=x['lanes']['blue'];self.assertNotEqual(hexmask(f['conflict_mask']),0);self.assertFalse(hexmask(lane['paired_mask'])&hexmask(f['conflict_mask']));self.assertEqual(lane['conflict_mask'],f['conflict_mask']);self.assertIsNotNone(receive_read(raw,b,q).canonical)
 def test_true_conflict_no_geometry(self):
  w,b=boot('stock',18709);q=_probe(key('held-0')).wire();p=_receipt(w.body._active['obs-held-0.red'][0]);o=next(decode(raw) for op,raw in reversed(w.body._journal) if op=='write' and decode(raw)['source']==p[0]);o['right']='duplicate';o['revision']=1;b.write((Write(encode(o),0),));raw=issue_read(b,q);x=parse(raw);self.assertEqual(x['body']['factual']['status'],'conflict');self.assertEqual(x['lanes']['blue']['rows'],[]);self.assertEqual(receive_read(raw,b,q).status,'verified_source_refusal')
 def test_pending_budget_and_refusal(self):
  w,b=boot('budget',18703,'tight');q=_probe(key('held-0')).wire();before=issue_read(b,q);ch=b.write(add(w));self.assertEqual(ch.status,'source_committed_memory_pending');raw=issue_read(b,_probe(key('duplicate')).wire());x=parse(raw);self.assertEqual(x['body']['factual']['status'],'observed');self.assertEqual(x['lanes']['blue']['status'],'pending_memory');self.assertEqual(x['lanes']['blue']['rows'],[]);self.assertIsNone(x['binding']['memory_generation']);self.assertEqual(receive_read(before,b,q).status,'stale_or_wrong_directory');pr=issue_proposal(b,(Route(HOME,'sense','agent','patient',factual(w.body,_probe(key('held-0'))).paired),));self.assertEqual(parse(pr)['body']['status'],'pending_memory');self.assertEqual(receive_proposal(pr,b,(Route(HOME,'sense','agent','patient',factual(w.body,_probe(key('held-0'))).paired),)).status,'verified_proposal_refusal')
 def test_budget_pages_and_empty_cue(self):
  from experiments.knowledge_core_unification.hkb.bound_world import world
  from experiments.knowledge_core_unification.hkb.superposition import Memory
  w=world(18711,24,reserved=('duplicate',));b=BodyInterface(Memory.acquire(w.body,('sense',),seed=18711),w.body);cue=factual(w.body,_probe(key('held-0'))).paired;r=(Route(HOME,'sense','agent','patient',cue),);raw=issue_proposal(b,r,max_pages=1);x=parse(raw);self.assertEqual(x['body']['status'],'budget');self.assertIsNone(x['lanes']['yellow']['global_candidate_hint']);self.assertEqual(receive_proposal(raw,b,r,max_pages=1).status,'verified_proposal_refusal')
  empty=(Route(HOME,'sense','agent','patient',Field(())),);self.assertEqual(parse(issue_proposal(b,empty))['body']['status'],'unqualified')
 def test_revocation_and_projection_recheck(self):
  w,b=boot('stock',18713);q=_probe(key('held-0')).wire();raw=issue_read(b,q);v=receive_read(raw,b,q);rel={r[0]:.5 for r in parse(raw)['lanes']['blue']['rows']};p=_receipt(w.body._active['obs-held-0.red'][0]);b.write((Revoke(p),));self.assertEqual(receive_read(raw,b,q).status,'stale_or_wrong_directory');self.assertRaises(ValueError,blue_projection,v,rel,b,q)
 def test_same_M_and_directory_new_epoch(self):
  from world import create
  b,s,req,truth,labels,pins,w,places,fixed,roots,mids=create(58001,n=4);body=BodyInterface(s.memory,b);routes=(Route(places[0],'b','agent','patient',req[0].layers[1].cue),);old=issue_proposal(body,routes);before=body._state();ops=[]
  for pin in pins[places[0],'a-1-one']:
   o=next(decode(raw) for op,raw in reversed(b._journal) if op=='write' and decode(raw)['source']==pin[0]);o['event']='north-extra-competitor';o['source']=o['event']+'.'+o['group'];o['right']=roots[0].rsplit('-',2)[0]+'-ghost';o['revision']=0;ops.append(Write(encode(o),None))
  self.assertEqual(body.write(tuple(ops)).status,'source_and_memory_current');after=body._state();self.assertGreater(after[0],before[0]);self.assertEqual(after[1:],before[1:]);self.assertEqual(receive_proposal(old,body,routes).status,'stale_or_wrong_directory');self.assertIsNotNone(receive_proposal(issue_proposal(body,routes),body,routes).canonical)
 def test_forged_hash_and_directory(self):
  x=parse(self.readraw);x['lanes']['blue']['rows'][0][1]=(x['lanes']['blue']['rows'][0][1]+1)%64;forged=pack_snapshot(encode(x));self.assertIsNone(receive_read(forged,self.b,self.q).canonical)
  x=parse(self.readraw);x['body']['source_directory']='0'*64;x['binding']['source_directory']='0'*64;x['binding']['frame_sha']=sha(encode(x['body']));forged=pack_snapshot(encode(x));self.assertEqual(receive_read(forged,self.b,self.q).status,'stale_or_wrong_directory')
 def test_fully_rehashed_forged_source_receipt(self):
  x=parse(self.readraw);x['body']['factual']['pins'][0][3]='0'*64;x['binding']['frame_sha']=sha(encode(x['body']));forged=pack_snapshot(encode(x));self.assertEqual(unpack_snapshot(forged),encode(x));self.assertEqual(receive_read(forged,self.b,self.q).status,'mismatch')
 def test_foreign_namespace(self):
  from world import create
  b,s,*_=create(58007,n=4);other=BodyInterface(s.memory,b);self.assertEqual(receive_read(self.readraw,other,self.q).status,'foreign')
 def test_malformed_pin_table_and_wrong_request(self):
  x=parse(pack_snapshot(self.propraw));x['pin_table'].append(x['pin_table'][0]);self.assertIsNone(receive_proposal(encode(x),self.b,self.r).canonical);self.assertIsNone(receive_proposal(b'[]',self.b,self.r).canonical);self.assertIsNone(receive_read(self.readraw,self.b,_probe(key('held-1')).wire()).canonical);self.assertIsNone(receive_proposal(self.propraw,self.b,self.r,top_k=2).canonical)
 def test_ukc_current_receipt_incompatible(self):
  # Actual UKC source-qualified API: a HKB hit/factual receipt is not a
  # registered external observed cue in a different owner/source ledger.
  from knowledge_core import KnowledgeCore,Cue,Evidence
  source=parse(self.readraw)['body']['factual'];core=KnowledgeCore(roles=('agent','patient'));a=np.zeros(64);a[0]=1;b=np.zeros(64);b[1]=1;core.add_anchor('held-0',a);core.add_anchor('sensor',b)
  c=Cue('agent','held-0',tuple((p[0],p[2]) for p in source['pins']),'hkb-read-is-not-UKC-cue');self.assertTrue(c.grounded);self.assertFalse(core._cue_valid('lab',c));ans=core.query('lab',(c,),'patient');self.assertIsNone(ans.identity);self.assertFalse(ans.execution_permitted);self.assertEqual(len(core._cue_receipts),0)
  # Positive control independently authored and registered as external source;
  # not derived from bridge candidate or HKB receipt.
  for j in range(2):core.observe(Evidence('lab',f'independent-{j}','fixture-occ',f'fixture-witness-{j}',f'fixture-group-{j}',-1,'append',(('agent','held-0'),('patient','sensor'))));core.observe_cue('lab','independent-q','agent','held-0',f'independent-q-{j}',f'fixture-group-{j}')
  good=Cue('agent','held-0',tuple((f'independent-q-{j}',f'fixture-group-{j}') for j in range(2)),'independent-q');self.assertTrue(core._cue_valid('lab',good));self.assertEqual(core.query('lab',(good,),'patient').identity,'sensor')
if __name__=='__main__':unittest.main()
