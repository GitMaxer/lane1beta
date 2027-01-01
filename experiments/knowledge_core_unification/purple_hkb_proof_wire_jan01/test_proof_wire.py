import copy,json,unittest,math
from dataclasses import replace
from hashlib import sha256
from world import create
from recursive import Session
from proof_wire import *
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.b,cls.s,cls.q,*_=create(58001,n=4);cls.session=Session(cls.b,cls.s);cls.q=cls.q[:3];cls.result=cls.session.query(cls.q);cls.original=cls.result.wire();cls.old=json.loads(cls.original);cls.raw=encode_result(cls.result,cls.session);cls.owner=cls.b._owner.namespace
 def mutate(self,op):
  d=json.loads(self.raw);op(d);return encode(d)
 def reject(self,raw):
  with self.assertRaises(ValueError):unpack(raw)
  self.assertNotEqual(verify_live(raw,self.session,self.q).status,'verified_candidate_read')
 def recert(self,old,fn):
  before,c=next(iter(old['cue_table'].items()));fn(c);after=h(c);del old['cue_table'][before];old['cue_table'][after]=c
  for o in old['outcomes']:o['cue_certificates']=[after if x==before else x for x in o['cue_certificates']]
  return pack(old,self.owner)
 def test_roundtrip_and_flat(self):
  self.assertEqual(unpack(self.raw),self.original);self.assertEqual(self.raw,encode_result(self.result,self.session));flat=self.session.query(self.q,strategy='flat');self.assertEqual(flat.wire(),self.original);self.assertEqual(encode_result(flat,self.session),self.raw)
  v=verify_live(self.raw,self.session,self.q);self.assertEqual(v.status,'verified_candidate_read');self.assertEqual(v.canonical,self.original);self.assertFalse(v.execution_permitted or v.source_authority)
 def test_truncation_duplicate_keys_noncanonical(self):
  self.reject(self.raw[:-1]);self.reject(b'{"version":"x",'+self.raw[1:]);self.reject(b' '+self.raw)
 def test_duplicate_intern_ids_orphan(self):
  self.reject(self.mutate(lambda d:d['tables']['names'].append(d['tables']['names'][0])))
  self.reject(self.mutate(lambda d:d['tables']['names'].append('unused-orphan')))
  self.reject(self.mutate(lambda d:d['tables']['edges'].append(d['tables']['edges'][0])))
 def test_bad_refs_and_wrong_authority(self):
  self.reject(self.mutate(lambda d:d['tables']['edges'][0].__setitem__(0,-1)))
  self.reject(self.mutate(lambda d:d['tables']['pins'][0].__setitem__(0,True)))
  self.reject(self.mutate(lambda d:d['tables']['routes'][0].__setitem__(0,999999)))
  self.reject(self.mutate(lambda d:d.__setitem__('execution_permitted',True)))
 def test_invalid_numeric(self):
  self.reject(self.mutate(lambda d:d['tables']['cues'][0][2][0].__setitem__(1,1.6)))
  d=json.loads(self.raw);d['tables']['cues'][0][2][0][1]=float('nan');self.reject(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=True).encode())
  self.reject(self.mutate(lambda d:d['tables']['cues'][0][2][0].__setitem__(2,True)))
 def test_full_sparse_metric_domain(self):
  from experiments.knowledge_core_unification.hkb.lattice import Field
  from experiments.knowledge_core_unification.hkb.content_search import distance
  q=Field(((2,0,(1.,0.,0.)),(8,0,(1.,0.,0.))));a=Field(((2,63,(0.,0.,1.)),));d,c,n=distance(q,a);self.assertAlmostEqual(d,1.5);self.assertEqual(c,.5)
  old=copy.deepcopy(self.old);raw=self.recert(old,lambda cue:cue['candidates'][0].__setitem__(1,round(d,10)));self.assertEqual(unpack(raw),encode(old));self.assertEqual(verify_live(raw,self.session,self.q).status,'mismatch')
 def test_exact_numeric_lossless(self):
  old=copy.deepcopy(self.old);raw=self.recert(old,lambda c:c['candidates'][0].__setitem__(1,math.nextafter(.1,1.)))
  self.assertEqual(unpack(raw),encode(old));self.assertEqual(verify_live(raw,self.session,self.q).status,'mismatch')
 def test_missing_candidate_rehashed(self):
  old=copy.deepcopy(self.old);raw=self.recert(old,lambda c:c['candidates'].pop());self.assertEqual(unpack(raw),encode(old));self.assertEqual(verify_live(raw,self.session,self.q).status,'mismatch')
 def test_missing_and_swapped_current_pin_rehashed(self):
  old=copy.deepcopy(self.old);raw=self.recert(old,lambda c:c['candidates'][0][3].pop());self.assertEqual(unpack(raw),encode(old));self.assertEqual(verify_live(raw,self.session,self.q).status,'mismatch')
  old=copy.deepcopy(self.old);raw=self.recert(old,lambda c:c['candidates'][0][3].__setitem__(0,c['candidates'][1][3][0]));self.assertEqual(unpack(raw),encode(old));self.assertEqual(verify_live(raw,self.session,self.q).status,'mismatch')
 def test_stale_revocation_rehashed_header(self):
  b,s,q,truth,labels,pins,w,places,*_=create(58007,n=4);session=Session(b,s);q=q[:1];old=encode_result(session.query(q),session);b.revoke(pins[places[0],'b-0'][0]);fresh=Session(b,s.reseal(s.memory.refresh()));self.assertEqual(verify_live(old,session,q).status,'stale');self.assertEqual(verify_live(old,fresh,q).status,'stale')
  current=fresh.query(q);f=json.loads(unpack(old));f.update(epoch=current.epoch,generation=current.generation,query_sha=current.query_sha);forged=pack(f,b._owner.namespace);self.assertEqual(unpack(forged),encode(f));self.assertEqual(verify_live(forged,fresh,q).status,'mismatch')
 def test_foreign_owner(self):
  b,s,q,*_=create(58007,n=4);foreign=Session(b,s);self.assertEqual(verify_live(self.raw,foreign,q[:3]).status,'foreign')
 def test_wrong_request(self):self.assertEqual(verify_live(self.raw,self.session,self.q[:1]).status,'mismatch')
 def test_budget(self):
  for lim in (Limits(packet_bytes=100),Limits(expanded_bytes=100),Limits(paths=1),Limits(candidate_rows=1),Limits(pin_refs=1),Limits(outcomes=1)):
   with self.assertRaises(ValueError):unpack(self.raw,lim)
 def test_swap_path_ref(self):
  d=json.loads(self.raw);rows=d['tables']['routes'];j=next(i for i,row in enumerate(rows) if len(row[1])>1);rows[j][1][0],rows[j][1][1]=rows[j][1][1],rows[j][1][0];self.reject(encode(d))
if __name__=='__main__':unittest.main()
