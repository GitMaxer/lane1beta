import json,unittest,copy
from proof_delta import *
from proof_wire import encode_result,pack,unpack
from churn import create,step,STAGES
from recursive import Session
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  b,s,q,truth,labels,pins,w,places,fixed,roots,mids=create(60001,n=4);cls.b=b;cls.q=q;cls.seals=[s];x=Session(b,s);p=encode_result(x.query(q),x);base=store_base(p,x,q).next_base;cls.bases=[base];cls.deltas=[];cls.sessions=[x]
  for stage in STAGES:
   s,x,detail=step(stage,b,s,pins,places,roots,mids);r=encode_result(x.query(q),x);d=make_delta(base.raw,r,base.request_pin);v=verify_delta(base,d,x,q);assert v.status=='verified_candidate_delta';cls.deltas.append(d);cls.bases.append(v.next_base);cls.sessions.append(x);cls.seals.append(s);base=v.next_base
  cls.current=x;cls.prior=cls.bases[-2];cls.raw=cls.deltas[-1];cls.new=cls.bases[-1]
 def test_exact_all_transitions(self):
  for a,d,b in zip(self.bases,self.deltas,self.bases[1:]):self.assertEqual(apply_delta(a.raw,d,a.request_pin),b.raw);self.assertEqual(make_delta(a.raw,b.raw,a.request_pin),d)
  v=verify_delta(self.prior,self.raw,self.current,self.q);self.assertEqual(v.status,'verified_candidate_delta');self.assertEqual(v.next_base,self.new);self.assertFalse(v.source_authority or v.execution_permitted or v.next_base.source_authority)
 def test_source_epoch_same_M_digest_hidden_competitor(self):
  self.assertEqual(self.prior.generation,self.new.generation);self.assertGreater(self.new.epoch,self.prior.epoch);p=json.loads(self.raw);self.assertTrue(p['affected_outcomes']);self.assertEqual(verify_delta(self.prior,self.raw,self.current,self.q).status,'verified_candidate_delta');self.assertEqual(store_base(self.prior.raw,self.current,self.q).status,'stale')
 def test_missing_base(self):
  self.assertEqual(verify_delta(None,self.raw,self.current,self.q).status,'missing_base')
  with self.assertRaises(ValueError):apply_delta(None,self.raw,self.prior.request_pin)
 def test_wrong_base_replay_reorder(self):
  self.assertEqual(verify_delta(self.new,self.raw,self.current,self.q).status,'stale')
  self.assertEqual(verify_delta(self.bases[0],self.raw,self.current,self.q).status,'invalid')
  self.assertEqual(verify_delta(self.bases[-3],self.deltas[-2],self.current,self.q).status,'stale')
  self.assertEqual(verify_delta(self.prior,self.raw,self.current,tuple(reversed(self.q))).status,'wrong_request')
 def reject(self,fn):
  d=json.loads(self.raw);fn(d);raw=encode(d)
  with self.assertRaises(ValueError):apply_delta(self.prior.raw,raw,self.prior.request_pin)
  self.assertNotEqual(verify_delta(self.prior,raw,self.current,self.q).status,'verified_candidate_delta')
 def test_removed_affected_manifests(self):
  self.reject(lambda d:d['tables']['edges']['removed'].append(99999));self.reject(lambda d:d['affected_outcomes'].clear())
 def test_run_bounds_duplicate_reuse(self):
  self.reject(lambda d:d['tables']['names']['rows'].insert(0,{'reuse':[0,10**9]}));self.reject(lambda d:d['tables']['names']['rows'].insert(0,0))
  self.reject(lambda d:d['tables']['names']['rows'].insert(0,True))
 def test_reordered_outcome(self):
  def modify(d):
   x=expand_rows(d['outcomes'],1024);j=next(i for i,v in enumerate(x) if type(v)is int);x[j]=j+1;d['outcomes']=x
  self.reject(modify)
 def test_header_pin_forgery(self):
  self.reject(lambda d:d['next'].__setitem__('compact_sha','0'*64));self.reject(lambda d:d['header'].__setitem__('generation','0'*64));self.reject(lambda d:d.__setitem__('execution_permitted',True))
 def test_hidden_competitor_fully_rehashed(self):
  # Adversary preserves old candidate/graph while copying current source pin.
  old=json.loads(unpack(self.prior.raw));new=json.loads(unpack(self.new.raw));old.update(epoch=new['epoch'],generation=new['generation'],query_sha=new['query_sha'],source_postings=new['source_postings']);forged=pack(old,self.new.owner)
  d=make_delta(self.prior.raw,forged,self.prior.request_pin);self.assertEqual(apply_delta(self.prior.raw,d,self.prior.request_pin),forged);self.assertEqual(verify_delta(self.prior,d,self.current,self.q).status,'mismatch')
 def test_swapped_pin_fully_rehashed(self):
  old=json.loads(unpack(self.new.raw));cid,c=next(iter(old['cue_table'].items()));c['candidates'][0][3][0]=c['candidates'][1][3][0];newid=sha(encode(c));del old['cue_table'][cid];old['cue_table'][newid]=c
  for o in old['outcomes']:o['cue_certificates']=[newid if t==cid else t for t in o['cue_certificates']]
  forged=pack(old,self.new.owner);d=make_delta(self.prior.raw,forged,self.prior.request_pin);self.assertEqual(apply_delta(self.prior.raw,d,self.prior.request_pin),forged);self.assertEqual(verify_delta(self.prior,d,self.current,self.q).status,'mismatch')
 def test_foreign(self):
  b,s,q,*_=create(60007,n=4);x=Session(b,s);self.assertEqual(verify_delta(self.prior,self.raw,x,self.q).status,'foreign')
 def test_truncate_and_caps(self):
  with self.assertRaises(ValueError):apply_delta(self.prior.raw,self.raw[:-1],self.prior.request_pin)
  with self.assertRaises(ValueError):apply_delta(self.prior.raw,self.raw,self.prior.request_pin,Limits(packet_bytes=100))
 def test_nonobject_packet_fails_closed(self):
  self.assertEqual(verify_delta(self.prior,b'[]',self.current,self.q).status,'invalid')
  self.assertEqual(store_base(b'[]',self.current,self.q).status,'invalid')
  self.assertEqual(verify_delta(self.prior,b'{"next":[]}',self.current,self.q).status,'invalid')
 def test_flat_current_exact(self):
  f=self.current.query(self.q,strategy='flat');self.assertEqual(encode_result(f,self.current),self.new.raw)
if __name__=='__main__':unittest.main()
