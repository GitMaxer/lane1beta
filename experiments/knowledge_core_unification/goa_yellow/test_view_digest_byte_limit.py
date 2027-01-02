import json,unittest,array
from dataclasses import asdict,replace
from hashlib import sha256
from unittest.mock import patch
from . import view_digest_byte_limit as L,view_digest_buffered as B,view_digest_stream as S,large_cardinality_admission as A
from .extraction import GraphView,ExtractionBudget,extract_view,verify_current_view,SeedHit
from .cognitive_menu import dispatch,LargeCardinalityIntent
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual
from .benchmark_large_cardinality_admission import fixture
from .test_view_digest_stream import rename_fixture

class TestCanonicalViewByteLimit(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  h,o,r,b,e,v=load_actual();cls.h=h;cls.Request=r;cls.binding=bind_hkb_read(h.read);cls.extract=staticmethod(e);cls.verify=staticmethod(v)
 def fixture(self,n=128,prefix=1,family='functional_pair'):
  w,q,_=fixture(self.h,self.Request,n,family,751139);return rename_fixture(self.h,w,q,prefix)
 def view(self,w,q,n):
  eb=ExtractionBudget(max_work_units=10**8,max_edges=n,max_rows=n,max_nodes=n+16);v=self.extract(w,q,eb,owner=q.owner);self.assertTrue(v.complete);self.assertTrue(self.verify(w,v,eb,owner=q.owner).ok);return v
 def canonical(self,v):return json.dumps(asdict(v),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
 def call(self,w,q,n,bytecap,budget=10**8,**opts):return dispatch(w,LargeCardinalityIntent(q,n,digest_mode='streaming',max_serialized_view_bytes=bytecap),budget=budget,**({'hkb_binding':self.binding}|opts))
 def test_standalone_exact_unicode_length_boundaries(self):
  for n,prefix in ((16,1),(128,8192),(8,65536),(4096,1)):
   w,q=self.fixture(n,prefix);v=self.view(w,q,n);data=self.canonical(v);size=len(data);self.assertNotEqual(size,len(data.decode('utf-8')))
   for cap in (size,size+1,L.MAX_SERIALIZED_VIEW_BYTES):
    r=L.bounded_view_digest(v,max_serialized_bytes=cap);self.assertEqual(r,L.DigestByteReceipt(sha256(data).hexdigest(),size,cap));self.assertEqual(r.digest,v.view_digest)
   for cap in (0,1,size-1):
    with self.assertRaises(L.SerializedViewByteLimitExceeded):L.bounded_view_digest(v,max_serialized_bytes=cap)
 def test_public_exact_success_and_no_partial_content_overcap(self):
  for n,prefix in ((8,65536),(128,8192),(4096,1)):
   w,q=self.fixture(n,prefix,'source_rich');legacy=dispatch(w,LargeCardinalityIntent(q,n),budget=10**8,hkb_binding=self.binding);self.assertTrue(legacy.independently_certified);size=len(self.canonical(legacy.query_view))
   uncapped=self.call(w,q,n,None);self.assertEqual(uncapped,legacy)
   # Explicit capped path must never materialize legacy or uncapped digest.
   with patch.object(GraphView,'view_digest',property(lambda _:(_ for _ in ()).throw(AssertionError('legacy fallback')))),patch.object(S,'stream_view_digest',side_effect=AssertionError('uncapped fallback')):
    for cap in (size,size+1):self.assertEqual(self.call(w,q,n,cap),legacy)
    for cap in (0,64,size-1):
     r=self.call(w,q,n,cap);self.assertEqual(r.reason,'serialized_view_byte_limit');self.assertEqual(r.status,'refused');self.assertFalse(r.independently_certified);self.assertEqual(r.work,legacy.work)
     self.assertIsNone(r.result);self.assertIsNone(r.query_view);self.assertIsNone(r.view_digest);self.assertIsNone(r.audit_receipt);self.assertIsNone(r.view_verification);self.assertIsNone(r.pair_evidence);self.assertFalse(r.execution_permitted)
 def test_early_stop_no_overcap_hash_or_partial_receipt(self):
  w,q=self.fixture(16,1);v=self.view(w,q,16);events=[];hashed=[]
  def chunks(*args,**kwargs):
   events.append('first');yield b'abc';events.append('over');yield memoryview(b'defg');events.append('past');raise AssertionError('continued after cap')
  class Probe:
   def update(self,x):hashed.append(bytes(x))
   def hexdigest(self):raise AssertionError('partial digest finalized')
  with patch.object(B,'canonical_buffered_chunks',side_effect=chunks),patch.object(L,'sha256',return_value=Probe()):
   with self.assertRaises(L.SerializedViewByteLimitExceeded):L.bounded_view_digest(v,max_serialized_bytes=6)
  self.assertEqual(events,['first','over']);self.assertEqual(hashed,[b'abc'])
  # Malformed non-byte/multi-byte/mutable chunks cannot silently undercount.
  for ch in ('text',memoryview(array.array('I',[1])),memoryview(bytearray(b'abc'))):
   with patch.object(B,'canonical_buffered_chunks',return_value=iter((ch,))):
    with self.assertRaises(TypeError):L.bounded_view_digest(v,max_serialized_bytes=100)
 def test_actual_unicode_early_refusal_generates_only_bounded_prefix(self):
  w,q=self.fixture(128,8192,'source_rich');v=self.view(w,q,128);complete_length=len(self.canonical(v));real=B.canonical_buffered_chunks;seen=[];hashed=[]
  def observe(*args,**kwargs):
   for chunk in real(*args,**kwargs):
    seen.append(len(chunk));yield chunk
  class Probe:
   def update(self,x):hashed.append(len(x))
   def hexdigest(self):raise AssertionError('partial canonical digest finalized')
  with patch.object(B,'canonical_buffered_chunks',new=observe),patch.object(L,'sha256',return_value=Probe()):
   with self.assertRaises(L.SerializedViewByteLimitExceeded):L.bounded_view_digest(v,max_serialized_bytes=64)
  self.assertEqual(hashed,seen[:-1]);self.assertLessEqual(sum(hashed),64);self.assertGreater(sum(seen),64)
  self.assertLessEqual(seen[-1],L.CHUNK_BYTES);self.assertLessEqual(sum(seen),64+L.CHUNK_BYTES);self.assertLess(sum(seen),complete_length)

 def test_validation_malformed_and_receipt(self):
  w,q=self.fixture(16,1);v=self.view(w,q,16)
  for bad in (-1,True,False,1.0,'1',L.MAX_SERIALIZED_VIEW_BYTES+1):
   with self.assertRaises(ValueError):L.bounded_view_digest(v,max_serialized_bytes=bad)
   with self.assertRaises(ValueError):LargeCardinalityIntent(q,16,digest_mode='streaming',max_serialized_view_bytes=bad)
  with self.assertRaises(ValueError):LargeCardinalityIntent(q,16,max_serialized_view_bytes=1)
  with self.assertRaises(ValueError):L.bounded_view_digest(object(),max_serialized_bytes=100)
  malformed=replace(v,edges=(replace(v.edges[0],id=['not','typed']),)+v.edges[1:]);self.assertFalse(self.verify(w,malformed,ExtractionBudget(max_work_units=10000),owner=q.owner).ok)
  with self.assertRaises(TypeError):L.bounded_view_digest(malformed,max_serialized_bytes=10**6)
  nan=replace(v,seeds=(SeedHit(v.seeds[0].subject,0,float('nan')),)+v.seeds[1:]);
  with self.assertRaises(ValueError):L.bounded_view_digest(nan,max_serialized_bytes=10**6)
  for d,count,cap in (('bad',1,1),('0'*64,0,1),('0'*64,2,1),('0'*64,True,1),('0'*64,1,True)):
   with self.assertRaises(ValueError):L.DigestByteReceipt(d,count,cap)
  good=self.call(w,q,16,None);cap=len(self.canonical(good.query_view));forged=L.DigestByteReceipt(good.view_digest,cap,cap+1)
  with patch.object(L,'bounded_view_digest',return_value=forged):r=self.call(w,q,16,cap)
  self.assertEqual(r.reason,'streaming_digest_unavailable');self.assertFalse(r.independently_certified);self.assertIsNone(r.query_view);self.assertIsNone(r.audit_receipt)
 def test_zero_view_logical_and_foreign_no_serialization(self):
  w,q=self.fixture(1024,1);legacy=self.call(w,q,1024,None);self.assertTrue(legacy.independently_certified);nbytes=len(self.canonical(legacy.query_view));empty=replace(q,subjects=(next(x for x in w.entities if x.endswith('empty')),));z=self.call(w,empty,1024,None);self.assertEqual(z.result.cardinality,0);size=len(self.canonical(z.query_view));self.assertEqual(self.call(w,empty,1024,size),z);self.assertEqual(self.call(w,empty,1024,size-1).reason,'serialized_view_byte_limit')
  eb=A._shape(10**8,1024);foreign=self.extract(w,empty,eb,owner=q.owner);self.assertTrue(foreign.complete);self.assertTrue(self.verify(w,foreign,eb,owner=q.owner).ok)
  with patch.object(L,'bounded_view_digest',side_effect=AssertionError('unverified view serialized')):
   under=self.call(w,q,1024,nbytes,budget=legacy.charged-1);self.assertFalse(under.independently_certified)
   incomplete=self.call(w,q,1023,nbytes);self.assertFalse(incomplete.independently_certified)
   with patch.object(A,'extract_view',return_value=foreign):r=self.call(w,q,1024,nbytes);self.assertEqual(r.reason,'foreign_requested_view');self.assertIsNone(r.query_view)
  from .stock_resource import intent_fingerprint
  with self.assertRaises(ValueError):intent_fingerprint(LargeCardinalityIntent(q,1024,digest_mode='streaming',max_serialized_view_bytes=nbytes))

if __name__=='__main__':unittest.main()
