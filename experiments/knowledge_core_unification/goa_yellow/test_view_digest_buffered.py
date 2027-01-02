import json,unittest,random
from dataclasses import asdict,replace
from unittest.mock import patch
from hashlib import sha256
from .view_digest_buffered import canonical_buffered_chunks,buffered_view_digest,POLICIES,_bound,_prepare
from .extraction import GraphView,ExtractionBudget,extract_view,verify_current_view,SeedHit,NavigationSeed,NavigationBatch
from .cognitive_menu import dispatch,LargeCardinalityIntent
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual
from .benchmark_large_cardinality_admission import fixture
from .test_view_digest_stream import rename_fixture

class TestBufferedDigest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  h,o,r,b,e,v=load_actual();cls.h=h;cls.Request=r;cls.binding=bind_hkb_read(h.read)
 def parity(self,v,policies):
  legacy=json.dumps(asdict(v),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
  for cap,rows in policies:
   # Every emitted chunk ≤ conservative configured UTF8 cap, including long
   # string split; not a bound on Python allocation or input query memory.
   chunks=list(canonical_buffered_chunks(v,max_batch_bytes=cap,max_batch_rows=rows));self.assertTrue(all(len(c)<=cap for c in chunks));self.assertEqual(b''.join(chunks),legacy)
  for name in POLICIES:self.assertEqual(buffered_view_digest(v,name),sha256(legacy).hexdigest());self.assertEqual(buffered_view_digest(v,name),v.view_digest)
 def fixture(self,n,prefix,f='functional_pair',seed=711137):
  w,q,_=fixture(self.h,self.Request,n,f,seed);return rename_fixture(self.h,w,q,prefix)
 def view(self,w,q,n):
  eb=ExtractionBudget(max_work_units=10**8,max_edges=n,max_rows=n,max_nodes=n+16);v=extract_view(w,q,eb,owner=q.owner);self.assertTrue(v.complete);self.assertTrue(verify_current_view(w,v,eb,owner=q.owner).ok);return v
 def test_long_actual_unicode_and_slot_arrays(self):
  for n,prefix in ((16,1),(128,8192),(8,65536),(4096,1)):
   w,q=self.fixture(n,prefix);v=self.view(w,q,n);self.parity(v,tuple(POLICIES.values()))
 def test_exact_chunk_boundaries_and_control_characters(self):
  for n,prefix in ((9,0),(16,17),(17,127),(32,16),(33,33),(65,63)):
   w,q=self.fixture(n,prefix);v=self.view(w,q,n);self.parity(v,((64,1),(127,3),(256,32),(1024,64),(16384,32),(65536,64)))
  h=self.h;x='a\\"\n\x00\u2028\u2029\r\b\f😀e\u0301';y='y\u00ad\u200d';w=h.Map({x:'T',y:'T'},(h.Role(x,'T','T',False),),(h.Fact(x,'C',x,x,y,y),));q=self.Request(x,w.version,'C',(x,),1,subjects=(x,),expected_scope_version=w.scope_versions['C']);self.parity(self.view(w,q,1),((64,1),(127,3)))
 def test_scalar_bound_and_float_canonical(self):
  rng=random.Random(711141)
  values=[None,True,False,0,1,-1,2**4096,-2**4096,-0.0,1e-300,1.7976931348623157e308,'','😀','\x00'*32]
  alphabet='abc😀α\u2028\u0000\\"\n\t\r\b\f\u0301'
  for i in range(500):values.extend((rng.randint(-10**30,10**30),rng.uniform(-1e100,1e100),''.join(rng.choice(alphabet) for _ in range(rng.randrange(200)))))
  for x in values:self.assertLessEqual(len(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')),_bound(x))
  w,q=self.fixture(16,1);cue=tuple([1.]+[0.]*63);nq=replace(q,subjects=(),cue=cue,active_zones=(0,),min_score=-1.);nav=NavigationBatch(q.owner,w.version,q.context,tuple(NavigationSeed(s,0,cue) for s in q.subjects));v=extract_view(w,nq,ExtractionBudget(max_work_units=10000),owner=q.owner,navigation=nav);self.assertTrue(v.complete);self.parity(v,((64,1),(127,3)))
  z=replace(v,seeds=(SeedHit(v.seeds[0].subject,0,-0.0),)+v.seeds[1:]);self.parity(z,((64,1),(127,3)))
  bad=replace(z,seeds=(SeedHit(z.seeds[0].subject,0,float('nan')),)+z.seeds[1:]);
  for p in POLICIES:
   with self.assertRaises(ValueError):buffered_view_digest(bad,p)
 def test_fixed_record_bound_and_random_current_views(self):
  for i in range(48):
   n=8+i;w,q=self.fixture(n,i,('cycle_typed','functional_pair','multi_source','mixed','source_rich','single_subject')[i%6],711143+i);v=self.view(w,q,n)
   for e in (*v.edges,*v.seeds,v.cost):
    obj,bound=_prepare(e);self.assertLessEqual(len(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')),bound)
   self.parity(v,((256,7),(16384,32),(65536,64)))
 def test_actual_complete_zero_partial_and_public_result(self):
  for n,prefix in ((8,65536),(128,8192),(4096,1)):
   w,q=self.fixture(n,prefix,'source_rich');legacy=dispatch(w,LargeCardinalityIntent(q,n),budget=n*10000,hkb_binding=self.binding);self.assertTrue(legacy.independently_certified)
   for p in POLICIES:
    with patch.object(GraphView,'view_digest',property(lambda view,m=p:buffered_view_digest(view,m))):r=dispatch(w,LargeCardinalityIntent(q,n),budget=n*10000,hkb_binding=self.binding)
    self.assertEqual(r,legacy)
   eb=ExtractionBudget(max_work_units=10**8,max_edges=n,max_rows=n,max_nodes=n+16);zero=replace(q,subjects=(next(x for x in w.entities if x.endswith('empty')),));z=extract_view(w,zero,eb,owner=q.owner);self.assertTrue(z.complete);self.assertFalse(z.edges);self.parity(z,tuple(POLICIES.values()))
   cut=extract_view(w,q,replace(eb,max_edges=0),owner=q.owner);self.assertFalse(cut.complete);self.parity(cut,tuple(POLICIES.values()))
 def test_actual_encoder_batch_bound_not_just_output_chunks(self):
  from . import view_digest_buffered as B
  w,q=self.fixture(128,8192);v=self.view(w,q,128);expected=v.view_digest
  for policy,(cap,rows) in POLICIES.items():
   class Checked(json.JSONEncoder):
    def encode(self,x):
     if type(x) is list:assert len(x)<=rows
     s=super().encode(x);assert len(s.encode('utf-8'))<=cap
     return s
   with patch.object(B,'_encoder',return_value=Checked(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)):
    self.assertEqual(buffered_view_digest(v,policy),expected)

 def test_invalid_policy(self):
  w,q=self.fixture(16,1);v=self.view(w,q,16)
  for cap,rows in ((63,1),(True,1),(1<<21,1),(64,0),(64,257),(64,True)):
   with self.assertRaises(ValueError):tuple(canonical_buffered_chunks(v,max_batch_bytes=cap,max_batch_rows=rows))
  for p in (None,True,'auto','record_chunks'):
   with self.assertRaises(ValueError):buffered_view_digest(v,p)

if __name__=='__main__':unittest.main()
