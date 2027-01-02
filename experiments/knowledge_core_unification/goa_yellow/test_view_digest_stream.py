import json,unittest,random
from dataclasses import asdict,replace
from unittest.mock import patch
from hashlib import sha256
from .view_digest_stream import stream_view_digest,canonical_view_chunks,MODES
from .extraction import GraphView,GraphRequest,ExtractionBudget,NavigationSeed,NavigationBatch,extract_view,verify_current_view,SeedHit
from .cognitive_menu import dispatch,LargeCardinalityIntent,CardinalityIntent
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual
from .benchmark_large_cardinality_admission import fixture


def rename_fixture(h,w,q,prefix):
    # Unicode including escaping and combining characters; preserve exact IDs,
    # role semantics, lexical order, source labels and topology.
    p=('α😀e\u0301\n\\"\t'*(prefix//8+2))[:prefix]
    rename=lambda x:p+x
    w=h.Map({rename(k):rename(v) for k,v in w.entities.items()},tuple(h.Role(rename(r.name),rename(r.domain),rename(r.target),r.functional) for r in w.roles),tuple(h.Fact(rename(f.key),rename(f.scope),rename(f.subject),rename(f.role),rename(f.obj),rename(f.source)) for f in w.facts))
    q=GraphRequest(rename(q.owner),w.version,rename(q.context),tuple(rename(x) for x in q.roles),q.depth,subjects=tuple(rename(x) for x in q.subjects),expected_scope_version=w.scope_versions[rename(q.context)],domain_dispatch=q.domain_dispatch)
    return w,q


class TestViewDigestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,o,r,b,e,v=load_actual();cls.h=h;cls.Request=r;cls.binding=bind_hkb_read(h.read)
    def assert_canonical(self,v):
        legacy=json.dumps(asdict(v),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
        for mode in MODES:
            self.assertEqual(b''.join(c.encode('utf-8') for c in canonical_view_chunks(v,mode)),legacy)
            self.assertEqual(stream_view_digest(v,mode),v.view_digest);self.assertEqual(stream_view_digest(v,mode),sha256(legacy).hexdigest())
    def test_exact_unicode_actual_current_view(self):
        for n,prefix in ((16,0),(16,1),(16,8192),(8,65536),(4096,1)):
            w,q,spec=fixture(self.h,self.Request,n,'functional_pair',513731);w,q=rename_fixture(self.h,w,q,prefix)
            eb=ExtractionBudget(max_work_units=10**8,max_edges=n,max_rows=n,max_nodes=n+8);v=extract_view(w,q,eb,owner=q.owner)
            self.assertTrue(v.complete);self.assertTrue(verify_current_view(w,v,eb,owner=q.owner).ok);self.assert_canonical(v)
            # Independently complete empty local view and valid truncation.
            empty=replace(q,subjects=(next(x for x in w.entities if x.endswith('empty')),));z=extract_view(w,empty,eb,owner=q.owner);self.assertTrue(z.complete);self.assertFalse(z.edges);self.assert_canonical(z)
            cut=extract_view(w,q,replace(eb,max_edges=0),owner=q.owner);self.assertFalse(cut.complete);self.assert_canonical(cut)
    def test_native_navigation_scores_and_escapes(self):
        w,q,spec=fixture(self.h,self.Request,16,'functional_pair',513731);w,q=rename_fixture(self.h,w,q,17)
        cue=tuple([1.]+[0.]*63);nq=replace(q,subjects=(),cue=cue,active_zones=(0,),min_score=-1.)
        nav=NavigationBatch(q.owner,w.version,q.context,tuple(NavigationSeed(s,0,cue if i%2==0 else tuple([0.,1.]+[0.]*62)) for i,s in enumerate(q.subjects)))
        v=extract_view(w,nq,ExtractionBudget(max_work_units=10000),owner=q.owner,navigation=nav);self.assertTrue(v.complete);self.assertTrue(all(type(s.score) is float for s in v.seeds));self.assert_canonical(v)
        # Exact JSON float canonicalization including negative zero and NaN
        # rejection. Semantic verifier remains separate; no claim token valid.
        z=replace(v,seeds=(SeedHit(v.seeds[0].subject,0,-0.0),)+v.seeds[1:]);self.assert_canonical(z)
        bad=replace(v,seeds=(SeedHit(v.seeds[0].subject,0,float('nan')),)+v.seeds[1:]);
        with self.assertRaises(ValueError):_ = bad.view_digest
        for mode in MODES:
            with self.assertRaises(ValueError):stream_view_digest(bad,mode)
    def test_public_result_and_receipt_parity(self):
        for n,prefix in ((16,1),(128,8192),(16,65536),(1024,1)):
            w,q,spec=fixture(self.h,self.Request,n,'source_rich',513731);w,q=rename_fixture(self.h,w,q,prefix)
            for intent in (LargeCardinalityIntent(q,n),*((CardinalityIntent(q),) if n<=512 else ())):
                original=dispatch(w,intent,budget=n*10000,hkb_binding=self.binding);self.assertTrue(original.independently_certified)
                for mode in MODES:
                    with patch.object(GraphView,'view_digest',property(lambda v,m=mode:stream_view_digest(v,m))):
                        other=dispatch(w,intent,budget=n*10000,hkb_binding=self.binding)
                    self.assertEqual(other,original)
    def test_actual_control_character_names(self):
        x='x\x00\u2028\u2029\r\b\f/';y='y\u00ad\u200d';h=self.h
        w=h.Map({x:'T',y:'T'},(h.Role(x,'T','T',False),),(h.Fact(x,'C',x,x,y,y),))
        q=self.Request(x,w.version,'C',(x,),1,subjects=(x,),expected_scope_version=w.scope_versions['C'])
        v=extract_view(w,q,ExtractionBudget(max_work_units=1000),owner=q.owner)
        self.assertTrue(v.complete);self.assertTrue(verify_current_view(w,v,ExtractionBudget(max_work_units=1000),owner=q.owner).ok);self.assert_canonical(v)

    def test_lazy_and_record_never_build_aggregate_asdict(self):
        from . import view_digest_stream as S
        w,q,spec=fixture(self.h,self.Request,128,'functional_pair',651371);w,q=rename_fixture(self.h,w,q,8192)
        v=extract_view(w,q,ExtractionBudget(max_work_units=10000),owner=q.owner);expected=v.view_digest
        with patch.object(S,'asdict',side_effect=AssertionError('aggregate dataclass conversion')):
            self.assertEqual(stream_view_digest(v,'lazy_fields'),expected)
            self.assertEqual(stream_view_digest(v,'record_chunks'),expected)
            with self.assertRaises(AssertionError):stream_view_digest(v,'asdict_iter')

    def test_random_actual_current_views(self):
        for i in range(32):
            n=16+i;w,q,spec=fixture(self.h,self.Request,n,('cycle_typed','functional_pair','multi_source','mixed','source_rich','single_subject')[i%6],613137+i);w,q=rename_fixture(self.h,w,q,i%19)
            v=extract_view(w,q,ExtractionBudget(max_work_units=100000),owner=q.owner);self.assertTrue(v.complete);self.assert_canonical(v)

if __name__=='__main__':unittest.main()
