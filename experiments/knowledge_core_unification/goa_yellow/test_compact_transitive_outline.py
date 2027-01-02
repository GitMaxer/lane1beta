"""Actual guarded U16 source-only compact outline equivalence and controls."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns,process_time_ns
from copy import deepcopy
import json,os,unittest,sys
from experiments.knowledge_core_unification.goa_yellow import test_transitive_witness_outline as original
from experiments.knowledge_core_unification.goa_yellow import compact_transitive_outline as C
from experiments.knowledge_core_unification.goa_yellow import transitive_witness_outline as O

OUT=os.environ.get('GOA_COMPACT_OUTLINE_RESULTS')
ROWS=[]
W=1_000_000
BIG=O.OutlineBudget(max_nodes=512,max_receipts=256,max_leaf_uses=1024,max_alternatives=512,max_missing_guards=1024,
                    max_compact_entries=2048,max_law_metadata=4096,max_payload_bytes=262144)

def digest(p):
    data=json.dumps(p,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode('utf8')
    return sha256(data).hexdigest(),len(data)

def body(wire):return json.loads(wire[len(C.MAGIC)+512:])
def rewrite(o,edit,*,rawcue=None):
    b=body(o.wire);edit(b)
    prefix=o.wire[:len(C.MAGIC)+512] if rawcue is None else C.MAGIC+rawcue
    data=prefix+json.dumps(b,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    return replace(o,wire=data,seal=sha256(data).hexdigest(),sealed_payload_bytes=len(data))

@unittest.skipUnless(original.ROOT,'requires pinned actual HKB')
class TestCompact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original.TestOutline.setUpClass();cls.t=original.TestOutline()
    @classmethod
    def tearDownClass(cls):
        original.TestOutline.tearDownClass()
    def args(self,w,p,target,**extra):
        kw=dict(expected_world=w,selected_object=target,input64=self.t.cue,total_work_units=W,budget=self.t.full,outline_budget=BIG)
        kw.update(extra);return kw
    def new(self,w,q,laws,p,result,target,**kw):
        return C.build_compact_outline(self.t.b,w,p,q,laws,result,**self.args(w,p,target,**kw))
    def old(self,w,q,laws,p,result,target,**kw):
        return O.build_transitive_outline(self.t.b,w,p,q,laws,result,**self.args(w,p,target,**kw))
    def checknew(self,w,q,laws,p,result,target,o,**kw):
        return C.verify_compact_outline(self.t.b,w,p,q,laws,result,o,**self.args(w,p,target,**kw))
    def checkold(self,w,q,laws,p,result,target,o,**kw):
        return O.verify_transitive_outline(self.t.b,w,p,q,laws,result,o,**self.args(w,p,target,**kw))
    def pair(self,w,q,laws,p,result,target):
        rc=self.new(w,q,laws,p,result,target);rv=self.old(w,q,laws,p,result,target)
        self.assertEqual(rc.status.startswith('qualified'),rv.status.startswith('qualified'))
        if rv.outline is None:return rv,rc,None,None,None
        self.assertIsNotNone(rc.outline,rc.reason)
        c=rc.outline;v=rv.outline
        self.assertFalse(any((c.execution_permitted,c.write_permitted,c.source_authenticated,c.candidate_mapping_verified,c.current_native_cut_authenticated,c.production_association_permitted,c.hkb_support_qualified,c.empirical_law_authority)))
        d=C.decode_compact_outline(c.wire,total_work_units=W,outline_budget=BIG)
        self.assertTrue(d.ok,d.reason)
        self.assertEqual(digest(d.semantic_payload),(v.seal,v.sealed_payload_bytes))
        self.assertEqual(c.wire[len(C.MAGIC):len(C.MAGIC)+512],self.t.cue)
        self.assertEqual((c.closure_work,c.expansion_work,c.selected_witness_work),(v.closure_work,v.expansion_work,v.selected_witness_work))
        cv=self.checknew(w,q,laws,p,result,target,c);vv=self.checkold(w,q,laws,p,result,target,v)
        self.assertTrue(cv.ok,cv.reason);self.assertTrue(vv.ok,vv.reason)
        return rv,rc,vv,cv,d
    def test_predeclared_actual_panels_lossless_same_caps(self):
        h=self.t.h;F=self.t.fixture
        panels=[
            ('single_observed',F(h,3,[],terminal=False,extra=(('x0','h0','x2','literal'),)),('x2',)),
            ('single_conditional',F(h,3,[(0,1)]),('x1',)),
            ('typed_guarded',self.t.typed_guarded(),('x1','x3','x4')),
            ('nonempty_root_cycle',F(h,6,[],roles_n=3,terminal=False,ternary=True,extra=(('x0','h1','x1','one'),('x1','h2','x2','two'),('x2','h0','x0','three'),('x0','h0','x4','direct'),('x4','h2','x5','four'))),('x0','x4','x5')),
            ('reused_same_group',F(h,3,[],terminal=False,extra=(('x0','edge','x0','same-group'),('x0','edge','x0','same-group')),other_laws=(h.Law('actual-double',('edge','edge'),'h1'),)),('x0',)),
            ('branch_cycle',F(h,12,[(0,1),(0,2),(1,3),(2,3),(3,4),(4,5),(5,3),(5,10),(10,11)],roles_n=3,ternary=True),('x3','x10','x11')),
        ]
        for n in (6,12,24,40):
            panels.append((f'chain_{n}',F(h,n,[(i,i+1) for i in range(n-1)],fit=True),(f'x{n-1}',f'x{n//2}')))
        # Same exact selected value from current actual map; multiple selected
        # targets evaluated separately, not a purported shared-root API.
        nsuccess=0
        for label,(w,q,laws),targets in panels:
            a,p=self.t.solve(self.t.b,w,q,laws); self.assertTrue(a.complete,(label,a.status,a.reason))
            for target in targets:
                rv,rc,vv,cv,d=self.pair(w,q,laws,p,a.result,target)
                common=dict(case=label,target=target,closure_status=a.status,closure_read_work=a.work,
                            v1_reason=rv.reason,v2_reason=rc.reason,observed_alternatives=len(a.result.values))
                if rv.outline is None:
                    ROWS.append(dict(common,accepted=False,v1_build_work=rv.work,v2_build_work=rc.work));continue
                nsuccess+=1;v=rv.outline;c=rc.outline
                b=body(c.wire)
                ROWS.append(dict(common,accepted=True,v1_bytes=v.sealed_payload_bytes,v2_bytes=c.sealed_payload_bytes,
                    v1_build_work=rv.work,v2_build_work=rc.work,v1_export_work=rv.export_work,v2_export_work=rc.export_work,
                    v1_verify_work=vv.work,v2_verify_work=cv.work,v2_decode_work=d.work,v2_semantic_work=cv.semantic_comparison_work,
                    actual_facts=len(v.facts),ordered_actual_occurrences=len(v.receipt_uses),node_count=len(v.nodes),
                    law_uses=len(v.laws),distinct_declared_laws=len(b[2]),interned_exact_texts=len(b[0]),same_semantic_payload=True))
        self.assertGreaterEqual(nsuccess,15)
    def test_atomic_caps_stale_foreign_and_authority(self):
        w,q,laws=self.t.typed_guarded();a,p=self.t.solve(self.t.b,w,q,laws);r=self.new(w,q,laws,p,a.result,'x3');o=r.outline
        d=C.decode_compact_outline(o.wire,total_work_units=W,outline_budget=BIG)
        good=self.checknew(w,q,laws,p,a.result,'x3',o);self.assertTrue(good.ok)
        for cap in (0,1,512,r.work//2,r.work-1):
            z=self.new(w,q,laws,p,a.result,'x3',total_work_units=cap)
            self.assertIsNone(z.outline);self.assertLessEqual(z.work,cap)
        self.assertEqual(self.new(w,q,laws,p,a.result,'x3',total_work_units=r.work),r)
        for cap in (0,1,d.work-1):
            z=C.decode_compact_outline(o.wire,total_work_units=cap,outline_budget=BIG);self.assertFalse(z.ok);self.assertIsNone(z.semantic_payload);self.assertLessEqual(z.work,cap)
        self.assertEqual(C.decode_compact_outline(o.wire,total_work_units=d.work,outline_budget=BIG),d)
        self.assertTrue(self.checknew(w,q,laws,p,a.result,'x3',o,total_work_units=good.work).ok)
        self.assertFalse(self.checknew(w,q,laws,p,a.result,'x3',o,total_work_units=good.work-1).ok)
        for k,v in (('max_nodes',1),('max_receipts',1),('max_leaf_uses',1),('max_alternatives',1),('max_missing_guards',1),('max_compact_entries',1),('max_law_metadata',1),('max_payload_bytes',o.sealed_payload_bytes-1)):
            caps=replace(BIG,**{k:v})
            self.assertIsNone(self.new(w,q,laws,p,a.result,'x3',outline_budget=caps).outline)
            if k not in ('max_compact_entries',):
                self.assertFalse(C.decode_compact_outline(o.wire,total_work_units=W,outline_budget=caps).ok)
        caps=replace(BIG,max_payload_bytes=o.sealed_payload_bytes)
        self.assertEqual(self.new(w,q,laws,p,a.result,'x3',outline_budget=caps),r)
        self.assertTrue(self.checknew(w,q,laws,p,a.result,'x3',o,outline_budget=caps).ok)
        clone=self.t.h.Map(dict(w.entities),w.roles,w.facts)
        self.assertEqual(clone.version,w.version)
        self.assertFalse(self.checknew(clone,q,laws,p,a.result,'x3',o,expected_world=w).ok)
        moved=w.revise(add=(self.t.h.Fact('aba-insertion',p.context,'x0','edge','x4','external'),))
        aba=moved.revise(retract=('aba-insertion',));self.assertEqual(aba.version,w.version)
        self.assertFalse(self.checknew(aba,q,laws,p,a.result,'x3',o,expected_world=w).ok)
        self.assertFalse(self.checknew(moved,q,laws,p,a.result,'x3',o).ok)
        for changed in (replace(o,source_authenticated=True),replace(o,execution_permitted=0),replace(o,export_work=True),replace(o,version='x'),replace(o,sealed_payload_bytes=o.sealed_payload_bytes-1)):
            self.assertFalse(self.checknew(w,q,laws,p,a.result,'x3',changed).ok)
        for bad in (None,'not-an-endpoint',('x1','x2')):
            self.assertIsNone(self.new(w,q,laws,p,a.result,bad).outline)
        bogus=replace(self.t.b)
        self.assertIsNone(C.build_compact_outline(bogus,w,p,q,laws,a.result,**self.args(w,p,'x3')).outline)
        ROWS.append(dict(control='caps_stale_authority',build_exact_work=r.work,decode_exact_work=d.work,verify_exact_work=good.work,
            exact_payload_bytes=o.sealed_payload_bytes,smaller_work_caps=5,decode_caps=3,shape_caps=8,
            identity_stale_authority_controls=9,no_partial=True))
    def test_adversarial_wire_inventory_and_current_replay(self):
        w,q,laws=self.t.typed_guarded();a,p=self.t.solve(self.t.b,w,q,laws);o=self.new(w,q,laws,p,a.result,'x3').outline
        # HEAD indices: snap0, cat1, query2, result3, selected4,
        # selected status5, rank6, bound7, alternatives8, root9, nodes10,
        # facts11, uses12.
        bad=[]
        bad.append(('unused_text',lambda b:b[0].append('unused-external')))
        bad.append(('duplicate_text',lambda b:b[0].append(b[0][0])))
        bad.append(('foreign_text_index',lambda b:b[1][0].__setitem__(0,999999)))
        bad.append(('noncanonical_text_order',lambda b:b[1][0].__setitem__(0,1)))
        bad.append(('wrong_node_root',lambda b:b[1].__setitem__(9,0)))
        bad.append(('dangling_child',lambda b:b[1][10][-1][4].__setitem__(0,999999)))
        bad.append(('dangling_fact',lambda b:b[1][12][0].__setitem__(4,999999)))
        bad.append(('missing_use',lambda b:b[1][12].pop()))
        bad.append(('permuted_uses',lambda b:b[1][12].reverse()))
        bad.append(('duplicate_fact',lambda b:b[1][11].append(deepcopy(b[1][11][0]))))
        bad.append(('unused_declaration',lambda b:b[2].append(deepcopy(b[2][0]))))
        bad.append(('dangling_decl',lambda b:b[3][0].__setitem__(1,999999)))
        bad.append(('missing_law_use',lambda b:b[3].pop()))
        bad.append(('missing_selected',lambda b:b[1][8].clear()))
        bad.append(('bool_rank',lambda b:b[1].__setitem__(6,True)))
        for key,edit in bad:
            z=rewrite(o,edit)
            d=C.decode_compact_outline(z.wire,total_work_units=W,outline_budget=BIG)
            self.assertFalse(d.ok,(key,d.reason))
            self.assertIsNone(d.semantic_payload)
            v=self.checknew(w,q,laws,p,a.result,'x3',z);self.assertFalse(v.ok,(key,v.reason))
        # Valid detached syntax cannot establish current owner/source/cue.
        # Mutate owner string in table; all same refs still internally agree.
        valid=[]
        valid.append(('foreign_owner',rewrite(o,lambda b:b[0].__setitem__(0,'foreign-owner'))))
        valid.append(('new_cue',rewrite(o,lambda b:None,rawcue=bytes(512))))
        valid.append(('different_source',rewrite(o,lambda b:b[0].__setitem__(b[0].index('e0'),'external-group'))))
        data=o.wire+b' '
        valid.append(('noncanonical_whitespace',replace(o,wire=data,seal=sha256(data).hexdigest(),sealed_payload_bytes=len(data))))
        for key,z in valid:
            d=C.decode_compact_outline(z.wire,total_work_units=W,outline_budget=BIG)
            self.assertTrue(d.ok,(key,d.reason))
            self.assertFalse(self.checknew(w,q,laws,p,a.result,'x3',z).ok,key)
        self.assertFalse(self.checknew(w,q,laws,p,a.result,'x3',replace(o,seal='0'*64)).ok)
        with self.assertRaises(ValueError):self.t.old_bridge(None,a.result,cue64=self.t.qcue,operator='outline',uncertainty=1.)
        with self.assertRaisesRegex(ValueError,'bounded ordered fact pins'):
            self.t.Request(O.SnapshotPin(p.owner,p.generation,p.context,p.scope_version),self.t.cue,'outline_wrong_type','derived',1.,(o,),o.seal)
        ROWS.append(dict(control='adversarial_wire',decode_and_replay_refusals=len(bad),internally_valid_current_replay_refusals=len(valid),
            digest_refused=True,stock_request_refused=True))
    def test_unicode_actual_source_fit_and_unsupported(self):
        # Actual typed HKB source groups / law declarations with UTF-8 and
        # JSON escapes. Independent verbose semantic SHA must still match.
        h=self.t.h
        w,q,laws=self.t.fixture(h,4,[(0,1),(1,2)],extra=(('x2','edge','x3','grüp "α" / \\ tab'),))
        laws=tuple(replace(l,sources=('déclaration "α"','source \\ β'),fit_versions=(('scope',w.scope_versions['scope']),)) for l in laws)
        a,p=self.t.solve(self.t.b,w,q,laws);self.assertTrue(a.complete)
        rv,rc,vv,cv,d=self.pair(w,q,laws,p,a.result,'x3');self.assertIsNotNone(rc.outline)
        self.assertIn('grüp "α" / \\ tab',body(rc.outline.wire)[0])
        self.assertIn('déclaration "α"',body(rc.outline.wire)[0])
        self.assertTrue(cv.ok);self.assertFalse(rc.outline.empirical_law_authority)
        # Exact byte ceiling is useful: same compact output fits, verbose
        # cannot fit identical accepted transport byte bound.
        small=replace(BIG,max_payload_bytes=rc.outline.sealed_payload_bytes)
        self.assertIsNone(self.old(w,q,laws,p,a.result,'x3',outline_budget=small).outline)
        self.assertEqual(self.new(w,q,laws,p,a.result,'x3',outline_budget=small),rc)
        new=w.revise(add=(h.Fact('external-fit-revision','scope','x0','edge','x3','external'),))
        self.assertFalse(self.checknew(new,q,laws,p,a.result,'x3',rc.outline).ok)
        from experiments.knowledge_core_unification.goa_yellow.observed_conjunctive import PatternIntent,PatternVariable,PatternAtom
        from experiments.knowledge_core_unification.goa_yellow.observed_distinct_sources import DistinctSourceIntent
        from experiments.knowledge_core_unification.goa_yellow.observed_source_capacity import qualify_source_capacity
        pw=PatternIntent(p.owner,w.version,p.context,p.scope_version,(PatternVariable('a','T',('x0',)),PatternVariable('b','T',('x1',))), (PatternAtom('a','edge','b'),))
        ag=qualify_source_capacity(self.t.b,w,DistinctSourceIntent(pw,('x0','x1')),budget=100000)
        self.assertTrue(ag.capacity_independently_verified)
        z=self.new(w,q,laws,p,ag,'x3')
        self.assertIsNone(z.outline);self.assertEqual(z.reason,'unsupported_nontransitive_or_aggregate_result')
        empty,qq,ll=self.t.fixture(h,3,[],terminal=False);e,pp=self.t.solve(self.t.b,empty,qq,ll)
        self.assertTrue(e.complete);self.assertEqual(e.status,'unknown')
        self.assertIsNone(self.new(empty,qq,ll,pp,e.result,'x0').outline)
        ROWS.append(dict(control='unicode_fit_and_unsupported',v1_bytes=rv.outline.sealed_payload_bytes,v2_bytes=rc.outline.sealed_payload_bytes,
                         same_semantic_payload=True,actual_fit_revision_refused=True,same_byte_cap_verbose_refused=True,
                         actual_qualified_aggregate_refused=True,actual_unknown_refused=True))
    def test_paired_timing_no_speed_claim(self):
        for label,(w,q,laws),target in [('typed',self.t.typed_guarded(),'x3'),
             ('chain24',self.t.fixture(self.t.h,24,[(i,i+1) for i in range(23)],fit=True),'x23')]:
            a,p=self.t.solve(self.t.b,w,q,laws);rv,rc,vv,cv,d=self.pair(w,q,laws,p,a.result,target)
            self.assertIsNotNone(rv.outline,(label,rv.reason))
            vals={k:[] for k in ('v1_build','v2_build','v1_verify','v2_verify')};cpu={k:[] for k in vals}
            fs={'v1_build':lambda:self.old(w,q,laws,p,a.result,target),
                'v2_build':lambda:self.new(w,q,laws,p,a.result,target),
                'v1_verify':lambda:self.checkold(w,q,laws,p,a.result,target,rv.outline),
                'v2_verify':lambda:self.checknew(w,q,laws,p,a.result,target,rc.outline)}
            for i in range(21):
                keys=tuple(fs);keys=keys if i%2==0 else keys[::-1]
                for k in keys:
                    start=perf_counter_ns();cpu_start=process_time_ns();z=fs[k]();cpu_elapsed=process_time_ns()-cpu_start;elapsed=perf_counter_ns()-start
                    self.assertTrue(z.ok if 'verify' in k else z.outline is not None)
                    vals[k].append(elapsed);cpu[k].append(cpu_elapsed)
            ROWS.append(dict(control='descriptive_timing',case=label,repetitions=21,median_ns={k:median(v) for k,v in vals.items()},all_ns=vals,median_cpu_ns={k:median(v) for k,v in cpu.items()},all_cpu_ns=cpu))

if __name__=='__main__':
    s=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestCompact))
    if OUT:
        Path(OUT).write_text(json.dumps(dict(tests_run=s.testsRun,success=s.wasSuccessful(),skips=len(s.skipped),
            proof_sha=original.TestOutline.proof_sha,rows=ROWS),indent=2)+'\n')
    sys.exit(0 if s.wasSuccessful() and not s.skipped else 1)
