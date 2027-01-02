"""Actual pinned U16 non-executing transitive diagnostic tests, no native."""
import os,sys,unittest,importlib.util,json
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch
ROOT=os.environ.get('GOA_HKB_ULTIMATE_CORE')
OUT=os.environ.get('GOA_TRANSITIVE_OUTLINE_RESULTS')
HERE=Path(__file__).parent
ROWS=[]
PKG='experiments.knowledge_core_unification.goa_yellow.'
@unittest.skipUnless(ROOT,'requires actual pinned HKB core')
class TestOutline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._native_modules_before=frozenset(n for n in sys.modules if n.startswith(('ziwago','torch')))
        from experiments.knowledge_core_unification.goa_yellow.test_transitive_copy_scc import fixture,solve,FULL
        from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
        from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
        from experiments.knowledge_core_unification.goa_yellow.transitive_copy_scc import expand_transitive_witness
        from experiments.knowledge_core_unification.goa_yellow.recursive_reasoning import certified_recursive_read
        from experiments.knowledge_core_unification.goa_yellow.recursive_handoff import recursive_envelope,verify_recursive_envelope
        from experiments.knowledge_core_unification.goa_yellow.goa_native import cue_bytes,Request
        from experiments.knowledge_core_unification.goa_yellow.goa_native_bridge import request_from_reason
        from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogBudget,caller_catalog_pin
        cls.h=load_core(ROOT);cls.b=bind_hkb_read(cls.h.read);cls.fixture=staticmethod(fixture);cls.solve=staticmethod(solve);cls.full=FULL
        cls.expand=staticmethod(expand_transitive_witness);cls.generic=staticmethod(certified_recursive_read);cls.old_envelope=staticmethod(recursive_envelope);cls.old_verify=staticmethod(verify_recursive_envelope)
        cls.CB=CatalogBudget();cls.pin=staticmethod(caller_catalog_pin);cls.Request=Request;cls.old_bridge=staticmethod(request_from_reason)
        # Exact existing cue syntax; no actual native C, zone or candidate here.
        cls.qcue=(1.,-0.)+(0.,)*62;cls.cue=cue_bytes(cls.qcue)
        name=PKG+'transitive_witness_outline'
        try:
            from experiments.knowledge_core_unification.goa_yellow import transitive_witness_outline as O
        except ImportError:
            spec=importlib.util.spec_from_file_location(name,HERE/'transitive_witness_outline.py')
            O=importlib.util.module_from_spec(spec);sys.modules[name]=O;spec.loader.exec_module(O)
        cls.O=O
        cls.proof_sha=sha256(Path(sys.modules[PKG+'transitive_copy_scc'].__file__).read_bytes()).hexdigest()
    @classmethod
    def tearDownClass(cls):
        after=frozenset(n for n in sys.modules if n.startswith(('ziwago','torch')))
        assert not after-cls._native_modules_before,('new native execution imports',sorted(after-cls._native_modules_before))
    def build(self,w,q,laws,p,result,selected,**kw):
        base=dict(expected_world=w,selected_object=selected,input64=self.cue,total_work_units=1000000,budget=self.full)
        base.update(kw);return self.O.build_transitive_outline(self.b,w,p,q,laws,result,**base)
    def verify(self,w,q,laws,p,result,selected,outline,**kw):
        base=dict(expected_world=w,selected_object=selected,input64=self.cue,total_work_units=1000000,budget=self.full)
        base.update(kw);return self.O.verify_transitive_outline(self.b,w,p,q,laws,result,outline,**base)
    def flags(self,o):
        self.assertTrue(o.cue_syntax_only and o.logical_order_only and o.complete_current_closure and o.selected_witness_replayed)
        self.assertFalse(any((o.empirical_law_authority,o.hkb_support_qualified,o.source_authenticated,o.current_native_cut_authenticated,o.candidate_mapping_verified,o.production_association_permitted,o.execution_permitted,o.write_permitted)))
    def refused(self,r):
        self.assertEqual(r.status,'refused');self.assertIsNone(r.outline)
        self.assertFalse(r.execution_permitted or r.write_permitted)
        self.assertEqual(r.work,r.closure_work+r.expansion_work+r.selected_witness_work+r.export_work+r.unreceipted_phase_grant)
    def typed_guarded(self):
        return self.fixture(self.h,6,[(0,1),(1,2),(2,3)],guarded=True,guards=((0,'yes'),(1,'no'),(2,'yes')),
                extra=(('x1','p','y1','typed-a'),('y1','q','x2','typed-b'),('x2','h1','x4','direct-mutual')))
    def test_exact_current_typed_receipt_order_against_generic_bridge(self):
        w,q,laws=self.typed_guarded();a,p=self.solve(self.b,w,q,laws);result=a.result;version=w.version
        r=self.build(w,q,laws,p,result,'x3');self.assertIsNotNone(r.outline,r.reason);o=r.outline
        self.flags(o);self.assertEqual(o.input64,self.cue);self.assertFalse(o.unique_value)
        self.assertEqual(o.selected_status,'conditional_law');self.assertLessEqual(o.selected_rank,o.selected_rank_bound)
        self.assertEqual([(x.object,x.status,x.rank_bound) for x in o.alternatives],[(x.object,x.status,x.rank_bound) for x in result.values])
        self.assertEqual(o.missing_guards,result.missing_guards)
        expected=(('premise','x0','edge','x1'),('guard','x0','g','yes'),('premise','x1','p','y1'),('premise','y1','q','x2'),('premise','x2','edge','x3'),('guard','x2','g','yes'))
        actual=tuple((u.kind,o.facts[u.fact_index].fact.subject,o.facts[u.fact_index].fact.predicate,o.facts[u.fact_index].fact.object) for u in o.receipt_uses)
        self.assertEqual(actual,expected)
        self.assertEqual([(f.domain,f.target_type) for f in o.facts if f.fact.predicate in ('p','q')],[('T','U'),('U','T')])
        self.assertTrue(all(f.fact.version==w.version and f.fact.scope_version==w.scope_versions[p.context] and w.records[f.fact.id].source==f.source_group for f in o.facts))
        # Strong existing generic exact recursive envelope is separately
        # current-qualified; the two proofs may choose different law ranks.
        old=self.generic(self.b,w,p,q,laws,total_work_units=1000000,budget=self.full)
        self.assertTrue(old.complete)
        e=self.old_envelope(self.b,w,p,q,laws,old.result,selected_object='x3',cue64=self.qcue,verification_budget=self.full,catalog_budget=self.CB)
        self.assertEqual(tuple(f.fact.key for f in e.receipts),tuple(f.fact.key for f in o.facts))
        self.assertEqual([(x.object,x.status=='observed') for x in e.alternatives],[(x.object,x.status=='observed') for x in o.alternatives])
        self.assertFalse(e.production_association_permitted or e.execution_permitted)
        self.assertFalse(self.old_verify(self.b,w,p,q,laws,result,o,selected_object='x3',cue64=self.qcue,verification_budget=self.full,catalog_budget=self.CB))
        with self.assertRaises(ValueError):self.old_envelope(self.b,w,p,q,laws,result,selected_object='x3',cue64=self.qcue,verification_budget=self.full,catalog_budget=self.CB)
        with self.assertRaises(ValueError):self.old_bridge(None,result,cue64=self.qcue,operator='outline',uncertainty=1.)
        with self.assertRaisesRegex(ValueError,'bounded ordered fact pins'):self.Request(o.snapshot,o.input64,'outline_wrong_type','derived',1.,(o,),o.seal)
        fresh=self.verify(w,q,laws,p,result,'x3',o);self.assertTrue(fresh.ok,fresh.reason)
        self.assertEqual(r.work,r.closure_work+r.expansion_work+r.selected_witness_work+r.export_work)
        self.assertEqual(fresh.work,r.work+o.sealed_payload_bytes+64)
        self.assertEqual(w.version,version)
        ROWS.append(dict(case='typed_guarded_generic_control',selected_rank=o.selected_rank,rank_bound=o.selected_rank_bound,generic_rank=e.selected_rank,
            distinct_facts=len(o.facts),ordered_actual_uses=len(o.receipt_uses),nodes=len(o.nodes),alternatives=len(o.alternatives),same_ordered_actual_fact_pins=True,
            same_alternative_statuses=True,closure_read_work=a.work,generic_read_work=old.work,outline_work=r.work,closure_work=r.closure_work,
            expansion_work=r.expansion_work,selected_verification_work=r.selected_witness_work,export_work=r.export_work,payload_bytes=o.sealed_payload_bytes,check_work=fresh.work))
    def test_observed_endpoint_and_repeated_receipts_are_distinct(self):
        w,q,laws=self.fixture(self.h,6,[],roles_n=3,terminal=False,ternary=True,extra=(('x0','h1','x1','one'),('x1','h2','x2','two'),('x2','h0','x0','three'),('x0','h0','x4','direct'),('x4','h2','x5','four')))
        a,p=self.solve(self.b,w,q,laws)
        direct=self.build(w,q,laws,p,a.result,'x4').outline
        self.flags(direct);self.assertEqual(direct.selected_status,'observed');self.assertEqual(direct.selected_rank,0)
        self.assertFalse(direct.unique_value);self.assertEqual(len(direct.nodes),1);self.assertEqual(direct.receipt_uses[0].kind,'root_observed')
        cyc=self.build(w,q,laws,p,a.result,'x0').outline
        self.flags(cyc);self.assertEqual(cyc.selected_status,'conditional_law');self.assertGreater(cyc.selected_rank,0)
        self.assertEqual([(cyc.facts[x.fact_index].fact.subject,cyc.facts[x.fact_index].fact.object) for x in cyc.receipt_uses],[('x0','x1'),('x1','x2'),('x2','x0')])
        # Exact nonempty loop terminal uses same actual slot twice and two
        # distinct same-group Fact IDs, four ordered receipt occurrences.
        extra=(('x0','edge','x0','same-group'),('x0','edge','x0','same-group'))
        w,q,laws=self.fixture(self.h,3,[],terminal=False,extra=extra,other_laws=(self.h.Law('actual-double',('edge','edge'),'h1'),))
        a,p=self.solve(self.b,w,q,laws);self.assertTrue(a.complete)
        z=self.build(w,q,laws,p,a.result,'x0');self.assertIsNotNone(z.outline,z.reason);o=z.outline
        self.flags(o);self.assertEqual(len(o.facts),2);self.assertEqual(len(o.receipt_uses),4)
        self.assertEqual([x.fact_index for x in o.receipt_uses],[0,1,0,1])
        self.assertEqual({x.source_group for x in o.facts},{'same-group'})
        self.assertEqual([o.facts[x.fact_index].fact.id for x in o.receipt_uses],['f0','f1','f0','f1'])
        self.assertTrue(self.verify(w,q,laws,p,a.result,'x0',o).ok)
        ROWS.append(dict(case='observed_alternative_root_cycle_repeated_receipts',direct_rank=0,multiple_values_preserved=len(direct.alternatives),
            nonempty_root_cycle_leaves=len(cyc.receipt_uses),repeated_distinct_fact_ids=2,repeated_occurrences=4,distinct_declared_groups=1,
            no_independence_or_native_authority=True))
    def test_budget_and_stale_or_ambiguous_atomic(self):
        w,q,laws=self.typed_guarded();a,p=self.solve(self.b,w,q,laws);result=a.result
        r=self.build(w,q,laws,p,result,'x3');self.assertIsNotNone(r.outline);o=r.outline
        controls=[]
        for cap in (0,1,512,r.work//2,r.work-1):
            z=self.build(w,q,laws,p,result,'x3',total_work_units=cap);self.refused(z);self.assertLessEqual(z.work,cap);controls.append(('work',cap,z.reason,z.work))
        exact=self.build(w,q,laws,p,result,'x3',total_work_units=r.work)
        self.assertEqual(exact,r)
        chk=self.verify(w,q,laws,p,result,'x3',o,total_work_units=r.work+o.sealed_payload_bytes+64);self.assertTrue(chk.ok)
        self.assertFalse(self.verify(w,q,laws,p,result,'x3',o,total_work_units=r.work+o.sealed_payload_bytes+63).ok)
        for k,v in (('max_nodes',1),('max_receipts',1),('max_leaf_uses',1),('max_alternatives',1),('max_missing_guards',1),('max_compact_entries',1),('max_law_metadata',1),('max_payload_bytes',o.sealed_payload_bytes-1)):
            cap=replace(self.O.OutlineBudget(),**{k:v})
            z=self.build(w,q,laws,p,result,'x3',outline_budget=cap);self.refused(z);controls.append((k,v,z.reason,z.work))
        # Missing guards cap1 fixture has >=2 actual missing guards.
        good=self.build(w,q,laws,p,result,'x3',outline_budget=replace(self.O.OutlineBudget(),max_payload_bytes=o.sealed_payload_bytes))
        self.assertEqual(good,r)
        for bad in (None,'not-an-endpoint',('x1','x2')):
            z=self.build(w,q,laws,p,result,bad);self.refused(z)
        clone=self.h.Map(dict(w.entities),w.roles,w.facts)
        self.assertEqual(clone.version,w.version);self.assertIsNot(w,clone)
        z=self.build(clone,q,laws,p,result,'x3',expected_world=w);self.refused(z)
        moved=w.revise(add=(self.h.Fact('aba-insertion',p.context,'x0','edge','x4','external'),))
        aba=moved.revise(retract=('aba-insertion',));self.assertEqual(aba.version,w.version);self.assertIsNot(aba,w)
        self.refused(self.build(aba,q,laws,p,result,'x3',expected_world=w))
        new=w.revise(add=(self.h.Fact('external','scope','x0','edge','x4','external'),))
        z=self.build(new,q,laws,p,result,'x3');self.refused(z)
        badresult=replace(result,values=result.values[:-1])
        self.refused(self.build(w,q,laws,p,badresult,'x3'))
        badresult=replace(result,execution_permitted=True)
        self.refused(self.build(w,q,laws,p,badresult,'x3'))
        self.refused(self.build(w,q,laws,p,result,'x3',input64=self.cue[:-1]))
        self.refused(self.build(w,q,laws,p,result,'x3',input64=(1.,)+(0.,)*63))
        # Forged caller-created binding is not issued.
        bogus=replace(self.b)
        self.refused(self.O.build_transitive_outline(bogus,w,p,q,laws,result,expected_world=w,selected_object='x3',input64=self.cue,total_work_units=1000000,budget=self.full))
        ROWS.append(dict(case='atomic_caps_and_stale',controls=controls,exact_cap_work=r.work,exact_payload_bytes=o.sealed_payload_bytes,
                         cold_clone_refused=True,stale_revised_refused=True,invalid_selection_count=3,no_partial=True))
    def test_current_declared_fit_metadata_not_empirical_authority(self):
        w,q,laws=self.typed_guarded()
        laws=tuple(replace(l,sources=('e0','e1'),fit_versions=(('scope',w.scope_versions['scope']),)) for l in laws)
        a,p=self.solve(self.b,w,q,laws);self.assertTrue(a.complete)
        z=self.build(w,q,laws,p,a.result,'x3');self.assertIsNotNone(z.outline,z.reason)
        o=z.outline;self.flags(o);self.assertTrue(o.laws)
        self.assertTrue(all(l.fit_source_groups==('e0','e1') and l.fit_versions==(('scope',w.scope_versions['scope']),) for l in o.laws))
        new=w.revise(add=(self.h.Fact('external-fit-revision','scope','x0','edge','x4','external'),))
        self.refused(self.build(new,q,laws,p,a.result,'x3'))
        bad,_=self.solve(self.b,new,q,laws);self.assertFalse(bad.complete)
        ROWS.append(dict(case='fit_declaration_metadata',law_uses=len(o.laws),actual_current_fit_scope_pins=True,stale_fit_refused=True,empirical_law_authority=False))
    def test_tamper_and_aggregate_not_native(self):
        w,q,laws=self.typed_guarded();a,p=self.solve(self.b,w,q,laws);o=self.build(w,q,laws,p,a.result,'x3').outline
        changes=[replace(o,input64=bytes(512)),replace(o,receipt_uses=tuple(reversed(o.receipt_uses))),
            replace(o,missing_guards=()),replace(o,alternatives=o.alternatives[:-1]),replace(o,source_authenticated=True),
            replace(o,execution_permitted=True),replace(o,laws=tuple(reversed(o.laws))),replace(o,selected_rank=0)]
        for x in changes:self.assertFalse(self.verify(w,q,laws,p,a.result,'x3',x).ok)
        # Real finite observed aggregate, not a proof witness.
        from experiments.knowledge_core_unification.goa_yellow.observed_conjunctive import PatternIntent,PatternVariable,PatternAtom
        from experiments.knowledge_core_unification.goa_yellow.observed_distinct_sources import DistinctSourceIntent
        from experiments.knowledge_core_unification.goa_yellow.observed_source_capacity import qualify_source_capacity
        pw=PatternIntent(p.owner,w.version,p.context,p.scope_version,(PatternVariable('a','T',('x0',)),PatternVariable('b','T',('x1',))), (PatternAtom('a','edge','b'),))
        ag=qualify_source_capacity(self.b,w,DistinctSourceIntent(pw,('x0','x1')),budget=100000)
        self.assertTrue(ag.capacity_independently_verified)
        z=self.build(w,q,laws,p,ag,'x3');self.refused(z);self.assertEqual(z.reason,'unsupported_nontransitive_or_aggregate_result')
        # Incomplete/unknown transitive result cannot be transported.
        empty,qq,ll=self.fixture(self.h,3,[],terminal=False);e,pp=self.solve(self.b,empty,qq,ll)
        self.assertTrue(e.complete);self.assertEqual(e.status,'unknown')
        self.refused(self.build(empty,qq,ll,pp,e.result,'x0'))
        # Simulated ordinary verification exception: no receipt, conservative
        # exact remaining grant charged separately from export, no output.
        with patch.object(self.O,'verify_transitive_scc',side_effect=RuntimeError('test fault')):
            z=self.build(w,q,laws,p,a.result,'x3',total_work_units=10000)
            self.refused(z);self.assertEqual(z.work,10000);self.assertGreater(z.unreceipted_phase_grant,0)
        ROWS.append(dict(case='tamper_and_aggregate',outline_tamper_refusals=len(changes),actual_qualified_aggregate_refused=True,unknown_refused=True,
            no_receipt_fault_full_grant_charged=True))

if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestOutline))
    ok=r.wasSuccessful() and len(r.skipped)==0
    if OUT:Path(OUT).write_text(json.dumps(dict(tests_run=r.testsRun,success=ok,proof_sha=TestOutline.proof_sha,rows=ROWS),ensure_ascii=False,indent=2))
    sys.exit(0 if ok else 1)
