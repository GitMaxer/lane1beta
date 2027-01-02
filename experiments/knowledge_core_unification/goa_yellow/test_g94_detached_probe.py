"""Actual pinned Orange G94 source reissue + independent Frame receipt audit."""
import os,sys,json,unittest,importlib.util
from pathlib import Path
from dataclasses import replace,asdict
from hashlib import sha256,sha1
from unittest.mock import patch
ROOT=os.environ.get('GOA_ORANGE_G94_SOURCE')
U16=os.environ.get('GOA_HKB_CORE_PATH')
OUTPUT=os.environ.get('GOA_G94_AUDIT_OUTPUT')
HERE=Path(__file__).parent
ROWS=[]
def _sha(b):return sha256(b).hexdigest()
def _blob(b):return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
@unittest.skipUnless(ROOT and U16,'requires exact authorized Orange+U16 source')
class G94(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(ROOT).resolve();raw=(HERE/'ORANGE_G94_SOURCE_PINS.json').read_bytes()
        assert _sha(raw)=='680c9680af8ca433e8d4fa3901b19df0409536bc18229d10bc9be9ebbd3cfeef'
        manifest=json.loads(raw);assert len(manifest['files'])==64
        for row in manifest['files']:
            b=(p/row['path']).read_bytes();assert _blob(b)==row['blob'] and _sha(b)==row['sha256']
        from experiments.knowledge_core_unification.goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture
        from experiments.knowledge_core_unification.goa_orange_integration.current_geometry_batch import PhasePairPlan,MultiScopePhasePlan,PhaseRankPlan
        from experiments.knowledge_core_unification.goa_orange_integration.multi_scope_phase_expression import ScopedPhaseAtom
        from experiments.knowledge_core_unification.goa_orange_integration.geometry_advisory import issue_geometry_advisory,verify_geometry_advisory
        from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
        from experiments.knowledge_core_unification.hkb.contract import decode,encode,Query
        from experiments.knowledge_core_unification.goa_yellow import goa_native as Y
        from experiments.knowledge_core_unification.goa_yellow import extraction as E
        from experiments.knowledge_core_unification.goa_yellow import hkb_direct as D
        import g94_detached_probe as P
        cls.fixture=staticmethod(fixture);cls.Pair=PhasePairPlan;cls.Multi=MultiScopePhasePlan;cls.Rank=PhaseRankPlan;cls.Atom=ScopedPhaseAtom
        cls.issue=staticmethod(issue_geometry_advisory);cls.verify=staticmethod(verify_geometry_advisory)
        cls.K=KnowledgeBody;cls.decode=staticmethod(decode);cls.encode=staticmethod(encode);cls.Query=Query;cls.P=P;cls.Y=Y;cls.E=E;cls.D=D
        # The exact scoped consumer modules must still match published GY33.
        for m,pin in ((Y,'b33ee9c07f1ca328d7d3b84d53c6af18f6e612ea'),(E,'18025439502fefb821ee33a89f0dd6c95a90270f'),(D,'465007dc6298b2bb7b8c7f18e006415711bde53a')):
            assert _blob(Path(m.__file__).read_bytes())==pin
        u=Path(U16);assert _sha(u.read_bytes())=='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
        spec=importlib.util.spec_from_file_location('external_u16_g94',u);h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h)
        cls.h=h;cls.u=u
        cls.p=p;cls.source_paths={str((p/r['path']).resolve()) for r in manifest['files']}
    @classmethod
    def tearDownClass(cls):
        assert not any(n.startswith(('ziwago','torch')) for n in sys.modules),'native runtime imported'
        for name,m in list(sys.modules.items()):
            if name.startswith(('experiments.knowledge_core_unification.goa_orange','experiments.knowledge_core_unification.hkb','experiments.knowledge_core_unification.hmce','experiments.knowledge_core_unification.microfield','experiments.hmce.typed_atlas')):
                file=getattr(m,'__file__',None)
                if file:assert str(Path(file).resolve()) in cls.source_paths,(name,file)
    def plan_panel(self,seed=None):
        b,s,r,t,u,basis,m,f,rev=self.fixture(seed)
        pair=self.Pair(s,r[0],basis,basis,(3,3),ratio=(1,2))
        q=self.Atom('q',s,r[0],basis,'explicit',(3,3));c=self.Atom('c',t,u[0],basis,'explicit',(3,3))
        mu=self.Multi('explicit',8,(q,c),(('q',1),),(('c',1),))
        return b,s,r,t,u,basis,(m,f,pair,mu,rev)
    def check(self,b,plans,wire,**kw):
        base=dict(expected_body=b,namespace=b._owner.namespace,plans=plans,wire=wire,max_reissue_reads=64,max_audit_reads=64)
        base.update(kw);return self.P.review_current_g94(b,**base)
    def flags(self,r):
        self.assertFalse(any((r.source_authenticated,r.hkb_fact_authority,r.native_source_association,r.owner_issued_candidate_mapping,r.execution_permitted,r.production_admitted)))
        self.assertTrue(all(v is None for v in (r.native_c_fingerprint,r.native_zap_pin,r.native_role_lease,r.physical_clock_incarnation,r.physical_resonance_tick)))
    def refused(self,r):
        self.flags(r);self.assertEqual(r.status,'refused')
        self.assertIsNone(r.wire_sha);self.assertEqual((r.declarations,r.proofs,r.plans),(0,0,0))
        self.assertEqual(r.roles,());self.assertEqual(r.proof_digests,())
    def observe(self,b,plans,wire,**kw):
        calls=[];old=self.K.read
        def read(x,p,*a,**k):
            f=old(x,p,*a,**k);calls.append((_sha(p),len(p)+len(f.wire())));return f
        with patch.object(self.K,'read',new=read):r=self.check(b,plans,wire,**kw)
        return r,calls
    def test_exact_author_panels_and_role_source_uncertainty(self):
        for seed in (None,26601,26603,26609):
            b,s,r,t,u,basis,plans=self.plan_panel(seed)
            raw=b.dumps();adv=self.issue(b,namespace=b._owner.namespace,plans=plans);doc=self.decode(adv.wire)
            x,calls=self.observe(b,plans,adv.wire)
            self.flags(x);self.assertEqual(x.status,'separate_current_geometry_diagnostic',x.reason)
            self.assertEqual((x.declarations,x.proofs,x.plans,x.reissue_actual_calls,x.audit_actual_calls),(7,9,5,7,7))
            self.assertEqual(len(calls),14);self.assertEqual(x.reissue_actual_bytes+x.audit_actual_bytes,sum(z[1] for z in calls))
            self.assertEqual(x.distinct_cue_digests,1);self.assertEqual(x.zero_query_cues,7)
            self.assertEqual(len(set(x.proof_digests)),7);self.assertEqual(len(set(x.roles)),7)
            # Same source pins/cue digest, different typed role and actual read Frame.
            pf=next(z for z in doc['source_proofs'] if z['role'][4:] == ['observer','src:a','object'])
            pr=next(z for z in doc['source_proofs'] if z['role'][4:] == ['object','a','observer'])
            self.assertEqual(pf['pins'],pr['pins']);self.assertNotEqual(pf['frame'],pr['frame'])
            ranks=[z for z in doc['results'] if z['kind']=='phase_rank'];self.assertEqual(len(ranks),2)
            self.assertTrue(any(z['status']=='unresolved_rank' for z in ranks))
            self.assertTrue(any(z['status']=='exact_current_topk' for z in ranks))
            self.assertTrue(all(z['exact_topk']==[] for z in ranks if z['status']=='unresolved_rank'))
            self.assertEqual(raw,b.dumps())
            ROWS.append(dict(case='author_panel',seed=seed,wire_bytes=len(adv.wire),review=asdict(x),unique_frames=7,
                actual_reads=len(calls),rank_statuses=[z['status'] for z in ranks],
                rank_coverage=[dict(possible=len(z['possible']),prefix=len(z['certified_prefix']),exact=len(z['exact_topk'])) for z in ranks],
                same_pin_different_role=True,body_unchanged=True))
    def test_same_content_clone_and_stale_same_value_source(self):
        b,s,r,t,u,basis,plans=self.plan_panel(26601);raw=b.dumps();ns=b._owner.namespace
        adv=self.issue(b,namespace=ns,plans=plans);cold=self.K.loads(raw)
        self.assertIsNot(b,cold);self.assertEqual(cold.dumps(),raw)
        # Stock explicitly permits reissue against new current copy, not an
        # owner identity or live source association. Separate checker fence.
        self.assertEqual(self.verify(cold,namespace=ns,plans=plans,wire=adv.wire),adv)
        x,calls=self.observe(cold,plans,adv.wire,expected_body=b)
        self.refused(x);self.assertEqual(calls,[])
        fresh,calls=self.observe(cold,plans,adv.wire,expected_body=cold)
        self.assertEqual(fresh.status,'separate_current_geometry_diagnostic');self.flags(fresh)
        self.assertEqual(len(calls),14)
        ROWS.append(dict(case='cold_clone',stock_current_reissue=True,cross_object_refused=True,diagnostic_only=True,new_local_scope_reads=len(calls)))
        obs=next(o for op,o in self.decode(raw)['actions'] if op=='write' and o['source']=='a:0')
        b.write(self.encode(dict(obs,revision=1)),expected_prior=0)
        changed=b.dumps();self.assertNotEqual(changed,raw)
        bad,calls=self.observe(b,plans,adv.wire)
        self.refused(bad);self.assertEqual(bad.reason,'current_reissue_mismatch')
        self.assertIsNone(bad.reissue_actual_calls);self.assertEqual(len(calls),7);self.assertEqual(bad.audit_actual_calls,0)
        newer=self.issue(b,namespace=ns,plans=plans);self.assertNotEqual(newer.wire,adv.wire)
        new,calls=self.observe(b,plans,newer.wire)
        self.assertEqual(new.status,'separate_current_geometry_diagnostic');self.flags(new)
        self.assertEqual(b.dumps(),changed)
        ROWS.append(dict(case='same_value_source_revision',old_wire_refused=True,actual_failed_reissue_reads=7,new=asdict(new)))
    def test_tampering_role_scope_caps_uncertain_and_no_authority(self):
        b,s,r,t,u,basis,plans=self.plan_panel(26603);ns=b._owner.namespace;raw=b.dumps()
        adv=self.issue(b,namespace=ns,plans=plans);wire=adv.wire
        cases=[]
        for tag in ('source_auth','exec','native','role','scope','pin','proof_table','uncertainty','candidate_zone'):
            d=self.decode(wire)
            if tag=='source_auth':d['source_authenticated']=True
            elif tag=='exec':d['execution_permitted']=True
            elif tag=='native':d['native']['native_c_fingerprint']=d['declared_queries'][0]['external_hkb_cue64_sha']
            elif tag=='role':d['source_proofs'][0]['role'][4]='wrong_role'
            elif tag=='scope':d['declared_queries'][0]['time']+=1
            elif tag=='pin':d['source_proofs'][0]['pins'][0][2]='wrong_group'
            elif tag=='proof_table':d['source_proofs'].pop()
            elif tag=='uncertainty':next(x for x in d['results'] if x['kind']=='phase_rank' and x['status']=='unresolved_rank')['exact_topk']=['forged_exact']
            else:d['declared_queries'][0]['zone']=0 # no fabricated vector
            bad,calls=self.observe(b,plans,self.encode(d))
            self.refused(bad);self.assertEqual(bad.reason,'current_reissue_mismatch')
            self.assertEqual(len(calls),7);self.assertIsNone(bad.reissue_actual_calls)
            cases.append(dict(tag=tag,reason=bad.reason,actual_reissue_reads=len(calls),independent_audit_reads=0))
        # Wrong typed order, source scopes and exact owner are refused. No
        # synthetic alteration to geometry, except explicit invalid query.
        for tag,kw in (('foreign_namespace',dict(namespace='foreign')),('audit_cap',dict(max_audit_reads=6)),('reissue_cap',dict(max_reissue_reads=6)),('zero_reissue_cap',dict(max_reissue_reads=0)),('over_wire',dict(wire=b'0'*(8<<20)+b'0'))):
            w=kw.pop('wire',wire);bad,calls=self.observe(b,plans,w,**kw);self.refused(bad);self.assertFalse(calls)
            cases.append(dict(tag=tag,reason=bad.reason,actual_reissue_reads=0,independent_audit_reads=0))
        bad,calls=self.observe(b,tuple(reversed(plans)),wire);self.refused(bad);self.assertEqual(len(calls),7)
        cases.append(dict(tag='reordered_plans',reason=bad.reason,actual_reissue_reads=len(calls),independent_audit_reads=0))
        q=self.Query.parse(r[0].packet);unc=replace(q,uncertain=True).wire()
        newer=replace(r[0],packet=unc);new_spec=replace(s,packets=tuple(unc if p==r[0].packet else p for p in s.packets))
        task=self.Rank(new_spec,newer,(r[1],r[2]),basis,(3,3),k=1)
        bad,calls=self.observe(b,(task,),wire);self.refused(bad);self.assertFalse(calls)
        self.assertIn('uncertain',bad.reason)
        cases.append(dict(tag='explicit_uncertain_query',reason=bad.reason,actual_reissue_reads=0,independent_audit_reads=0))
        self.assertEqual(raw,b.dumps());ROWS.append(dict(case='tamper_caps',cases=cases,body_unchanged=True))
    def test_independent_audit_detects_source_change_after_matched_reissue(self):
        b,s,r,t,u,basis,plans=self.plan_panel(26609);raw=b.dumps();ns=b._owner.namespace
        adv=self.issue(b,namespace=ns,plans=plans);old=self.K.read
        obs=next(o for op,o in self.decode(raw)['actions'] if op=='write' and o['source']=='a:0')
        calls=[]
        def changed(owner,packet,*a,**kw):
            frame=old(owner,packet,*a,**kw);calls.append(packet)
            if len(calls)==8:owner.write(self.encode(dict(obs,revision=1)),expected_prior=0)
            return frame
        with patch.object(self.K,'read',new=changed):bad=self.check(b,plans,adv.wire)
        self.refused(bad);self.assertEqual(bad.reason,'current owner/source changed')
        self.assertEqual((bad.reissue_actual_calls,bad.audit_actual_calls,len(calls)),(7,1,8))
        self.assertNotEqual(b.dumps(),raw)
        ROWS.append(dict(case='post_reissue_mutation',reissue_reads=7,audit_reads=1,partial_metadata_refused=True,reason=bad.reason))

    def test_partial_exact_query_refusal_is_not_closed_geometry(self):
        b,s,r,t,u,basis,_=self.plan_panel(26609)
        plans=(self.Rank(s,r[3],(r[0],r[1]),basis,(3,3),k=1),)
        adv=self.issue(b,namespace=b._owner.namespace,plans=plans);doc=self.decode(adv.wire)
        self.assertEqual(doc['results'][0]['status'],'unqualified_exact_query')
        x,calls=self.observe(b,plans,adv.wire)
        self.flags(x);self.assertEqual(x.status,'separate_current_geometry_diagnostic')
        self.assertEqual(x.current_result_statuses,('unqualified_exact_query',))
        self.assertEqual(x.reissue_actual_calls,1)
        self.assertEqual(x.audit_actual_calls,3)
        self.assertEqual(x.proofs,1);self.assertEqual(x.declarations,3);self.assertEqual(len(calls),4)
        ROWS.append(dict(case='partial_query',review=asdict(x),unread_in_stock_not_proofs=x.declarations-x.proofs))
    def test_actual_yellow_scoped_types_do_not_consume_orange_proofs(self):
        b,s,r,t,u,basis,plans=self.plan_panel(26601)
        adv=self.issue(b,namespace=b._owner.namespace,plans=plans)
        q=self.Query.parse(r[0].packet);self.assertEqual(len(q.cue64),64);self.assertFalse(any(q.cue64))
        # Exact source-only transport shape is separate from candidate vector.
        input_bytes=self.Y.cue_bytes(q.cue64)
        self.assertEqual(len(input_bytes),512);self.assertNotEqual(_sha(input_bytes),_sha(self.encode(q.cue64)))
        core=self.h;chess=self.u.parent.parent/'examples/chess.json'
        raw=chess.read_bytes();self.assertEqual(_sha(raw),'43025976498c30c432750430b541443b98abcec86aefb27aeb11c0ccf22703cc')
        world=core.Map.load(json.loads(raw)['map']);binding=self.D.bind_hkb_read(core.read)
        obs=next(f for f in world.facts if f.scope=='Б')
        request=self.E.GraphRequest('separate-u16-owner',world.version,obs.scope,(obs.role,),subjects=(obs.subject,),expected_scope_version=world.scope_versions[obs.scope])
        budget=self.E.ExtractionBudget(max_work_units=10000)
        view=self.E.extract_view(world,request,budget,owner=request.owner)
        self.assertTrue(view.complete);self.assertTrue(self.E.verify_current_view(world,view,budget,owner=request.owner).ok)
        snap=self.Y.SnapshotPin.from_view(view);fact=self.Y.FactPin.from_edge(next(e for e in view.edges if e.id==obs.key))
        self.assertEqual(fact.source,obs.source)
        proof=adv.batch.results[1].query_source
        # Actual G94 BlockEvidence has source proof pins, NOT an actual U16
        # observed FactPin. Never instantiate a valid Request or handoff.
        with self.assertRaisesRegex(ValueError,'bounded ordered fact pins'):
            self.Y.Request(snap,input_bytes,'diagnostic_wrong_source','fact',1.,(proof,),_sha(adv.wire))
        with self.assertRaisesRegex(ValueError,'finite nonzero norm'):
            self.E.GraphRequest(snap.owner,snap.generation,snap.context,(fact.predicate,),cue=q.cue64,expected_scope_version=snap.scope_version)
        # Actual proof and cue hash never fabricate a candidate / source.
        self.assertFalse(hasattr(proof,'zone'));self.assertFalse(hasattr(proof,'vector'))
        self.assertFalse(adv.execution_permitted);self.assertFalse(adv.source_authenticated)
        ROWS.append(dict(case='cross_schema',actual_u16_fact_verified=True,actual_orange_proof_refused_as_fact_pin=True,actual_zero_external_cue_rejected_as_navigation_direction=True,external_query_abi_bytes=len(input_bytes),cue_digests_distinct_encoding=True,authority_granted=False))

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(G94))
    if OUTPUT:Path(OUTPUT).write_text(json.dumps(dict(tests_run=result.testsRun,success=result.wasSuccessful(),rows=ROWS),ensure_ascii=False,indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)
