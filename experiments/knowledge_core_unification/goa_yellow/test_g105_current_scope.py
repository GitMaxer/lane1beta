"""Independent actual Orange G105 FIT/selection/residual/held source diagnostic.

Exact external author source only. No native consumer, U16 fact authority,
candidate vector/zone conversion, physical run, exchangeability claim or
training of any new GOA model. Original author fixture learner is replayed.
"""
import os,sys,json,unittest,collections
from pathlib import Path
from hashlib import sha256,sha1
from dataclasses import replace
from unittest.mock import patch
ROOT=os.environ.get('GOA_ORANGE_G105_SOURCE')
OUT=os.environ.get('GOA_G105_AUDIT_OUTPUT')
HERE=Path(__file__).parent
ROWS=[]
def sha(b):return sha256(b).hexdigest()
def blob(b):return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

@unittest.skipUnless(ROOT,'requires exact authorized Orange G105 source root')
class CurrentG105(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(ROOT).resolve();raw=(HERE/'ORANGE_G105_SOURCE_PINS.json').read_bytes()
        assert sha(raw)=='2b177b6b2113897c187158326a61ca1bd4db0133696cb2d0cbd892d9616f1f52'
        m=json.loads(raw);assert len(m['files'])==73
        for row in m['files']:
            b=(p/row['path']).read_bytes();assert blob(b)==row['blob'] and sha(b)==row['sha256']
        from experiments.knowledge_core_unification.goa_orange_integration.test_current_contrastive_atlas import fixture
        from experiments.knowledge_core_unification.goa_orange_integration.current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
        from experiments.knowledge_core_unification.goa_orange_integration.current_contrastive_set import calibrate_current_contrastive_set
        from experiments.knowledge_core_unification.goa_orange_integration.batch_current_contrastive import ContrastiveRankRequest,batch_rank_current_contrastive
        from experiments.knowledge_core_unification.goa_orange_integration.contrastive_geometry_advisory import issue_contrastive_advisory,verify_contrastive_advisory
        from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
        from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
        from experiments.knowledge_core_unification.goa_orange.cross_space import Receipt
        cls.fixture=staticmethod(fixture);cls.fit=staticmethod(fit_current_contrastive);cls.rank=staticmethod(rank_current_contrastive)
        cls.calibrate=staticmethod(calibrate_current_contrastive_set);cls.Request=ContrastiveRankRequest;cls.batch=staticmethod(batch_rank_current_contrastive)
        cls.issue=staticmethod(issue_contrastive_advisory);cls.verify=staticmethod(verify_contrastive_advisory)
        cls.K=KnowledgeBody;cls.Query=Query;cls.Receipt=Receipt;cls.decode=staticmethod(decode);cls.encode=staticmethod(encode)
        cls.source_paths={str((p/r['path']).resolve()) for r in m['files']}
    @classmethod
    def tearDownClass(cls):
        assert not any(n.startswith(('ziwago','torch','experiments.knowledge_core_unification.goa_yellow')) for n in sys.modules)
        for n,m in list(sys.modules.items()):
            if n.startswith(('experiments.knowledge_core_unification.goa_orange','experiments.knowledge_core_unification.hkb','experiments.knowledge_core_unification.hmce','experiments.knowledge_core_unification.microfield','experiments.hmce.typed_atlas')):
                f=getattr(m,'__file__',None)
                if f:assert str(Path(f).resolve()) in cls.source_paths,(n,f)
    def capture(self,fn,b,**kw):
        seen=[];old=self.K.read
        def read(owner,packet,*a,**k):
            frame=old(owner,packet,*a,**k);seen.append((packet,frame));return frame
        with patch.object(self.K,'read',new=read):val=fn(b,**kw)
        return val,tuple(seen)
    def flags(self,a,d):
        self.assertEqual(d['version'],'goa.contrastive-advisory.v1')
        self.assertFalse(a.source_authenticated or a.execution_permitted or d['source_authenticated'] or d['execution_permitted'])
        n=d['native'];self.assertFalse(n['source_association_verified'] or n['old_skill_current_positive'])
        self.assertTrue(all(n[k] is None for k in ('native_c_fingerprint','native_zap_pin','native_role_lease','physical_resonance_tick')))
        self.assertFalse(any(getattr(a,k) is not None for k in ('native_c_fingerprint','native_zap_pin','native_role_lease','physical_resonance_tick')))
        if d['ranking'] is not None:self.assertFalse(d['ranking']['factual_match_verified'])
        if d['calibration'] is not None:self.assertFalse(d['calibration']['exchangeability_verified'])
    def decode_wire(self,a):return self.decode(a.wire,8<<20)
    def source_proof_audit(self,d,trace,fit,select,residual,query,candidates):
        """Independent match actual captured Frame bytes/pins to each wire
        declaration and indexed proof; never read unknown source or model data."""
        self.assertEqual(len(trace),d['actual_source_calls'])
        actual_bytes=sum(len(p)+len(f.wire()) for p,f in trace);self.assertEqual(d['actual_source_bytes'],actual_bytes)
        byquery={sha(p):(p,f) for p,f in trace};self.assertEqual(len(byquery),len(trace))
        decl=d['declared_queries'];proofs=d['source_proofs'];refs=d['declared_plan_refs']
        self.assertEqual(len(decl),len(byquery));self.assertEqual(len(proofs),len(byquery))
        # Fit/selection/residual source groups are distinct actual observed
        # provenance groups, not cryptographic or independent population proof.
        provenance_by_decl={}
        for i,z in enumerate(decl):
            p,f=byquery[z['query']];q=self.Query.parse(p);o=q.orientations[0]
            self.assertEqual((q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role), (z['scope'],z['context'],z['time'],z['predicate'],z['from_role'],z['identity'],z['to_role']))
            self.assertEqual((f.anchor,f.identity),(z['expected_anchor'],z['expected_identity']))
            self.assertEqual((f.query_sha,f.status),(z['query'],'observed'))
            self.assertEqual(z['external_hkb_cue64_sha'],sha(self.encode(q.cue64)))
            self.assertEqual(z['cue_kind'],'external_hkb64_not_native_c')
            self.assertEqual(len(q.cue64),64);self.assertFalse(any(q.cue64))
            provenance_by_decl[i]=set(pin[2] for pin in f.pins)
        proof_query=[]
        for z in proofs:
            hits=[(p,f) for p,f in trace if sha(f.wire())==z['frame'] and tuple(z['role'])==self.Receipt(p,f).roles and (z['query_sha'] is None or sha(p)==z['query_sha'])]
            self.assertEqual(len(hits),1);p,f=hits[0]
            self.assertEqual((z['status'],z['pins']),(f.status,self.decode(self.encode(f.pins),8<<20)))
            self.assertTrue(all(len(x)==5 for x in z['pins']))
            proof_query.append(sha(p))
        self.assertEqual(len(set(proof_query)),len(proof_query))
        def actual_pair_list(pairs):
            return [(sha(self.Query.parse(p.left.packet).wire()),sha(self.Query.parse(p.right.packet).wire()),p.group) for p in pairs]
        def wire_pairs(rows):
            return [(decl[l]['query'],decl[r]['query'],g) for l,r,g in rows]
        for tag,pairs in [('fit',fit),('selection',select),('residual',residual)]:
            self.assertEqual(wire_pairs(refs[tag]),actual_pair_list(pairs),tag)
        self.assertEqual(decl[refs['held'][0]]['query'],sha(self.Query.parse(query.packet).wire()))
        self.assertEqual([decl[i]['query'] for i in refs['held'][1]],[sha(self.Query.parse(r.packet).wire()) for r in candidates])
        fieldsets=[]
        for tag in ('fit','selection','residual'):
            groups=collections.defaultdict(set)
            for l,r,g in refs[tag]:groups[g].update(provenance_by_decl[l]|provenance_by_decl[r])
            vals=list(groups.values())
            self.assertTrue(all(not vals[i]&vals[j] for i in range(len(vals)) for j in range(i)))
            fieldsets.append(set().union(*vals) if vals else set())
        held_groups=set().union(*(provenance_by_decl[i] for i in [refs['held'][0],*refs['held'][1]]))
        fieldsets.append(held_groups)
        self.assertTrue(all(not fieldsets[i]&fieldsets[j] for i in range(4) for j in range(i)))
        support=refs['fit']+refs['selection'];self.assertEqual(len(support),len(d['model']['support_refs']))
        used=set()
        for (l,r,_),(u,v) in zip(support,d['model']['support_refs'],strict=True):
            self.assertEqual((decl[l]['query'],decl[r]['query']),(proof_query[u],proof_query[v]));used.update((u,v))
        if residual:
            rr=d['calibration']['residual_source_refs'];self.assertEqual(len(rr),len(refs['residual']))
            for (l,r,g),rp in zip(refs['residual'],rr,strict=True):
                expected=[decl[l]['query'],*(decl[j]['query'] for _,j,gg in refs['residual'] if gg==g)]
                self.assertEqual([proof_query[i] for i in rp],expected);used.update(rp)
        ranked=d['ranking'];qi=ranked['query_source'];self.assertEqual(proof_query[qi],decl[refs['held'][0]]['query']);used.add(qi)
        self.assertEqual([proof_query[x['source']] for x in ranked['rows']],[decl[j]['query'] for j in refs['held'][1]])
        used.update(x['source'] for x in ranked['rows'])
        self.assertEqual(used,set(range(len(proofs))))
        return dict(actual_reads=len(trace),actual_bytes=actual_bytes,proofs=len(proofs),declared=len(decl),fit_groups=len(set(p.group for p in fit)),selection_groups=len(set(p.group for p in select)),residual_groups=len(set(p.group for p in residual)),all_zero_query_cues=len(decl))
    def test_raw_current_typed_support_and_fit_revision(self):
        b,s,F,C,x,y,p=self.fixture();raw=b.dumps();ns=b._owner.namespace
        f=self.fit(b,namespace=ns,specs=s,fit=F,select=C,mode='cross_diagonal',regs=(.01,))
        self.assertEqual(f.status,'candidate_orientation_only');self.assertEqual(f.source_calls,72)
        a,trace=self.capture(self.issue,b,proof=f.proof,query=x[0],candidates=y[:4]);d=self.decode_wire(a);self.flags(a,d)
        self.assertEqual(a.status,'numeric_ranking_only');self.assertIsNone(d['calibration'])
        self.assertFalse(d['ranking']['identity_matches'])
        counts=self.source_proof_audit(d,trace,F,C,(),x[0],y[:4])
        self.assertEqual((counts['actual_reads'],counts['proofs']), (77,77))
        self.assertEqual(b.dumps(),raw)
        # Exact raw current reissue, actual source proof and model revision.
        v,t=self.capture(self.verify,b,proof=f.proof,query=x[0],candidates=y[:4],wire=a.wire)
        self.assertEqual(v,a);self.assertEqual(len(t),77)
        obs=next(o for op,o in self.decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
        b.write(self.encode(dict(obs,revision=1)),expected_prior=0)
        stale,tr=self.capture(self.issue,b,proof=f.proof,query=x[0],candidates=y[:4]);ds=self.decode_wire(stale);self.flags(stale,ds)
        self.assertEqual(stale.status,'stale_or_unqualified_model');self.assertIsNone(ds['model']);self.assertFalse(ds['source_proofs']);self.assertIsNone(ds['calibration'])
        self.assertIsNone(self.verify(b,proof=f.proof,query=x[0],candidates=y[:4],wire=a.wire))
        ROWS.append(dict(case='raw_fit_scope',fit_calls=f.source_calls,wire_sha=sha(a.wire),wire_bytes=len(a.wire),**counts,raw_identity_matches_empty=True,verify_reads=len(t),actual_fit_stale_reads=len(tr),stale_status=stale.status,source_authority=False))
    def test_actual_group_rank_math_and_full_set_fallback(self):
        for groups,query_group in ((13,11),(20,18)):
            b,s,F,C,x,y,p=self.fixture(groups=groups);raw=b.dumps();ns=b._owner.namespace
            sel=C[:12];res=C[12:]
            f=self.fit(b,namespace=ns,specs=s,fit=F,select=sel,mode='cross_diagonal',regs=(.01,))
            c=self.calibrate(b,orientation=f.proof,residual=res,mode='rank')
            self.assertEqual(f.status,'candidate_orientation_only')
            self.assertIsNotNone(c.proof)
            # Independent grouped rank calculation consumes actual current
            # numerical ranking only, never held label or manufactured score.
            buckets=collections.defaultdict(list)
            for p0 in res:buckets[p0.group].append(p0)
            req=tuple(self.Request(p0.left,tuple(z.right for z in buckets[p0.group])) for p0 in res)+(self.Request(x[0],tuple(y[:4])),)
            oracle=self.batch(b,proof=f.proof,requests=req,max_reads=4096)
            self.assertEqual(oracle.status,'complete')
            bygroup={}
            for p0,z in zip(res,oracle.rankings[:-1],strict=True):
                self.assertEqual(z.status,'numeric_ranking_only');self.assertEqual(z.identity_matches,(p0.right.anchor,))
                target=next(w.distance for w in z.rows if w.anchor==p0.right.anchor)
                worst=sum(w.distance<=target for w in z.rows) # all ties included
                bygroup[str(p0.group)]=max(bygroup.get(str(p0.group),0),worst)
            n=len(bygroup);k=((n+1)*9+9)//10;threshold=None if k>n else sorted(bygroup.values())[k-1]
            self.assertEqual(c.proof.calibration.groups,tuple(sorted(bygroup.items())))
            self.assertEqual((c.proof.calibration.order_rank,c.proof.calibration.threshold),(k,threshold))
            last=oracle.rankings[-1];dist=[w.distance for w in last.rows]
            bound=None if threshold is None else sorted(dist)[min(len(dist),threshold)-1]
            expected=[w.anchor for w in last.rows if bound is None or w.distance<=bound]
            a,trace=self.capture(self.issue,b,proof=c.proof,query=x[0],candidates=y[:4],query_group=query_group)
            d=self.decode_wire(a);self.flags(a,d)
            counts=self.source_proof_audit(d,trace,F,sel,res,x[0],y[:4])
            q=d['calibration'];self.assertEqual((q['group_count'],q['rank'],q['threshold'],q['selected']),(n,k,threshold,expected))
            self.assertFalse(q['exchangeability_verified']);self.assertFalse(d['ranking']['identity_matches'])
            self.assertEqual(a.status,'insufficient_groups_full_set' if threshold is None else 'candidate_set_only')
            self.assertEqual(counts['actual_reads'],93 if groups==13 else 149)
            self.assertEqual(d['ranking']['numeric_order'],list(last.numeric_order))
            self.assertEqual(raw,b.dumps())
            ROWS.append(dict(case='grouped_set',groups=groups,query_group=query_group,fit_calls=f.source_calls,calibrate_calls=c.source_calls,
                independent_rank_oracle_calls=oracle.source_calls,group_worst_tie_ranks=sorted(bygroup.values()),order_rank=k,threshold=threshold,
                selected_count=len(expected),candidate_count=4,status=a.status,wire_sha=sha(a.wire),wire_bytes=len(a.wire),**counts,exchangeability_verified=False,source_authority=False))
            if groups==20:
                # Meaningful G105 calibration-specific checks, not duplicate G94 port.
                for tag in ('threshold','exchangeability','query_group','factual_match','source_auth'):
                    tamper=self.decode_wire(a)
                    if tag=='threshold':tamper['calibration']['threshold']+=1
                    elif tag=='exchangeability':tamper['calibration']['exchangeability_verified']=True
                    elif tag=='query_group':tamper['query_group']=19
                    elif tag=='factual_match':tamper['ranking']['factual_match_verified']=True
                    else:tamper['source_authenticated']=True
                    bad,tr=self.capture(self.verify,b,proof=c.proof,query=x[0],candidates=y[:4],query_group=query_group,wire=self.encode(tamper))
                    self.assertIsNone(bad);self.assertEqual(len(tr),149)
                    ROWS.append(dict(case='calibrated_tamper',tag=tag,refused=True,actual_reissue_reads=len(tr)))
                # Same genuine current candidates under different explicitly
                # declared group do not requalify prior projection binding.
                other,tr=self.capture(self.verify,b,proof=c.proof,query=x[0],candidates=y[:4],query_group=19,wire=a.wire)
                self.assertIsNone(other);self.assertEqual(len(tr),149)
                denied,tr=self.capture(self.verify,b,proof=c.proof,query=x[0],candidates=y[:4],query_group=query_group,wire=a.wire,max_reads=148)
                self.assertIsNone(denied);self.assertEqual(len(tr),0)
                with self.assertRaises(ValueError):self.issue(b,proof=c.proof,query=x[0],candidates=y[:4],query_group=9)
                self.assertEqual(b.dumps(),raw)
                obs=next(o for op,o in self.decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
                b.write(self.encode(dict(obs,revision=1)),expected_prior=0)
                stale,tr=self.capture(self.issue,b,proof=c.proof,query=x[0],candidates=y[:4],query_group=query_group);ds=self.decode_wire(stale);self.flags(stale,ds)
                self.assertEqual(stale.status,'stale_or_unqualified_residual')
                self.assertIsNone(ds['calibration']);self.assertIsNone(ds['model']);self.assertFalse(ds['source_proofs']);self.assertIsNone(ds['ranking'])
                current=self.issue(b,proof=f.proof,query=x[0],candidates=y[:4]);self.assertEqual(current.status,'numeric_ranking_only')
                ROWS.append(dict(case='calibrated_bound_and_stale',query_group_mismatch_refused=True,group_overlap_refused=True,cap_refused_reads=0,
                    stale_status=stale.status,actual_residual_stale_reads=len(tr),raw_model_still_current=True,all_source_authority_false=True))

if __name__=='__main__':
    res=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CurrentG105))
    ok=res.wasSuccessful() and len(res.skipped)==0
    if OUT:Path(OUT).write_text(json.dumps(dict(tests_run=res.testsRun,success=ok,rows=ROWS),ensure_ascii=False,indent=2))
    sys.exit(0 if ok else 1)
