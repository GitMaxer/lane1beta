"""Independent actual external nonzero HKB cue controls, no native import.

Uses the exact unchanged prior Orange source closure, newly pinned via
the full 252d54e9→c0faacd2 compare (zero overlap) and direct key blobs.
Fresh authored external observations/cues, not production candidate/zone,
U16 fact association, native C or physical clocks.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json,os,sys,unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS,encode,decode
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.current_phase_image import PhaseBasis
from experiments.knowledge_core_unification.goa_orange_integration.current_geometry_batch import PhasePairPlan
from experiments.knowledge_core_unification.goa_orange_integration.geometry_advisory import issue_geometry_advisory,verify_geometry_advisory

ROWS=[]
SEEDS=(54101,54103,54107)
def sha(x):return sha256(x).hexdigest()
def cue_hash(v):return sha(encode(tuple(map(float,v))))
def cue_packet(pk,cue):
    d=decode(pk);d['cue64']=tuple(map(float,cue));return Query.parse(encode(d)).wire()

def world(seed):
    b=KnowledgeBody(f'n54-independent-{seed}',('a','src:a','unknown'),{'loc':('observer','object')})
    # Explicit same authored geometry across distinct current sources/scopes.
    x=np.array([[.26,.24,.50],[.29,.31,.40]])@_SIMPLEX
    for ctx,t in (('target',1),('other',1),('target',2)):
        for w in range(2):
            o=decode(witness(ctx,'src:a','a',x.ravel(),f'{ctx}:{t}:group{w}',labels=LABELS[:2],time=t,
                source=f'{ctx}:{t}:source{w}',event=f'{ctx}:{t}:event'))
            b.write(encode(dict(o,before=o['after'])))
    return b

def plans_for(body,a,c=None):
    ba=PhaseBasis(np.tile([.1,.2,-.1,.05],(8,1)),np.zeros(8))
    bb=PhaseBasis(np.tile([-.05,.1,.2,-.1],(8,1)),np.full(8,.01))
    inv=[('forward','target',1,False,a),('reverse','target',1,True,a),('context','other',1,False,a),('time','target',2,False,a)]
    if c is not None:inv.insert(1,('forward','target',1,False,c))
    out=[]
    for label,ctx,t,rev,v in inv:
        p=cue_packet(packet(ctx,'a'if rev else'src:a',time=t,reverse=rev),v)
        f=body.read(p);assert f.status=='observed'
        out.append(PhasePairPlan(RegionSpec(label,'scope',ctx,t,LABELS[:2],(p,)),FacetRequest(f.anchor,f.identity,p),ba,bb,(6,6)))
    return tuple(out)

def counted(fn,b,plans,**kw):
    rows=[];old=KnowledgeBody.read
    def read(owner,pk,*a,**k):
        f=old(owner,pk,*a,**k);rows.append((owner,pk,f));return f
    with patch.object(KnowledgeBody,'read',new=read):
        z=fn(b,namespace=b._owner.namespace,plans=plans,**kw)
    nbytes=sum(len(p)+len(f.wire())for o,p,f in rows)
    return z,rows,nbytes

class TestN54SourceOnly(unittest.TestCase):
    def assert_advisory(self,b,plans,z,rows,nbytes):
        self.assertIsNotNone(z)
        self.assertTrue(z.external_geometry_only)
        self.assertFalse(z.source_authenticated or z.execution_permitted or z.batch.execution_permitted)
        self.assertTrue(all(v is None for v in (z.native_c_fingerprint,z.native_zap_pin,z.native_role_lease,z.physical_resonance_tick)))
        self.assertEqual(len(rows),z.batch.actual_calls);self.assertEqual(nbytes,z.batch.actual_source_bytes)
        self.assertEqual(len(rows),z.batch.frame_serializations)
        self.assertTrue(all(o is b for o,p,f in rows))
        d=decode(z.wire,8<<20)
        read={sha(Query.parse(p).wire()):(p,f) for o,p,f in rows}
        self.assertEqual(len(read),len(rows))
        for plan,r,ix in zip(plans,d['results'],d['declared_plan_refs'],strict=True):
            self.assertEqual(len(ix),1)
            q=Query.parse(plan.request.packet);sq=sha(q.wire());o=q.orientations[0];decl=d['declared_queries'][ix[0]]
            self.assertEqual(decl['query'],sq);self.assertEqual(decl['external_hkb_cue64_sha'],cue_hash(q.cue64))
            self.assertEqual(decl['cue_kind'],'external_hkb64_not_native_c')
            self.assertTrue(np.linalg.norm(q.cue64)>0)
            self.assertTrue('candidate_vector' not in decl and 'zone' not in decl and 'native_c' not in decl)
            self.assertEqual((decl['scope'],decl['context'],decl['time'],decl['predicate'],decl['from_role'],decl['identity'],decl['to_role']),
                             (q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
            _,f=read[sq];p=d['source_proofs'][r['source']]
            self.assertEqual(f.query_sha,sq);self.assertEqual(p['frame'],sha(f.wire()))
            self.assertEqual(tuple(tuple(x)for x in p['pins']),f.pins)
            self.assertEqual(tuple(p['role']),(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
        return d
    def test_nonzero_scope_source_actual_current(self):
        for seed in SEEDS:
            b=world(seed);raw=b.dumps();rng=np.random.default_rng(seed)
            a=rng.normal(size=64);a/=np.linalg.norm(a);c=rng.normal(size=64);c/=np.linalg.norm(c)
            plans=plans_for(b,a,c);self.assertEqual(len(plans),5)
            f0,f1,f2,f3,f4=(b.read(p.request.packet)for p in plans)
            self.assertNotEqual(f0.query_sha,f1.query_sha)
            self.assertEqual(replace(f0,query_sha=f1.query_sha),f1)
            self.assertEqual(f0.pins,f2.pins);self.assertNotEqual(f0.identity,f2.identity)
            self.assertEqual(len({f0.pins,f3.pins,f4.pins}),3)
            self.assertFalse(b.current(plans[1].request.packet,f0));self.assertTrue(b.current(plans[1].request.packet,f1))
            old,reads,nb=counted(issue_geometry_advisory,b,plans);doc=self.assert_advisory(b,plans,old,reads,nb)
            self.assertEqual(len(reads),5);self.assertEqual(len({x['decision']for x in doc['results']}),5)
            self.assertEqual(len({x['external_hkb_cue64_sha']for x in doc['declared_queries']}),2)
            self.assertEqual(len({encode((x['shared_score'],x['independent_score']))for x in doc['results']}),1)
            self.assertEqual(raw,b.dumps())
            cold=KnowledgeBody.loads(raw)
            same,cor,cob=counted(verify_geometry_advisory,cold,plans,wire=old.wire)
            self.assertEqual(same.wire,old.wire);self.assert_advisory(cold,plans,same,cor,cob)
            self.assertEqual(len(cor),5);self.assertIsNot(b,cold)
            obs=next(o for op,o in decode(raw,16<<20)['actions'] if op=='write'and o['source']=='target:1:source0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            stale,rr,rb=counted(verify_geometry_advisory,b,plans,wire=old.wire)
            self.assertIsNone(stale);self.assertEqual(len(rr),5)
            fresh,fr,fb=counted(issue_geometry_advisory,b,plans);new=self.assert_advisory(b,plans,fresh,fr,fb)
            self.assertNotEqual(fresh.wire,old.wire)
            self.assertEqual([(x['shared_score'],x['independent_score'])for x in doc['results']],[(x['shared_score'],x['independent_score'])for x in new['results']])
            changed=[i for i,(x,y)in enumerate(zip(doc['results'],new['results'],strict=True))if x['decision']!=y['decision']]
            self.assertEqual(changed,[0,1,2])
            ROWS.append(dict(case='nonzero_source_scope',seed=seed,distinct_nonzero_norms=[float(np.linalg.norm(a)),float(np.linalg.norm(c))],
                same_actual_frame_except_query_sha=True,same_geometry_distinct_typed_decisions=5,exact_source_frames=5,
                separate_context_time_pins=True,cold_current_reissue=True,same_value_revision_changed_plan_indices=changed,
                issue_reads=len(reads),issue_source_bytes=nb,cold_reads=len(cor),stale_actual_reads=len(rr),fresh_reads=len(fr),fresh_source_bytes=fb))
    def test_float32_alias_not_current_canonical_query(self):
        for seed in SEEDS:
            b=world(seed);raw=b.dumps();rng=np.random.default_rng(seed+100)
            v=rng.normal(size=64);v/=np.linalg.norm(v);w=v.copy();w[0]=np.nextafter(w[0],np.inf)
            self.assertNotEqual(v[0],w[0]);self.assertEqual(np.asarray(v,dtype='<f4').tobytes(),np.asarray(w,dtype='<f4').tobytes())
            self.assertNotEqual(cue_hash(v),cue_hash(w))
            p=plans_for(b,v);q=plans_for(b,w)
            a,ar,ab=counted(issue_geometry_advisory,b,p);c,cr,cb=counted(issue_geometry_advisory,b,q)
            ad=self.assert_advisory(b,p,a,ar,ab);cd=self.assert_advisory(b,q,c,cr,cb)
            self.assertNotEqual(a.wire,c.wire)
            self.assertEqual([(x['shared_score'],x['independent_score'])for x in ad['results']],[(x['shared_score'],x['independent_score'])for x in cd['results']])
            bad,rr,rb=counted(verify_geometry_advisory,b,q,wire=a.wire);self.assertIsNone(bad);self.assertEqual(len(rr),4)
            # External canonical raw whitespace equality is specifically not
            # a typed observer request commitment or physical fingerprint.
            alias=replace(p[0],request=replace(p[0].request,packet=b' '+p[0].request.packet+b'\n'))
            same,sr,sb=counted(verify_geometry_advisory,b,(alias,*p[1:]),wire=a.wire)
            self.assertEqual(same.wire,a.wire);self.assertEqual(len(sr),4)
            self.assertEqual(raw,b.dumps())
            ROWS.append(dict(case='float64_ulp_alias',seed=seed,raw_float32_bytes_equal=True,canonical_external_cue_distinct=True,
                both_current_actual_geometry_equal=True,old_cross_cue_wire_refused=True,old_cross_cue_actual_reads=len(rr),
                canonical_whitespace_alias_current=True,alias_reads=len(sr),physical_c_fingerprint_verified=False,
                issue1_reads=len(ar),issue2_reads=len(cr),source_bytes_first=ab,source_bytes_second=cb))
    def test_invalid_nonzero_and_unknown(self):
        b=world(SEEDS[0]);a=np.full(64,.125);plans=plans_for(b,a)
        old=KnowledgeBody.read;reads=[]
        def read(x,p,*aa,**kw):
            reads.append(p);return old(x,p,*aa,**kw)
        for invalid in ([2.]*64,[.1]*63):
            d=decode(plans[0].request.packet);d['cue64']=invalid;pk=encode(d)
            with self.assertRaises(ValueError),patch.object(KnowledgeBody,'read',new=read):
                bad=replace(plans[0],spec=replace(plans[0].spec,packets=(pk,)),request=replace(plans[0].request,packet=pk))
                issue_geometry_advisory(b,namespace=b._owner.namespace,plans=(bad,*plans[1:]))
            self.assertEqual(reads,[])
        pk=cue_packet(packet('target','unknown'),a);f=b.read(pk);self.assertEqual(f.status,'unknown')
        self.assertFalse(b.current(pk,b.read(plans[0].request.packet)))
        ROWS.append(dict(case='invalid_unknown',invalid_cue_refusals=2,actual_reads_before_invalid_refusal=0,nonzero_unknown_remains_unknown=True))
    @classmethod
    def tearDownClass(cls):
        assert not any(n.startswith(('ziwago','torch','experiments.knowledge_core_unification.goa_yellow'))for n in sys.modules)

if __name__=='__main__':
    s=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestN54SourceOnly))
    out=os.environ.get('GOA_N54_AUDIT_OUTPUT')
    if out:Path(out).write_text(json.dumps(dict(tests_run=s.testsRun,success=s.wasSuccessful(),skips=len(s.skipped),rows=ROWS),indent=2)+'\n')
    sys.exit(0 if s.wasSuccessful() and not s.skipped else 1)
