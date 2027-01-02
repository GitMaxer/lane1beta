import json
from hashlib import sha256
from dataclasses import replace
import unittest
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,encode
from .test_cross_space import packet,witness
from .current_report_relation_atlas import ReportEndpointRequest,read_report_endpoint,build_current_report_atlas,project_current_report_relation,direct_current_report_relation,proof_manifest
from .relation_atlas_wire import restore_numeric_atlas,pack_numeric_atlas

def fixture(seed=42,contexts=4,groups=8,missing=False,within_conflict=False):
    rng=np.random.default_rng(seed);labels=tuple(LABELS[:2]);b=KnowledgeBody(f'report-atlas-{seed}',('observer','entity','other'),{'loc':('observer','object')});req=[];values={}
    for i in range(contexts):
        c=f'ctx{i}';e=f'event:{c}';req.append(ReportEndpointRequest(c,packet(c,'observer'),e,'entity',labels))
        for g in range(groups):
            if missing and (i+g)%7==0:continue
            v=rng.uniform(-.08,.08,4);values[i,g]=v
            b.write(witness(c,'observer','entity',v,f'actual-group-{g}',labels=labels,source=f'{c}:{g}:0',event=e))
            if g==0: # repeated exact same group report, not independent
                b.write(witness(c,'observer','entity',v,f'actual-group-{g}',labels=labels,source=f'{c}:{g}:1',event=e))
        if within_conflict and i==0:
            b.write(witness(c,'observer','entity',values[i,0]+.01,'actual-group-0',labels=labels,source=f'{c}:0:2',event=e))
            b.write(witness(c,'observer','entity',values[i,1][:2],'actual-group-1',labels=labels[:1],source=f'{c}:1:1',event=e))
    return b,tuple(req),values

class CurrentReportAtlasTests(unittest.TestCase):
    def test_exact_current_reported_pair_and_no_fact_override(self):
        b,r,v=fixture();prior=b.dumps();ns=b._owner.namespace
        # The aggregate HKB facet remains conflict, though actual per-source
        # reports are individually observed. Never replace this fact status.
        f=b.read(r[0].packet);self.assertEqual(f.status,'observed');self.assertTrue(all(z[1]=='conflict'for z in f.facets))
        a=build_current_report_atlas(b,ns,r,min_groups=2);self.assertEqual(a.status,'reported_atlas_only');self.assertEqual(a.admitted_groups,8);self.assertEqual(a.admitted_endpoint_reports,32);self.assertEqual(a.hkb_calls,4);self.assertEqual(a.raw_source_reads,36)
        p=project_current_report_relation(b,a.proof,'ctx0','ctx1');d=direct_current_report_relation(b,ns,r[0],r[1]);self.assertEqual(p.status,'reported_numeric_candidate_only');self.assertEqual(p.displacement,d.displacement);self.assertEqual(p.decision_sha,d.decision_sha);self.assertEqual(p.hkb_calls,2);self.assertEqual(p.raw_source_reads,18);self.assertEqual(p.raw_source_bytes,d.raw_source_bytes)
        self.assertEqual(p.actual_groups,tuple(f'actual-group-{i}'for i in range(8)));self.assertEqual(p.reported_value_disagreement,(True,True));self.assertFalse(p.source_authenticated);self.assertFalse(p.execution_permitted)
        rr=project_current_report_relation(b,a.proof,'ctx1','ctx0');np.testing.assert_array_equal(rr.displacement,-np.asarray(p.displacement));self.assertEqual(len(p.source_pins[0][1]),2)
        self.assertEqual(b.dumps(),prior);self.assertEqual(b.read(r[0].packet).wire(),f.wire())
    def test_missing_and_within_group_conflict_exclusion(self):
        b,r,v=fixture(within_conflict=True);ns=b._owner.namespace;e=read_report_endpoint(b,ns,r[0]);by={g.group:g for g in e.receipt.groups};self.assertEqual(by['actual-group-0'].status,'within_group_value_conflict');self.assertEqual(by['actual-group-1'].status,'missing_requested_facet')
        a=build_current_report_atlas(b,ns,r);p=project_current_report_relation(b,a.proof,'ctx0','ctx1');self.assertEqual(len(p.actual_groups),6);self.assertNotIn('actual-group-0',p.actual_groups);self.assertNotIn('actual-group-1',p.actual_groups)
        b,r,v=fixture(missing=True);a=build_current_report_atlas(b,b._owner.namespace,r);p=project_current_report_relation(b,a.proof,'ctx0','ctx1');self.assertEqual(p.actual_groups,tuple(f'actual-group-{i}'for i in range(8)if i%7 and (1+i)%7))
    def test_revision_exact_scope_and_cold(self):
        b,r,v=fixture();ns=b._owner.namespace;a=build_current_report_atlas(b,ns,r);p=project_current_report_relation(b,a.proof,'ctx0','ctx1')
        cold=KnowledgeBody.loads(b.dumps());q=project_current_report_relation(cold,a.proof,'ctx0','ctx1');self.assertEqual(p.decision_sha,q.decision_sha)
        b.write(witness('ctx2','observer','entity',v[2,1],'actual-group-1',labels=r[2].labels,source='ctx2:1:0',event=r[2].event,revision=1),expected_prior=0)
        self.assertEqual(project_current_report_relation(b,a.proof,'ctx0','ctx1').decision_sha,p.decision_sha)
        self.assertEqual(project_current_report_relation(b,a.proof,'ctx0','ctx2').status,'stale_endpoint_receipt')
        b.write(witness('ctx0','observer','entity',v[0,1],'actual-group-1',labels=r[0].labels,source='ctx0:1:0',event=r[0].event,revision=1),expected_prior=0)
        self.assertEqual(project_current_report_relation(b,a.proof,'ctx0','ctx1').status,'stale_endpoint_receipt')
    def test_role_time_polarity_identity_conflict(self):
        b,r,v=fixture();ns=b._owner.namespace
        bad=replace(r[1],packet=packet('ctx1','observer',time=2));self.assertEqual(build_current_report_atlas(b,ns,(r[0],bad)).status,'incompatible_endpoint_inventory')
        bad=replace(r[1],target_identity='other');self.assertEqual(build_current_report_atlas(b,ns,(r[0],bad)).status,'incompatible_endpoint_inventory')
        bad=replace(r[0],event='wrong');self.assertEqual(read_report_endpoint(b,ns,bad).status,'event_identity_or_polarity_mismatch')
        b.write(witness('ctx0','observer','other',v[0,1],'new-actual-group',labels=r[0].labels,source='conflict',event=r[0].event))
        self.assertEqual(read_report_endpoint(b,ns,r[0]).status,'event_conflict_or_ambiguity')
    def test_forged_numeric_capsule_and_receipt(self):
        b,r,v=fixture();a=build_current_report_atlas(b,b._owner.namespace,r);p=a.proof;m=restore_numeric_atlas(p.capsule,p.capsule_sha);key=next(k for k in m.sums if k[1]=='ctx0');m.sums[key][0]+=1<<m.exponents[0]
        cap=pack_numeric_atlas(m);bad=replace(p,capsule=cap.wire,capsule_sha=cap.sha);bad=replace(bad,manifest_sha=sha256(proof_manifest(bad)).hexdigest())
        self.assertEqual(project_current_report_relation(b,bad,'ctx0','ctx1').status,'stored_numeric_relation_mismatch')
        rr=replace(p.endpoint_receipts[0],binding_sha='0'*64);bad=replace(p,endpoint_receipts=(rr,*p.endpoint_receipts[1:]));bad=replace(bad,manifest_sha=sha256(proof_manifest(bad)).hexdigest())
        self.assertEqual(project_current_report_relation(b,bad,'ctx0','ctx1').status,'stale_endpoint_receipt')
    def test_reverse_actual_before_not_after(self):
        b,r,v=fixture(contexts=2,groups=4);ns=b._owner.namespace
        reverse=tuple(replace(q,packet=packet(q.context,'entity',reverse=True),target_identity='observer')for q in r)
        a=build_current_report_atlas(b,ns,reverse);self.assertEqual(a.status,'insufficient_complete_endpoints')
        for q in r:
            for g in range(4):
                c=q.context;x=json.loads(witness(c,'observer','entity',v[int(c[-1]),g],f'actual-group-{g}',labels=q.labels,source=f'{c}:{g}:0',event=q.event,revision=1));x['before']=x['after'];b.write(encode(x),expected_prior=0)
            x=json.loads(witness(c,'observer','entity',v[int(c[-1]),0],'actual-group-0',labels=q.labels,source=f'{c}:0:1',event=q.event,revision=1));x['before']=x['after'];b.write(encode(x),expected_prior=0)
        a=build_current_report_atlas(b,ns,reverse);self.assertEqual(a.status,'reported_atlas_only');p=project_current_report_relation(b,a.proof,'ctx0','ctx1');self.assertEqual(p.status,'reported_numeric_candidate_only')
    def test_batch_union_and_local_stale(self):
        from .current_report_relation_atlas import project_current_report_relations,direct_current_report_relations
        b,r,v=fixture();ns=b._owner.namespace;a=build_current_report_atlas(b,ns,r);pairs=(('ctx0','ctx1'),('ctx0','ctx2'),('ctx2','ctx3'))
        batch=project_current_report_relations(b,a.proof,pairs);direct=direct_current_report_relations(b,ns,r,pairs)
        self.assertEqual(batch.hkb_calls,4);self.assertEqual(direct.hkb_calls,4);self.assertEqual(batch.raw_source_reads,direct.raw_source_reads);self.assertEqual(tuple(p.decision_sha for _,_,p in batch.results),tuple(p.decision_sha for _,_,p in direct.results))
        b.write(witness('ctx2','observer','entity',v[2,1],'actual-group-1',labels=r[2].labels,source='ctx2:1:0',event=r[2].event,revision=1),expected_prior=0)
        z=project_current_report_relations(b,a.proof,pairs);self.assertEqual(tuple(p.status for _,_,p in z.results),('reported_numeric_candidate_only','stale_endpoint_receipt','stale_endpoint_receipt'));self.assertEqual(z.results[0][2].decision_sha,batch.results[0][2].decision_sha)
    def test_compact_requalification_no_digest_authority(self):
        from .current_report_relation_atlas import compact_report_proof,compact_manifest,project_compact_current_report_relations,project_current_report_relations
        b,r,v=fixture();ns=b._owner.namespace;a=build_current_report_atlas(b,ns,r);p=compact_report_proof(a.proof);pairs=(('ctx0','ctx1'),('ctx2','ctx3'))
        self.assertLess(len(compact_manifest(p)),len(proof_manifest(a.proof)))
        full=project_current_report_relations(b,a.proof,pairs);compact=project_compact_current_report_relations(KnowledgeBody.loads(b.dumps()),p,pairs);self.assertEqual(tuple(z.decision_sha for _,_,z in full.results),tuple(z.decision_sha for _,_,z in compact.results));self.assertEqual(full.raw_source_reads,compact.raw_source_reads)
        b.write(witness('ctx0','observer','entity',v[0,1],'actual-group-1',labels=r[0].labels,source='ctx0:1:0',event=r[0].event,revision=1),expected_prior=0)
        z=project_compact_current_report_relations(b,p,pairs);self.assertEqual(tuple(q.status for _,_,q in z.results),('stale_endpoint_receipt','reported_numeric_candidate_only'))
        # Even replacing the old endpoint digest with the new current digest
        # and rehashing the manifest cannot authorize stale numeric bindings.
        e=read_report_endpoint(b,ns,r[0]);bad=replace(p,endpoint_bindings=tuple((k,e.receipt.binding_sha if k=='ctx0'else v)for k,v in p.endpoint_bindings));bad=replace(bad,manifest_sha=sha256(compact_manifest(bad)).hexdigest())
        self.assertNotEqual(project_compact_current_report_relations(b,bad,pairs).results[0][2].status,'reported_numeric_candidate_only')
    def test_exact_value_refresh_old_record_required_and_no_global_current_claim(self):
        from .current_report_relation_atlas import refresh_current_report_endpoint,project_current_report_relations
        b,r,v=fixture();ns=b._owner.namespace;a=build_current_report_atlas(b,ns,r);old=read_report_endpoint(b,ns,r[0]);pairs=(('ctx0','ctx1'),('ctx1','ctx2'),('ctx2','ctx3'))
        b.write(witness('ctx0','observer','entity',v[0,1]+.01,'actual-group-1',labels=r[0].labels,source='ctx0:1:0',event=r[0].event,revision=1),expected_prior=0)
        b.write(witness('ctx2','observer','entity',v[2,1],'actual-group-1',labels=r[2].labels,source='ctx2:1:0',event=r[2].event,revision=1),expected_prior=0)
        bad=replace(old,values=((old.values[0][0],tuple(np.asarray(old.values[0][1])+.01),old.values[0][2]),*old.values[1:]))
        self.assertEqual(refresh_current_report_endpoint(b,a.proof,'ctx0',bad).status,'old_report_coordinate_mismatch')
        z=refresh_current_report_endpoint(b,a.proof,'ctx0',old);self.assertEqual(z.status,'reported_local_numeric_refresh_only');self.assertEqual(z.hkb_calls,1);self.assertEqual(z.changed_groups,1);self.assertEqual(z.changed_sum_slots+z.changed_raw_slots,1)
        batch=project_current_report_relations(b,z.proof,pairs);self.assertEqual(tuple(p.status for _,_,p in batch.results),('reported_numeric_candidate_only','stale_endpoint_receipt','stale_endpoint_receipt'))
        current=direct_current_report_relation(b,ns,r[0],r[1]);self.assertEqual(batch.results[0][2].decision_sha,current.decision_sha)
    def test_refresh_availability_change_refused(self):
        from .current_report_relation_atlas import refresh_current_report_endpoint
        b,r,v=fixture();ns=b._owner.namespace;a=build_current_report_atlas(b,ns,r);old=read_report_endpoint(b,ns,r[0])
        b.write(witness('ctx0','observer','entity',v[0,1],'new-actual-group',labels=r[0].labels,source='new-group',event=r[0].event))
        self.assertEqual(refresh_current_report_endpoint(b,a.proof,'ctx0',old).status,'availability_or_group_scope_changed')
    def test_one_declared_group_repeated_is_not_paired_support(self):
        b,r,v=fixture(contexts=2,groups=1);ns=b._owner.namespace;a=build_current_report_atlas(b,ns,r,min_groups=2);self.assertEqual(a.status,'reported_atlas_only');self.assertEqual(a.admitted_groups,1);self.assertEqual(a.admitted_endpoint_reports,2);self.assertEqual(a.raw_source_reads,4)
        p=project_current_report_relation(b,a.proof,'ctx0','ctx1');self.assertEqual(p.status,'insufficient_shared_actual_groups');self.assertEqual(p.actual_groups,('actual-group-0',));self.assertEqual(p.aggregate_status,('insufficient_evidence','insufficient_evidence'));self.assertFalse(p.execution_permitted)
    def test_explicit_absent_event_refused(self):
        b,r,v=fixture(contexts=2,groups=2);ns=b._owner.namespace
        for g in range(2):
            b.write(witness('ctx0','observer','entity',v[0,g],'actual-group-'+str(g),labels=r[0].labels,source=f'ctx0:{g}:0',event=r[0].event,revision=1,present=False),expected_prior=0)
        b.write(witness('ctx0','observer','entity',v[0,0],'actual-group-0',labels=r[0].labels,source='ctx0:0:1',event=r[0].event,revision=1,present=False),expected_prior=0)
        self.assertNotEqual(read_report_endpoint(b,ns,r[0]).status,'reported_endpoint_only')
