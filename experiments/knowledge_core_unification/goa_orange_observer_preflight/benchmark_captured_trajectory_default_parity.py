import json
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.goa_orange.test_current_report_relation_atlas import fixture
from experiments.knowledge_core_unification.goa_orange.test_cross_space import witness
from experiments.knowledge_core_unification.goa_orange_integration.reported_variant_atlas import current_reported_variants
from experiments.knowledge_core_unification.goa_orange.current_report_relation_atlas import read_report_endpoint
from experiments.knowledge_core_unification.goa_orange.current_report_trajectory import current_report_trajectories
from experiments.knowledge_core_unification.goa_orange_integration.reported_trajectory_advisory import issue_reported_trajectory_advisory,_clean_path
rows=[]
for seed,miss,conflict in ((57091,False,False),(57093,True,False),(57097,True,True)):
    b,r,v=fixture(seed=seed,contexts=5,groups=8,missing=miss);ns=b._owner.namespace
    if conflict:
        b.write(witness('ctx0','observer','other',v[0,1],'conflict-group',labels=r[0].labels,source='n57-conflict',event=r[0].event))
        for sid in tuple(b._active):
            if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
    p=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
    for mode in ('integer_cached','integer','direct'):
        raw=tuple(asdict(current_reported_variants(b,namespace=ns,packet=q.packet,max_events=2,max_variants=8))for q in r)
        endpoints=tuple(asdict(read_report_endpoint(b,ns,q,allow_unavailable=True))for q in r)
        batch=current_report_trajectories(b,ns,r,p,mode=mode)
        counts={k:getattr(batch,k) for k in ('hkb_calls','event_checks','raw_source_reads','frame_bytes','raw_source_bytes','logical_numeric_bytes','subset_cache_entries','subset_cache_hits','subset_cache_bytes','receipt_cache_entries','receipt_cache_hits','receipt_cache_index_bytes','request_cache_manifest_bytes')}
        adv=issue_reported_trajectory_advisory(b,namespace=ns,requests=r,paths=p,mode=mode)
        rows.append(dict(seed=seed,mode=mode,variants_sha=sha256(encode(raw)).hexdigest(),endpoint_sha=sha256(encode(endpoints)).hexdigest(),
            batch_sha=sha256(encode(tuple(_clean_path(z)for z in batch.results))).hexdigest(),counts=counts,advisory_sha=sha256(adv.wire).hexdigest(),
            advisory_calls=adv.actual_source_calls,advisory_bytes=adv.actual_source_bytes))
print(json.dumps(rows,sort_keys=True,indent=2))
