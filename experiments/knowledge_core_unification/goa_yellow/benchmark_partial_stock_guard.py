"""Read-only, detached exact-content audit of locked partial stock acquisition.

No native calls. Recreate exact externally reported HKB rows; verify every
Map digest against the contemporaneous log, recreate original learner output
under a NEW local fixture issuer, not the historical issuer authority.
"""
from pathlib import Path
import argparse,json,sys
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.goa_yellow.benchmark_u16_recurrent_transfer import load_reference
from experiments.knowledge_core_unification.goa_yellow.u16_fixture_issuer import ExternalFixtureIssuer
from experiments.knowledge_core_unification.goa_yellow.fixture_law_verify import verify_fixture_law
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,issue_law_catalog
from experiments.knowledge_core_unification.goa_yellow.cognitive_menu import dispatch,NestedEvidenceIntent
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
CAP=1000000
def run(reference,manifest,raw):
    core,_,bench,_,n=load_reference(reference,manifest)
    geom=sys.modules['hkb.geometry'];worlds=sys.modules['experiments.worlds'];binding=bind_hkb_read(core.read)
    inputs=json.loads(raw.read_text());rows=[];errors=[]
    for p in inputs['panel']:
        seed=p['seed']; scope=f'fixture/goa-yellow/seeded-owner-{seed}'
        split=worlds.generate(1000,1701)
        w=split.visible
        issuer=ExternalFixtureIssuer(core,geom,bench,worlds,reference,manifest,f'fixture-author-{seed}')
        token=issuer.preissue(split,1701);receipts,sels=issuer.execute(token,split)
        laws=tuple(s.law for s in sels)
        assert w.version==p['original_author_generation'] and token.token_id==p['learner_token']
        assert [x.issue_id for x in receipts]==p['issue_ids'] # public content, NOT historical identity
        assert [(a,b) for a,b in laws[0].fit_versions]==[tuple(x) for x in p['fit_versions']]
        a,b,c=('n.1701.2.0','n.1701.2.1','n.1701.2.2')
        query=Query(a,'h')
        for i,(sub,role,obj) in enumerate(((a,'a',b),(b,'b',c))):
            lesson=p['lessons'][i];assert lesson['hkb_commit'] and lesson['correlation']
            assert not p['lessons'][2]['hkb_commit']
            rec=core.Fact(f'fixture-source-{seed}-{i}',scope,sub,role,obj,f'fixture-source-group-{seed}-{i}')
            w=w.revise(add=(rec,))
            assert w.version==lesson['map_generation']
            assert not w.lookup(scope,a,'mode') and not w.lookup(scope,a,'h')
            ans=core.read(w,laws,scope,a)
            traces=tuple((law.key,tuple(t.status for t in core.inspect(w,law,scope,a))) for law in laws)
            assert all(st==('unknown_guard',) for _,st in traces)
            assert ans.status==p['query_history'][i]['author_status']=='unknown' and ans.values==()
            law_checks=[verify_fixture_law(binding,w,issuer.registry,r,s,s.law,total_work_units=CAP,query_scope=scope,query_subject=a) for r,s in zip(receipts,sels)]
            assert all(v.status=='fixture_current_verified' and v.actual_fit_witness_match and not v.empirical_law_authority for v in law_checks)
            pin,fee=caller_catalog_pin(binding,w,laws,owner=f'detached-guard-audit-{seed}',context=scope)
            issue=issue_law_catalog(binding,w,laws,pin)
            intent=NestedEvidenceIntent(pin,issue.catalog,laws,query)
            r=dispatch(w,intent,budget=CAP-fee-issue.work_units,hkb_binding=binding); e=r.result
            assert r.status=='unknown_questions_only' and e.complete_frontier and not e.routes and not e.nodes
            assert all(x.object is None and x.generation==w.version and x.scope_version==w.scope_versions[scope] and not x.execution_permitted and not x.write_permitted and not w.lookup(scope,x.subject,x.predicate) for x in e.questions)
            assert (a,'mode') in {(x.subject,x.predicate) for x in e.questions}
            assert not e.hkb_support_qualified and not r.execution_permitted and not e.write_permitted
            assert e.source.base.read.nested.values==()
            low=dispatch(w,intent,budget=1,hkb_binding=binding)
            assert not low.result.complete_frontier and not low.result.questions and not low.result.routes
            rows.append(dict(seed=seed,step=i+1,map_generation=w.version,scope_version=w.scope_versions[scope],historical_map_content_digest_match=True,historical_issuer_identity_reused=False,detached_reissued_law_content_match=True,actual_original_learner_reexecution=True,oracle_status=ans.status,oracle_values=ans.values,per_law_traces=traces,declared_guard_alternatives=[l.guard for l in laws],questions=[asdict(x) for x in e.questions],source_status=e.source.status,reason=e.reason,status=r.status,complete=e.complete_frontier,unknown_replay_work=e.witness_work,work=fee+issue.work_units+e.work_units,low_cap_status=low.status,source_routes=0,proof_nodes=0,hkb_support_qualified=False,write_permitted=False,execution_permitted=False))
    return dict(input_log_sha256=sha256(raw.read_bytes()).hexdigest(),detached=True,live_source_authority=False,actual_stock_physics_ticks=0,map_writes_to_current_hkb=0,rows=rows,summary=dict(owners=len(inputs['panel']),epochs=len(rows),exact_generation_matches=sum(r['historical_map_content_digest_match'] for r in rows),oracle_unknown=sum(r['oracle_status']=='unknown' for r in rows),guard_question_epochs=sum(any(q['predicate']=='mode' for q in r['questions']) for r in rows),final_guard_questions=sum(any(q['predicate']=='mode' for q in r['questions']) for r in rows if r['step']==2),source_routes=sum(r['source_routes'] for r in rows),errors=errors))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--log',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();d=run(a.reference,a.manifest,Path(a.log));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2))
