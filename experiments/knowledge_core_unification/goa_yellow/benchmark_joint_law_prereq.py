"""Design-only prerequisite: current original law after new scope Map epochs.

This deliberately uses detached synthetic Map revisions with no native
captures or source-correlation authority. It is not the joint fixture run,
not a real stock source commitment, no physics or native preflight.
"""
import argparse,json,sys
from pathlib import Path
from .benchmark_u16_recurrent_transfer import load_reference
from .u16_fixture_issuer import ExternalFixtureIssuer
from .fixture_law_verify import verify_fixture_law
from .law_fit_audit import FitBudget
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
from .qualified_catalog_read import read_qualified_catalog
from .nested_reasoning import NestedBudget
from .extraction import ExtractionBudget
from .proofs import Query
SEEDS=(20270102,20270103,20270104);CAP=1000000
CB=CatalogBudget(max_work_units=500000);NB=NestedBudget(max_work_units=500000)
VB=ExtractionBudget(max_work_units=500000,max_nodes=2048,max_seeds=1,max_roles=128,max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096)
FB=FitBudget(max_work_units=500000,max_scope_rows=65536)
def run(reference,manifest):
    core,_,bench,_,_=load_reference(reference,manifest);geo=sys.modules['hkb.geometry'];worlds=sys.modules['experiments.worlds'];binding=bind_hkb_read(core.read)
    errors=[];rows=[]
    for seed in SEEDS:
        split=worlds.generate(1000,1701);issuer=ExternalFixtureIssuer(core,geo,bench,worlds,reference,manifest,f'design-only-{seed}')
        token=issuer.preissue(split,1701);receipts,selected=issuer.execute(token,split)
        actual_laws=tuple(s.law for s in selected);day=next(i for i,s in enumerate(selected) if s.law.guard==('mode','day'));night=1-day
        qscope=f'design-only-not-stock/seed-{seed}';names=split.vocab['area/02'];a,b,c=names[:3];q=Query(a,'h')
        assert (a,b,c)==('n.1701.2.0','n.1701.2.1','n.1701.2.2')
        w=split.visible;original=w.version
        facts=(core.Fact(f'design-{seed}-a',qscope,a,'a',b,f'design-{seed}-src-a'),
               core.Fact(f'design-{seed}-b',qscope,b,'b',c,f'design-{seed}-src-b'),
               core.Fact(f'design-{seed}-guard',qscope,a,'mode','day',f'design-{seed}-src-guard'))
        for step in range(4):
            if step:w=w.revise(add=(facts[step-1],))
            # Actual current Map object differs from original after each
            # design-only scope revision. Original Law object/fit pins not re-pinned.
            vr=[verify_fixture_law(binding,w,issuer.registry,r,s,s.law,total_work_units=CAP,fit_budget=FB,query_scope=qscope,query_subject=a) for r,s in zip(receipts,selected)]
            actual=core.read(w,actual_laws,qscope,a)
            expected='inferred' if step==3 else 'unknown'
            if any(x.status!='fixture_current_verified' or not x.active_original_issuance_verified or not x.current_fit_verified or not x.actual_fit_witness_match or x.production_authority or x.query_hkb_supported for x in vr):errors.append((seed,step,'issuer_current_verification'))
            if vr[day].query_status!=expected or vr[night].query_status!='unknown' or actual.status!=expected or actual.values!=((c,) if step==3 else ()):errors.append((seed,step,'actual_query_oracle',actual.status,actual.values))
            if any(w.scope_versions[s]!=pin for s,pin in token.fit_versions):errors.append((seed,step,'fit_scope_changed'))
            p,pc=caller_catalog_pin(binding,w,actual_laws,owner=f'design-only-{seed}',context=qscope,budget=CB);catalog=issue_law_catalog(binding,w,actual_laws,p,CB)
            r=read_qualified_catalog(w,q,binding=binding,catalog=catalog.catalog,pin=p,laws=actual_laws,total_work_units=CAP-pc-catalog.work_units,catalog_budget=CB,nested_budget=NB,verification_budget=VB,shared_prefix=True)
            leafs=[]
            if step<3:
                if r.qualified_values:errors.append((seed,step,'invented_missing_guard_proof'))
            else:
                if r.status!='conditional_derived' or tuple(v.object for v in r.qualified_values)!=(c,) or not r.replay_verified:errors.append((seed,step,'conditional_proof'))
                f=r.read.nested;node=next(n for n in f.nodes if n.id==f.values[0].proof_node);by={n.id:n for n in f.nodes}
                leafs=[(by[j].claim.subject,by[j].claim.predicate,by[j].claim.object) for j in (*node.children,node.observed_guard)]
                if leafs!=[(a,'a',b),(b,'b',c),(a,'mode','day')] or any(by[j].kind!='observed' for j in (*node.children,node.observed_guard)):errors.append((seed,step,'guard_or_body_order'))
            rows.append(dict(seed_label_only=seed,step=step,design_only_not_stock=True,generation=w.version,original_generation=original,original_fit_versions_unchanged=all(w.scope_versions[s]==pin for s,pin in token.fit_versions),original_law_identity_unchanged=all(issuer.registry.lookup(r.issue_id).law is s.law for r,s in zip(receipts,selected)),law_fixture_current=[x.status for x in vr],day_query=vr[day].query_status,night_query=vr[night].query_status,hkb=actual.status,values=actual.values,nested=r.status,qualified=bool(r.qualified_values),body_then_guard=leafs,source_capture=False,native_preflight=False,execution_permitted=False))
    return dict(rows=rows,summary=dict(design_only=True,actual_stock_captures=0,native_preflights=0,physics_ticks=0,planned_seed_labels=SEEDS,actual_external_issuer_current_checks=24,map_epoch_rows=len(rows),errors=errors,missing_guard_unknown=sum(x['hkb']=='unknown' for x in rows),synthetic_complete_inferred=sum(x['hkb']=='inferred' for x in rows)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(a.reference,a.manifest);Path(a.out).write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps(d['summary'],ensure_ascii=False,indent=2));assert not d['summary']['errors']
