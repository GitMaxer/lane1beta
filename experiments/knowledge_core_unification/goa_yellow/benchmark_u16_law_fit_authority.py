"""Actual externally authored U16 discover/learn authority seam audit.
No GOA learning or HKB writes. Author functions execute on original immutable
fixtures; adversarial changes are detached synthetic validation cases.
"""
import argparse,json,sys
from pathlib import Path
from dataclasses import replace,asdict
from collections import Counter
from .benchmark_u16_recurrent_transfer import load_reference
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog,select_laws_scan,CatalogBudget
from .law_fit_audit import FitPanel,FitManifest,FitBudget,check_fit_metadata,audit_path_fit

CB=CatalogBudget(max_work_units=500000);B=FitBudget(max_work_units=1000000,max_scope_rows=65536)
def manifest(split,law,roles):
    # External test fixture owner supplies its complete fit scope IDs. The
    # audited operator does NOT scan whole Map.facts; provider preparation
    # cost is separately reported to avoid hiding lack of upstream census API.
    scopes=tuple(s for s,_ in law.fit_versions);panels=tuple(FitPanel(s,tuple(sorted(split.vocab[s])),tuple(r.key for r in split.visible.facts if r.scope==s)) for s in scopes)
    return FitManifest(*panels,tuple(sorted(roles)),law.head,law.guard)
def repin(world,law,manifest):
    scopes=(manifest.training.scope,manifest.validation.scope)
    sources=tuple(sorted({world.records[k].source for p in (manifest.training,manifest.validation) for k in p.fact_ids}))
    return replace(law,fit_versions=tuple((s,world.scope_versions[s]) for s in scopes),sources=sources)
def author_fit_oracle(core,w,l,m):
    """Actual original unbound learner support oracle independent of GOA audit."""
    candidate=replace(l,sources=(),fit_versions=());n=[];counts=[];bound=[]
    for panel in (m.training,m.validation):
        examples=0;traces=0
        for subject in panel.names:
            g=w.lookup(panel.scope,subject,m.guard[0]);h=w.lookup(panel.scope,subject,m.head)
            if {r.obj for r in g}!={m.guard[1]} or len({r.obj for r in h})!=1:continue
            ts=core.inspect(w,candidate,panel.scope,subject);assert ts and all(t.status=='supported' for t in ts)
            examples+=1;traces+=len(ts)
            current=core.read(w,(l,),panel.scope,subject);bound.append(current.status)
        n.append(examples);counts.append(traces)
    return tuple(n),sum(counts),Counter(bound)
def structural(core,b,w,l,scope,registry):
    record=registry.LawRecord.path(l);index=registry.LawIndex((record,))
    assert index.laws[record.key]==record
    p,_=caller_catalog_pin(b,w,(l,),owner='external-fit-claim',context=scope,budget=CB);c=issue_law_catalog(b,w,(l,),p,CB)
    selection=select_laws_scan(b,w,(l,),p,l.head,CB)
    return c.status,record.key,selection.status,selection.reason
def run(root,manifest_path):
    core,_,bench,tests,npins=load_reference(root,manifest_path)
    worlds=sys.modules['experiments.worlds'];registry=sys.modules['hkb.registry']
    b=bind_hkb_read(core.read);errors=[];original=[];variants=[];sample_pool=[]
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);selections=bench.learn(split,seed)
            for sel in selections:
                l=sel.law
                if sel.status!='selected' or l is None:errors.append((size,seed,'upstream_selection_refused'));continue
                m=manifest(split,l,worlds.ROLES);r=audit_path_fit(b,split.visible,l,m,selection=sel,budget=B);oracle,ntrace,bound=author_fit_oracle(core,split.visible,l,m)
                if not r.finite_support_verified or not r.scope_census_verified or not r.ranking_shape_verified or (r.training_examples,r.validation_examples)!=oracle or r.trace_count!=ntrace or set(bound)!={'dependent_match'} or r.learner_origin_verified or r.empirical_law_authority:errors.append((size,seed,l.key,'original_fit',r.status,r.reason))
                cat,record,selected,selected_reason=structural(core,b,split.visible,l,m.training.scope,registry)
                # Actual author holdout values not opened until inference
                # captured. For one matching guard, original author visible
                # read inferred; original author full Map has independent head.
                sample=next(f for f in split.hidden if split.visible.lookup(f.scope,f.subject,l.guard[0])[0].obj==l.guard[1])
                before=core.read(split.visible,(l,),sample.scope,sample.subject)
                full=split.visible.revise(add=split.hidden);after=core.read(full,(l,),sample.scope,sample.subject)
                if before.status!='inferred' or before.values!=(sample.obj,) or after.status!='supported':errors.append((size,seed,l.key,'held_support'))
                original.append(dict(size=size,seed=seed,law=l.key,law_digest=r.law_digest,global_rows=len(split.visible.facts),provider_manifest_scanned_rows=len(split.visible.facts),scope_rows=r.scope_rows,lookup_rows=r.rows_exposed,lookups=r.lookups,work=r.work,examples=oracle,traces=ntrace,bound_original_panel_status=dict(bound),held_before=before.status,held_after=after.status,declared_catalog=cat,current_selection=selected,record=record,learner_authority=r.learner_origin_verified))
                if size==bench.SIZES[0]:sample_pool.append((split,sel,m,sample))
    # Original author outputs only, altered detached Maps/Selection claims.
    for i,(split,sel,m,sample) in enumerate(sample_pool):
        w=split.visible;l=sel.law;held_scope=sample.scope
        def case(name,nw,nl,nm,ns,want,reason_prefix=None):
            cat,record,selected,selected_reason=structural(core,b,nw,nl,held_scope,registry)
            md=check_fit_metadata(b,nw,nl,expected_scopes=(nm.training.scope,nm.validation.scope))
            r=audit_path_fit(b,nw,nl,nm,selection=ns,budget=B)
            if r.finite_support_verified!=want or r.learner_origin_verified or r.empirical_law_authority or (reason_prefix and not r.reason.startswith(reason_prefix)):errors.append((i,name,r.status,r.reason,want,reason_prefix))
            fit_subject=next(x for x in nm.training.names if nw.lookup(nm.training.scope,x,nl.guard[0]) and nw.lookup(nm.training.scope,x,nl.guard[0])[0].obj==nl.guard[1])
            native_fit=core.read(nw,(nl,),nm.training.scope,fit_subject)
            native_held=core.read(nw,(nl,),held_scope,sample.subject)
            variants.append(dict(i=i,law=l.key,case=name,declared_catalog=cat,current_selection=selected,selection_reason=selected_reason,native_fit_status=native_fit.status,native_held_status=native_held.status,held_value_matches_author=(native_held.values==(sample.obj,)),metadata=md.status,status=r.status,reason=r.reason,current_fit=r.current_fit,census=r.scope_census_verified,panel_support=r.finite_support_verified,ranking_shape=r.ranking_shape_verified,learner_authority=r.learner_origin_verified,work=r.work))
        # An arbitrary public Selection object is freely reconstructible,
        # and a changed but consistently ordered numeric ranking is neither
        # detected nor authenticated by the finite support audit.
        copy=replace(sel);assert copy==sel and copy is not sel
        case('public_selection_copy',w,l,m,copy,True)
        forged=replace(sel,ranking=tuple((v*.8,p) for v,p in sel.ranking))
        case('forged_numeric_ranking',w,l,m,forged,True)
        wrong=replace(l,path=l.path[::-1]);ranking=tuple(sorted(((1. if p==wrong.path else v*.8,p) for v,p in sel.ranking),reverse=True));badsel=replace(sel,law=wrong,ranking=ranking)
        case('forged_swapped_path',w,wrong,m,badsel,False,'fit_path_disagrees')
        missing=replace(l,sources=l.sources[1:]);case('forged_source_omission',w,missing,m,replace(sel,law=missing),False,'declared_source_inventory')
        stripped=replace(l,sources=());case('stripped_training_sources',w,stripped,m,replace(sel,law=stripped),False,'expected_sorted_distinct_source_inventory')
        extra=replace(l,sources=tuple(sorted((*l.sources,'invented_source'))));case('forged_source_addition',w,extra,m,replace(sel,law=extra),False,'declared_source_inventory')
        empty=replace(l,fit_versions=());case('stripped_fit_pins',w,empty,m,replace(sel,law=empty),False,'no_declared_fit')
        one=replace(l,fit_versions=l.fit_versions[:1]);case('truncated_fit_pins',w,one,m,replace(sel,law=one),False,'expected_two_distinct')
        case('forged_support_count',w,l,m,replace(sel,support=sel.support-1),False,'selection_count')
        omitted=replace(m,training=replace(m.training,fact_ids=m.training.fact_ids[:-1]));case('scope_census_omission',w,l,omitted,sel,False,'incomplete_or_foreign_scope')
        # Actual fit example with matching original guard. Changing only head
        # source to a current body group violates every-trace independence.
        subject=next(x for x in m.training.names if w.lookup(m.training.scope,x,l.guard[0])[0].obj==l.guard[1])
        row=w.lookup(m.training.scope,subject,l.head)[0];body=w.lookup(m.training.scope,subject,l.path[0])[0]
        nw=w.revise(retract=(row.key,),add=(replace(row,source=body.source),))
        case('same_value_source_change_stale',nw,l,m,sel,False,'declared_fit_version')
        forgedlaw=repin(nw,l,m);case('forged_current_repin_dependent',nw,forgedlaw,m,replace(sel,law=forgedlaw),False,'fit_source_dependent')
        # Same value new independent observation: original fit law stale.
        # A caller-repinned declaration can pass finite support but never
        # authenticates issuance by original discover, which was not rerun.
        new=replace(row,key='diagnostic-corroboration',source='new-current-group')
        nw=w.revise(add=(new,));case('same_value_new_source_stale',nw,l,m,sel,False,'declared_fit_version')
        nm=replace(m,training=replace(m.training,fact_ids=tuple(sorted((*m.training.fact_ids,new.key)))))
        forgedlaw=repin(nw,l,nm);case('repinned_corroboration_consistent_not_issued',nw,forgedlaw,nm,replace(sel,law=forgedlaw),True)
        restored=nw.revise(retract=(new.key,));assert restored.version==w.version
        case('fit_ABA_restore',restored,l,m,sel,True)
        full=w.revise(add=split.hidden);case('author_held_observations_new_epoch',full,l,m,sel,True)
        # One validation row source now linked to training source. Exact
        # repinned scope digest and source inventory cannot mask overlap.
        row=w.records[m.validation.fact_ids[0]];train_src=w.records[m.training.fact_ids[0]].source
        nw=w.revise(retract=(row.key,),add=(replace(row,source=train_src),));badlaw=repin(nw,l,m)
        case('repinned_source_panel_overlap',nw,badlaw,m,replace(sel,law=badlaw),False,'overlapping_entity_or_source')
    return dict(original=original,variants=variants,summary=dict(commit='8cfbb195f8884e46a73074b7478d3adc4c03ca13',pinned_files=npins,errors=errors,original_selected=len(original),original_fit_consistent=sum(x['examples']==(25,25) for x in original),original_learner_authority=sum(x['learner_authority'] for x in original),variants=len(variants),variant_status=dict(Counter(x['status'] for x in variants)),by_case={k:dict(n=sum(x['case']==k for x in variants),panel_consistent=sum(x['case']==k and x['panel_support'] for x in variants),catalog_issued=sum(x['case']==k and x['declared_catalog']=='issued' for x in variants),current_selected=sum(x['case']==k and x['current_selection']=='selected' for x in variants),native_fit_status=dict(Counter(x['native_fit_status'] for x in variants if x['case']==k)),native_held_status=dict(Counter(x['native_held_status'] for x in variants if x['case']==k)),authority=sum(x['case']==k and x['learner_authority'] for x in variants)) for k in sorted({x['case'] for x in variants})},by_size={str(size):dict(global_rows=next(x['global_rows'] for x in original if x['size']==size),scope_rows=sorted({x['scope_rows'] for x in original if x['size']==size}),work=sorted({x['work'] for x in original if x['size']==size})) for size in bench.SIZES}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(a.reference,a.manifest);Path(a.out).write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps(d['summary'],ensure_ascii=False,indent=2));assert not d['summary']['errors']
