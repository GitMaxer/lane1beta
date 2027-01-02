#!/usr/bin/env python3
"""C01 actual pinned Orange + Yellow interfaces, detached joint fixture."""
from __future__ import annotations
import argparse, dataclasses, hashlib, importlib.util, json, statistics, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
for part in ('orange','yellow'):
    sys.path.insert(0,str(ROOT/'pinned'/part))
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,extract,align,project_batch_current
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.context_product_atlas import ProductFactor,rank_context_product
from experiments.knowledge_core_unification.goa_orange_integration.atlas_query import rank_atlas_batch
from experiments.knowledge_core_unification.goa_yellow.left_regular import certified_left_regular_read,left_regular,verify_left_regular
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read,direct_hkb_read,DirectBudget
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
from experiments.knowledge_core_unification.goa_yellow.proofs import Query

SPEC=importlib.util.spec_from_file_location('goa_c01_ultimate',ROOT/'pinned/ultimate/hkb/core.py')
core=importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name]=core;SPEC.loader.exec_module(core)
BINDING=bind_hkb_read(core.read)
SCOPE='scope';OWNER='c01-detached';FULL=4096;LOW=128;K=5
SHARES=np.array([[1.,0.],[0.,1.],[.3,.7],[.7,.3],[.5,.5],[1.,0.]])
SEEDS=(27353,27367,27389,27407,27421,27443)

def timecall(fn):
    t=time.perf_counter_ns();r=fn();return r,(time.perf_counter_ns()-t)/1e6

def source_check():
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for item in manifest:
        raw=(ROOT/item['local']).read_bytes()
        sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        assert sha==item['sha'],item['local']
    assert hashlib.sha256((ROOT/'pinned/ultimate/hkb/core.py').read_bytes()).hexdigest()==BINDING.source_sha256
    return len(manifest)

def geometry_world(seed,ncandidate=32,nlocal=16):
    rng=np.random.default_rng(seed);nfit=12;ncal=6;nq=len(SHARES);qstart=nfit+ncal;cstart=qstart+nq;n=cstart+ncandidate
    ids=tuple(f'ent{i:03}' for i in range(n));ctx=('a','b','c','d')
    body=KnowledgeBody(f'c01-{seed}',(*ids,*(f'{k}:{i}'for k in ctx for i in range(n))),{'loc':('observer','object')})
    factors=[];anchors=None;latent=[];reads=inspected=0;align_ms=0.;setup_start=time.perf_counter_ns()
    for j,(source,target,d) in enumerate((('a','b',2),('c','d',4))):
        x=rng.uniform(-.1,.1,(n,d));rot=np.linalg.qr(rng.normal(size=(d,d)))[0];y=x@rot+rng.uniform(-.02,.02,d);spec=[]
        labels=tuple(LABELS[:d//2])
        for name,z in ((source,x),(target,y)):
            ps=[]
            for i,k in enumerate(ids):
                left=f'{name}:{i}'
                for g in range(2):body.write(witness(name,left,k,z[i],f'{name}:{i}:{g}',labels=labels))
                ps.append(packet(name,left))
            spec.append(RegionSpec(name,'scope',name,1,labels,tuple(ps)))
        a=extract(body,tuple(spec));reads+=a.hkb_calls;inspected+=a.hkb_inspected
        idx={p.identity:p.anchor for p in a.region(source).points};kk=tuple(idx[k]for k in ids)
        if anchors is None:anchors=kk
        else:assert anchors==kk
        aresult,ms=timecall(lambda:align(a,source,target,fit_anchors=kk[:nfit],validation_anchors=kk[nfit:qstart],tolerance=.01))
        align_ms+=ms;m=aresult.candidate;assert m is not None
        # Independently supplied query anchors are excluded from map fitting and validation.
        assert not set(kk[qstart:cstart])&set(m.fit_anchors+m.validation_anchors)
        diff=y[:nfit,None,:]-y[None,:nfit,:]
        scale=float(np.sqrt(np.mean(np.sum(diff**2,axis=-1))))
        factors.append(ProductFactor(f'factor{j}',a,m,scale));latent.append((y,scale))
    queries=anchors[qstart:cstart];held=anchors[cstart:];candidate_ids=ids[cstart:];qids=ids[qstart:cstart]
    sets=[];latent_orders=[];outside=[]
    for qi in range(nq):
        indices=tuple(map(int,rng.choice(ncandidate,nlocal,replace=False)))
        sets.append(tuple(held[i] for i in indices))
        # Independent generative target coordinate order. Does not call or inspect Orange ranking.
        ds=sum(SHARES[qi,j]*np.sum((y[cstart:]-y[qstart+qi])**2,axis=-1)/scale**2 for j,(y,scale) in enumerate(latent))
        local=sorted(indices,key=lambda i:(ds[i],candidate_ids[i]))
        latent_orders.append(tuple(candidate_ids[i]for i in local))
        outside.append(candidate_ids[max(set(range(ncandidate))-set(indices),key=lambda i:(ds[i],candidate_ids[i]))])
    sets=tuple(sets);union=tuple(dict.fromkeys(k for p in sets for k in p))
    return dict(body=body,factors=tuple(factors),queries=queries,held=held,sets=sets,union=union,
        candidate_ids=candidate_ids,qids=qids,latent_orders=tuple(latent_orders),outside=tuple(outside),
        setup={'initial_hkb_calls':reads,'initial_hkb_inspected':inspected,'align_calls':2,
               'align_ms':align_ms,'fixture_setup_ms':(time.perf_counter_ns()-setup_start)/1e6,
               'candidate_union':len(union),'candidate_rows':sum(map(len,sets))})

def orange_rank(g):
    r=rank_context_product(g['body'],g['factors'],g['union'],g['queries'],SHARES,candidate_sets=g['sets'])
    assert not r.execution_permitted and all(z.status=='candidate_only' for z in r.results)
    assert all(not c.execution_permitted for z in r.results for c in z.candidates)
    return r

def flat_rank(g):
    """Information-identical flat scaled concat; separate live factor qualification."""
    tables={};calls=rows=0;fc=[]
    for i,f in enumerate(g['factors']):
        active=np.flatnonzero(SHARES[:,i]>0)
        if not len(active):fc.append((f.name,0,0));continue
        local=tuple(g['sets'][j]for j in active);union=tuple(dict.fromkeys(k for p in local for k in p))
        # Strong flat baseline uses raw qualified projections directly, avoiding
        # unnecessary per-factor score/sort. Same source requalification.
        r=project_batch_current(g['body'],f.atlas,f.transform,union)
        assert not r.execution_permitted and r.status=='candidate_only'
        calls+=r.hkb_calls;rows+=r.hkb_inspected;fc.append((f.name,r.hkb_calls,r.hkb_inspected))
        projections={p.anchor:p for p in r.points}
        tables[i]={int(j):{k:projections[k]for k in local_row}for j,local_row in zip(active,local,strict=True)}
    all_rows=[]
    for j,query in enumerate(g['queries']):
        active=tuple(int(i)for i in np.flatnonzero(SHARES[j]>0))
        anchors=g['sets'][j]
        scales=[np.sqrt(SHARES[j,i])/g['factors'][i].scale for i in active]
        q=np.concatenate([np.asarray(g['factors'][i].atlas.region(g['factors'][i].transform.target).point(query).coordinate)*s for i,s in zip(active,scales)])
        matrix=np.stack([np.concatenate([np.asarray(tables[i][j][k].coordinate)*s for i,s in zip(active,scales)])for k in anchors])
        distances=np.sum((matrix-q)**2,axis=1)
        out=[]
        for k,d in zip(anchors,distances):
            v=tuple(tables[i][j][k]for i in active)
            assert len({c.identity for c in v})==1
            lineage=[]
            for i,c in zip(active,v):
                f=g['factors'][i];qpoint=f.atlas.region(f.transform.target).point(query)
                lineage.append((f.name,tuple(sorted(set(c.pins)|set(qpoint.pins))),
                                tuple(sorted(set(c.typed_roles)|set(qpoint.roles)))))
            out.append((v[0].identity,k,float(d),tuple(lineage)))
        all_rows.append(tuple(sorted(out,key=lambda a:(a[2],a[1]))))
    return dict(rows=tuple(all_rows),hkb_calls=calls,hkb_inspected=rows,factor_calls=tuple(fc))

def compared_ranks(g,repeats=2):
    before=g['body'].dumps();o,oms=timecall(lambda:orange_rank(g));f,fms=timecall(lambda:flat_rank(g))
    om=[oms];fm=[fms];maxerr=0.;count=0;lineage=0
    for z,zz in zip(o.results,f['rows']):
        assert tuple(v.identity for v in z.candidates)==tuple(v[0]for v in zz)
        for v,w in zip(z.candidates,zz):
            maxerr=max(maxerr,abs(v.squared_distance-w[2]));count+=1
            assert np.isclose(v.squared_distance,w[2],rtol=1e-12,atol=1e-12)
            assert tuple((x.name,x.pins,x.roles)for x in v.factors)==w[3];lineage+=1
    for _ in range(repeats):
        a,ms=timecall(lambda:orange_rank(g));om.append(ms);assert a==o
        b,ms=timecall(lambda:flat_rank(g));fm.append(ms);assert b==f
    assert g['body'].dumps()==before
    assert o.hkb_calls==f['hkb_calls'] and o.hkb_inspected==f['hkb_inspected'] and o.factor_calls==f['factor_calls']
    reads=dict(candidate_rows=count,identical_lineage_rows=lineage,max_abs_distance_error=maxerr,
        factor_rows=sum(len(v.factors)for z in o.results for v in z.candidates),orange_hkb_calls=o.hkb_calls,
        flat_hkb_calls=f['hkb_calls'],orange_hkb_inspected=o.hkb_inspected,flat_hkb_inspected=f['hkb_inspected'],
        factor_calls=o.factor_calls,orange_cold_ms=om[0],flat_cold_ms=fm[0],
        orange_repeat_ms=om[1:],flat_repeat_ms=fm[1:],
        rank_order_match=True)
    return o,f,reads

def make_logical(g,j):
    q=g['qids'][j];near=g['latent_orders'][j][:3];far=g['latent_orders'][j][-1];outside=g['outside'][j]
    entities={q:'Q',**{x:'T'for x in g['candidate_ids']}}
    roles=(core.Role('seed','Q','T',False),core.Role('step','T','T',False),
      core.Role('reach','Q','T',False),core.Role('next','Q','T',False),
      core.Role('choice','Q','T',True),core.Role('noise','T','T',False))
    fs=[core.Fact('seed',SCOPE,q,'seed',near[0],'source-seed'),
        core.Fact('first_step',SCOPE,near[0],'step',near[1],'source-step1'),
        core.Fact('terminal',SCOPE,near[1],'step',near[2],'source-step2'),
        core.Fact('head',SCOPE,q,'choice',near[0],'independent-head')]
    # Unrelated graph rows: exact index need not enumerate full candidate corpus.
    fs.extend(core.Fact(f'noise{i}',SCOPE,a,'noise',g['candidate_ids'][(i+7)%len(g['candidate_ids'])],'noise-source')for i,a in enumerate(g['candidate_ids']))
    normal=core.Map(entities,roles,tuple(fs))
    def revise_target(target):
        return normal.revise(retract=('terminal',),add=(core.Fact('replacement',SCOPE,near[1],'step',target,'replacement-source'),))
    conflict=normal.revise(add=(core.Fact('conflicting_head',SCOPE,q,'choice',far,'conflicting-source'),))
    laws=(core.Law('seedlaw',('seed',),'reach'),core.Law('advance',('reach','step'),'next'),core.Law('fold',('next',),'reach'))
    direct=(core.Law('choice_rule',('seed',),'choice'),)
    return normal,revise_target(far),revise_target(outside),conflict,Query(q,'reach'),laws,direct,near,far,outside

def profile_lookups(fn):
    calls=rows=0;code=core.Map.lookup.__code__;previous=sys.getprofile()
    if previous is not None:raise RuntimeError('unexpected preexisting profiler')
    def meter(frame,event,arg):
        nonlocal calls,rows
        if frame.f_code is code and event=='return':
            calls+=1
            if type(arg) is tuple:rows+=len(arg)
    sys.setprofile(meter)
    try:r=fn()
    finally:sys.setprofile(previous)
    return r,calls,rows

def closure_read(w,q,laws,cap=FULL,repeats=2):
    before=w.version
    def cold():
        p,c=caller_catalog_pin(BINDING,w,laws,owner=OWNER,context=SCOPE)
        r=certified_left_regular_read(BINDING,w,p,q,laws,total_work_units=max(0,cap-c),global_suffix=True)
        return p,c,r
    z,ms=timecall(cold);pin,pc,r=z
    rep=[]
    for _ in range(repeats):
        rr,t=timecall(lambda:certified_left_regular_read(BINDING,w,pin,q,laws,total_work_units=max(0,cap-pc),global_suffix=True))
        assert rr==r;rep.append(t)
    pp,lookups,rows=profile_lookups(cold);assert pp==z
    assert w.version==before and not r.execution_permitted and not r.write_permitted
    assert pc+r.work<=cap
    assert r.complete or r.result is None
    data=dict(status=r.status,reason=r.reason,complete=r.complete,values=tuple(v.object for v in r.result.values)if r.result else (),
         catalog_pin_work=pc,producer_work=r.read_work,verifier_work=r.verification_work,total_work=pc+r.work,
         producer_rows=r.result.rows if r.result else None,producer_slots=r.result.slots if r.result else None,
         actual_lookup_calls=lookups,actual_rows=rows,cold_ms=ms,repeat_ms=rep,
         certificate=r.result.certificate if r.result else None)
    return data,pin,r

def direct_read(w,q,laws,cap=2**63-1,repeats=2):
    def call():
        return direct_hkb_read(BINDING,w,laws,SCOPE,q.subject,DirectBudget(max_visible_units=cap),
                               owner=OWNER,generation=w.version,expected_scope_version=w.scope_versions[SCOPE])
    r,ms=timecall(call);rr=[]
    for _ in range(repeats):
        a,t=timecall(call);assert a==r;rr.append(t)
    a,lookups,rows=profile_lookups(call);assert a==r
    assert not r.execution_permitted
    assert r.cost.visible_units<=cap
    data=dict(status=r.status,reason=r.reason,answer_status=r.answer.status if r.answer else None,
         values=r.answer.values if r.answer else (),visible_work=r.cost.visible_units,
         actual_lookup_calls=lookups,actual_rows=rows,meter_lookup_calls=r.cost.lookup_calls,
         meter_rows=r.cost.rows_exposed,validation_units=r.cost.validation_units,cold_ms=ms,repeat_ms=rr)
    return data,r

def safe_arms(w,q,laws,shortlists,kind='closure'):
    # No ranker is a coverage certificate. All three safe arms use same
    # actual full-source producer/independent verifier, never filtered Map.
    results={};ret=None
    for name in ('exact','flat','orange'):
        if kind=='closure':
            d,p,r=closure_read(w,q,laws)
            if name=='exact':ret=(p,r)
        else:
            d,r=direct_read(w,q,laws)
            if name=='exact':ret=r
        results[name]=d
    fields=('status','reason','complete','values','catalog_pin_work','producer_work','verifier_work','total_work','actual_lookup_calls','actual_rows','certificate')if kind=='closure' else ('status','reason','answer_status','values','visible_work','actual_lookup_calls','actual_rows')
    for name in ('flat','orange'):
        assert all(results[name][k]==results['exact'][k] for k in fields)
        if kind=='closure':
            actual=set(results[name]['values'])
            results[name]['outside_shortlist']=tuple(sorted(actual-set(shortlists[name])))
            results[name]['complete_source_verification_mandatory']=True
        else:
            results[name]['complete_source_verification_mandatory']=True
    return results,ret

def restricted(w,shortlist):
    keep=set(shortlist)
    return w.revise(retract=tuple(f.key for f in w.facts if
        (w.entities[f.subject]=='T' and f.subject not in keep) or
        (w.entities[f.obj]=='T' and f.obj not in keep)))

def adversarial_partial(w,q,laws,pin,cert,shortlist):
    assert cert.complete
    p=restricted(w,shortlist);pd,pp,pr=closure_read(p,q,laws,repeats=0)
    # Restricted certificate belongs to different version and is NOT accepted.
    vr=verify_left_regular(BINDING,w,laws,pr.result,pin=pin,query=q) if pr.result else None
    # Stronger omission with full-current pins and untouched retained receipts.
    # Actual independent verifier must reject an incomplete endpoint list.
    removed=set(v.object for v in cert.result.values)-set(shortlist)
    trimmed=tuple(v for v in cert.result.values if v.object not in removed)
    bad=dataclasses.replace(cert.result,values=trimmed)
    vv=verify_left_regular(BINDING,w,laws,bad,pin=pin,query=q) if removed else None
    # Omit corresponding states using genuine remaining current receipts.
    # This cannot be repaired merely by rehashing certificate.
    bad2=dataclasses.replace(cert.result,values=trimmed,
              tree=tuple(l for l in cert.result.tree if l.state.object not in removed))
    vv2=verify_left_regular(BINDING,w,laws,bad2,pin=pin,query=q) if removed else None
    assert vr is None or not vr.ok
    assert vv is None or not vv.ok
    assert vv2 is None or not vv2.ok
    return dict(restricted_values=pd['values'],restricted_complete=pd['complete'],
      restricted_pin_rejected=vr is None or not vr.ok,restricted_reason=vr.reason if vr else None,
      removed=tuple(sorted(removed)),current_pin_value_omission_refused=None if vv is None else not vv.ok,
      current_pin_value_reason=None if vv is None else vv.reason,
      current_pin_tree_omission_refused=None if vv2 is None else not vv2.ok,
      current_pin_tree_reason=None if vv2 is None else vv2.reason)

def panel(seed,repeats=2):
    g=geometry_world(seed);orange,flat,geo=compared_ranks(g,repeats)
    rows=[]
    for j,z in enumerate(orange.results):
        sl={'orange':tuple(v.identity for v in z.candidates[:K]),
            'flat':tuple(v[0]for v in flat['rows'][j][:K])}
        assert sl['orange']==sl['flat'] and len(sl['orange'])==K
        normal,reassignment,outside,conflict,q,laws,direct,near,far,outer=make_logical(g,j)
        row=dict(query=q.subject,shortlists=sl,latent_near=near,latent_far=far,latent_outside=outer,
                 same_explicit_ID_fixture_only=True,arms={})
        for label,w in (('normal',normal),('reassigned',reassignment),('outside_scope',outside)):
            a,(pin,cert)=safe_arms(w,q,laws,sl)
            expected=set(near) if label=='normal' else {near[0],near[1],far if label=='reassigned'else outer}
            assert cert.complete and set(a['exact']['values'])==expected
            a['shortlist_only_invalid_ablation']=adversarial_partial(w,q,laws,pin,cert,sl['orange'])
            low,_,_=closure_read(w,q,laws,cap=LOW,repeats=0)
            assert not low['complete'] and not low['values']
            a['low_cap_unresolved']=low
            a['global_source_version']=w.version
            row['arms'][label]=a
        a,_=safe_arms(conflict,q,direct,sl,kind='direct')
        assert a['exact']['answer_status']=='map_conflict' and a['exact']['values']==()
        narrower=restricted(conflict,sl['orange'])
        ab,_=direct_read(narrower,q,direct,repeats=0)
        assert far not in sl['orange'] and far not in sl['flat']
        assert ab['answer_status']=='supported'
        low,_=direct_read(conflict,q,direct,cap=10,repeats=0)
        assert low['status']=='deferred' and not low['values']
        raw,raw_ms=timecall(lambda:core.read(conflict,direct,SCOPE,q.subject))
        assert raw.status=='map_conflict'
        _,look,rows_exposed=profile_lookups(lambda:core.read(conflict,direct,SCOPE,q.subject))
        a['shortlist_only_invalid_ablation']=ab
        a['low_cap_unresolved']=low
        a['raw_core_exact']={'status':raw.status,'lookup_calls':look,'rows':rows_exposed,'ms':raw_ms}
        a['contradiction_outside_shortlist']=True
        row['arms']['functional_conflict']=a
        rows.append(row)
    return {'seed':seed,'geometry_setup':g['setup'],'geometry':geo,'queries':rows}

def summary(panels):
    d=dict(panels=len(panels),queries=sum(len(p['queries'])for p in panels),geometry_candidate_rows=0,
           identical_lineage_rows=0,geometry_factor_rows=0,initial_hkb_calls=0,orange_hkb_calls=0,flat_hkb_calls=0,
           orange_hkb_inspected=0,flat_hkb_inspected=0,normal_endpoint_all_in_shortlist=0,
           reassigned_endpoint_miss=0,outside_scope_endpoint_miss=0,
           functional_conflict_outside_shortlist=0,full_verifier_equal_arms=0,
           low_cap_unresolved=0,restricted_pin_rejected=0,current_pin_omission_refused=0,
           current_pin_tree_omission_refused=0,unsafe_restricted_conflict_supported=0)
    for p in panels:
        g=p['geometry'];d['geometry_candidate_rows']+=g['candidate_rows'];d['identical_lineage_rows']+=g['identical_lineage_rows'];d['geometry_factor_rows']+=g['factor_rows']
        d['initial_hkb_calls']+=p['geometry_setup']['initial_hkb_calls']
        for k in ('orange_hkb_calls','flat_hkb_calls','orange_hkb_inspected','flat_hkb_inspected'):d[k]+=g[k]
        for q in p['queries']:
            for label,a in q['arms'].items():
                d['full_verifier_equal_arms']+=2;d['low_cap_unresolved']+=1
                if label=='functional_conflict':
                    d['functional_conflict_outside_shortlist']+=int(a['contradiction_outside_shortlist'])
                    d['unsafe_restricted_conflict_supported']+=int(a['shortlist_only_invalid_ablation']['answer_status']=='supported')
                else:
                    miss=bool(a['orange']['outside_shortlist'])
                    d['normal_endpoint_all_in_shortlist']+=int(label=='normal' and not miss)
                    d['reassigned_endpoint_miss']+=int(label=='reassigned' and miss)
                    d['outside_scope_endpoint_miss']+=int(label=='outside_scope' and miss)
                    ab=a['shortlist_only_invalid_ablation'];d['restricted_pin_rejected']+=int(ab['restricted_pin_rejected'])
                    d['current_pin_omission_refused']+=int(ab['current_pin_value_omission_refused'] is True)
                    d['current_pin_tree_omission_refused']+=int(ab['current_pin_tree_omission_refused'] is True)
    for arm in ('exact','flat','orange'):
        sums={}
        for p in panels:
            for q in p['queries']:
                for label,a in q['arms'].items():
                    r=a[arm]
                    for k in ('actual_lookup_calls','actual_rows','catalog_pin_work','producer_work','verifier_work','total_work','visible_work','validation_units'):
                        sums[k]=sums.get(k,0)+r.get(k,0)
        d[arm+'_logical_counters']=sums
    d['orange_rank_cold_ms_median']=statistics.median(p['geometry']['orange_cold_ms']for p in panels)
    d['flat_rank_cold_ms_median']=statistics.median(p['geometry']['flat_cold_ms']for p in panels)
    d['orange_rank_repeat_ms_median']=statistics.median(x for p in panels for x in p['geometry']['orange_repeat_ms'])
    d['flat_rank_repeat_ms_median']=statistics.median(x for p in panels for x in p['geometry']['flat_repeat_ms'])
    for arm in ('exact','flat','orange'):
        d[arm+'_logical_cold_ms_median']=statistics.median(q['arms'][k][arm]['cold_ms']for p in panels for q in p['queries']for k in q['arms'])
        d[arm+'_logical_repeat_ms_median']=statistics.median(x for p in panels for q in p['queries'] for k in q['arms'] for x in q['arms'][k][arm]['repeat_ms'])
    d['mandatory_complete_source_verifications_for_shortlist_arms']=d['full_verifier_equal_arms']
    d['outside_shortlist_complete_source_fallbacks']=2*(d['reassigned_endpoint_miss']+d['outside_scope_endpoint_miss']+d['functional_conflict_outside_shortlist'])
    for arm in ('exact','flat','orange'):
        cold=sum(q['arms'][k][arm]['cold_ms']for p in panels for q in p['queries']for k in q['arms'])
        repeat=sum(statistics.mean(q['arms'][k][arm]['repeat_ms'])for p in panels for q in p['queries']for k in q['arms'])
        if arm!='exact':
            cold+=sum(p['geometry'][arm+'_cold_ms']for p in panels)
            repeat+=sum(statistics.mean(p['geometry'][arm+'_repeat_ms'])for p in panels)
        d[arm+'_cold_component_sum_ms']=cold
        d[arm+'_repeat_component_sum_ms']=repeat
    return d

def campaign(seeds=SEEDS,repeats=2):
    count=source_check();panels=[panel(s,repeats)for s in seeds]
    return dict(scope='pinned actual detached fixture; explicit IDs only; no native owner',pinned_files=count,
                seeds=seeds,repeats=repeats,summary=summary(panels),panels=panels)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=ROOT/'result.json');a.add_argument('--panels',type=int,default=len(SEEDS));z=a.parse_args()
    r=campaign(SEEDS[:z.panels]);z.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n');print(json.dumps(r['summary'],indent=2))
if __name__=='__main__':main()
