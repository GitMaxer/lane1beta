"""GEO13 noise-budget CAL source chart, true coverage and external family holdout."""
from pathlib import Path
import argparse,json,time
import numpy as np
from .benchmark_taxonomy_lineage_geometry import load,split_lineages,sampled_inventory,rank_stats,fingerprint_eval
from .taxonomy_lineage_geometry import audit_fingerprints
from .taxonomy_prefix_batch import encode_prefix_batch
from .precision_conditioned_lineage import WIDTH,BUDGETS,RADIAL,GRIDS,CONTROL_MODES,radial_cap,direction_bank,perturb,pair_inventory,fit_precision_chart,score_pair_draws
from .lineage_precision_certificate import relative_noise_radius,difference_norm_upper,screen_bounds,screen_winner,IntervalVerifier
from .benchmark_lineage_precision import contains,unique_winner

SEEDS=(130901,130907,130913)
DEPTHS=(5,4)


def eval_certificates(model,inv,seed,salt):
    unique=tuple(sorted({x for a,b in inv.pairs for x in (a,b)}|{x for q,cs,j in inv.candidates for x in (q,*cs)}));ix={p:i for i,p in enumerate(unique)};times=[]
    for _ in range(3):
        t=time.perf_counter();prepared=encode_prefix_batch(model,unique);times.append(1000*(time.perf_counter()-t))
    exact=prepared.codes;t=time.perf_counter();direct=model.encode_many(unique);direct_ms=1000*(time.perf_counter()-t)
    if not np.array_equal(exact,direct):raise AssertionError('conditioned exact source batch parity failure')
    u=direction_bank(unique,seed,salt);q=perturb(exact,u,model.declared_sigma);error=np.asarray([relative_noise_radius(x,model.declared_sigma) for x in q]);actual=np.asarray([difference_norm_upper(a,b) for a,b in zip(exact,q)])
    if np.any(actual>error):raise AssertionError('generated transport exceeded declared bound')
    pa=np.array([ix[a] for a,b in inv.pairs]);pb=np.array([ix[b] for a,b in inv.pairs]);qa=[];qb=[];sizes=[]
    for a,cs,j in inv.candidates:qa.extend([ix[a]]*len(cs));qb.extend(ix[b] for b in cs);sizes.append(len(cs))
    qa=np.asarray(qa);qb=np.asarray(qb);t=time.perf_counter();source=model.score_distance(exact[qa],exact[qb]);obs=model.score_distance(q[qa],q[qb]);pair=model.score_distance(q[pa],q[pb]);raw_ms=1000*(time.perf_counter()-t)
    t=time.perf_counter();screen=screen_bounds(model,q[qa],q[qb],error[qa],error[qb]);screen_ms=1000*(time.perf_counter()-t)
    iv=IntervalVerifier();counts=dict(lists=len(sizes),source_unique=0,source_correct=0,raw_correct=0,raw_source_agreement=0,screen_pass=0,exact_reject=0,exact_invalid=0,certified=0,certified_correct=0,certified_source_agreement=0,false_certificates=0,verified_candidate_pairs=0,verified_candidate_pairs_covered=0)
    t=time.perf_counter();start=0
    for (a,cs,j),k in zip(inv.candidates,sizes):
        sl=slice(start,start+k);start+=k;true=unique_winner(source[sl]);raw=unique_winner(obs[sl]);counts['source_unique']+=int(true is not None);counts['source_correct']+=int(true==j);counts['raw_correct']+=int(raw==j);counts['raw_source_agreement']+=int(raw is not None and raw==true)
        i=screen_winner(screen.lower[sl],screen.upper[sl])
        if i is None:continue
        counts['screen_pass']+=1
        try:b=np.array([iv.distance_bound(model,q[qa[z]],q[qb[z]],float(error[qa[z]]),float(error[qb[z]])) for z in range(sl.start,sl.stop)])
        except ValueError:counts['exact_invalid']+=1;continue
        covered=contains(b,source[sl]);counts['verified_candidate_pairs']+=len(b);counts['verified_candidate_pairs_covered']+=int(np.sum(covered))
        if not covered.all():raise AssertionError('conditioned interval excluded source numeric score')
        winner=screen_winner(b[:,0],b[:,1])
        if winner is None or winner!=i:counts['exact_reject']+=1;continue
        counts['certified']+=1;counts['certified_correct']+=int(winner==j);counts['certified_source_agreement']+=int(winner==true)
        if winner!=true:counts['false_certificates']+=1;raise AssertionError('conditioned false certificate')
    verify_ms=1000*(time.perf_counter()-t);counts['abstain_re_read']=counts['lists']-counts['certified'];peak=iv.peak_prepared_entries;iv.clear()
    return dict(counts=counts,third_draw_pair_rmse=float(np.sqrt(np.mean((pair-inv.target)**2))),source_retrieval=rank_stats(source,sizes,inv),observed_retrieval=rank_stats(obs,sizes,inv),exact_source_rebuild_batch_ms=float(np.median(times)),exact_source_rebuild_direct_ms=direct_ms,code_count=len(unique),intermediate_numeric_bytes=prepared.intermediate_numeric_bytes,output_numeric_bytes=prepared.output_numeric_bytes,raw_score_ms=raw_ms,screen_ms=screen_ms,verify_ms=verify_ms,peak_ephemeral_prepared_entries=peak,max_declared_error=float(np.max(error)),max_actual_error=float(np.max(actual)),verified_source_code_parity=True)


def guard(a,b):
    c=a['certificate']['counts'];d=b['certificate']['counts'];margin=.02*c['lists']
    if c['lists']!=d['lists']:raise ValueError('different explicit list budgets')
    quality=a['pairs']['mean_noisy_rmse']<.98*b['pairs']['mean_noisy_rmse'];coverage=c['certified']>=d['certified']-margin;correct=c['certified_correct']>=d['certified_correct']-margin;raw=c['raw_correct']>=d['raw_correct']-margin
    return dict(rmse_advantage=quality,coverage_noninferior=coverage,certified_correct_noninferior=correct,raw_correct_noninferior=raw,qualified=bool(quality and coverage and correct and raw and c['false_certificates']==d['false_certificates']==0),coverage_margin_lists=margin)


def panel(fit,cal,held,external,seed,depth,sigma):
    invs={'fit':fit,'cal':cal,'held':held,'external':external};banks={key:pair_inventory(inv) for key,inv in invs.items()};directions={key:[direction_bank(bank.prefixes,seed,f'{depth}:{key}:draw{i}') for i in range(2)] for key,bank in banks.items()}
    candidates=[]
    for mode in ('hyperbolic_nested_rotor',*CONTROL_MODES):
        for variant in GRIDS[mode]:
            t=time.perf_counter();m=fit_precision_chart(banks['fit'],directions['fit'],mode,variant,seed,sigma);fit_ms=1000*(time.perf_counter()-t);s=score_pair_draws(m,banks['cal'],directions['cal']);candidates.append(dict(mode=mode,variant=variant,model=m,cal_pairs=s,fit_ms=fit_ms,radial_eligible=mode!='hyperbolic_nested_rotor' or variant<=radial_cap(sigma)))
    eligible=[x for x in candidates if x['mode']=='hyperbolic_nested_rotor' and x['radial_eligible']];allh=[x for x in candidates if x['mode']=='hyperbolic_nested_rotor'];es=[x for x in candidates if x['mode'] in CONTROL_MODES]
    h=min(eligible,key=lambda x:x['cal_pairs']['mean_noisy_rmse']);unrestricted=min(allh,key=lambda x:x['cal_pairs']['mean_noisy_rmse']);e=min(es,key=lambda x:x['cal_pairs']['mean_noisy_rmse'])
    rows={}
    for family,c in (('geometry',h),('control',e)):
        model=c['model'];model.validate_declared_budget(sigma);r={}
        for role in ('cal','held','external'):
            pairs=c['cal_pairs'] if role=='cal' else score_pair_draws(model,banks[role],directions[role]);cert=eval_certificates(model,invs[role],seed,f'{depth}:{role}:draw2');r[role]=dict(pairs=pairs,certificate=cert)
        rows[family]=dict(mode=model.mode,variant=model.variant,state_sha256=model.state_digest,fit_sha256=model.fit_digest,metadata=model.metadata.tolist(),code_numeric_bytes=model.code_numeric_bytes,metadata_numeric_bytes=model.metadata_numeric_bytes,rows=r)
    gates={role:guard(rows['geometry']['rows'][role],rows['control']['rows'][role]) for role in ('cal','held','external')}
    return dict(seed=seed,group_depth=depth,width=WIDTH,declared_sigma=sigma,radial_cap=radial_cap(sigma),fit_inventory_sha256=fit.sha,cal_inventory_sha256=cal.sha,held_inventory_sha256=held.sha,external_inventory_sha256=external.sha,fit_counts=fit.counts,cal_counts=cal.counts,held_counts=held.counts,external_counts=external.counts,all_cal=[{k:v for k,v in x.items() if k!='model'} for x in candidates],unrestricted_h_cal_variant=unrestricted['variant'],unrestricted_h_cal_rmse=unrestricted['cal_pairs']['mean_noisy_rmse'],gates=gates,robust_all=all(x['qualified'] for x in gates.values()),rows=rows)


def summary(rows):
    out={}
    for sigma in BUDGETS:
        pp=[x for x in rows if x['declared_sigma']==sigma]
        if not pp:continue
        a=dict(panels=len(pp),cal_promotions=sum(x['gates']['cal']['qualified'] for x in pp),held_qualified=sum(x['gates']['held']['qualified'] for x in pp),external_qualified=sum(x['gates']['external']['qualified'] for x in pp),robust_all=sum(x['robust_all'] for x in pp),selected_rho=[x['rows']['geometry']['variant'] for x in pp],unrestricted_h_cal_rho=[x['unrestricted_h_cal_variant'] for x in pp],roles={})
        for role in ('cal','held','external'):
            r={}
            for family in ('geometry','control'):
                z=[x['rows'][family]['rows'][role] for x in pp];c={k:sum(t['certificate']['counts'][k] for t in z) for k in z[0]['certificate']['counts']};r[family]=dict(**c,mean_noisy_rmse=float(np.mean([t['pairs']['mean_noisy_rmse'] for t in z])),mean_exact_rmse=float(np.mean([t['pairs']['exact_rmse'] for t in z])),third_draw_rmse=float(np.mean([t['certificate']['third_draw_pair_rmse'] for t in z])),mean_rebuild_ms=float(np.mean([t['certificate']['exact_source_rebuild_batch_ms'] for t in z])),mean_verify_ms=float(np.mean([t['certificate']['verify_ms'] for t in z])))
            a['roles'][role]=r
        out[str(sigma)]=a
    return out


def run(ar_path,bac_path,quick=False):
    ar=load(ar_path,'ar53');bac=load(bac_path,'bac120');old_rng=np.random.default_rng(110947);ids=old_rng.choice(len(bac.lineages),12000,replace=False);old={bac.lineages[int(i)][:5] for i in ids};rem=tuple(x for x in bac.lineages if x[:5] not in old)
    if len(old)!=2030 or len(rem)!=7756 or len({x[:5] for x in rem})!=2866 or old&{x[:5] for x in rem}:raise ValueError('external family disjoint source changed')
    audit=audit_fingerprints(ar.lineages+rem);ext=sampled_inventory(rem,bac.source_sha,5,130947,pair_cap=20 if quick else 100,ancestor_cap=40 if quick else 300,query_cap=10 if quick else 60)
    rows=[];fingerprint=[]
    for seed in SEEDS[:1] if quick else SEEDS:
        for depth in DEPTHS[:1] if quick else DEPTHS:
            ss=split_lineages(ar.lineages,depth,seed);fit,cal,held=[sampled_inventory(x,ar.source_sha,depth,seed+depth*701+j*19,pair_cap=20 if quick else 100,ancestor_cap=40 if quick else 300,query_cap=10 if quick else 60) for j,x in enumerate(ss)]
            fingerprint.append(dict(seed=seed,group_depth=depth,fit_sha256=fit.sha,held_sha256=held.sha,held=fingerprint_eval(held,WIDTH)))
            for sigma in BUDGETS:
                t=time.perf_counter();p=panel(fit,cal,held,ext,seed,depth,sigma);rows.append(p);print(f'{seed} {depth} sigma {sigma} rho {p["rows"]["geometry"]["variant"]} E {p["rows"]["control"]["mode"]} gates {p["robust_all"]} {time.perf_counter()-t:.1f}s',flush=True)
    return dict(scope='Detached precision-conditioned chart constructed only from supplied exact source before declared bounded synthetic transport. No graph, HKB authority or native C remapping. New source group seeds repeated same taxonomy; external bacterial families disjoint from previous sample.',ar53=ar.summary,bac120=bac.summary,excluded_previous_external_families=len(old),external_species=len(rem),external_families=len({x[:5] for x in rem}),external_orders=len({x[:4] for x in rem}),audited_unique_fingerprints=audit,external_inventory_sha256=ext.sha,external_fingerprint=fingerprint_eval(ext,WIDTH),held_fingerprints=fingerprint,width=WIDTH,quick=quick,panels=rows,summary=summary(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--bacteria',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO13_CONDITIONED_RESULTS.json'));a=p.parse_args();d=run(a.archaea,a.bacteria,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
