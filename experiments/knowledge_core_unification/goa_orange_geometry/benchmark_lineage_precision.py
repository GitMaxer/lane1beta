"""GEO12 exact-source code transport, bounded score and winner certificates."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from .benchmark_taxonomy_lineage_geometry import load,split_lineages,sampled_inventory,pair_stats,rank_stats
from .taxonomy_lineage_geometry import LineageGeometry
from .benchmark_taxonomy_lineage_noise import NoiseChart
from .lineage_precision_certificate import (CODECS,PrecisionCode,_prefix_digest,difference_norm_upper,relative_noise_radius,rounding_cell_radius,screen_bounds,screen_winner,IntervalVerifier)

TRANSPORTS=('fp64','fp32','fp16','noise_.001','noise_.01','noise_.05')


def make_bank(model,inv):
    unique=sorted({x for a,b in inv.pairs for x in (a,b)}|{x for q,cs,p in inv.candidates for x in (q,*cs)});index={p:i for i,p in enumerate(unique)};exact=model.encode_many(unique)
    pa=np.array([index[a] for a,b in inv.pairs]);pb=np.array([index[b] for a,b in inv.pairs]);qa=[];qb=[];sizes=[]
    for q,cs,p in inv.candidates:qa.extend([index[q]]*len(cs));qb.extend(index[b] for b in cs);sizes.append(len(cs))
    return unique,exact,pa,pb,np.array(qa),np.array(qb),sizes


def transport(model,source,unique,exact,mode):
    t=time.perf_counter();errors=[];dig=hashlib.sha256(b'GEO12:transport-bank:v1\0');max_actual=0.;max_radius=0.
    if mode in CODECS:
        raw=exact.astype(CODECS[mode]);observed=raw.astype(np.float64);nbytes=raw.shape[1]*raw.dtype.itemsize
        for i,p in enumerate(unique):
            ph=_prefix_digest(p,source);receipt=PrecisionCode(source,ph,model.state_digest,mode,model.width,raw[i].tobytes());v,radius=receipt.verify_current(source_version=source,chart_digest=model.state_digest,prefix_digest=ph,expected_digest=receipt.digest)
            if not np.array_equal(v,observed[i]):raise AssertionError('payload replay changed')
            actual=difference_norm_upper(exact[i],v)
            if actual>radius:raise AssertionError('rounding cell did not contain exact source')
            errors.append(radius);dig.update(bytes.fromhex(receipt.digest));max_actual=max(max_actual,actual);max_radius=max(max_radius,radius)
        wire_bytes=nbytes+131;auth='source/version/chart/prefix and externally expected receipt digest (verified only in detached replay)'
    else:
        frac=float(mode.split('_')[1]);observed=NoiseChart(model,frac).encode_many(unique);nbytes=model.width*8
        for i,p in enumerate(unique):
            radius=relative_noise_radius(observed[i],frac);actual=difference_norm_upper(exact[i],observed[i])
            if actual>radius:raise AssertionError('generated perturbation exceeds declared receipt')
            errors.append(radius);dig.update(np.asarray(observed[i],dtype='<f8').tobytes());dig.update(np.asarray(radius,dtype='<f8').tobytes());max_actual=max(max_actual,actual);max_radius=max(max_radius,radius)
        wire_bytes=nbytes+8;auth='synthetic bounded vector only; no source transport authority'
    return observed,np.asarray(errors),dict(transport_ms=1000*(time.perf_counter()-t),bank_sha256=dig.hexdigest(),code_count=len(unique),code_numeric_bytes=nbytes,logical_code_and_receipt_bytes=wire_bytes,max_actual_l2_error=max_actual,max_declared_l2_error=max_radius,mean_declared_l2_error=float(np.mean(errors)),authority_scope=auth)


def unique_winner(scores):
    j=int(np.argmin(scores));return j if np.sum(scores==scores[j])==1 else None


def contains(bounds,true):
    # Reference float64 source score has numerical rounding error. This small
    # check tolerance is validation only, never used to certify a winner.
    e=5e-10*(1+np.abs(true));return (bounds[:,0]-e<=true)&(bounds[:,1]+e>=true)


def evaluate(model,inv,bank,mode,*,pair_sample=64):
    unique,exact,pa,pb,qa,qb,sizes=bank;source=inv.source_sha;x,err,receipt=transport(model,source,unique,exact,mode)
    t=time.perf_counter();source_pair=model.score_distance(exact[pa],exact[pb]);source_retr=model.score_distance(exact[qa],exact[qb]);obs_pair=model.score_distance(x[pa],x[pb]);obs_retr=model.score_distance(x[qa],x[qb]);raw_ms=1000*(time.perf_counter()-t)
    t=time.perf_counter();ps=screen_bounds(model,x[pa],x[pb],err[pa],err[pb]);rs=screen_bounds(model,x[qa],x[qb],err[qa],err[qb]);screen_ms=1000*(time.perf_counter()-t)
    screen_pair_covered=contains(np.c_[ps.lower,ps.upper],source_pair);screen_retr_covered=contains(np.c_[rs.lower,rs.upper],source_retr)
    iv=IntervalVerifier();t=time.perf_counter();exact_pair_checks=0;exact_pair_covered=0;pair_invalid=0
    # Fixed independent pair check beyond retrieved lists, irrespective of
    # screen. Score containment is numeric, not source truth.
    sample=np.random.default_rng(model.seed+773).choice(len(pa),min(pair_sample,len(pa)),replace=False)
    for i in sample:
        try:b=iv.distance_bound(model,x[pa[i]],x[pb[i]],float(err[pa[i]]),float(err[pb[i]]))
        except ValueError:pair_invalid+=1;continue
        exact_pair_checks+=1;exact_pair_covered+=int(contains(np.asarray([b]),source_pair[i:i+1])[0])
    pair_verify_ms=1000*(time.perf_counter()-t)
    if exact_pair_checks!=exact_pair_covered:raise AssertionError('analytic pair enclosure missed reference')
    counts=dict(lists=len(sizes),source_unique=0,source_correct=0,raw_unique=0,raw_source_agreement=0,raw_correct=0,screen_pass=0,exact_invalid=0,exact_pass=0,exact_reject=0,certified=0,certified_source_agreement=0,certified_correct=0,false_certificates=0,verified_candidate_pairs=0,verified_candidate_pairs_covered=0)
    by_rank={};t=time.perf_counter();start=0
    for (q,cs,pos),k in zip(inv.candidates,sizes):
        stop=start+k;sl=slice(start,stop);rank=str(len(cs[pos]));r=by_rank.setdefault(rank,dict(count=0,certified=0,certified_correct=0,source_unique=0,raw_correct=0,screen_pass=0));r['count']+=1
        true=unique_winner(source_retr[sl]);raw=unique_winner(obs_retr[sl]);counts['source_unique']+=int(true is not None);r['source_unique']+=int(true is not None);counts['source_correct']+=int(true==pos);counts['raw_unique']+=int(raw is not None);counts['raw_source_agreement']+=int(raw is not None and raw==true);counts['raw_correct']+=int(raw==pos);r['raw_correct']+=int(raw==pos)
        candidate=screen_winner(rs.lower[sl],rs.upper[sl]);start=stop
        if candidate is None:continue
        counts['screen_pass']+=1;r['screen_pass']+=1;b=[]
        try:
            for i in range(sl.start,sl.stop):b.append(iv.distance_bound(model,x[qa[i]],x[qb[i]],float(err[qa[i]]),float(err[qb[i]])))
        except ValueError:counts['exact_invalid']+=1;continue
        b=np.asarray(b);covered=contains(b,source_retr[sl]);counts['verified_candidate_pairs']+=len(b);counts['verified_candidate_pairs_covered']+=int(np.sum(covered))
        if not covered.all():raise AssertionError('verified candidate interval missed source reference')
        j=screen_winner(b[:,0],b[:,1]);counts['exact_pass']+=int(j is not None)
        if j is None or j!=candidate:counts['exact_reject']+=1;continue
        counts['certified']+=1;r['certified']+=1;counts['certified_source_agreement']+=int(j==true);counts['certified_correct']+=int(j==pos);r['certified_correct']+=int(j==pos)
        if j!=true:
            counts['false_certificates']+=1;raise AssertionError('certified candidate changed exact-source winner')
    verify_ms=1000*(time.perf_counter()-t);counts['abstain_re_read']=counts['lists']-counts['certified'];peak=iv.peak_prepared_entries;peakbytes=iv.peak_prepared_key_bytes;iv.clear()
    return dict(transport=receipt,counts=counts,by_rank=by_rank,observed_pair=pair_stats(obs_pair,inv),source_pair=pair_stats(source_pair,inv),observed_retrieval=rank_stats(obs_retr,sizes,inv),screen_pair_covered=int(np.sum(screen_pair_covered)),screen_pair_count=len(pa),screen_candidate_covered=int(np.sum(screen_retr_covered)),screen_candidate_count=len(qa),exact_pair_checks=exact_pair_checks,exact_pair_covered=exact_pair_covered,exact_pair_invalid=pair_invalid,screen_radius_invalid_pairs=int(np.sum(ps.invalid)),screen_radius_invalid_candidate_pairs=int(np.sum(rs.invalid)),raw_score_ms=raw_ms,screen_ms=screen_ms,exact_candidate_verify_ms=verify_ms,exact_pair_verify_ms=pair_verify_ms,peak_ephemeral_prepared_entries=peak,peak_ephemeral_key_numeric_bytes=peakbytes)


def summary(panels):
    out={}
    for depth,width in sorted({(x['group_depth'],x['width']) for x in panels}):
        pp=[x for x in panels if (x['group_depth'],x['width'])==(depth,width)];a={}
        for family in ('geometry','control'):
            a[family]={}
            for mode in TRANSPORTS:
                rr=[x['rows'][family]['transports'][mode] for x in pp];c={k:sum(r['counts'][k] for r in rr) for k in rr[0]['counts']};a[family][mode]=dict(**c,mean_pair_rmse=float(np.mean([r['observed_pair']['rmse'] for r in rr])),screen_pair_covered=sum(r['screen_pair_covered'] for r in rr),screen_pair_count=sum(r['screen_pair_count'] for r in rr),exact_pair_covered=sum(r['exact_pair_covered'] for r in rr),exact_pair_checks=sum(r['exact_pair_checks'] for r in rr),code_numeric_bytes=rr[0]['transport']['code_numeric_bytes'],logical_code_and_receipt_bytes=rr[0]['transport']['logical_code_and_receipt_bytes'],mean_screen_ms=float(np.mean([r['screen_ms'] for r in rr])),mean_exact_candidate_verify_ms=float(np.mean([r['exact_candidate_verify_ms'] for r in rr])),mean_raw_score_ms=float(np.mean([r['raw_score_ms'] for r in rr])),max_ephemeral_prepared_entries=max(r['peak_ephemeral_prepared_entries'] for r in rr),max_ephemeral_key_numeric_bytes=max(r['peak_ephemeral_key_numeric_bytes'] for r in rr))
        out[f'{depth}/{width}D']=a
    return out


def run(path,results_path,quick=False):
    d=json.loads(results_path.read_text())
    if d['quick']:raise ValueError('full primary GTDB results required')
    ar=load(path,'ar53')
    if ar.summary!=d['ar53']:raise ValueError('source replay mismatch')
    panels=[]
    source_panels=[x for x in d['panels'] if x['width']==64][:1] if quick else d['panels']
    for p in source_panels:
        t=time.perf_counter();seed=p['seed'];depth=p['group_depth'];width=p['width'];ss=split_lineages(ar.lineages,depth,seed);fit,cal,held=[sampled_inventory(x,ar.source_sha,depth,seed+depth*701+j*19) for j,x in enumerate(ss)]
        if (fit.sha,cal.sha,held.sha)!=(p['fit_sha256'],p['cal_sha256'],p['held_sha256']):raise ValueError('inventory replay mismatch')
        rr={}
        for family,k in (('geometry','cal_geometry_selected'),('control','cal_control_selected')):
            mode=p[k];a=p['rows'][mode];m=LineageGeometry(mode,a['variant'],width,seed,np.asarray(a['metadata']),fit.sha)
            if m.state_digest!=a['state_sha256']:raise ValueError('chart state replay mismatch')
            bank=make_bank(m,held);r={}
            for trans in TRANSPORTS:
                u=time.perf_counter();r[trans]=evaluate(m,held,bank,trans)
                if r[trans]['source_pair']!=a['held_pair']:raise ValueError('exact source pair replay mismatch')
                if trans=='fp64' and r[trans]['observed_retrieval']!=a['held_retrieval']:raise ValueError('exact source rank replay mismatch')
                print(f'{seed} {depth} {width} {family} {trans} cert {r[trans]["counts"]["certified"]}/{r[trans]["counts"]["lists"]} {time.perf_counter()-u:.1f}s',flush=True)
            rr[family]=dict(mode=mode,state_sha256=m.state_digest,transports=r)
        panels.append(dict(seed=seed,group_depth=depth,width=width,fit_sha256=fit.sha,held_sha256=held.sha,exact_fingerprint_held=p['fingerprint_control_held'],rows=rr,panel_ms=1000*(time.perf_counter()-t)))
    return dict(scope='Detached precision receipt under valid L2 bounds. Exact source numerical winner or abstain; source identity and authority separate. No HKB/native, re-read counts hypothetical, mpmath interval verification optional research dependency. Repeated folds overlap.',ar53=ar.source_sha,quick=quick,panels=panels,summary=summary(panels))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO12_PRECISION_RESULTS.json'));a=p.parse_args();d=run(a.archaea,a.results,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
