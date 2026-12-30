"""Read exact archived Y36 training-only prefix, then hypothetical full-vocab completions.

No held B/A outcome used by selection; post-selection bytes hashed only. Current
pre-B W columns outside known target shortlist are absent, never reconstructed
as actual. Synthetic score completions are declared diagnostic controls.
"""
from pathlib import Path
import base64,dataclasses,hashlib,json,sys,time,resource
import numpy as np
import torch
from full_utility import Input,choose,_shape_pin
from selection import choose as donor_choose,margins

torch.set_num_threads(1)

def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def arr(d):
    z=base64.b64decode(d['b64'],validate=True);assert sha(z)==d['sha256'];return np.frombuffer(z,dtype=np.float32).reshape(d['shape']).astype(np.float64)

def extract(path,expected_sha,*,allow_local_ce_comparison=False):
    H=hashlib.sha256();hist={};last=None;cases={};pairs={};risk=None;proposal=None;selection=None;train_updates=0;ce_matches=0;maxnormerr=0.;actual_pairs=0;skip=False;read_rows=0;total_bytes=0
    with Path(path).open('rb') as f:
        for l in f:
            H.update(l);total_bytes+=len(l)
            if skip:continue # intentionally don't parse post-selection held outputs
            r=json.loads(l);read_rows+=1;stage=r['stage']
            if stage=='start':
                cases={x['key']:tuple(x['response_ids'])+(50256,) for x in r['cases'] if x['split']=='train'}
                seed=r['seed'];arm=r['arm'];assert seed==3719 and len(cases)==36
            elif stage=='relation_token_result':last=r
            elif stage=='margin_guard':
                sid=r['lesson_id'].split('-',2)[2];w=int(r['lesson_id'].split('-')[0][4:]);pos=0 if r['role']=='ONSET'else 1
                assert r['role'] in ('ONSET','STOP') and w<=6 and sid in cases and last['source']==sid and last['pos']==pos and last['eventful'] and r['target']==cases[sid][pos]
                raw=base64.b64decode(last['score_f32_b64'],validate=True);assert len(raw)==50257*4 and sha(raw)==last['score_f32_sha256']
                err=-torch.softmax(torch.from_numpy(np.frombuffer(raw,dtype=np.float32).copy()),dim=0);err[r['target']]+=1.;local_ce_sha=sha(err.numpy().tobytes());exact_ce=local_ce_sha==r['native_error_sha'];ce_matches+=exact_ce
                if not exact_ce and not allow_local_ce_comparison:raise RuntimeError('historical native CE byte SHA mismatch; only explicit local-CE comparison allowed')
                e=err.numpy().astype(np.float64);z=arr(r['projected']);x=arr(r['feature']);g=float(r['gain'])
                normerr=abs(g*np.linalg.norm(z)*np.linalg.norm(e)-r['native_update_norm']);maxnormerr=max(maxnormerr,normerr);assert x.shape==z.shape==(516,) and normerr<3e-6
                hist.setdefault(sid,{})[pos]=dict(feature=x,projected=z,error=e,gain=g,target=r['target'],lesson=r['lesson_id'],score_sha=last['score_f32_sha256'],error_sha=r['native_error_sha'],local_error_sha=local_ce_sha,error_bytes_exact=exact_ce,feature_sha=r['feature']['sha256'],projected_sha=r['projected']['sha256']);train_updates+=1
            elif stage=='native_pair_credit':
                pairs[r['lesson_id']]=r;actual_pairs+=1;assert r['wave']<=6
            elif stage=='risk_snapshot':
                risk=r
            elif stage=='benefit_snapshot':proposal=r['proposal']
            elif stage=='selection':
                selection=r;assert r['selection_preheld'] and risk is not None and proposal is not None;skip=True
    assert H.hexdigest()==expected_sha and skip and len(hist)==36 and actual_pairs==108
    sources=tuple(sorted(hist));known=tuple(q['token'] for q in risk['candidate_columns']);assert all(set(hist[s])=={0,1}for s in sources) and set(known)=={hist[s][p]['target']for s in sources for p in (0,1)} and len(known)==10
    M=np.stack([arr(q['weight'])for q in risk['candidate_columns']],axis=1);assert M.shape==(516,len(known));X=np.stack([hist[s][0]['feature']for s in sources]);S=X@M
    phase=np.array([[hist[s][p]['target']for p in (0,1)]for s in sources],dtype=np.int64);y=phase[:,0].copy();ix=np.searchsorted(np.asarray(known),y)
    observed=np.array([risk['risk'][s]['margin']for s in sources]);m=margins(S,ix);assert np.max(np.abs(m-observed))<1e-10
    E=np.stack([[hist[s][p]['error']for p in (0,1)]for s in sources]);G=np.array([[hist[s][p]['gain']for p in (0,1)]for s in sources],np.float64)
    C=np.stack([[X@hist[s][p]['projected']for p in (0,1)]for s in sources]);pins=[]
    for sid in sources:
        lst=[]
        for p in (0,1):
            r=hist[sid][p];pair=pairs[r['lesson']];a=pair['actual'][p];assert a['loss_status']=='scored' and a['target_position']==p and a['target_token_id']==r['target'] and a['pair_id']==pair['pair_id'] and a['prefix_ids']==list(cases[sid][:p])
            if p==0:assert risk['risk'][sid]['target']==r['target'] and risk['risk'][sid]['feature_sha']==r['feature_sha'] and risk['risk'][sid]['pair_id']==pair['pair_id']
            lst.append({k:r[k]for k in ('lesson','target','score_sha','error_sha','local_error_sha','error_bytes_exact','feature_sha','projected_sha','gain')}|{'pair_id':pair['pair_id']})
        pins.append(sha(canon([sid,lst])))
    # Match exact donor gain * outer(dot, historical error) operation order.
    D=np.stack([sum(G[j,p]*np.outer(C[j,p],E[j,p,np.asarray(known)])for p in (0,1))for j in range(len(sources))]);contexts=tuple(int(s.split('-')[1])for s in sources)
    reference=donor_choose(sources,S,ix,D,contexts);same_choice=reference['chosen']==proposal['chosen']
    maxerr=max(abs(reference['objective']-proposal['objective']),float(np.max(np.abs(np.asarray(reference['after'])-np.asarray(proposal['after'])))),float(np.max(np.abs(np.asarray(reference['before'])-np.asarray(proposal['before'])))),max(abs(a['utility_gain']-b['utility_gain'])for a,b in zip(reference['receipts'],proposal['receipts']))) if same_choice else None
    if ce_matches==train_updates:assert same_choice and maxerr<1e-10
    data=dict(sources=sources,known=known,X=np.ascontiguousarray(X),M=np.ascontiguousarray(M),S=np.ascontiguousarray(S),E=np.ascontiguousarray(E),G=np.ascontiguousarray(G),C=np.ascontiguousarray(C),phase=np.ascontiguousarray(phase),y=np.ascontiguousarray(y),contexts=contexts,pins=tuple(pins),actual_projector_sha=risk['projector_sha'],historical_CE_byte_exact=ce_matches==train_updates)
    report=dict(seed=seed,arm=arm,raw_sha256=expected_sha,raw_bytes=total_bytes,parsed_preselection_rows=read_rows,actual_training_pairs=actual_pairs,actual_full_score_SHA_checks=train_updates,historical_CE_error_SHA_matches=ce_matches,historical_CE_error_SHA_mismatches=train_updates-ce_matches,local_CE_byte_exact=ce_matches==train_updates,local_CE_runtime=torch.__version__,max_native_update_norm_diff=maxnormerr,qualified_sources=len(sources),phase_records=len(sources)*2,known_columns=list(known),risk_snapshot_keys=sorted(risk),actual_projector_sha=risk['projector_sha'],current_full_baseline_present=False,shortlist_reproduced=same_choice,shortlist_max_numeric_difference=maxerr,shortlist_chosen=reference['chosen'],donor_shortlist_chosen=proposal['chosen'],selected_archive_arm=selection['chosen'],shortlist_objective=reference['objective'],all_input_sha={k:_shape_pin(data[k])for k in ('X','M','S','E','G','C','phase','y')},held_outcomes_used=False,execution_permitted=False)
    return data,report

def completions(d):
    n=len(d['sources']);v=50257;known=np.asarray(d['known'],np.int64);outside=np.setdiff1d(np.arange(v,dtype=np.int64),known);results=[]
    # Deliberately hypothetical full score matrices. All retain EXACT actual known current scores, features and full CE errors.
    for case in ('low_omitted','zero_omitted','copied_known_rivals','high_hidden_rivals'):
        S=np.zeros((n,v),np.float64)
        if case=='low_omitted':S[:]=-100.0  # score-space negative control, not reconstructed W
        elif case=='zero_omitted':pass     # hypothetical all omitted W columns zero
        elif case=='copied_known_rivals':
            # Exact physically realizable synthetic W completion: duplicate known current W columns into otherwise zero columns.
            # No assertion that actual native omitted W columns look like this.
            for k,col in enumerate(outside[:len(known)]):S[:,col]=d['S'][:,k]
        else:
            # Stress missing-rival ambiguity from actual training-only projected score geometry.
            # Synthetic copies of current known W columns with mild scale change, not held fit or actual missing W.
            for k,col in enumerate(outside[:len(known)]):S[:,col]=1.10*d['S'][:,k]
            # One omitted historical high-probability token per source, assigned synthetic score from that source's known target column.
            for j in range(n):
                col=int(outside[np.argmin(d['E'][j,0,outside])]);k=np.searchsorted(known,d['y'][j]);S[:,col]=1.15*d['S'][:,k]
        S[:,known]=d['S'];assert np.array_equal(S[:,known],d['S'])
        fake_sha=sha(canon(['synthetic-completion',case,d['actual_projector_sha'],_shape_pin(S)]))
        x=Input(d['sources'],tuple(range(v)),d['y'],np.ascontiguousarray(S),d['C'],d['G'],d['E'],d['phase'],d['contexts'],d['known'],'synthetic_completion',d['pins'],fake_sha)
        results0={};times={}
        for method in ('shortlist','dense','bounded'):
            t=time.perf_counter();q=choose(x,method=method,top_k=32);times[method]=time.perf_counter()-t;results0[method]=q
        for key in ('chosen','receipts','before','after','objective'):assert results0['dense'][key]==results0['bounded'][key]
        results.append(dict(case=case,actual_known_score_sha=_shape_pin(d['S']),synthetic_baseline_sha=_shape_pin(S),same_order=results0['shortlist']['chosen']==results0['bounded']['chosen'],overlap=len(set(results0['shortlist']['chosen'])&set(results0['bounded']['chosen'])),timing_seconds=times,results=results0))
    return results
if __name__=='__main__':
    root=Path(sys.argv[1]);audits=Path(sys.argv[2]);reports=[];base=None;allow_local='--allow-local-ce-comparison'in sys.argv[4:]
    for arm in ('benefit_old','risk_old','random_old'):
        expected=json.loads((audits/f'3719-{arm}.audit.json').read_text())['raw_sha256'];d,r=extract(root/f'3719-{arm}.jsonl',expected,allow_local_ce_comparison=allow_local)
        if base is None:base=d
        else:
            for k in ('X','M','S','E','G','C','phase','y'):assert np.array_equal(d[k],base[k]),k
            for k in ('sources','known','contexts','pins','actual_projector_sha'):assert d[k]==base[k],k
        reports.append(r)
    results=completions(base);x=dict(archive_seed=3719,preselection_source_data_and_local_CE_exact_across_all_arms=True,historical_CE_byte_exact=base['historical_CE_byte_exact'],archive_reports=reports,actual_full_baseline_absent=True,synthetic_completions=results,held_outcomes_used=False,execution_permitted=False,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(sys.argv[3]).write_text(json.dumps(x,indent=2)+'\n')
    for r in reports:print(r['arm'],r['actual_full_score_SHA_checks'],r['historical_CE_error_SHA_matches'],r['shortlist_max_numeric_difference'],r['actual_projector_sha'])
    for r in results:
        q=r['results']['bounded'];print(r['case'],'same order',r['same_order'],'overlap',r['overlap'],'certified',q['certified_rows'],'fallback',q['fallback_rows'],'work',q['score_cell_evaluations'],'dense',q['dense_candidate_cells'],'time',r['timing_seconds'])
    print('peak RSS',x['peak_process_rss_kib'])
