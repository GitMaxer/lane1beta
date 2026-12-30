#!/usr/bin/env python3
"""Independent actual G7b hidden-trace read-only causal address audit.

Uses frozen G7b v2 runner raw receipt, exact native full scores, actual
selected cleanup evidence vs Flat telemetry and actual native apical witness
returned context. Explicit passive policy diagnostic distinguishes missing
lineage/threshold abstention; no inference of teacher targets or row.
"""
import argparse,collections,json
from pathlib import Path
from audit_native_v3 import iter_receipts,req,score,unpack
from audit_row_telemetry import inspect as row_compare

def run(path):
    start=None;trained=None;terminal=None;arms={};panels=collections.defaultdict(dict);writes=[];traces=[];train=[];relation_reads=[];n=0
    for r in iter_receipts(path):
        n+=1;st=r['stage']
        if st=='start':start=r
        elif st=='trained':trained=r
        elif st=='terminal':terminal=r
        elif st=='arm_terminal':arms[r['arm']]=r
        elif st=='relation_write':writes.append(r)
        elif st=='relation_trace':traces.append(r)
        elif st=='relation_read':relation_reads.append(r)
        elif st=='training':train.append(r)
        elif st=='panel':panels[(r['tag'],r['arm'])][r['key']]=r
    req(start is not None and start['seed']==3543 and trained is not None,'frozen G7b native owner receipt')
    cases={r['key']:r for r in start['cases']};req(len(cases)==16,'fixed declared source inventory')
    req(len(writes)==len(traces)==96 and sum(r['physical_ticks']for r in train)==960 and trained['tick']==960,'actual 96 keyed hidden badge native lessons')
    req(all(a['source']==b['source']and a['row']==b['row']for a,b in zip(writes,traces)),'exact actual write/trace row join')
    out={};same={};total_scores=0;free_ticks=0
    def actual(r):
        nonlocal total_scores,free_ticks
        w=cases[r['key']];req(w['response'].encode()not in w['prompt'].encode(),'hidden target absent actual source')
        req(r['expected']==list(w['response_ids'])+[50256],'actual expected metric only')
        av=r['actual'];req(bool(r['exact'])==bool(av['decision_ids']==r['expected']and av['learned_eos']and av['eventless_decisions']==0 and av['observed_output'].strip()==w['response']),'actual exact full content+EOS receipt')
        [score(x)for x in r['ranks']];total_scores+=len(r['ranks']);free_ticks+=r['actual']['physical_ticks']
        frames=[x for x in r['events']if x['stage']=='physical'];req(len(frames)==r['actual']['physical_ticks']and all(b['tick']==a['tick']+1 for a,b in zip(frames,frames[1:])),'actual physical frame ticks')
        for f in frames:
            for k in ('input','weights','spikes','mesh','winner','final','router'):
                if f[k]is not None:unpack(f[k])
        if r['tag']=='post':req(r['owner_after']==trained['owner']and r['W_after']==trained['W']and r['sidecar_after']==trained['sidecar'],'same acquired owner/W/sidecar')
        rec=row_compare(r['events']);selq=[x for x in r['events']if x['stage']=='selected_query'];req(len(selq)==1,'actual selected q witness');unpack(selq[0]['q']);ap=r['apical'];se=[x for x in ap if x['stage']=='selected_provenance'];aw=[x for x in ap if x['stage']=='apical_provenance'];ret=[x for x in ap if x['stage']=='apical_returned'];res=[x for x in ap if x['stage']=='apical_resolver'];prepdiag=[x for x in ap if x['stage']=='provenance_prepare_diagnostic'];policy=[x for x in ap if x['stage']=='apical_policy_diagnostic']
        for z in se:
            req(z['source_sha']==w['raw_sha'],'actual source-bound selected row witness')
            if rec['status']in('MATCH','MISMATCH'):req(z['actual_selected']==rec['cleanup_row']and z['pole_sha']==rec['selected_sha'],'selected witness actual cleanup evidence')
        for z in prepdiag:
            req(z['source_sha']==w['raw_sha'],'actual source prep diagnostic')
            if z['prepared_exact_witness']:req(z['selected_object_is_q']and z['pole_count']==1,'exact native selected object proof')
        for z in policy:
            req(z['source_sha']==w['raw_sha'],'actual syntax policy source')
            if z['reason']=='eligible_native_threshold':req(z['active_token']and z['row']is not None and z['score']>=z['threshold']+1e-6,'actual eligible native threshold')
            if z['reason']=='native_threshold_refused':req(z['score']<z['threshold']+1e-6,'actual native threshold refusal')
        for z in aw:
            req(z['source_sha']==w['raw_sha']and z['actual_returned_row']==z['witnessed_row'] and any(x['query_sha']==z['syntax_query_sha']and x['row']==z['actual_returned_row']and x['trace_status']==z['actual_status']for x in ret),'actual apical witnessed native returned context')
            req(any(x['query_sha']==z['syntax_query_sha']and x['row']==z['native_original_row']for x in res),'actual original resolver passive witness')
            if policy:req(any(x['reason']=='eligible_native_threshold'and x['syntax_query_sha']==z['syntax_query_sha']and x['row']==z['witnessed_row']and abs(x['score']-z['witness_resonance'])<1e-8 for x in policy),'actual witness policy diagnostic join')
        rr=rec.get('cleanup_row');flat=rec.get('flat_row');d=dict(key=r['key'],pair=r['pair'],split=r['split'],target=r['expected'][0],exact=r['exact'],eventful=bool(r['ranks']and r['ranks'][0]['eventful']),first_winner=r['ranks'][0].get('winner')if r['ranks']else None,decision_ids=r['actual']['decision_ids'],learned_eos=r['actual']['learned_eos'],first_score=r['ranks'][0]['score_f32_sha256']if r['ranks']else None,actual_selected_query_sha=selq[0]['q']['sha256'],cleanup_flat=rec,selected_witness=se,apical_witness=aw,apical_returned=ret,apical_resolver=res,prepare_diagnostics=prepdiag,policy_diagnostics=policy,apical_calls=len(ret),actual_apical_row_to_cleanup=[dict(query_sha=x['query_sha'],same_row=x['row']==rr if rr is not None else None,returned=x['row'],trace_status=x['trace_status'])for x in ret],no_successful_witness=bool(ret and not aw),exact_first_and_EOS=bool(r['exact']))
        return d
    for k,rs in panels.items():
        req(len(rs)==16,'full fixed native panel source set')
        if k[0]=='post':req(k[1]in arms and arms[k[1]]['owner']==trained['owner']and arms[k[1]]['W']==trained['W']and arms[k[1]]['tick']==trained['tick'],'completed common acquired state')
        d={key:actual(r)for key,r in rs.items()};same[k]=d
        summary={}
        for split in('train','heldout','all'):
            z=[x for x in d.values()if split=='all'or x['split']==split]
            pairgroups=collections.defaultdict(list)
            for x in z:pairgroups[(x['pair'],x['split'])].append(x)
            pairlist=[v for v in pairgroups.values()if len(v)==2]
            apcalls=sum(x['apical_calls']for x in z);apw=sum(len(x['apical_witness'])for x in z);ret=[q for x in z for q in x['actual_apical_row_to_cleanup'] if q['same_row']is not None]
            summary[split]=dict(n=len(z),exact=sum(x['exact']for x in z),first_eventful=sum(x['eventful']for x in z),first_correct=sum(x['eventful']and x['first_winner']==x['target']for x in z),learned_EOS=sum(x['learned_eos']for x in z),paired_both_exact=sum(all(x['exact']for x in p)for p in pairlist),paired_score_equal=sum(p[0]['first_score']==p[1]['first_score']for p in pairlist),paired_actual_selected_query_equal=sum(p[0]['actual_selected_query_sha']==p[1]['actual_selected_query_sha']for p in pairlist),pair_n=len(pairlist),actual_cleanup_flat_status=dict(collections.Counter(x['cleanup_flat']['status']for x in z)),selected_witnesses=sum(len(x['selected_witness'])for x in z),actual_apical_calls=apcalls,successful_apical_witness_calls=apw,no_successful_apical_witness_sources=sum(x['no_successful_witness']for x in z),apical_returned_same_cleanup_row=sum(x['same_row']for x in ret),apical_returned_comparable_calls=len(ret),apical_return_status=dict(collections.Counter(str(x['trace_status'])for v in z for x in v['apical_returned'])),native_original_to_witness_row_changes=sum(x['native_original_row']!=x['witnessed_row']for v in z for x in v['apical_witness']),actual_prepare_witnesses=sum(x['prepared_exact_witness']for v in z for x in v['prepare_diagnostics']),actual_policy_reasons=dict(collections.Counter(x['reason']for v in z for x in v['policy_diagnostics'])),eligible_but_no_actual_witness=sum(x['reason']=='eligible_native_threshold'for v in z for x in v['policy_diagnostics'])-apw)
        out['/'.join(k)]=dict(summary=summary,rows=d)
    contrasts={}
    base=same.get(('post','native'),{})
    for (tag,arm),rr in same.items():
        if tag!='post'or arm=='native':continue
        req(set(rr)==set(base),'same source paired causal read cohort')
        gains=[k for k in rr if rr[k]['exact']and not base[k]['exact']];losses=[k for k in rr if base[k]['exact']and not rr[k]['exact']]
        phy=collections.Counter();dt=0;direct=0
        for key in rr:
            a=panels[('post','native')][key];b=panels[('post',arm)][key]
            aa=[x for x in a['events']if x['stage']=='physical'];bb=[x for x in b['events']if x['stage']=='physical'];req(len(aa)==len(bb),'same actual physical read dose')
            dt+=len(aa)
            for x,y in zip(aa,bb):
                for field in ('input','active','weights','spikes','mesh','winner','final','router'):phy[field+'_changed']+=x[field]!=y[field]
            aa=[x for x in a['events']if x['stage']=='decoder_component'];bb=[x for x in b['events']if x['stage']=='decoder_component'];req(len(aa)==len(bb),'actual matching decoder component positions');direct+=len(aa)
            for x,y in zip(aa,bb):
                for field in ('read','presented'):phy[field+'_changed']+=x[field]!=y[field]
        contrasts[arm]=dict(exact_gains=gains,exact_losses=losses,first_score_changed=sum(rr[k]['first_score']!=base[k]['first_score']for k in rr),same_cleanup_row=sum(rr[k]['cleanup_flat'].get('cleanup_row')==base[k]['cleanup_flat'].get('cleanup_row')for k in rr),same_actual_selected_query=sum(rr[k]['actual_selected_query_sha']==base[k]['actual_selected_query_sha']for k in rr),first_eventful_changed=sum(rr[k]['eventful']!=base[k]['eventful']for k in rr),actual_aligned_physical_frames=dt,actual_aligned_decoder_components=direct,exact_physical_differences=dict(phy))
    return dict(scope='G7b actual source-selected row + native apical returned context, no target witness; actual v2 passive policy diagnostic (unknown if absent); no threshold inference from silence',status=terminal.get('status')if terminal else None,seed=start['seed'],rows=n,actual_train_lessons=len(writes),actual_train_ticks=sum(r['physical_ticks']for r in train),actual_train_scored=sum(r['scored']for r in train),actual_trace_writes=len(traces),actual_trained_trace_statuses=dict(collections.Counter(trained['actual_trace_status'])),row_count=trained['rows'],free_ticks=free_ticks,score_receipts=total_scores,panels=out,paired_vs_native=contrasts)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k not in('panels',)})
    for k,x in d['panels'].items():print(k,x['summary']['all'])
if __name__=='__main__':main()
