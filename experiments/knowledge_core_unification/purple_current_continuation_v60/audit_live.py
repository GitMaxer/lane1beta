"""Independent read-only raw receipt audit of P60 actual paired panels."""
import argparse,base64,gzip,hashlib,json,math,collections
from pathlib import Path
import numpy as np
E=50256
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def audit_panel(x):
    a=x['actual'];ranks=x['ranks'];receipts=x['receipts'];raw=a['raw_decisions']
    native=[z for z in x['scoped'] if z['stage']=='relation_token_result']
    gates=[z for z in x['scoped'] if z['stage']=='p60_retry_admission']
    req(len(ranks)==len(receipts)==len(raw)==len(native)==a['decision_count'],'actual full inventory')
    prefix=[];previous=None;extra=extra_ticks=0
    for i,(r,w,d,z) in enumerate(zip(ranks,receipts,raw,native)):
        req(i==r['position']==w['position']==d['position']==z['pos'] and r['prefix']==w['prefix']==z['prefix']==prefix,'actual prefix path')
        req(z['target_input'] is False and z['score_count']==50257 and z['score_f32_sha256']==r['score_f32_sha256'],'native/observer score join')
        req(r['eventful'] is w['eventful'] is d['eventful'] is z['eventful'],'native event join')
        bs=base64.b64decode(r['score_f32_b64'],validate=True)
        s=np.frombuffer(bs,dtype='<f4')
        req(len(s)==50257 and np.isfinite(s).all() and sha(bs)==r['score_f32_sha256'],'exact full score bytes')
        if r['eventful']:
            win=int(s.argmax());req(win==r['winner']==w['argmax']==z['raw_winner']==d['selected'],'actual emitted winner')
            prefix.append(win)
            req(win!=E or i==len(ranks)-1,'no event after actual EOS')
        else:
            req(i==len(ranks)-1 and d['selected'] is None and d['status']=='no_mesh_event','genuine silent terminal')
        if previous is not None:req(previous==w['tick_before'],'adjacent actual clocks')
        prev=w['tick_before'];ticks=[]
        for j,win in enumerate(w['windows']):
            req(j<=1 and win['tick_before']==prev and 1<=win['actual_ticks']<=4,'actual fixed bounded recovery')
            req(win['frame_ticks']==list(range(prev+1,win['tick_after']+1)) and len(win['frame_ticks'])==win['actual_ticks'],'physical window clock')
            req(j==len(w['windows'])-1 or not win['final_zonal_event'],'no retry after event')
            ticks+=win['frame_ticks'];prev=win['tick_after']
            if j:extra+=1;extra_ticks+=win['actual_ticks']
        req(prev==w['tick_after'] and ticks==w['physical_frame_ticks'] and ticks==z['physical_frame_ticks'] and w['windows'][-1]['final_zonal_event'] is r['eventful'],'actual window frames')
        previous=prev
    req(prefix==a['decision_ids'] and extra==a['declared_recovery']['extra_windows_used'] and extra_ticks==a['declared_recovery']['extra_ticks_used'],'actual decisions and recovery accounting')
    req(a['learned_eos'] is (prefix[-1:]==[E]),'actual learned EOS')
    if x['expected'] is not None:
        req(x['exact'] is (prefix==x['expected'] and a['learned_eos'] and a['eventless_decisions']==0 and a['content_exact']),'exact complete content EOS')
    for g in gates:
        pos=g['pos'];req(type(pos)is int and 0<pos<len(receipts),'actual continuation only')
        w=receipts[pos];ordinary=w['windows'][0]
        req(g['attempt']==0 and g['eventful'] is False and ordinary['final_zonal_event'] is False and g['actual_ticks']==ordinary['actual_ticks'] and g['clock_at_admission']==ordinary['tick_after'] and g['clock_before']==ordinary['tick_before'],'gate exact ordinary no-event clock')
        req(g['source']==native[pos]['source'],'gate actual current source')
        prior=native[pos-1];current=native[pos]
        prior_matches=prior['eventful'] is True and prior['source']==current['source'] and prior['clock_after']==current['clock_before']==g['clock_before'] and type(prior['raw_winner'])is int and 0<=prior['raw_winner']<E and list(prior['prefix'])+[prior['raw_winner']]==current['prefix']
        if not prior_matches:req(not g['admitted'] and g['reason']=='NO_EXACT_PRIOR_NATIVE_COMMIT','no retry after unavailable/uncommitted/mismatched prior native event')
        if g['admitted']:req(prior_matches,'admission actual prior native event provenance')
        req(g['admitted']==(len(w['windows'])==2),'admission iff existing retry physically executed')
        if x['split']=='negative':req(not g['admitted'],'unsupported negative admission')
    return gates

def run(raw,expected_result):
    expected=json.loads(Path(expected_result).read_text());h=hashlib.sha256();n=0;panels={k:{}for k in ('ordinary','candidate')};terminal=[];waves=[]
    with gzip.open(raw,'rb')as f:
        for l in f:
            n+=1;h.update(l);x=json.loads(l)
            if x.get('stage')=='terminal':terminal.append(x)
            if all(k in x for k in ('wave','actual','bank','source_rows','fact_counts','records')):
                waves.append({k:x[k] for k in ('wave','actual','bank','source_rows','fact_counts')})
            if x.get('stage')=='panel' and x['tag']in panels:
                req(x['key']not in panels[x['tag']],'duplicate case')
                x['p60_gates']=audit_panel(x)
                compact_expected=expected['arms'][x['tag']][x['key']]
                compact_row=dict(exact=x['exact'],actual=x['actual'],receipts=x['receipts'],
                    ranks=[{k:v for k,v in z.items() if k!='score_f32_b64'}for z in x['ranks']],
                    scoped=[z for z in x['scoped'] if z['stage'] in ('relation_selected','relation_apical','p60_retry_admission')],
                    owner_after=x['owner_after'],sidecar_after=x['sidecar_after'])
                req(compact_row==compact_expected,'published compact actual receipt parity')
                panels[x['tag']][x['key']]=x
    req(h.hexdigest()==expected['raw_sha256'] and n==expected['raw_lines'] and len(terminal)==1 and terminal[0]['exact_restore'] is True,'exact complete raw terminal archive')
    if 'waves' in expected:
        req(len(waves)==6 and waves==expected['waves'] and sum(z['actual']['physical_ticks'] for z in waves)==1440 and sum(z['actual']['scored'] for z in waves)==263,'actual prior training schedule aggregate')
    a,b=panels.values();req(a.keys()==b.keys() and set(a)==set(expected['arms']['ordinary'])==set(expected['arms']['candidate']),'complete paired inventory')
    out=collections.Counter();states=collections.Counter();opportunities=[]
    for k,x in a.items():
        y=b[k];req(x['owner_after']==y['owner_after']==terminal[0]['owner'] and x['sidecar_after']==y['sidecar_after'],'same restored source owner')
        req(x['ranks'][0]==y['ranks'][0] and x['receipts'][0]==y['receipts'][0],'unchanged first actual decision path')
        out['pairs']+=1;out['native_free_calls']+=2
        out['ordinary_exact']+=x['exact'] is True;out['candidate_exact']+=y['exact'] is True
        out['ordinary_ticks']+=x['actual']['physical_ticks'];out['candidate_ticks']+=y['actual']['physical_ticks']
        out['ordinary_continuations']+=len(x['ranks'])>1;out['candidate_continuations']+=len(y['ranks'])>1
        out['ordinary_learned_eos']+=x['actual']['learned_eos'];out['candidate_learned_eos']+=y['actual']['learned_eos']
        out['ordinary_unsupported_nonempty']+=x['split']=='negative' and bool(x['actual']['surface_ids'])
        out['candidate_unsupported_nonempty']+=y['split']=='negative' and bool(y['actual']['surface_ids'])
        for arm,z in (('ordinary',x),('candidate',y)):
            out[arm+'_unsupported_nonempty_closed']+=z['split']=='negative' and bool(z['actual']['surface_ids']) and z['actual']['learned_eos']
            out[arm+'_first_native_eventful']+=z['ranks'][0]['eventful']
            out[arm+'_actual_eventful_positions']+=sum(r['eventful']for r in z['ranks'])
            out[arm+'_actual_positions']+=len(z['ranks'])
            native=[r for r in z['scoped'] if r['stage']=='relation_token_result']
            for prev,current in zip(native,native[1:]):
                out[arm+'_observed_continuation_positions']+=1
                linked=prev['eventful'] is True and prev['source']==current['source'] and prev['clock_after']==current['clock_before'] and type(prev['raw_winner'])is int and 0<=prev['raw_winner']<E and list(prev['prefix'])+[prev['raw_winner']]==current['prefix']
                out[arm+'_continuation_prior_native_linked']+=linked
            for rec in z['receipts'][1:]:
                out[arm+'_continuation_initial_silent']+=not rec['windows'][0]['final_zonal_event']
                out[arm+'_continuation_existing_retry_executed']+=len(rec['windows'])==2
                out[arm+'_continuation_existing_retry_recovered']+=len(rec['windows'])==2 and rec['eventful']
        refused=[g for g in y['p60_gates'] if not g['admitted']]
        if not refused:
            req(x['ranks']==y['ranks'] and x['receipts']==y['receipts'],'all unchanged non-refusal receipt parity')
            out['unchanged_full_receipts']+=1
        else:
            p=refused[0]['pos'];req(len(y['receipts'])==p+1 and x['ranks'][:p]==y['ranks'][:p] and x['receipts'][:p]==y['receipts'][:p],'paired prefix up to refusal')
            out['refused_cases']+=1
        for g in y['p60_gates']:
            p=g['pos'];rx=x['receipts'][p];ry=y['receipts'][p]
            req(rx['windows'][0]==ry['windows'][0],'ordinary window matched')
            req(y['ranks'][p]['prefix']==x['ranks'][p]['prefix'],'same actual prefix')
            states[g['reason']]+=1;out['gate_boundaries']+=1;out['admitted']+=g['admitted'];out['denied']+=not g['admitted']
            out['admitted_recovered']+=g['admitted'] and ry['eventful']
            out['admitted_exact']+=g['admitted'] and y['exact'] is True
            if y['expected'] is not None:
                evaluator_prefix_matches=y['ranks'][p]['prefix']==y['expected'][:p]
                out['admitted_wrong_evaluator_prefix']+=g['admitted'] and not evaluator_prefix_matches
                out['denied_correct_evaluator_prefix']+=(not g['admitted']) and evaluator_prefix_matches
            else:
                evaluator_prefix_matches=None
            out['denied_baseline_recovered']+=(not g['admitted']) and rx['eventful']
            out['denied_baseline_exact']+=(not g['admitted']) and x['exact'] is True
            opportunities.append(dict(key=k,pos=p,reason=g['reason'],admitted=g['admitted'],ordinary_eventful=rx['eventful'],candidate_eventful=ry['eventful'],ordinary_exact=x['exact'],candidate_exact=y['exact'],evaluator_prefix_matches=evaluator_prefix_matches))
    for arm,group in (('ordinary',a),('candidate',b)):
        pairs=collections.defaultdict(list)
        for key,z in group.items():
            if key.startswith('held-'):
                _,context,identity,role=key.split('-')
                pairs[(identity,role)].append(z['exact'] is True)
        out[arm+'_paired_contexts']=sum(len(p)==2 for p in pairs.values())
        out[arm+'_both_contexts_exact']=sum(len(p)==2 and all(p) for p in pairs.values())
    return dict(raw_sha256=h.hexdigest(),raw_lines=n,summary=dict(out),states=dict(states),opportunities=opportunities,release=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('result',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.raw,a.result),sort_keys=True,indent=2)+'\n')
