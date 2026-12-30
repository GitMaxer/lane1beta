#!/usr/bin/env python3
import json,sys,math
from pathlib import Path
from shared_pins import PINNED

def need(ok,msg):
    if not ok:raise ValueError(msg)
def summarize(x):
    need(x['status']=='complete' and x['root_restored']and x['source_pins']==PINNED and len(x['lessons'])==2,'complete actual fixed root')
    ws=[l['writes'][0]for l in x['lessons']];need(ws[0]['row']==ws[1]['row']==0 and ws[0]['native_global_status']=='unique'and ws[1]['native_global_status']=='ambiguous'and ws[1]['fact_counts']['facts']==2,'one stable row two genuine conflicting global traces')
    results={};expected={q:w['actual_teacher_trace']for q,w in zip(x['queries'],ws)}
    for sid,es in x['comparisons'].items():
        need(len(es)==3 and [e['mode']for e in es]==['context','sham','context']and all(e['owner_sha']==x['acquired_sha']for e in es),'same acquired owner and repeat')
        p=[e['preparation'][0]for e in es];m=[e['mesh'][0]for e in es];r=[e['reads'][0]for e in es];t=[e['transport'][0]for e in es]
        need(p[0]==p[1]==p[2]and all(v['context']['trace']==expected[sid]and v['pos']==0 for v in r)and all(v['eventful']and v['cue_available']and v['vocab_count']==50257 for v in m),'current actual fact trace, source and physical onset')
        need(t[0]['raw']==t[1]['raw']==t[2]['raw']and all(v['changed']and abs(v['cosine']-math.cos(.125))<3e-6 and abs(v['norm_before']-v['norm_after'])<3e-6 for v in t),'actual matched input and angle')
        fields=('input_sha','feature_sha','scores_sha','frame_ticks');need(all(m[0][f]==m[2][f]for f in fields)and es[0]['selected_token']==es[2]['selected_token'],'exact physical context repeat')
        results[sid]=dict(input_changed=m[0]['input_sha']!=m[1]['input_sha'],feature_changed=m[0]['feature_sha']!=m[1]['feature_sha'],full_scores_changed=m[0]['scores_sha']!=m[1]['scores_sha'],winner_changed=es[0]['selected_token']!=es[1]['selected_token'],winners=[e['selected_token']for e in es],exact_repeat=True)
    a,b=x['queries'];rev=x['revocation'];need(all(rev[s]['owner_sha']==x['acquired_sha']for s in (a,b)),'source only revocation at fixed owner');need(all(not v['cue_available']and v['trace_status']!='unique'for v in rev[a]['mesh']),'revoked fact leaked cue');need(rev[b]['reads'][0]['context']['trace']==expected[b]and rev[b]['mesh'][0]['cue_available'],'unaffected sibling fact cue lost')
    same=[f for f in ('input_sha','feature_sha','scores_sha','frame_ticks')if rev[b]['mesh'][0][f]==x['comparisons'][b][0]['mesh'][0][f]]
    return dict(seed=x['seed'],training_ticks=sum(l['ticks']for l in x['lessons']),fixed_pairs=results,revoked_source=rev['source_id'],revoked_cue=False,unaffected_cue=True,unaffected_exact_fields=same,actual_read_ticks=sum(e['ticks']for es in x['comparisons'].values()for e in es)+sum(rev[s]['ticks']for s in (a,b)))
if __name__=='__main__':print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())),indent=2))
