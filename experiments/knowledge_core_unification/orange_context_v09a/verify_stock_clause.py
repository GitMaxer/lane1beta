#!/usr/bin/env python3
"""Receipt-only verification of the actual stock-clause probe."""
import json,sys,math
from pathlib import Path
from shared_pins import PINNED

def need(ok,msg):
    if not ok:raise ValueError(msg)
FIELDS=('input_sha','feature_sha','scores_sha','frame_ticks')
def same(a,b):return all(a['mesh'][0][k]==b['mesh'][0][k]for k in FIELDS)and a['token']==b['token']and a['finish']==b['finish']
def valid(r):
    need(r['preparation'][0]['route']in ('stock_clause','source_fallback')and len(r['mesh'])==len(r['reads'])==1,'one actual stock onset')
    p=r['preparation'][0];need(p['selected_count']==len(p['selected_sha'])==len(p['selected_objects']),'native exact selected geometry')
    for i,sha in zip(p['selected_objects'],p['selected_sha']):
        if i is not None:need(p['cleanup'][i]['selected_sha']==sha,'selected object receipt mismatch')
    if p['bound']:
        need(len(p['selected_objects'])==1 and p['selected_objects'][0]is not None and p['cleanup'][p['selected_objects'][0]]['candidate'],'bound without actual selected cue')
    need(r['mesh'][0]['vocab_count']==50257,'not full native vocabulary')
    for t in p.get('retention',[]):
        full=t['input_ids'];native=t['native_filtered'];effective=t['effective'];added=t['added_positions']
        keep={i for i,v in enumerate(full)if v in set(native)}
        need([full[i]for i in sorted(keep)]==native,'fallback filter is not exact source subset')
        need([full[i]for i in sorted(keep|set(added))]==effective and not set(added)&keep,'fallback added non-source or reordered IDs')
        if added:need(t['reason']=='retained_observed_cue'and t['fact_status']in ('QUALIFIED','NOT_REQUESTED')and p['cleanup'][-1]['ids']==effective,'fallback retention not actual qualified consumption')
    return p,r['mesh'][0],r['reads'][0]['context']

def check(x):
    need(x['status']=='complete'and x['root_restored']and x['source_pins']==PINNED,'complete exact native source state')
    need(len(x['cold_stock_repeats'])==2 and same(*x['cold_stock_repeats']),'pristine exact stock repeat')
    need(set(x['cold'])==set(x['train']) and set(x['acquired'])==set(x['train']+x['held']+x['negative']),'frozen shared panel')
    cold={}
    for sid,r in x['cold'].items():
        p,m,c=valid(r);need(not m['cue_available']and c['trace_status']!='unique','cold trace fabricated')
        cold[sid]=dict(bound=p['bound'],original_clause_candidates=sum(i['candidate']for i in p['cleanup'][:-1]),fallback_source_status=p['cleanup'][-1]['source_status'],actual_cleanup_calls=len(p['cleanup']),selected_objects=p['selected_objects'],physical_eventful=m['eventful'],added_source_positions=sum(len(t['added_positions'])for t in p.get('retention',[])))
    need(x['cold_gate']==all(v['bound']for v in cold.values()),'cold gate misreported')
    need(x['acquisition_route']==(x.get('route','stock_clause')if x['cold_gate']else'controlled_fixture_only'),'cold failure not labelled')
    trace_by_slot={};rows={}
    for sid,l in zip(x['train'],x['lessons']):
        need(l['sid']==sid and len(l['writes'])==1,'actual acquired lesson missing')
        w=l['writes'][0];need(w.get('writer_source','full')==x.get('writer_source','full'),'writer convention drift');need(w.get('imprint_source_bpe',w['source_bpe'])==(w['native_filtered_source']if x.get('writer_source')=='native'else w['source_bpe']),'actual writer source mismatch');sl='-'.join(sid.split('-')[1:3]);trace_by_slot[sl]=w['actual_teacher_trace'];rows[sl]=w['row']
    acquired={}
    for sid,r in x['acquired'].items():
        p,m,c=valid(r);is_negative=sid in x['negative'];sl='-'.join(sid.split('-')[1:3]);known_trace=c['trace_status']=='unique'
        if is_negative:
            need(not m['cue_available']and not known_trace,'negative granted actual fact authority')
            if x.get('source_policy','fact')=='fact'or sid not in ('neg-conflicting-relation','neg-missing-relation'):
                need(not p['bound']and not r['transport'],'negative granted actual input authority')
        elif known_trace:need(c['trace']==trace_by_slot[sl]and c['pole_idx']==rows[sl],'wrong actual fact trace or row')
        acquired[sid]=dict(bound=p['bound'],trace_status=c['trace_status'],cue=m['cue_available'],eventful=m['eventful'],token=r['token'],score_sha=m['scores_sha'],cleanup_calls=len(p['cleanup']))
    comps={}
    for sid,es in x['comparisons'].items():
        a,b,c=es;need(a['owner_sha']==b['owner_sha']==c['owner_sha']==x['acquired_sha'],'fixed acquired root');need(a['mode']==c['mode']=='context'and b['mode']=='sham','fixed comparisons')
        for r in es:valid(r)
        repeat=same(a,c);need(repeat,'fixed acquired repeat not exact')
        matched=bool(a['transport'] and b['transport']and a['transport'][0]['raw']==b['transport'][0]['raw']and a['transport'][0]['changed']and b['transport'][0]['changed']and abs(a['transport'][0]['cosine']-math.cos(.125))<3e-6 and abs(b['transport'][0]['cosine']-math.cos(.125))<3e-6)
        comps[sid]=dict(matched=matched,repeat=repeat,changed={k:a['mesh'][0][k]!=b['mesh'][0][k]for k in FIELDS[:-1]},winner_changed=a['token']!=b['token'])
    cross={}
    if len(x['comparisons'])==2:
        a,b=[x['comparisons'][sid]for sid in x['held'][:2]]
        for i,mode in enumerate(('context','sham')):
            l,r=a[i],b[i];p,q=l['preparation'][0],r['preparation'][0]
            cross[mode]=dict(same_owner=l['owner_sha']==r['owner_sha']==x['acquired_sha'],same_selected_anchor=p['selected_sha']==q['selected_sha'],same_pre_transport=bool(l['transport']and r['transport']and l['transport'][0]['raw']==r['transport'][0]['raw']),actual_input_distinct=l['mesh'][0]['input_sha']!=r['mesh'][0]['input_sha'],feature_distinct=l['mesh'][0]['feature_sha']!=r['mesh'][0]['feature_sha'],full_scores_distinct=l['mesh'][0]['scores_sha']!=r['mesh'][0]['scores_sha'],winner_distinct=l['token']!=r['token'])
    rev={}
    for kind,r in x['revocations'].items():
        a,b=r['affected'],r['sibling'];pa,ma,ca=valid(a);pb,mb,cb=valid(b);need(not ma['cue_available'],'revocation leaked fact authority')
        if kind!='fact'or x.get('source_policy','fact')=='fact':need(not pa['bound']and not a['transport'],'revocation leaked input authority')
        else:need(pa['bound']and bool(a['transport'])and a['transport'][0]['changed'],'valid input transport lost on fact-only revocation')
        sibling=r.get('sibling_sid',x['held'][2] if kind in ('cue','context')else x['held'][1])
        ref=x['acquired'][sibling];rev[kind]=dict(revoked=r.get('revoked',r.get('source')),affected_bound=pa['bound'],affected_transport=bool(a['transport']),affected_cue=ma['cue_available'],affected_status=ca['trace_status'],sibling=sibling,sibling_cue=mb['cue_available'],sibling_exact=same(b,ref))
    revision={}
    if 'revision'in x:
        q=x['revision'];pb,mb,cb=valid(q['baseline']);ps,ms,cs=valid(q['stale']);pf,mf,cf=valid(q['fresh']);need(not ps['bound']and not ms['cue_available']and not q['stale']['transport'],'stale superseded query obtained authority');revision=dict(baseline_cue=mb['cue_available'],stale_cue=ms['cue_available'],fresh_cue=mf['cue_available'],fresh_exact=same(q['baseline'],q['fresh']))
    fault={}
    if x.get('route')=='source_fallback' and not x.get('short'):
        f=x['fault'];need(f['caught']and f['root_restored']and f['sidecar_discarded']and f['record']['owner_changed']and f['record']['facts']['events']==1 and len(f['record']['writes'])==1 and f['record']['ticks']>0,'actual post-register fault not recovered');fault=dict(ticks_rewound=f['record']['ticks'],root_restored=f['root_restored'],sidecar_discarded=f['sidecar_discarded'])
    return dict(seed=x['seed'],route=x.get('route','stock_clause'),writer_source=x.get('writer_source','full'),source_policy=x.get('source_policy','fact'),short=x.get('short',False),cold_gate=x['cold_gate'],cold=cold,cold_stock_repeated=True,cold_first_stock_parity=same(x['cold_stock_repeats'][0],x['cold'][x['train'][0]]),acquisition_route=x['acquisition_route'],actual_fixture_train_ticks=sum(l['ticks']for l in x['lessons']),rows=x['rows'],facts=x['facts']['facts'],acquired=acquired,known_unique=sum(acquired[s]['trace_status']=='unique'for s in x['train']+x['held']),negative_cues=sum(acquired[s]['cue']for s in x['negative']),fixed_pairs=comps,cross_context_same_identity=cross,revocations=rev,revision=revision,fault=fault,read_ticks=sum(r['ticks']for r in x['cold'].values())+sum(r['ticks']for r in x['cold_stock_repeats'])+sum(r['ticks']for r in x['acquired'].values())+sum(r['ticks']for es in x['comparisons'].values()for r in es[1:])+sum(v[k]['ticks']for v in x['revocations'].values()for k in ('affected','sibling'))+sum(x.get('revision',{}).get(k,{}).get('ticks',0)for k in ('baseline','stale','fresh')))
if __name__=='__main__':print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())),indent=2))
