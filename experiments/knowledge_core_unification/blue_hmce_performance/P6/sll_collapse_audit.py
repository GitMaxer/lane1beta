"""Actual native V7 writer norms and full-score conditional preference, no owner."""
import argparse,collections,statistics,json,math
from pathlib import Path
import numpy as np
import audit_v7 as a
METAL,WOOD=6147,4898
def stats(v):
    x=[float(z) for z in v if z is not None]
    return dict(n=len(x),median=statistics.median(x) if x else None,mean=statistics.mean(x) if x else None,min=min(x) if x else None,max=max(x) if x else None)
def margin(score,target):
    d=float(score[METAL])-float(score[WOOD])
    return d,d if target==METAL else -d if target==WOOD else None
def free(r,inv):
    key=r['key'];m=inv['metadata'][key];q=a.one(r['events'],'selected_query')['q'];rank=[x for x in r['ranks'] if x['position']==0];a.req(len(rank)==1,'first score')
    rank=rank[0];score=a.score(rank);d,s=margin(score,m['target_id'])
    dc=[x for x in r['events'] if x['stage']=='decoder_component' and x['pos']==0];a.req(len(dc)==1,'first read')
    read=a.arr(dc[0]['read']);a.req(read.shape==(516,) and np.isfinite(read).all(),'actual 516D physical read')
    f=[x for x in r['events'] if x['stage']=='physical'];first=[x for x in f if not a.p4.frame(x)['prep'] and a.p4.frame(x)['position']==0]
    a.req(first,'actual first decoder frames');i=first[0]['input']
    w=rank['winner'] if rank['eventful'] else None;a.req(w is None or w==int(np.argmax(score)),'actual full vocab argmax')
    return dict(key=key,tag=r['tag'],category=m['category'],target=m['target'],target_id=m['target_id'],eventful=rank['eventful'],winner=w,exact=r['exact'],metal=float(score[METAL]),wood=float(score[WOOD]),margin=d,signed=s,read=read,read_sha=dc[0]['read']['sha256'],q=a.arr(q),q_sha=q['sha256'],input=a.arr(i),input_sha=i['sha256'],score_sha=rank['score_f32_sha256'])
def cohort(rs):
    e=[r for r in rs if r['eventful']]
    return dict(n=len(rs),eventful=len(e),first_correct=sum(r['winner']==r['target_id'] and r['target_id'] is not None for r in e),exact=sum(r['exact'] is True for r in rs),winners=dict(collections.Counter(str(r['winner']) for r in e)),metal_preferred=sum(r['margin']>0 for r in e),wood_preferred=sum(r['margin']<0 for r in e),ties=sum(r['margin']==0 for r in e),margin_metal_wood=stats(r['margin'] for r in e),requested_signed_margin=stats(r['signed'] for r in e))
def summarize_writers(rs):
    fields=('w_applied','actual_applied_norm','temporal_applied','mesh_applied')
    return dict(n=len(rs),preupdate_predictions=dict(collections.Counter(str(r.get('predicted_before_update')) for r in rs if r['scored'])),preupdate_correct=sum(r['scored'] and r.get('predicted_before_update')==r.get('target') for r in rs),scored=sum(r['scored'] for r in rs),eventless=sum(not r['scored'] for r in rs),ticks=sum(len(r['ticks']) for r in rs),dose={f:dict(sum=math.fsum(r[f] for r in rs),**stats(r[f] for r in rs)) for f in fields})
def pairs(rs,inv):
    out={}
    for typ in ('role_reversal','query_contrast'):
        g=collections.defaultdict(list)
        for r in rs:
            m=inv['metadata'][r['key']];k=(m['category'],m['context'],m['template'],m['facet'])
            k+=(tuple(sorted(m['participants'])),m['query']) if typ=='role_reversal' else (m['participants'],)
            g[k].append(r)
        ps=[]
        for rr in g.values():
            if len(rr)!=2 or {r['target_id'] for r in rr}!={METAL,WOOD}:continue
            u,v=sorted(rr,key=lambda r:r['target_id'],reverse=True);a.req(u['target_id']==METAL and v['target_id']==WOOD,'binary requested ordering')
            m,n=[inv['metadata'][z['key']] for z in (u,v)]
            a.req(tuple(reversed(m['participants']))==n['participants'] and m['query']==n['query'] if typ=='role_reversal' else m['participants']==n['participants'] and m['query']!=n['query'],'actual literal contrast')
            e=u['eventful'] and v['eventful'];ps.append(dict(keys=[u['key'],v['key']],category=u['category'],both_eventful=e,read_cos=a.cos(u['read'],v['read']),read_l2=float(np.linalg.norm(u['read']-v['read'])),q_cos=a.cos(u['q'],v['q']),input_cos=a.cos(u['input'],v['input']),metal_requested_margin=u['margin'],wood_requested_margin=v['margin'],margin_difference=u['margin']-v['margin'],both_preference_correct=bool(e and u['margin']>0>v['margin']),both_first_correct=bool(e and u['winner']==METAL and v['winner']==WOOD),both_exact=u['exact'] is True and v['exact'] is True,read_sha=[u['read_sha'],v['read_sha']],score_sha=[u['score_sha'],v['score_sha']]))
        es=[r for r in ps if r['both_eventful']]
        fields=('read_cos','read_l2','q_cos','input_cos','metal_requested_margin','wood_requested_margin','margin_difference')
        out[typ]=dict(n=len(ps),both_eventful=len(es),both_preference_correct=sum(r['both_preference_correct'] for r in ps),both_first_correct=sum(r['both_first_correct'] for r in ps),both_exact=sum(r['both_exact'] for r in ps),same_read=sum(r['read_sha'][0]==r['read_sha'][1] for r in es),same_score=sum(r['score_sha'][0]==r['score_sha'][1] for r in es),metrics={k:stats(r[k] for r in es) for k in fields},pairs=ps)
    return out
def run(path,limit):
    complete=set();panels=collections.defaultdict(list);writers=collections.defaultdict(list);credits=collections.defaultdict(dict);inv=None;prefix=None
    for r,info in a.prefix_read(path,limit):
        if r is None:prefix=info;break
        st=r['stage']
        if st=='start':inv=a.source_inventory(r)
        elif st=='panel':panels[r['arm']].append(free(r,inv))
        elif st=='writer':
            x=r['receipt'];key=r['lesson_id'].split('-',2)[2];m=inv['metadata'][key];a.req(m['split']=='train' and x['target']==(m['target_id'] if x['position']==0 else a.EOS),'actual teacher content/EOS and source')
            writers[r['arm']].append(dict(**x,wave=r['wave'],kind=m['target']))
        elif st=='native_pair_credit':
            for x in r['actual']:
                k=(r['lesson_id'],x['target_position']);a.req(k not in credits[r['arm']],'actual one pre-update decision per target');credits[r['arm']][k]=x
        elif st=='arm_restored':complete.add(r['arm'])
    out=dict(scope='Actual V7 visible-property source, full native first-score vector and 516D read; actual training norm doses only, no gradient/read-direction or causality inference. Completed/restored arms only.',raw_prefix=prefix,completed=sorted(complete),arms={})
    for arm in sorted(complete):
        rows=panels[arm];ts=writers[arm];a.req(len(rows)==72 and len(ts)==192,'complete expected panels and actual writer receipts')
        a.req(len(credits[arm])==192,'complete actual pre-update decision receipts')
        for r in ts:
            c=credits[arm][r['lesson_id'],r['position']];a.req(c['target_token_id']==r['target'] and c['loss_status']==r['loss_status'],'actual pre-update target and score status matched native writer');r['predicted_before_update']=c['predicted_before_update']
        z=dict(training={},panels={},pairs={})
        for w in (1,2):
            for pos in (0,1):
                for kind in ('metal','wood'):
                    rr=[r for r in ts if r['wave']==w and r['position']==pos and r['kind']==kind];a.req(len(rr)==24,'balanced actual teacher counts')
                    z['training'][f'wave{w}/'+('content' if pos==0 else 'EOS')+'/'+kind]=summarize_writers(rr)
        for tag in ('pre','post'):
            rr=[r for r in rows if r['tag']==tag];groups=collections.defaultdict(list)
            for r in rr:
                groups[r['target'] or '<no_target>'].append(r)
                groups[r['category']+'/'+(r['target'] or '<no_target>')].append(r)
            z['panels'][tag]={g:cohort(v) for g,v in groups.items()};z['pairs'][tag]=pairs(rr,inv)
        z['rows']=[{k:v for k,v in r.items() if k not in ('read','q','input')} for r in rows]
        out['arms'][arm]=z
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--prefix-bytes',type=int);p.add_argument('--out',type=Path,required=True);r=p.parse_args();d=run(r.input,r.prefix_bytes);r.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
