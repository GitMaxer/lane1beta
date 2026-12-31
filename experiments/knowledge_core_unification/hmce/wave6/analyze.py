#!/usr/bin/env python3
"""Recompute native acquisition, recovery causality, matched budgets and retention."""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,argparse,sys,numpy as np
MODES=('frame','recover','compose','yoked','D7_off')

def load(paths):
    chunks=[]
    for p in paths:
        b=Path(p).read_bytes();chunks.append(gzip.decompress(b) if str(p).endswith('.gz') else b)
    return [json.loads(l) for l in b''.join(chunks).splitlines()]

def score(r,c):
    got,ref=r['decision_ids'],c['targets'];n=0
    for a,b in zip(got,ref):
        if a!=b:break
        n+=1
    target3=50256 if len(ref)==3 else ref[3];target4=50256 if len(ref)==4 else ref[4] if len(ref)>4 else None
    correct3=n>=3 and len(got)>3;correct4=n>=4 and len(got)>4 and target4 is not None
    return Counter(cases=1,first=int(n>=1),two=int(n>=2),reference_prefix=int(n==len(ref)),
        content=int(r['content_exact']),complete=int(r['completed_correct']),learned_eos=int(r['learned_eos']),
        early_eos=int(50256 in got and got.index(50256)<len(ref)),budget=int(r['finish_reason']=='token_budget'),
        pos3_correct_prefix=int(correct3),pos3_exact_given_prefix=int(correct3 and got[3]==target3),
        pos4_correct_prefix=int(correct4),pos4_exact_given_prefix=int(correct4 and got[4]==target4))

def train_stats(r):
    routes=[x['wave6'] for x in r['routes']];fw=[f for x in routes for f in x['forward']];cr=[c for x in routes for c in x['credit']]
    if len(fw)!=len(cr):raise ValueError('native token forward/credit count mismatch')
    rows=[];skips=Counter();phase=Counter();recovered=0;silent_initial=0;event_extra=0;released=[];atp=[];receivers=defaultdict(Counter)
    for f,c in zip(fw,cr):
        if f['position']!=c['position']:raise ValueError('native position mismatch')
        a=f['recovery'];first_event=a[0]['witness'] if a else f['winners']>0
        silent_initial+=not first_event;recovered+=bool(not first_event and f['extra'] and f['winners']>0);event_extra+=bool(first_event and f['extra'])
        if not c['updated']:skips[str(c['skip'])]+=1;phase[c['phase']]+=1
        for x in a:
            if x['continued']:released.append(x['release']['max_removed_mv'])
            if x['atp_min'] is not None:atp.extend((x['atp_min'],x['atp_max']))
        for x in c['receivers']:
            u=receivers[x['kind']];u['calls']+=1;u['changed']+=x['delta_norm']>1e-10;u['before']+=x['norm_before'];u['after']+=x['norm_after'];u['violations']+=x['norm_after']>x['norm_before']+1e-6
        rows.append(dict(position=f['position'],phase=c['phase'],silent_initial=not first_event,extra=f['extra'],winners=f['winners'],updated=c['updated'],skip=c['skip']))
    native={k:sum(t.get(k,0) for t in r['training']) for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_recovery_extra_windows','spiking_recovered_tokens','spiking_readout_applied_delta_norm_sum','synaptic_mesh_update_norm_sum')}
    if native['spiking_recovery_extra_windows']!=sum(f['extra'] for f in fw):raise ValueError('native recovery counter mismatch')
    return dict(ticks=r['ticks'],tokens=len(fw),native=native,extra=sum(f['extra'] for f in fw),initial_silent=silent_initial,rescued=recovered,eventful_extra=event_extra,updated=sum(c['updated'] for c in cr),skips=dict(skips),skipped_phase=dict(phase),max_removed_mv=max(released,default=0.),atp_range=[min(atp),max(atp)] if atp else None,
      physical_ticks=sum(f['actual_ticks'] for f in fw),apical=sum(sum(c['applied_apical']) for c in cr),basal=sum(sum(c['applied_basal']) for c in cr),budget_violations=sum(x['violations'] for x in receivers.values()),receivers={k:dict(v) for k,v in receivers.items()},positions=rows)

def dist(a,b):
    if a is None or b is None:return None
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);na=np.linalg.norm(a);nb=np.linalg.norm(b)
    return float(np.linalg.norm(a-b)/max(1e-12,na+nb))

def frozen(rr):
    groups=defaultdict(list);chall=[]
    for q in rr['route_records']:
        s=q['wave6'];d=s['diagnostic']
        if not d:continue
        if d[0]=='physiology':groups[tuple(d)].append(s)
        elif d[0]=='observed_prefix':chall.append(s)
    facts=[]
    for k,p in sorted(groups.items()):
        assert len(p)==2 and all(len(s['forward'])==1 for s in p)
        a,b=[s['forward'][0] for s in p];ign=[v for s in p for v in s['ignition']];sm=[v for s in p for v in s['somatic']]
        facts.append(dict(variant=list(k),winners=[a['winners'],b['winners']],roles=[s['role'] for s in p],
           layers={key:dist(a[key],b[key]) for key in ('D_raw','D_drive','D_plateau','formal_l5','mesh','features','read_features')},
           margin_max=max(x['margin_max'] for x in ign),ignited=sum(x['positive_count'] for x in ign),ignition_cells=sum(x['cells'] for x in ign),
           native_saturated=sum(x['native_saturated'] for x in sm),actual_saturated=sum(x['actual_saturated'] for x in sm),somatic_cells=sum(x['cells'] for x in sm)))
    return dict(physiology=facts,prefix_challenge=rr['report'].get('wave6_prefix_challenge',[]))

def analyze(rows):
    ss=defaultdict(list)
    for r in rows:ss[r['seed']].append(r)
    arms=[];completion=[]
    for seed,raw in sorted(ss.items()):
        s=next(r for r in raw if r['stage']=='start');cases={c['id']:c for c in s['cases']};prompts={c['prompt']:c for c in s['cases']}
        for mode in MODES:
            mm={r['stage']:r for r in raw if r.get('mode')==mode}
            if 'train_A' not in mm:continue
            a=dict(seed=seed,mode=mode,training={},stages={},D7={},retention={},restored='arm_restored' in mm and mm['arm_restored']['owner']==s['owner_sha'],start_exact=mm['before_A']['owner_sha']==s['owner_sha'])
            for k in ('train_A','train_B'):
                if k in mm:a['training'][k]=train_stats(mm[k])
            for k in ('after_A','after_B'):
                if k not in mm:continue
                rr=mm[k];g=defaultdict(Counter);output=[]
                for r in rr['report']['rows']:
                    c=cases[r['case_id']];n=score(r,c)
                    for key in ('all',c['family'],c['split'],c['family']+'-'+c['split'],'len'+str(len(c['targets']))):g[key].update(n)
                    if c['id'].startswith('B-held2'):g['extra_scene'].update(n)
                    output.append(dict(case=c['id'],output=r['observed_output'],decisions=r['decision_ids'],finish=r['finish_reason'],correct=r['completed_correct']))
                assert g['all']['complete']==rr['report']['completed_correct'] and g['all']['content']==rr['report']['content_exact']
                a['stages'][k]=dict(counts={key:dict(v) for key,v in g.items()},outputs=output)
                d=defaultdict(Counter)
                for q in rr['route_records']:
                    w=q['wave6'];c=prompts.get(q['prompt'])
                    if w['diagnostic'] is None and c:d[c['split']][w['retained_context']]+=1
                a['D7'][k]={key:dict(v) for key,v in d.items()}
                if mode=='compose' and k=='after_B':a['frozen']=frozen(rr)
            if 'after_B' in a['stages'] and 'after_A' in a['stages']:
                x,y=[{r['case']:r for r in a['stages'][k]['outputs'] if r['case'].startswith('A-')} for k in ('after_A','after_B')]
                for name,L in (('complete',None),('first',1),('two',2)):
                    ok=lambda r,k:r['correct'] if L is None else r['decisions'][:L]==cases[k]['targets'][:L]
                    before={k for k,v in x.items() if ok(v,k)};retained={k for k in before if ok(y[k],k)}
                    a['retention'][name]=dict(before=len(before),retained=len(retained),cases=sorted(retained))
            for i,r in enumerate(raw):
                if r['stage']=='fallback_no_grant' and r.get('mode')==mode:
                    q=raw[i-1];a['no_grant']=q['stage']=='fallback_stock' and q['owner_sha']==r['owner_sha'] and q['report']['rows']==r['report']['rows']
            arms.append(a)
        for r in raw:
            if r['stage']=='complete':completion.append(r)
    ag={}
    for mode in MODES:
        aa=[a for a in arms if a['mode']==mode]
        if not aa:continue
        b=dict(stages={},training=Counter(),retention={},D7=defaultdict(Counter),restored=sum(a['restored'] for a in aa),no_grant=sum(a.get('no_grant',False) for a in aa),start_exact=sum(a['start_exact'] for a in aa))
        for k in ('after_A','after_B'):
            g=defaultdict(Counter)
            for a in aa:
                for key,v in a['stages'].get(k,{}).get('counts',{}).items():g[key].update(v)
            b['stages'][k]={key:dict(v) for key,v in g.items()}
        for a in aa:
            for t in a['training'].values():b['training'].update({k:t[k] for k in ('ticks','tokens','extra','initial_silent','rescued','eventful_extra','updated','physical_ticks','apical','basal','budget_violations')})
            for key,v in a['D7'].get('after_B',{}).items():b['D7'][key].update(v)
        for key in ('complete','first','two'):b['retention'][key]={k:sum(a['retention'].get(key,{}).get(k,0) for a in aa) for k in ('before','retained')}
        ag[mode]=b
    return dict(seeds=sorted(ss),arms=arms,aggregate=ag,completion=completion)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',nargs='+');p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(analyze(load(a.raw)),indent=2,sort_keys=True,allow_nan=False)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
