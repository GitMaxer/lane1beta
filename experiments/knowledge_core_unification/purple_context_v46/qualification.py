"""Verify native paired receipts offline, publish aggregate scalars only."""
import argparse,importlib.util,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('q45',ROOT/'purple_context_v45/qualification.py');q45=importlib.util.module_from_spec(spec);spec.loader.exec_module(q45)
p43=q45.p43;req=q45.require
rspec=importlib.util.spec_from_file_location('p46run',Path(__file__).with_name('run.py'));r46=importlib.util.module_from_spec(rspec);rspec.loader.exec_module(r46)
cap_for=r46.cap_for;son_inputs=r46.son_inputs

def auc(pos,neg):
    if not pos or not neg:return None
    return sum((a>b)+.5*(a==b)for a in pos for b in neg)/(len(pos)*len(neg))

def summary(rows,ledger,variant):
    req(len(rows)==len(ledger),'complete native ledger');groups=defaultdict(list)
    for r,l in zip(rows,ledger):
        req(len(l['pre'])==1 and len(l['windows'])==len(r['ranks']) and r['ranks'],'actual native decoder inventory')
        pre=l['pre'][0];st=(pre['fact'],pre['edge']);cap=20 if variant=='stock' else cap_for(st,variant);drive,conf=son_inputs(st)if variant=='observed_son'else(1.,0.)
        req(pre['drive']==drive and pre['conflict']==conf and pre['stock_uncertainty']==round(max(0.,1.-min(1.,pre['resonance']/.55)),4),'native predecode control and telemetry')
        req(all(w['cap']==cap and w['ticks']==4 for w in l['windows']),'actual bounded native cap')
        req(all(x['full_vocabulary_count']==50257 for x in r['ranks']),'native full-coverage score')
        req(all(x['trace_status']!='unique'for x in r['scoped']if x['stage']=='relation_apical'),'no fact content trace injection')
        req(r['exact'] is not True or (r['actual']['learned_eos'] and r['actual']['eventless_decisions']==0),'strict exact completion')
        req(all(not x['motor_stop'] for x in l['reflections']),'no active SON motor stop')
        req(all(0<=x['drive_after']<=x['drive_before']+0.00005 and 0<=x['dissonance']<=1 and 0<=x['confidence']<=1 and math.isfinite(x['free_energy'])for x in l['reflections']),'bounded actual SON state')
        groups['/'.join(st)].append((r,l))
    def group(xs):
        reflections=[v for _,l in xs for v in l['reflections']];pre=[l['pre'][0]for _,l in xs]
        return dict(n=len(xs),exact=sum(r['exact']is True for r,_ in xs),first_eventful=sum(p43.first(r)for r,_ in xs),nonempty=sum(bool(r['actual']['observed_output'].strip())for r,_ in xs),nonempty_eos=sum(bool(r['actual']['observed_output'].strip())and r['actual']['learned_eos']for r,_ in xs),first_fast=sum(l['windows'][0]['cap']==4 for _,l in xs),zero_stock_uncertainty=sum(p['stock_uncertainty']==0 for p in pre),mean_stock_uncertainty=statistics.mean(p['stock_uncertainty']for p in pre),reflections=len(reflections),mean_dissonance=statistics.mean(r['dissonance']for r in reflections)if reflections else None,mean_drive_before=statistics.mean(r['drive_before']for r in reflections)if reflections else None,mean_drive_after=statistics.mean(r['drive_after']for r in reflections)if reflections else None)
    return dict(total=group(list(zip(rows,ledger))),states={k:group(v)for k,v in sorted(groups.items())})

def verify(f):
    d=json.loads(f.read_text());seed=d['seed'];credit=d['credit'];q=d['panels'];l=d['epistemic_receipts']
    req(d['variant']=='native_fact_access_son_factor' and d['route']=='context' and not d['release'],'fixed arm')
    old=ROOT/(f'purple_context_v45/raw/{seed}_{credit}_authority.json' if seed in (2963,2971) else f'purple_context_v43/raw/{seed}_{credit}_train20.json')
    p=json.loads(old.read_text());p43.matched(d,p);a=p43.wave_records(f);b=p43.wave_records(old)
    req(len(a)==len(b)==6 and all(p43.signature(x)==p43.signature(y)for x,y in zip(a,b)),'exact prior native teacher wave signatures')
    for k in ('A6','negative'):
        req(p43.panel_sig(q[k])==p43.panel_sig(p['panels'][k]),'exact prior stock native panel')
        if seed in (2963,2971):req(p43.panel_sig(q[k+'_observed'])==p43.panel_sig(p['panels'][k+'_fact_gate']),'exact prior P45 observed gate')
        else:req(p43.panel_sig(q[k+'_qualified'])==p43.panel_sig(p['panels'][k+'_rise4']) if k=='A6' else True,'qualified held equals prior fast')
    groups={};pairs={};son={}
    for tag in ('A6','negative'):
        for variant in ('stock','qualified','observed','observed_son'):
            k=tag if variant=='stock'else tag+'_'+variant
            req(len(q[k])==(16 if tag=='A6'else 6),'fixed held and unsupported panels')
            groups[k]=summary(q[k],l[k],variant)
            if variant!='stock':
                req(all(x['pre'][0]['fact']==y['pre'][0]['fact']and x['pre'][0]['edge']==y['pre'][0]['edge']and x['pre'][0]['resonance']==y['pre'][0]['resonance']for x,y in zip(l[tag],l[k])),'same predecode authority/CA3 across policies')
                pairs[k]=p43.paired(q[tag],q[k],True)
                pairs[k]['exact_full_native_receipt_equal']=sum(p43.panel_sig([x])==p43.panel_sig([y])for x,y in zip(q[tag],q[k]))
        pairs[tag+'_qualified_vs_observed']=p43.paired(q[tag+'_qualified'],q[tag+'_observed'],True)
        base=q[tag+'_observed'];alt=q[tag+'_observed_son'];lb=l[tag+'_observed'];la=l[tag+'_observed_son']
        son[tag]=dict(paired=p43.paired(base,alt,True),exact_full_decoder_receipts=sum(p43.panel_sig([x])==p43.panel_sig([y])for x,y in zip(base,alt)),reflection_count_pairs=sum(len(x['reflections'])==len(y['reflections'])for x,y in zip(lb,la)),actual_reflection_delta_count=sum(x['reflections']!=y['reflections']for x,y in zip(lb,la)))
    c=lambda k:[1-v['pre'][0]['stock_uncertainty']for v in l[k]]
    uncertainty=dict(support_auc=auc(c('A6'),c('negative')),held_correct_auc={k:auc([s for s,r in zip(c(k),q[k])if r['exact']is True],[s for s,r in zip(c(k),q[k])if r['exact']is False])for k in ('A6','A6_qualified','A6_observed','A6_observed_son')})
    return dict(seed=seed,credit=credit,physical_ticks=sum(w['actual']['physical_ticks']for w in d['waves'])+sum(z['clock']for rows in q.values()for z in rows),native_free_calls=sum(len(rows)for rows in q.values()),sll_updates=sum(w['actual']['scored']for w in d['waves']),groups=groups,panels={k:p43.aggregate(q[k])for k in groups if k.startswith('A6')},negative={k:p43.neg(q[k])for k in groups if k.startswith('negative')},pairs=pairs,son=son,uncertainty=uncertainty)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();arms=[verify(f)for f in a.files];req({(z['seed'],z['credit'])for z in arms}=={(2963,'dose'),(2971,'dose'),(3011,'stock')},'complete prospective matched cohort');result=dict(status='EXPERIMENTAL_FACT_ACCESS_SON_FACTOR',release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ('physical_ticks','native_free_calls','sll_updates')});a.out.write_text(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');print(result['physical_ticks'],result['native_free_calls'],result['sll_updates']);
    for z in arms:print(z['seed'], {k:(v['total']['exact'],v['total']['first_eventful'],v['total']['nonempty_eos'])for k,v in z['groups'].items()},z['son'],z['uncertainty'])
