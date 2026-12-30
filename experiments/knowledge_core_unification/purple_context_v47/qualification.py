"""Validate complete P47 raw native ledgers locally; publish scalar aggregates only."""
import argparse,importlib.util,json,math,statistics
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('q45',ROOT/'purple_context_v45/qualification.py');q45=importlib.util.module_from_spec(spec);spec.loader.exec_module(q45)
p43=q45.p43;req=q45.require
VARIANTS=('observed','repeat','context_scout','sham_scout')
ANGLE=.65

def verify_panel(rows,ledger,variant):
    req(len(rows)==len(ledger),'full native scout ledger');out=defaultdict(list);err=[]
    for r,l in zip(rows,ledger):
        req(len(l['pre'])==1 and len(l['windows'])==len(r['ranks']) and r['ranks'],'native scout/decoder receipt join')
        p=l['pre'][0];st=(p['fact'],p['edge']);scout=variant!='observed' and st[0]=='QUALIFIED' and st[1]in('OBSERVED','UNKNOWN');cap=4 if st==('QUALIFIED','OBSERVED')else 20
        req(p['scout']==scout and p['ticks']==(4 if scout else 2) and len(p['inputs'])==p['ticks'] and all(i['ticks']==1 for i in p['inputs']),'exact bounded native scout clock')
        inp=p['inputs'];req(inp[0]['same_anchor'] and abs(inp[0]['cosine']-1)<2e-6,'first unchanged anchor')
        if scout:
            req(inp[2]['same_anchor'],'actual second anchor reactivation')
            v=1. if variant=='repeat'else math.cos(ANGLE);err.append(abs(inp[1]['cosine']-v));req(err[-1]<2e-6 and inp[1]['same_anchor']==(variant=='repeat'),'actual matched scout geometry')
            req(all(abs(i['norm']-inp[0]['norm'])<2e-6*max(1.,inp[0]['norm'])for i in inp[:3]),'matched native norm')
        req(all(w['cap']==cap and w['ticks']==4 for w in l['windows']) and r['clock']==p['ticks']+4*len(l['windows']),'whole-call native tick budget')
        req(all(v['full_vocabulary_count']==50257 for v in r['ranks']),'full native vocabulary')
        req(all(v['trace_status']!='unique'for v in r['scoped']if v['stage']=='relation_apical'),'withheld fact content')
        req(r['exact']is not True or (r['actual']['learned_eos'] and r['actual']['eventless_decisions']==0),'strict exact acquisition')
        out['/'.join(st)].append((r,l))
    def group(xs):
        first=[r['ranks'][0]for r,_ in xs if p43.first(r) and r['ranks'][0]['target'] is not None]
        return dict(eventful_target_rank_median=statistics.median(v['rank']for v in first)if first else None,eventful_target_rank_one=sum(v['rank']==1 for v in first),eventful_target_margin_mean=statistics.mean(v['margin']for v in first)if first else None,n=len(xs),exact=sum(r['exact']is True for r,_ in xs),first_eventful=sum(p43.first(r)for r,_ in xs),nonempty=sum(bool(r['actual']['observed_output'].strip())for r,_ in xs),nonempty_eos=sum(bool(r['actual']['observed_output'].strip())and r['actual']['learned_eos']for r,_ in xs),first_fast=sum(l['windows'][0]['cap']==4 for _,l in xs),scout_calls=sum(l['pre'][0]['scout']for _,l in xs),scout_extra_ticks=sum(l['pre'][0]['ticks']-2 for _,l in xs),ticks=sum(r['clock']for r,_ in xs))
    return dict(total=group(list(zip(rows,ledger))),states={k:group(v)for k,v in sorted(out.items())},max_actual_cosine_error=max(err,default=0.))

def verify(f):
    d=json.loads(f.read_text());seed=d['seed'];credit=d['credit'];q=d['panels'];l=d['scout_receipts'];old=ROOT/f'purple_context_v46/raw/{seed}_{credit}.json';p=json.loads(old.read_text())
    req(d['variant']=='native_source_context_scout' and d['route']=='context' and not d['release'],'fixed experimental arm')
    p43.matched(d,p);a=p43.wave_records(f);b=p43.wave_records(old);req(len(a)==len(b)==6 and all(p43.signature(x)==p43.signature(y)for x,y in zip(a,b)),'actual previous six wave receipts exact')
    groups={};pairs={};negative={};geometry={};pinned={}
    for tag in ('A6','negative'):
        req(p43.panel_sig(q[tag])==p43.panel_sig(p['panels'][tag]),'exact P46 stock control')
        req(p43.panel_sig(q[tag+'_observed'])==p43.panel_sig(p['panels'][tag+'_observed']),'exact P46 observed timing')
        pinned[tag+'_observed']=len(q[tag+'_observed'])
        for variant in VARIANTS:
            k=tag+'_'+variant;req(len(q[k])==(16 if tag=='A6'else 6),'complete fixed panel');groups[k]=verify_panel(q[k],l[k],variant)
            if variant!='observed':
                orig=tag+'_observed';req(all((x['pre'][0]['fact'],x['pre'][0]['edge'])==(y['pre'][0]['fact'],y['pre'][0]['edge'])for x,y in zip(l[k],l[orig])),'same independent source and edge state')
                pairs[k]=p43.paired(q[orig],q[k],True);pairs[k]['exact_full_native_receipt_equal']=sum(p43.panel_sig([x])==p43.panel_sig([y])for x,y in zip(q[orig],q[k]))
            if tag=='negative':negative[k]=p43.neg(q[k])
            else:geometry[k]=p43.aggregate(q[k])
        for control in ('repeat','sham_scout'):
            ka=tag+'_'+control;kb=tag+'_context_scout'
            pairs[ka+'_vs_true']=p43.paired(q[ka],q[kb],True)
            first=[(u['ranks'][0],v['ranks'][0])for u,v in zip(q[ka],q[kb])if p43.first(u)and p43.first(v)]
            t=[(u,v)for u,v in first if u['target'] is not None and v['target'] is not None]
            pairs[ka+'_vs_true']['first_eventful_geometry']=dict(n=len(first),score_changed=sum(u['score_f32_sha256']!=v['score_f32_sha256']for u,v in first),feature_changed=sum(u['feature_sha256']!=v['feature_sha256']for u,v in first),target_rank_changed=sum(u['rank']!=v['rank']for u,v in t),target_rank_improved=sum(v['rank']<u['rank']for u,v in t),target_rank_worsened=sum(v['rank']>u['rank']for u,v in t),mean_target_margin_delta=statistics.mean(v['margin']-u['margin']for u,v in t)if t else None,mean_abs_target_margin_delta=statistics.mean(abs(v['margin']-u['margin'])for u,v in t)if t else None)
            req(all(x['pre'][0]['ticks']==y['pre'][0]['ticks']for x,y in zip(l[ka],l[kb])),'equal prep physical budget vs true')
    return dict(seed=seed,credit=credit,physical_ticks=sum(w['actual']['physical_ticks']for w in d['waves'])+sum(z['clock']for rows in q.values()for z in rows),native_free_calls=sum(len(rows)for rows in q.values()),sll_updates=sum(w['actual']['scored']for w in d['waves']),groups=groups,panels=geometry,negative=negative,pairs=pairs,exact_p46_control_calls=pinned)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();arms=[verify(f)for f in a.files];req({(z['seed'],z['credit'])for z in arms}=={(2963,'dose'),(2971,'dose'),(3011,'stock')},'complete matched prospective cohort');result=dict(status='EXPERIMENTAL_NATIVE_SOURCE_CONTEXT_SCOUT',release=False,arms=arms,**{k:sum(z[k]for z in arms)for k in ('physical_ticks','native_free_calls','sll_updates')});a.out.write_text(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');print(result['physical_ticks'],result['native_free_calls'],result['sll_updates']);
    for z in arms:print(z['seed'],{k:(v['total']['exact'],v['total']['first_eventful'],v['total']['nonempty_eos'],v['total']['ticks'])for k,v in z['groups'].items()})
