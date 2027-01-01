"""Recompute compact report from lossless experiment receipts."""
import argparse,json,lzma,statistics
from pathlib import Path
from collections import Counter
import numpy as np
def load(path):return json.loads(lzma.decompress(path.read_bytes())) if path.suffix=='.xz' else json.loads(path.read_text())
def aggregate_geometry(bench,fast):
    out={}
    for regime in ('conditional','additive'):
        def scores(rows,mode,key):
            res=[]
            for x in rows:
                if x['provenance']['regime']!=regime:continue
                g=x['arms'][mode]
                r=g['widths']['512']['results'][key] if 'widths'in g else g['512'][key]
                res.append(r)
            return res
        out[regime]={}
        for m in ['embedded','external','factorized']:
            a=scores(bench,m,'3/adaptive')+scores(fast,m if m!='factorized' else 'factorized_qr','3/adaptive')
            out[regime][m]={k:sum(x[key]['correct']for x in a)for k,key in (('A','phaseA'),('old_afterB','afterB_old'),('new_afterB','afterB_new'))}
            out[regime][m].update(A_n=sum(x['phaseA']['n']for x in a),B_n=sum(x['afterB_new']['n']for x in a),retained=sum(x['retained']for x in a),prior_correct=sum(x['prior_correct']for x in a))
        for m in ['factorized_qr','factorized_walsh']:
            out[regime][m+'_fast']={}
            for key in ('8/adaptive','8/uniform','3/adaptive','3/uniform','3/permuted','1/adaptive'):
                a=scores(fast,m,key)
                out[regime][m+'_fast'][key]=dict(A=sum(x['phaseA']['correct']for x in a),A_n=sum(x['phaseA']['n']for x in a),old_afterB=sum(x['afterB_old']['correct']for x in a),new_afterB=sum(x['afterB_new']['correct']for x in a),B_n=sum(x['afterB_new']['n']for x in a),retained=sum(x['retained']for x in a),prior_correct=sum(x['prior_correct']for x in a),exact_rows=sum(x['exact_rows']for x in a),max_delta=max(x['delta']for x in a),slow_us=statistics.median(x['slow_us']for x in a),fast_us=statistics.median(x['fast_us']for x in a))
    return out
def aggregate_native(native):
    out={'seeds':{},'totals':{},'ticks':0}
    for d in native:
        s=d['seed'];out['seeds'].setdefault(str(s),{})
        for m,a in d['arms'].items():
            if a['status']!='complete':continue
            u={}
            for stage in ('A','B'):
                r=a['stages'][stage];p=r['evaluation']
                yes=Counter(x['family_id']for x in p['rows']if x['completed_correct']);n=Counter(x['family_id']for x in p['rows'])
                u[stage]=dict(correct=p['completed_correct'],n=p['case_count'],families={k:[yes[k],v]for k,v in n.items()},eos=p['learned_eos'],content=p['content_exact'],immediate_eos=p['immediate_eos'],ticks=r['train_ticks']+p['physical_ticks'],train_ticks=r['train_ticks'],eval_ticks=p['physical_ticks'],eval_timed_ticks=r['eval_timed_ticks'],eval_physical_ms=r['eval_physical_ms'],eval_reader_us=r['eval_reader_us'],train_unique=r['train_unique'],eval_unique=len(set(z['prompt']for z in r['eval_transport'])),vocab=p['registered_vocab_count'])
                out['ticks']+=u[stage]['ticks']
            old={x['case_id']for x in a['stages']['A']['evaluation']['rows']if x['completed_correct']};after={x['case_id']for x in a['stages']['B']['evaluation']['rows']if x['completed_correct']}
            u.update(retained=len(old&after),prior_correct=len(old))
            out['seeds'][str(s)][m]=u
            t=out['totals'].setdefault(m,{'A':Counter(),'B':Counter(),'retained':0,'prior_correct':0,'families':{'A':{},'B':{}}})
            for stage in ('A','B'):
                for k in ('correct','n','eos','content','immediate_eos','ticks','train_ticks','eval_ticks'):t[stage][k]+=u[stage][k]
                for k,p in u[stage]['families'].items():
                    z=t['families'][stage].setdefault(k,[0,0]);z[0]+=p[0];z[1]+=p[1]
            t['retained']+=u['retained'];t['prior_correct']+=u['prior_correct']
    return out
def aggregate_speed(r):
    out={}
    for m in r[0]['results']:
        rec=[v for s in r for rep in s['results'][m] for v in rep]
        a=[v for s in r for rep in s['results'][m] for v in rep[8:]]
        out[m]=dict(total_ticks=len(rec),timed_ticks=len(a),frame_reader_us=float(np.median([z['read_ns']for z in a])/1e3),physical_ms=float(np.median([z['physical_ns']for z in a])/1e6),total_ms=float(np.median([z['total_ns']for z in a])/1e6),mean_atp=float(np.mean([z['atp']for z in a])))
    return out
def aggregate_stress(r):
    out={}
    for m in r[0]['arms']:
        a=[s['arms'][m]for s in r];out[m]={}
        for k in a[0]['scores']:
            out[m][k]={key:sum(x['scores'][k][key]for x in a)for key in ('correct','n','all_three','ties')}
        out[m]['substitution']={key:sum(x['substitution'][key]or 0 for x in a)for key in ('n','cos99','exact','protected_slots')}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    def series(prefix):
        z=[]
        for f in sorted(a.dir.glob(prefix+'*.json.xz')):
            x=load(f);z.extend(x if isinstance(x,list)else [x])
        return z
    out=dict(geometry=aggregate_geometry(series('benchmark_'),series('fast_')),native=aggregate_native(series('native_')),speed=aggregate_speed(series('speed_')),stress=aggregate_stress(series('stress_')))
    out['chem_native']=aggregate_native(series('chem_'))
    out['adaptive_speed']=aggregate_speed(series('adaptive_speed_'))
    latest=series('latest_speed_')
    ref=series('speed_')
    if latest:
        old=next(x for x in ref if x['seed']==latest[0]['seed']);new=latest[0]
        n=0;good=0
        for arm,reps in old['results'].items():
            for i,rec in enumerate(reps):
                for j,v in enumerate(rec):
                    w=new['results'][arm][i][j];n+=1
                    good+=int(all(v[k]==w[k]for k in ('key','raw','presented','spikes','atp','ado','tick')))
        out['latest_parity']=dict(rows=n,identical=good,same_initial=old['initial']==new['initial'],restored=new['restored'])
    out['physical_ticks']=out['native']['ticks']+out['chem_native']['ticks']+sum(x['total_ticks']for x in out['speed'].values())+out.get('latest_parity',{}).get('rows',0)+sum(x['total_ticks']for x in out['adaptive_speed'].values())
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
