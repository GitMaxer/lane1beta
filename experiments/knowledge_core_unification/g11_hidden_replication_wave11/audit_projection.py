"""Recompute historical audit projections, not authenticate raw or grant release."""
import json,sys,collections,statistics,math
from pathlib import Path
ARMS={'stock','key_only','source_cue','common_cue_sham'}
HELD={'pair_only','grammar_only','both'}
SHARED={'actual_ca3_q','ca3_sdr','cleanup_pole','first_presented','raw_query','selected_q'}
DIFFERENT={'first_read','first_score'}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def boolean(x):
    require(type(x) is bool,'typed boolean');return x
def hidden(x):
    require(set(x['arms'])==ARMS and x['structural'] is True and all(v is True for v in x['restore'].values()),'arm/restoration gate')
    result={}
    for arm,groups in x['arms'].items():
        require(set(groups)==HELD|{'train'},'strata')
        counts={}
        for tag,g in groups.items():
            require(g['n']==8 and len(g['records'])==8 and len(g['pairs'])==4,'fixed source inventory')
            rows={}
            for key,first,exact,acq in g['records']:
                require(key not in rows and all(type(v)is bool for v in (first,exact,acq)) and (not acq or exact) and (not exact or first),'case identity/booleans')
                rows[key]=acq
            require(g['baseline_wrong']==g['eventful']==g['learned_eos']==8,'actual baseline/post availability')
            used=set();pairs=0
            for r in g['pairs']:
                a,b=r['keys']
                require(a!=b and a in rows and b in rows and not ({a,b}&used),'exact pair partition')
                used|={a,b};v=rows[a] and rows[b]
                require(boolean(r['acquired'])==v,'pair acquisition disagreement')
                pairs+=v
            require(used==set(rows),'full pair inventory')
            counts[tag]={'acquired':sum(rows.values()),'pairs':pairs,'ticks':sum(sum(r['ticks']) for r in g['pairs']),'mesh_near':g['mesh_near']}
        result[arm]={'strata':counts,'held':sum(counts[t]['acquired'] for t in HELD),'held_pairs':sum(counts[t]['pairs'] for t in HELD),'total':sum(v['acquired']for v in counts.values()),'unknown_content':sum(boolean(v['emits_content'])for v in x['unknown'][arm]),'unknown_foreign':sum(boolean(v['source']) or boolean(v['cue'])for v in x['unknown'][arm])}
    s=result['source_cue']; ctr=[result[a]for a in ARMS-{'source_cue'}]
    strict=s['held']>max(r['held']for r in ctr) and s['held_pairs']>max(r['held_pairs']for r in ctr) and all(s['strata'][t]['pairs']>=1 and s['strata'][t]['acquired']>=max(r['strata'][t]['acquired']for r in ctr)for t in HELD)
    require(strict==boolean(x['strict']),'strict acquisition gate disagreement')
    return {'strict':strict,'arms':result,'totals':x['totals']}
def cold(x):
    require(x['initial_equal'] is True and x['source_equal'] is True and set(x['arms'])==ARMS,'matched pristine source/W')
    out=collections.Counter()
    by_arm={}
    for arm,rows in x['arms'].items():
        require(len(rows)==32 and len({r['key']for r in rows})==32,'pristine source inventory')
        c=collections.Counter()
        for r in rows:
            require(set(r['same_hash'])==SHARED|DIFFERENT,'complete stage inventory')
            for k,v in r['same_hash'].items():c[k]+=boolean(v)
            c['winner_equal']+=boolean(r['winner_equal'])
            a,b=r['frames']
            for side,fs,width in [('base',a,256),('scale',b,512)]:
                require([f[0]for f in fs]==list(range(fs[0][0],fs[0][0]+len(fs))),'physical clock continuity')
                for t,prep,p,active,h,n,sp,shape in fs:
                    require(n==4*width and shape==[1,width] and 0<=sp<=n and len(active)==len(set(active)) and all(type(z)is int and 0<=z<4 for z in active),'geometry/spike exposure')
                    c[side+'_all_frames']+=1
                    if prep:c[side+'_prep_spikes']+=sp
                    elif p==0:c[side+'_first_spikes']+=sp;c[side+'_first_cell_ticks']+=n;c[side+'_first_frames']+=1
            require(sum(not f[1] and f[2]==0 for f in a)==sum(not f[1] and f[2]==0 for f in b),'first-position matched frame count')
            for f,g in zip(a,b):
                require(f[:3]==g[:3],'phase/clock alignment')
                c['aligned']+=1;c['input_equal']+=f[4]==g[4];c['active_equal']+=f[3]==g[3]
        c['cases']=len(rows);out.update(c);by_arm[arm]=dict(c)
    require(all(v==out['cases'] for k,v in out.items()if k in SHARED) and all(out[k]==0 for k in DIFFERENT),'cold divergence stage evidence')
    updates=x['first_updates'];require(set(updates)==ARMS,'first writer inventory')
    require(all(v['Wbefore'] is True and v['Wafter'] is False and v['direction'] is False for v in updates.values()),'first update stage disagreement')
    return {'total':dict(out),'by_arm':by_arm,'preteacher_divergence':True,'mechanism_identified':False,'release_permitted':False}
def phase(x):
    out={}
    for arm,v in x['arms'].items():
        ts={}
        for tag in ('final-A','final-B'):
            r=[q for q in v['case_results']if q['tag']==tag]
            require(len(r)==24 and len({q['key']for q in r})==24,'phase case inventory')
            ts[tag]={'exact':sum(boolean(q['exact'])for q in r),'eventful':sum(boolean(q['eventful'])for q in r),'eos':sum(boolean(q['learned_eos'])for q in r),'immediate_eos':sum(boolean(q['immediate'])for q in r),'ticks':sum(q['ticks']for q in r)}
        out[arm]={'panels':ts,'dose':v['total'],'event_counts':v['event_counts']}
    require(len(out)==3,'three actual capped controls')
    return out
def report(x):
    return {'hidden':{k:hidden(v)for k,v in x['hidden'].items()},'cold':cold(x['cold']),'phase':phase(x['phase']),'scope':'derived_from_published_summary_not_raw_replay','release_permitted':False}
if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text());print(json.dumps(report(data),sort_keys=True,allow_nan=False))
