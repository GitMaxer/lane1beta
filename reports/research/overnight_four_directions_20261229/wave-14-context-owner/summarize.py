"""Summarize only actual archived successful runs. All metrics distinguish diagnostic and live."""
import argparse,collections,json,statistics,hashlib
from pathlib import Path
C=collections.Counter
def primary(r):return next((x for x in r['calls'] if x['top_k']==5),None)
def names(c,k):return c['native']['top_episode_ids'] if k=='native' else [v[1] for v in c['ranks'][k]]
def retained(r):return set(y for e in r['events'] if e['phase']=='source' and e['retained'] for y in e['retained'][1])
def direct(r):return set(y for x in r['calls'] if x['top_k']==5 for y in x['chosen']['top_episode_ids'])
def evidence(r):return [e for e in r.get('evidence',[]) if e.get('phase')!='warm']
def voteowners(r):
    return set(i for e in evidence(r) for ids in e['diagnostics'].get('vote_owner_episode_ids',{}).values() for i in ids)
def actual_target_ids(w):
    k=[int(v) for v in w['fingerprint'][0].split(':')];return k[k.index(-1)+1:]
def armstat(rows,owner):
    known=[r for r in rows if r['target'] is not None];neg=[r for r in rows if r['target'] is None]
    d=dict(queries=len(rows),known=len(known),negative=len(neg),primary_calls=sum(sum(c['top_k']==5 for c in r['calls']) for r in rows),
           no_primary=sum(primary(r) is None for r in rows),actual_ticks=sum(r['ticks'] for r in rows),
           known_direct=sum(r['target'] in direct(r) for r in known),known_retained=sum(r['target'] in retained(r) for r in known),
           wrong_direct=sum(bool(direct(r)-{r['target']}) for r in known),negative_direct=sum(bool(direct(r)) for r in neg),negative_retained=sum(bool(retained(r)) for r in neg),
           negative_concept=sum(any(e['concepts'] for e in r['events'] if e['phase']=='source') for r in neg),
           decoder_present=sum(bool(r['decoder']) for r in rows),negative_decoder=sum(bool(r['decoder']) for r in neg),
           decoder_first_target=sum(bool(r['decoder']) and r['decoder'][0]==actual_target_ids(owner[r['target']])[0] for r in known),
           decoder_target_tokens=sorted(set(actual_target_ids(owner[r['target']])[0] for r in known)),
           evidence_available=sum(bool(evidence(r)) for r in rows),positive_known=sum(bool(voteowners(r)) for r in known),
           positive_target=sum(r['target'] in voteowners(r) for r in known),positive_wrong=sum(bool(voteowners(r)-{r['target']}) for r in known),
           positive_negative=sum(bool(voteowners(r)) for r in neg),
           selected_token_target_vote=sum(bool(r['decoder']) and any(r['target'] in e['diagnostics'].get('vote_owner_episode_ids',{}).get(str(r['decoder'][0]),[]) for e in evidence(r)) for r in known),
           evidence_status=dict(C(e['status'] for r in rows for e in evidence(r))),negative_reason=dict(C(primary(r)['admissions'].get(r['arm'],primary(r)['admissions']['fixed'])[1] for r in neg if primary(r))),
           rank={})
    for k in ('native','source','late','fixed','chem','pre','post'):
        rr=[(r,names(primary(r),k)) for r in known if primary(r)]
        d['rank'][k]=dict(top1=sum(bool(ids) and ids[0]==r['target'] for r,ids in rr),top5=sum(r['target'] in ids for r,ids in rr))
    return d
def summarize(run):
    owner={x['eid']:x for x in run['owners']};rows=run['queries'];a={}
    for arm in ('stock','fixed','chem'):
        rr=[r for r in rows if r['arm']==arm];a[arm]=armstat(rr,owner)
        a[arm]['by_state']={s:armstat([r for r in rr if r['state']==s],owner) for s in ('natural','low','high')}
    groups=[rows[i:i+3] for i in range(0,len(rows),3)];assert all([r['arm'] for r in g]==['stock','fixed','chem'] for g in groups)
    unchanged={}
    for j in (1,2):
        unchanged[groups[0][j]['arm']]=dict(source_physical=0,total_pairs=len(groups),decoder_changed=0,source_recall_changed=0,evidence_changed=0)
        z=unchanged[groups[0][j]['arm']]
        for g in groups:
            l,r=g[0],g[j];lp=[e for e in l['events'] if e['phase']=='source'];rp=[e for e in r['events'] if e['phase']=='source']
            assert len(lp)==len(rp)==2
            z['source_physical']+=sum(all(x[k]==y[k] for k in ('input','ec','dg','ca3','context','chem')) for x,y in zip(lp,rp))
            z['decoder_changed']+=l['decoder']!=r['decoder'];z['source_recall_changed']+=direct(l)!=direct(r)
            z['evidence_changed']+=voteowners(l)!=voteowners(r)
    stock=[r for r in rows if r['arm']=='stock'];compare={}
    for s in ('natural','low','high'):
        rr=[primary(r) for r in stock if r['state']==s and primary(r)]
        compare[s]=dict(n=len(rr),weight_min=min(x['m'] for x in rr),weight_max=max(x['m'] for x in rr),
                        ach_min=min(x['bundle']['ach'] for x in rr),ach_max=max(x['bundle']['ach'] for x in rr),
                        order_changed=sum(names(x,'fixed')!=names(x,'chem') for x in rr),top1_changed=sum(names(x,'fixed')[:1]!=names(x,'chem')[:1] for x in rr))
    low_high=C()
    states=collections.defaultdict(dict)
    for r in stock:
        if r['variant']=='exact':states[r['target']][r['state']]=r
    for z in states.values():
        lo,hi=z['low'],z['high'];c=primary(lo);d=primary(hi);assert c and d
        low_high['pairs']+=1
        low_high['native_order_changed']+=names(c,'native')!=names(d,'native')
        low_high['native_scores_changed']+=c['native']['top_scores']!=d['native']['top_scores']
        low_high['chem_order_changed']+=names(c,'chem')!=names(d,'chem')
        low_high['decoder_changed']+=lo['decoder']!=hi['decoder']
        ef=[e for e in lo['events'] if e['phase']=='source'];eg=[e for e in hi['events'] if e['phase']=='source']
        for x,y in zip(ef,eg):
            low_high['physical_pairs']+=1
            for k in ('input','ec','dg','ca3','context'):low_high[k+'_same']+=x[k]==y[k]
    # Actual source and ordered context codes: distinct among native admitted owners
    pairs={}
    for w in owner.values():pairs.setdefault(w['source'],[]).append(w)
    contrast=[]
    for src,ww in pairs.items():
        if len(ww)>1:
            for i,l in enumerate(ww):
                for r in ww[i+1:]:
                    contrast.append(dict(same_source_code=l['source_code']==r['source_code'],different_history_codes=l['history_codes']!=r['history_codes'],
                        different_native_ca3=l['native_address']['ca3']!=r['native_address']['ca3'],different_native_context=l['native_address']['context']!=r['native_address']['context']))
    return dict(seed=run['seed'],event_mode=run.get('event_mode',False),physical_ticks=run['physical_ticks'],training_ticks=run['training_ticks'],sll=run['sll'],owners=len(owner),
                public_calls=run.get('public_calls',len(rows)),groups=len(groups),arms=a,matched=unchanged,chemistry=compare,low_high=dict(low_high),
                address_contrasts={k:sum(r[k] for r in contrast) for k in contrast[0]}|{'n':len(contrast)})
def excerpt(run):
    owner={x['eid']:x for x in run['owners']};rows=run['queries'];g=[rows[i:i+3] for i in range(0,len(rows),3)]
    def select(group):
        a=[]
        for r in group:
            p=primary(r);e=[x for x in r['events'] if x['phase']=='source']
            a.append(dict(arm=r['arm'],primary=p,physical=e,evidence=evidence(r),decoder=r['decoder']))
        t=group[0];return dict(seed=run['seed'],source=t['source'],history=t['history'],variant=t['variant'],state=t['state'],target=t['target'],source_observed=t['obs'],arms=a)
    g1=[x for x in g if x[0]['target'] is not None and primary(x[0]) and x[0]['target'] not in names(primary(x[0]),'source') and x[0]['target'] in direct(x[1])]
    g2=[x for x in g if x[0]['target'] is None and direct(x[0]) and not direct(x[1])]
    g3=[x for x in g if x[0]['target'] is not None and evidence(x[1]) and not voteowners(x[1]) and x[0]['target'] in direct(x[1])]
    chosen=[*(g1[:1]),*(g2[:1]),*(g3[:1])]
    return [select(x) for x in chosen]
def same_replay(a,b):
    # Instrumented replay must not affect original experiment decisions.
    def strip(d):
        d=json.loads(json.dumps(d));[r.pop('evidence',None) for r in d['queries']];return d
    return strip(a)==strip(b)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);a=p.parse_args();d=a.dir
    runs=[json.loads((d/f'context_{i}.json').read_text())['result'] for i in (164,165,166)]+[json.loads((d/f'event_{i}.json').read_text())['result'] for i in (168,169)]
    replay=json.loads((d/'replay/context_164.json').read_text())['result']
    life=json.loads((d/'lifecycle.json').read_text())['result'];batch=json.loads((d/'batch.json').read_text())['result']
    occ=json.loads((d/'occurrences.json').read_text())['runs'];ol=json.loads((d/'occurrence_live.json').read_text())['result']
    bpe=json.loads((d/'public_bpe.json').read_text())
    occ_live={k:v for k,v in ol.items() if k not in ('data','queries')}
    occ_live['queries']=[dict(stage=r['stage'],arm=r['arm'],target=r['target'],source=r['source'],history=[v['text'] for v in r['history']],gap=r['gap'],
                              chosen=list(direct(r)),positive_owner=list(voteowners(r)),decoder=r['decoder'],reason=primary(r)['reason']) for r in ol['queries']]
    rec=[summarize(r) for r in runs];rs=summarize(replay);same=same_replay(runs[0],replay)
    out=dict(runs=rec,replay=rs,replay_exact=same,occurrence_lifecycle=[{k:v for k,v in x.items() if k!='data'} for x in occ],occurrence_live=occ_live,public_bpe={k:v for k,v in bpe.items() if k!='rows'},lifecycle={k:v for k,v in life.items() if k!='data'},batch={k:v for k,v in batch.items() if k!='data'},
             total=dict(physical_ticks=sum(x['physical_ticks'] for x in rec+[rs,life,batch,ol]+occ),training_ticks=sum(x['training_ticks'] for x in rec+[rs,ol])+life['physical_ticks']+batch['physical_ticks']+sum(x['physical_ticks'] for x in occ),
                        sll=sum(x['sll'] for x in rec+[rs,life,batch,ol]+occ),owners=sum(x['owners'] for x in rec+[rs,life,batch,ol]+occ),public_calls=sum(x['public_calls'] for x in rec+[rs,ol])))
    (d/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    ex=[v for r in (runs[2],runs[3],runs[4]) for v in excerpt(r)]
    (d/'evidence_excerpt.json').write_text(json.dumps(ex,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
