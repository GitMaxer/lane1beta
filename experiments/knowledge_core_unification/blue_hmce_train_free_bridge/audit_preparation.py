"""Detached exact native G5b train→free source join. No owner, weights, or causal efficacy."""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np

def arr(x):
    b=base64.b64decode(x['b64'],validate=True)
    assert hashlib.sha256(b).hexdigest()==x['sha256']
    a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']).astype(np.float64)
    assert np.isfinite(a).all()
    return a
def cos(x,y):
    a,b=arr(x).ravel(),arr(y).ravel()
    assert a.shape==b.shape
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a,b)/d,-1,1)) if d else None

def inputs(events):
    out=[]
    for i,r in enumerate(events):
        if r['stage']=='stimulus_vector' and r.get('caller',[None])[0]=='compute_clause_attractor_poles':
            q=events[i+1]
            assert q['stage']=='ca3_cleanup' and q['q']['sha256']==r['vector']['sha256']
            out.append((tuple(r['ids']),q))
    assert out
    return out

def one(events,stage):
    a=[x for x in events if x['stage']==stage]
    assert len(a)==1,(stage,len(a))
    return a[0]

def audit(path):
    hs=hashlib.sha256(); n=0; train={}; credit={}; panels={}; restored=set(); term=None
    with path.open('rb') as f:
        for line in f:
            assert line.endswith(b'\n')
            hs.update(line);n+=1
            r=json.loads(line);st=r['stage']
            if st=='train_query' and r['wave']==2:
                k=(r['arm'],r['key']); assert k not in train; train[k]=r
            elif st=='native_pair_credit' and r['wave']==2:
                k=(r['arm'],r['lesson_id']);assert k not in credit; credit[k]=r['actual']
            elif st=='panel' and r['split']=='train' and r['tag']=='post':
                k=(r['arm'],r['key']);assert k not in panels;panels[k]=r
            elif st=='arm_restored': restored.add(r['arm'])
            elif st=='terminal':term=r
    assert term and term['status']=='COMPLETE' and len(restored)==6
    rows=[]
    for (arm,src),p in panels.items():
        t=train[(arm,src)]
        c=credit[(arm,f"wave2-{t['lesson']}-{src}")][0]
        s=one(p['geometry'],'hmce_begin');assert tuple(s['prompt_ids'])==tuple(t['source_ids']) and s['source']==src
        assert p['expected'][0]==c['target_token_id'] and c['target_position']==0 and c['prefix_ids']==[]
        tpre=one(t['events'],'preparation');fpre=one(p['events'],'preparation')
        fs=one(p['events'],'selected_query')
        assert tpre['q']['sha256']==t['q']['sha256'] and fpre['q']['sha256']==fs['q']['sha256']
        ti,fi=inputs(t['events']),inputs(p['events'])
        common=[(a,b)for u,a in ti for v,b in fi if u==v]
        # Counts must describe observed actual calls, never infer matching from one equal vector.
        assert len(common)<=min(len(ti),len(fi))
        tclean=ti[-1][1];fclean=fi[-1][1]
        tp=[x for x in t['events'] if x['stage']=='physical']; fp=[x for x in p['events'] if x['stage']=='physical' and x['tick']<=fs['tick']]
        assert len(tp)==len(fp)==2
        phys=[]
        for a,b in zip(tp,fp):
            # This is ordinal early-tick matching, not asserted physical phase equivalence. Preserve flags.
            pairs={k:{'exact':a[k]['sha256']==b[k]['sha256'],'cos':cos(a[k],b[k])}for k in ('input','mesh','spikes','router','weights','winner','final')}
            phys.append(dict(train_tick=a['tick'],free_tick=b['tick'],active_exact=a['active']==b['active'],train_position=a['position'],free_position=b['position'],train_prep=a['prep'],free_prep=b['prep'],same_phase_flags=(a['position'],a['prep'])==(b['position'],b['prep']),arrays=pairs))
        rows.append(dict(arm=arm,source=src,source_ids_sha=hashlib.sha256(json.dumps(t['source_ids'],separators=(',',':')).encode()).hexdigest(),
            target=c['target_token_id'],train_scored=c['loss_status']=='scored',train_first=c['predicted_before_update'],free_first=p['actual']['decision_ids'][0],
            free_exact=p['exact'],free_eos=p['actual']['learned_eos'],train_clause_count=len(ti),free_clause_count=len(fi),common_clause_calls=len(common),
            common_clauses=[dict(train_q=a['q']['sha256'],free_q=b['q']['sha256'],cos=cos(a['q'],b['q']),exact_q=a['q']['sha256']==b['q']['sha256'],
            train_row=a['top_index'],free_row=b['top_index'])for a,b in common],last_cleanup_train=tclean['top_index'],last_cleanup_free=fclean['top_index'],
            train_preparation_sha=t['q']['sha256'],free_preparation_sha=fs['q']['sha256'],preparation_cos=cos(t['q'],fs['q']),physical_prep=phys))
    assert len(rows)==96 and all(sum(r['arm']==a for r in rows)==16 for a in restored)
    def summary(rs):
        return dict(n=len(rs),teacher_correct=sum(r['train_scored']and r['train_first']==r['target']for r in rs),
            free_correct_first=sum(r['free_first']==r['target']for r in rs),
            train_correct_free_wrong=sum(r['train_scored']and r['train_first']==r['target']and r['free_first']!=r['target']for r in rs),
            free_exact=sum(r['free_exact']for r in rs),
            train_free_clause_count_same=sum(r['train_clause_count']==r['free_clause_count']for r in rs),
            all_clause_ids_same=sum(r['train_clause_count']==r['free_clause_count']==r['common_clause_calls']for r in rs),
            common_clause_count=sum(r['common_clause_calls']for r in rs),
            common_clause_q_same=sum(x['exact_q']for r in rs for x in r['common_clauses']),
            last_cleanup_row_same=sum(r['last_cleanup_train']==r['last_cleanup_free']for r in rs),
            preparation_exact=sum(r['train_preparation_sha']==r['free_preparation_sha']for r in rs),
            median_preparation_cos=float(np.median([r['preparation_cos']for r in rs])),
            median_sameinput_cos=float(np.median([x['cos']for r in rs for x in r['common_clauses']])),
            actual_preparation_tick_pairs=sum(len(r['physical_prep'])for r in rs),
            physical_active_exact=sum(x['active_exact']for r in rs for x in r['physical_prep']),
            physical_phase_flag_exact=sum(x['same_phase_flags']for r in rs for x in r['physical_prep']),
            physical_exact={k:sum(x['arrays'][k]['exact']for r in rs for x in r['physical_prep'])for k in ('input','mesh','spikes','router','weights','winner','final')},
            physical_median_cos={k:float(np.median(v))if(v:=[x['arrays'][k]['cos']for r in rs for x in r['physical_prep']if x['arrays'][k]['cos']is not None])else None for k in ('input','mesh','spikes','router','weights','winner','final')})
    return dict(scope='detached actual source-joined wave2 teacher preparation vs post same prompt free; sequential nonidentical owner times, not causal',raw_sha256=hs.hexdigest(),raw_bytes=path.stat().st_size,lines=n,arms={a:summary([r for r in rows if r['arm']==a])for a in sorted(restored)},rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    o=audit(a.raw);a.out.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');print(json.dumps(o['arms'],indent=2))
