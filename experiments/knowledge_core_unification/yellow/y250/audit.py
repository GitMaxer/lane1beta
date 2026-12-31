"""Independent audit of Y250 published JSON, no native or decoder execution."""
import argparse,json
from pathlib import Path
import numpy as np
SEEDS=(21223,21227,21233)
ARMS=('stock','bound75','sham1','sham2')
FEATURES=('input','mesh','l5','spikes')
LAMBDAS=(.001,.01,.1,1.,10.)
def verify(payload):
    if payload['assets']!={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}:raise ValueError('assets')
    r=payload['result'];assert r['seed'] in SEEDS and r['physical_ticks']==1544 and r['rollback_exact'] and r['width_parity'] and r['revoked_exact_stock'] and r['no_native_training']
    rows=r['rows'];assert len(rows)==48
    source_sets=[{x['source'] for x in rows if x['split']==i} for i in range(3)]
    cue_sets=[{x['cue'] for x in rows if x['split']==i} for i in range(3)]
    witnesses=[{json.dumps(pin,sort_keys=True) for x in rows if x['split']==i for pin in x['witnesses']} for i in range(3)]
    assert list(map(len,source_sets))==[12,6,6] and list(map(len,cue_sets))==[2,2,2]
    for sets in (source_sets,cue_sets,witnesses):
        assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    for x in rows:
        t=np.array(x['target']).reshape(8,4)
        assert np.count_nonzero(t[:,0])==4 and np.allclose(t[:,1:].sum(1),t[:,0],atol=1e-10)
        assert len({json.dumps(pin,sort_keys=True) for pin in x['witnesses']})>=2 and all(type(i) is int and 0<=i<=50256 for i in x['ids'])
    assert set(r['arms'])==set(ARMS)
    # Identical stock cues from identical state must give the same physical hashes.
    stock=r['arms']['stock']['event_hashes']
    for cue in set(x['cue'] for x in rows):assert len({h for h,x in zip(stock,rows,strict=True) if x['cue']==cue})==1
    held=np.stack([x['target'] for x in rows if x['split']==2]).reshape(-1,8,4)
    present=held[:,:,0]>0
    table={}
    for arm,a in r['arms'].items():
        assert len(a['event_hashes'])==48 and all(len(h)==64 for h in a['event_hashes'])
        assert set(a['features'])==set(FEATURES);table[arm]={}
        for feature,v in a['features'].items():
            assert v['lambda_chosen'] in LAMBDAS and np.isfinite(v['cal_mse']) and len(v['feature_sha'])==64
            pred=np.array(v['held_predictions']).reshape(held.shape);assert np.isfinite(pred).all()
            mask=pred[:,:,0]>=.5;sens=float(np.mean(mask[present]));spec=float(np.mean(~mask[~present]))
            local=dict(mse=float(np.mean((pred-held)**2)),mask_balanced_accuracy=(sens+spec)/2,
                       presence_recall=sens,absence_recall=spec,
                       known_probability_mse=float(np.mean((pred[:,:,1:][present]-held[:,:,1:][present])**2)))
            for key,score in local.items():assert abs(score-v['held'][key])<1e-14
            table[arm][feature]=local
    # Positive qualification requires same feature family beating *both* shams and own input.
    winners=[]
    for f in ('mesh','l5','spikes'):
        x=table['bound75'][f]['mse'];controls=[table[k][f]['mse'] for k in ('sham1','sham2')]+[table['bound75']['input']['mse']]
        if x<min(controls):winners.append(f)
    return dict(seed=r['seed'],physical_ticks=r['physical_ticks'],held_sources=6,held_queries=12,
                combinations=len(ARMS)*len(FEATURES),winners=winners,table=table)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    rows=[verify(json.loads(x.read_text())) for x in a.paths]
    assert len({r['seed'] for r in rows})==len(rows)
    out=dict(checked_seeds=[r['seed'] for r in rows],rows=rows,
             winners_on_all=sorted(set.intersection(*(set(r['winners']) for r in rows))) if len(rows)==3 else None)
    if a.out:a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
