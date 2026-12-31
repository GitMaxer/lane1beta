"""Independent output audit of preregistered aligned physical readout; no native execution."""
import argparse,json
from pathlib import Path
import numpy as np
SEEDS=(21371,21373,21379)
ARMS=('stock','fixed35','aligned35','reverse35','sham35')
FEATURES=('input','mesh','l5','spikes')
LAMBDAS=(.001,.01,.1,1.,10.)
def verify(payload):
    if payload['assets']!={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}:raise ValueError('assets')
    r=payload['result'];dim=r['complement'];assert r['seed'] in SEEDS and r['cue_rank']+dim==64 and 8<=dim<=63
    assert r['calibration_ticks']==16*dim and r['physical_ticks']==16*dim+1928 and r['rollback_exact'] and r['width_parity'] and r['revoked_exact_stock'] and r['no_native_training']
    c=r['calibration'];obj=c['objective'];assert len(c['event_hashes'])==dim and len(c['response_sha'])==64
    cv=np.array(c['code_eigenvalues']);sv=np.array(c['sensitivity_eigenvalues'])
    assert cv.shape==sv.shape==(dim,) and np.all(np.diff(cv)<=1e-12) and np.all(np.diff(sv)<=1e-12)
    np.testing.assert_allclose(obj['aligned35'],np.dot(cv,sv),atol=1e-10,rtol=1e-8)
    np.testing.assert_allclose(obj['reverse35'],np.dot(cv,sv[::-1]),atol=1e-10,rtol=1e-8)
    assert obj['aligned35']+1e-10>=max(obj.values()) and obj['reverse35']-1e-10<=min(obj.values())
    assert all(0<=x['fp64']<=1e-5 and 0<=x['fp32']<=1e-4 for x in r['gram'].values())
    rows=r['rows'];assert len(rows)==48
    source_sets=[{x['source'] for x in rows if x['split']==i} for i in range(3)]
    cue_sets=[{x['cue'] for x in rows if x['split']==i} for i in range(3)]
    witnesses=[{json.dumps(pin,sort_keys=True) for x in rows if x['split']==i for pin in x['witnesses']} for i in range(3)]
    assert list(map(len,source_sets))==[12,6,6] and list(map(len,cue_sets))==[2,2,2]
    for sets in (source_sets,cue_sets,witnesses):assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    for x in rows:
        t=np.array(x['target']).reshape(8,4)
        assert np.count_nonzero(t[:,0])==4 and np.allclose(t[:,1:].sum(1),t[:,0],atol=1e-10)
    assert set(r['arms'])==set(ARMS)
    stock=r['arms']['stock']['event_hashes']
    for cue in set(x['cue'] for x in rows):assert len({h for h,x in zip(stock,rows,strict=True) if x['cue']==cue})==1
    held=np.stack([x['target'] for x in rows if x['split']==2]).reshape(-1,8,4);present=held[:,:,0]>0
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
    # Matched complete Gram => direct-input kernel ridge is invariant.
    ref=np.array(r['arms']['fixed35']['features']['input']['held_predictions'])
    for k in ('aligned35','reverse35','sham35'):
        np.testing.assert_allclose(ref,r['arms'][k]['features']['input']['held_predictions'],atol=1e-9,rtol=0.)
    winners=[]
    for f in ('mesh','l5','spikes'):
        x=table['aligned35'][f]['mse'];controls=[table[k][f]['mse'] for k in ('fixed35','reverse35','sham35','stock')]+[table['aligned35']['input']['mse']]
        if x<min(controls):winners.append(f)
    return dict(seed=r['seed'],physical_ticks=r['physical_ticks'],calibration_ticks=r['calibration_ticks'],objective=obj,held_sources=6,held_queries=12,winners=winners,table=table)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    rows=[verify(json.loads(x.read_text())) for x in a.paths];assert len({r['seed'] for r in rows})==len(rows)
    out=dict(checked_seeds=[r['seed'] for r in rows],rows=rows,winners_on_all=sorted(set.intersection(*(set(r['winners']) for r in rows))) if len(rows)==3 else None)
    if a.out:a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
