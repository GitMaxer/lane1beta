#!/usr/bin/env python3
"""Replay ALL frozen R11 primary sparse runs from exact archived receipts/source.
No new model hypotheses or data; exact operator/update/prediction bytes.
"""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
from packed_bridge_v13 import PackedBridge,Shape,byte_sha
from typed_geometry import require,sha,canon
HERE=Path(__file__).resolve().parent;R=HERE.parent/'blue_hmce_research';sys.path.insert(0,str(R))
import temporal_bridge_benchmark as r11
PINS={'r11_primary/sources_6131.json':'1d9bee8bd06f6cc75027283fdbc737fd3d9c8ed6f12fa74e9443401a6fc78f12',
      'r11_primary/sources_6197.json':'33df9e791cb0acb495a719827d6fdc9b9c1c11d9d8e61a0a59d953a3fe3737d2',
      'r11_primary/receipts.jsonl.gz':'f31b8d8f783255c932bd275c901aa6d2f1806c5c6e055cbb18f13d8090a39bfa',
      'transition_bridge.py':'904f87f7a7f572b9f5987ea9eb190656dec5cb66f36de4e5f03da2c524e70f8a',
      'temporal_bridge_benchmark.py':'e1e075a539a6dcbe402241859f6d29ae2239d4c090f32c9b1b795506a66ba481',
      'chronological_source_protocol.py':'1da4747885d28cc85c90b793c59f2a187393320735c3558d56f232abf1e9d84e',
      'source_protocol_common.py':'fb1d66ccc8d947176de0ed03619e69fe6a6599f2b2494ce1e2eed980a7ddf0ed'}
def run(out):
    for p,h in PINS.items():
        require(sha((R/p).read_bytes())==h,'exact frozen archive '+p)
    source={}
    for seed in (6131,6197):
        raw=json.loads((R/f'r11_primary/sources_{seed}.json').read_text());source[seed]={r['id']:r for r in raw}
        for q in raw:
            require(byte_sha(r11.features(q['first'].encode()))==byte_sha(np.asarray(q['x'],dtype=np.float64)),'actual original source feature reconstruction')
            require(byte_sha(r11.observed_transition(q['first'].encode(),q['second'].encode()))==byte_sha(np.asarray(q['y'],dtype=np.float64)),'actual observed transition reconstruction')
    runs={};counts=dict(writes=0,structures=0,panels=0,predictions=0,reverse_predictions=0,replacements=0)
    with gzip.open(R/'r11_primary/receipts.jsonl.gz','rt')as f:
        for line in f:
            z=json.loads(line)
            if z.get('kind')=='selection':
                require(z['chosen']==1,'archived CAL selected interval');continue
            if z['mode']=='dense':continue
            key=(z['seed'],tuple(z['order']),z['mode'],z['schedule'],z['trial'])
            if key not in runs:runs[key]=dict(model=PackedBridge('adaptive'if z['mode']in ('adaptive','deranged')else'fixed',z['seed']+100),
                                             counters=dict(writes=0,structures=0,panels=0,predictions=0,reverse_predictions=0,replacements=0),
                                             digest=hashlib.sha256())
            rec=runs[key];m=rec['model'];c=rec['counters'];rows=source[z['seed']]
            def inc(k,n=1):c[k]+=n;counts[k]+=n
            if z['kind']=='write':
                a,b=rows[z['source']],rows[z['observed_target_source']]
                require(a['split']==b['split']=='fit'and a['domain']==b['domain']==z['order'][z['phase']]and (a['id']!=b['id'])==(z['mode']=='deranged'),'archive source authority and control')
                got=m.update(np.asarray(a['x'],dtype=np.float64),np.asarray(b['y'],dtype=np.float64))
                require(got==(z['dose'],z['operator_sha'],z['support_sha']),'exact archived rounded update receipt')
                inc('writes')
            elif z['kind']=='structure':
                got=m.adapt(bool(z['schedule'] and (z['epoch']+1)%z['schedule']==0))
                require(canon(got)==canon({k:z[k]for k in got}),'exact archived structural reallocation')
                inc('structures');inc('replacements',len(got['changes']))
            elif z['kind']=='panel':
                require(byte_sha(m.matrix())==byte_sha(np.asarray(z['operator'],dtype=np.float64))and m.total_ops==z['correlation_diagnostic_multiplications']and m.replacements==z['actual_replacements'],'exact archived operator and count')
                for pred in z['predictions']:
                    r=rows[pred['id']];q=m.predict(np.asarray(r['x'],dtype=np.float64));rev=m.predict(r11.features(r['second'].encode()))
                    require(byte_sha(q)==byte_sha(np.asarray(pred['prediction'],dtype=np.float64)),'exact archived prediction')
                    require(byte_sha(rev)==byte_sha(np.asarray(pred['reverse_first_prediction'],dtype=np.float64)),'exact archived reverse prediction')
                    inc('predictions');inc('reverse_predictions')
                inc('panels')
            else:raise ValueError('unknown archived receipt')
            rec['digest'].update(canon(z))
    out.write_text(json.dumps(dict(status='ALL_SPARSE_R11_PRIMARY_EXACT',pinned_sources=PINS,runs=[dict(seed=k[0],order=k[1],mode=k[2],schedule=k[3],trial=k[4],
            **r['counters'],exact_archived_receipt_sha=r['digest'].hexdigest(),final_operator_sha=byte_sha(r['model'].matrix()),final_support_sha=byte_sha(r['model'].support))for k,r in runs.items()],
           **counts,native_claim=False),sort_keys=True,indent=2)+'\n')
    print(counts,'runs',len(runs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();require(not a.out.exists(),'unique output');run(a.out)
