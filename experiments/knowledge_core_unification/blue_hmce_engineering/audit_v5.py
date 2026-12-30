"""Fresh detached V5 structural integration receipt. 64D bases synthetic, not native."""
import argparse,json,dataclasses
from collections import Counter
import numpy as np
from candidate_v5 import CandidateConfig,CrossedCandidateV5,sha,canon
from crossed_panel import inventory,composition_inventory
SEEDS=(3643,3659,3671)
def run(seed,phase,snapshot=None):
    rows=inventory(phase);train=[s for s in rows if s.split in ('fit','cal')]
    m=CrossedCandidateV5(CandidateConfig(enabled=True,allow_shared_fallback=True,seed=seed))
    stages=[]
    for w in (0,1):
        s=m.observe_window([a for a in train if a.bits[0]==w],w);stages.append({'window':w,'storage':s['storage'],'chart':s['chart'],'model_sha':s['model_sha']})
    snap=m.snapshot();assert m.verify_snapshot(snap)
    if snapshot is not None:snapshot.write_text(json.dumps(snap,sort_keys=True,indent=2)+'\n')
    digest=snap['sha256'];status=Counter();pairs=[];max_norm=0.;max_angle=0.;max_sham_angle=0.;bytes_used=Counter()
    # Synthetic fixed base held constant for every source in one seed/phase to isolate candidate geometry.
    q=np.random.default_rng(np.random.SeedSequence([seed,77 if phase=='A'else 79])).normal(size=64).astype(np.float32)
    for s in (*rows,*composition_inventory(phase)):
        a=m.transport(s.raw,q);b=m.transport(s.raw,q,'norm_angle_sham');c=m.transport(s.raw,q,'stock')
        status[f'{s.split}:{a.source_status}']+=1
        assert c.vector_bytes==q.tobytes() and a.anchor_sha==b.anchor_sha and a.used_coefficient_bytes==b.used_coefficient_bytes
        if a.actual_chart=='stock':assert a.vector_bytes==b.vector_bytes==q.tobytes()
        else:
            assert a.vector_bytes!=b.vector_bytes and a.actual_chart==b.actual_chart
            max_norm=max(max_norm,abs(a.norm-c.norm),abs(b.norm-c.norm))
            max_angle=max(max_angle,abs(a.angle-.25),abs(b.angle-.25))
            max_sham_angle=max(max_sham_angle,abs(a.angle-b.angle))
            bytes_used[a.used_coefficient_bytes]+=1
        pairs.append({'source':s.source_id,'raw_sha':s.digest,'split':s.split,'status':a.source_status,'angle':a.angle,'sham_angle':b.angle,
                      'norm':a.norm,'sham_norm':b.norm,'coefficient_bytes':a.used_coefficient_bytes,'candidate_receipt':a.digest,
                      'sham_receipt':b.digest,'stock_receipt':c.digest,'base_sha':a.base_sha,'anchor_sha':a.anchor_sha})
    return dict(seed=seed,phase=phase,stages=stages,snapshot_sha=digest,snapshot_verified=True,status=dict(status),rows=len(pairs),
                matched_pair_rows=sum(bytes_used.values()),used_map_bytes_frequency=dict(bytes_used),max_norm_error=max_norm,max_angle_error=max_angle,
                max_candidate_sham_angle_difference=max_sham_angle,receipts=pairs)
if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--snapshot',required=True,type=Path);a=p.parse_args()
    runs=[run(seed,phase,a.snapshot if (seed,phase)==(SEEDS[0],'A')else None)for seed in SEEDS for phase in ('A','B')]
    a.out.write_text(json.dumps({'scope':'detached synthetic 64D base, exact V4 raw source, no native read/update','runs':runs},sort_keys=True,indent=2)+'\n')
    for r in runs:print(r['seed'],r['phase'],'active routes',r['stages'][-1]['chart']['active_routes'],'storage',r['stages'][-1]['storage'],'status',r['status'],'used',r['used_map_bytes_frequency'],'norm/angle errors',r['max_norm_error'],r['max_angle_error'])
