import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from .reference import choose
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);ar=d['capture']['arms']['factor'];rr={(r['source'],r['context'],r['mode']):r for r in ar['read']}
    assert len(rr)==96
    out={};detail=[]
    for mode in ('swap_keyed','swap_sham','swap_wrong','swap_zero'):
        n=dict(rows=0,local_unavailable=0,reference_zone_absent=0,matched_count=0,local_counterfactual_spikes=0,actual_spikes=0,reference_spikes=0,over_reference_rows=0,under_reference_rows=0,over_reference_spikes=0,under_reference_spikes=0,feasible=0,optimal=0,feasible_unproven=0,infeasible=0,count_bound=0,no_cell_mask=0,invalid_target=0,unresolved=0,nonfinite=0,exact_budget_rows=0)
        t0=time.monotonic()
        for s in ar['probe_subjects']:
            for ctx in ('A','D','E'):
                base=rr[s,ctx,'keyed'];cand=rr[s,ctx,mode]
                for i,(bz,cz) in enumerate(zip(base['rows'],cand['rows'],strict=True)):
                    for z in cz['active']:
                        n['rows']+=1
                        if z not in bz['active']:n['reference_zone_absent']+=1
                        target=int(unpack(bz['lanes']['spikes'])[z].sum()) if z in bz['active'] else 0
                        rec=cz['local_receipts'][str(z)];actual=int(unpack(cz['lanes']['spikes'])[z].sum())
                        n['reference_spikes']+=target;n['actual_spikes']+=actual;n['matched_count']+=int(actual==target)
                        n['over_reference_rows']+=int(actual>target);n['under_reference_rows']+=int(actual<target);n['over_reference_spikes']+=max(actual-target,0);n['under_reference_spikes']+=max(target-actual,0)
                        if not rec['admitted']:n['local_unavailable']+=1;continue
                        n['local_counterfactual_spikes']+=rec['base_count']
                        g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);e=unpack(rec['eligible']).astype(bool);p=unpack(cz['lanes']['basal'])[z].astype(float)
                        if mode=='swap_sham':p=np.roll(p,47+14*z)
                        q,status=choose(g,k,e,p,target)
                        n[status]+=1
                        if q is not None:
                            v,s0,cert=q;n['feasible']+=1;n['exact_budget_rows']+=int(v.sum()==192 and np.count_nonzero(s0)==target)
        n['seconds']=time.monotonic()-t0;out[mode]=n
    return dict(seed=d['capture']['manifest']['seed'],raw_sha256=sha,source='Y387 actual recorded counterfactual states; fixed original trajectory count, not replay',new_physical_ticks=0,modes=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
