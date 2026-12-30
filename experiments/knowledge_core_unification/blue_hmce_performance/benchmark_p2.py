"""P2 exact CPU comparison; fresh independent source worlds."""
import argparse, gc, hashlib, json, statistics, time, resource
from pathlib import Path
import numpy as np
from packed_cache import PackedAtlas64
from benchmark_cache import (v1,dataset,CONFIG,require,fit_owner,workload,bare_pass,
                             timed_pass,checked,recsha,stats,delta,reset,timing,allocation_audit)
MODES=('baseline','typed','full','packed_typed','packed_full','packed_second_hit')
PAIRS=((5801,'local'),(5861,'sparse_mix'),(5879,'global_mix'))

def fit(rows,seed,mode):
    if not mode.startswith('packed_'):return fit_owner(rows,seed,mode)
    m=PackedAtlas64(seed=seed,packed_mode=mode[len('packed_'):],**CONFIG)
    start=time.perf_counter()
    for r in rows:
        spl=r.gold.split
        if spl in ('fit','fit_trajectory','cal'):m.observe(r.observation,split='cal'if spl=='cal'else'fit')
    obs_t=time.perf_counter()-start;start=time.perf_counter();s=m.fit();fit_t=time.perf_counter()-start
    require(s['fit_sources']==896 and s['cal_sources']==384,'exact source split')
    return m,dict(observe_seconds=obs_t,fit_seconds=fit_t,summary=s)

def one(seed,family,n,repeats):
    start=time.perf_counter();rows=dataset.build(seed,family,v1)
    samples,unique,changed,single=workload(rows,seed,n)
    outputs={}
    base,base_fit=fit(rows,seed,'baseline')
    eu=bare_pass(base,unique);ec=bare_pass(base,changed);es=bare_pass(base,single)
    snapshot=base.bridge_snapshot();summary=base.summary()
    for mode in MODES:
        m,f=(base,base_fit)if mode=='baseline'else fit(rows,seed,mode)
        require(f['summary']==summary and m.bridge_snapshot()==snapshot,'fit exact parity')
        rs={}
        rs['unique_single_cold']=timing(m,single,es,repeats)
        rs['multi_variant_cold']=timing(m,unique,eu,repeats)
        rs['multi_variant_one_prime_warm']=timing(m,unique,eu,repeats,prime=unique)
        rs['multi_variant_two_prime_warm']=timing(m,unique,eu,repeats,prime=unique+unique)
        rs['multi_variant_changed_base_warm']=timing(m,changed,ec,repeats,prime=unique)
        require(m.summary()==summary,'frozen eval')
        outputs[mode]=dict(training=dict(observe_seconds=f['observe_seconds'],fit_seconds=f['fit_seconds']),
                           performance=rs,allocation=allocation_audit(m)if mode=='baseline'else m.allocation_audit())
        if mode!='baseline':del m
    for mode,x in outputs.items():
        for k,r in x['performance'].items():
            r['speedup_vs_baseline']=outputs['baseline']['performance'][k]['median_seconds']/r['median_seconds']
    return dict(seed=seed,family=family,model_sha=summary['model_sha'],modes=outputs,
                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                wall_s=time.perf_counter()-start)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--n',type=int,default=128)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--first',action='store_true');a=p.parse_args()
    require(1<=a.n<=128 and 1<=a.repeats<=5,'bounded workload')
    rows=[];result=dict(scope='detached CPU exact source encode; no native ticks/GPU/energy claims',n=a.n,repeats=a.repeats,rows=rows)
    for seed,fam in PAIRS[:1]if a.first else PAIRS:
        r=one(seed,fam,a.n,a.repeats);rows.append(r)
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(a.out)
        print(seed,fam,'wall',round(r['wall_s'],2),'peakRSSKiB',r['peak_process_rss_kib'],
              {mode:{k:round(z['speedup_vs_baseline'],3)for k,z in m['performance'].items()}for mode,m in r['modes'].items()},flush=True)
if __name__=='__main__':main()
