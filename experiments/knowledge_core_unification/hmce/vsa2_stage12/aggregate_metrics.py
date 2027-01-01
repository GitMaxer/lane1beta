"""Public aggregate only, reconstruct trial and clock counters from private logs."""
import argparse,json,re
from pathlib import Path
from collections import Counter
if __package__:
    from .paired_metrics import HeldPairs
else:
    from paired_metrics import HeldPairs

RUNTIME=['682fec6b5cbcf68491b84166a13e43f562bad154f22b6500392ebf67a77c1c44',245]
SEEDS=[8311,8317]

def records(path):
    with open(path) as f:
        for l in f:yield json.loads(l)

def audit(prefix,s,n,a,tm):
    counts={seed:Counter() for seed in SEEDS};ticks={seed:Counter() for seed in SEEDS};pairs=HeldPairs()
    for path in ('semantic','native','axes','arrival-clock'):
        for r in records(prefix+path+'.jsonl'):
            seed=r['seed'];track=r['track'];counts[seed][track]+=1
            pairs.add(r)
            es=r.get('events')
            if es is not None:
                ts=[x['tick'] for x in es]
                assert ts and ts==list(range(ts[0],ts[-1]+1)),(seed,track)
                ticks[seed][track]+=len(es)
    for r,ar,ax,cl in zip(n,s,a,tm):
        seed=r['seed'];co=counts[seed];ts=ticks[seed];held=sum(v['exposures'] for v in r['arms'].values())
        assert co['composition']==120 and co['arrival']==300 and co['axis64']==6*208
        assert co['composition_physical']==8+28+8+8+16+22+held
        assert co['reverse_read']==3*held and co['distractor']==2
        assert co['challenge']==45 and ts['challenge']==r['challenge']['physical_ticks']==405
        assert co['generation']==9 and ts['generation']==r['speech']['physical_ticks']
        assert co['arrival_clock']==cl['trials']==18 and ts['arrival_clock']==cl['actual_ticks']==36 and cl['rollback_exact'] and cl['owner_unchanged']
        assert ts['composition_physical']+ts['distractor']==r['composition_ticks']
        assert r['owner_unchanged'] and r['rollback_exact'] and r['challenge']['rollback_exact'] and r['speech']['rollback_exact']
        assert all(v['retention_exact'] for v in r['training'].values()) and all(v['replay_rejected'] for v in r['challenge']['training'].values())
        assert ax['typed_charts']==ax['dual_recovery']==64 and ax['owner_unchanged'] and ax['clock_unchanged']
        assert ar['owner_unchanged'] and ar['clock_unchanged']
        print(seed,'records',dict(co),'ticks',dict(ts))
    return counts,ticks,pairs.aggregate()

def main():
    p=argparse.ArgumentParser();p.add_argument('--prefix',default='stage12-');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    s,n,x,tm=[json.load(open(a.prefix+k+'.json')) for k in ('semantic','native','axes','arrival-clock')]
    for rs in (s,n,x,tm):assert [r['seed'] for r in rs]==SEEDS and all(r['runtime']==RUNTIME for r in rs)
    counts,ticks,paired=audit(a.prefix,s,n,x,tm)
    t=Path(a.prefix+'tests.log').read_text();assert 'FAILED' not in t and t.strip().endswith('OK')
    for r in n:
        for v in r['challenge']['arms'].values():
            d=v['diagnostic'];v['diagnostic']={k:d[k] for k in ('n','correct','wrong','refused')}
    out=dict(source='3f5b41a1c0fb703511dc9c97145934ebc688c2fa',runtime=RUNTIME,semantic=s,native=n,axes=x,arrival_clock=tm,
             paired_held_physics=paired,records={k:dict(v) for k,v in counts.items()},native_ticks_by_track={k:dict(v) for k,v in ticks.items()},
             native_ticks=sum(sum(t.values()) for t in ticks.values()),source_observations=sum(r['source_observations']+r['arrival']['observed_utterances'] for r in s)+sum(r['source_observations'] for r in x),
             repeated_native_source_observations=sum(r['source_observations'] for r in n)+sum(r['source_observations']+r['additional_stimulus_observations'] for r in tm),regression=dict(executions=sum(map(int,re.findall(r'Ran (\d+) tests in',t))),final_suite=int(re.findall(r'Ran (\d+) tests in',t)[-1]),passed=True))
    a.out.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')

if __name__=='__main__':main()
