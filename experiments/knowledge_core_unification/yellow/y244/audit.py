"""Independent aggregation of exact Wave15C physical receipts, not a new native run."""
from pathlib import Path
from itertools import product
from hashlib import sha256
from math import comb
import json,statistics
BASE=Path(__file__).resolve().parents[2]/'global_merge'
FILES=('native_memory_response_results.json','native_memory_path_results.json','native_memory_replication_results.json')
PINS={'native_memory_path_results.json': '5918cc17809cbc9a4fb530d9eddbc05d6490d7ad7caacf8872d0c37053db18c1', 'native_memory_replication_results.json': '7df9955ba68863da4a42f1862d704f1f97ea233fc14175b8a9f836000b87f0b0', 'native_memory_response_results.json': '6f52d9dd44005bb502f4f14c13665185f742846ff3da3c7a9b2854e81a1146cc'}


def p_exact(b,s):
    n=b+s
    return 1. if not n else min(1.,2*sum(comb(n,k) for k in range(min(b,s)+1))/2**n)


def pair_bounds(rows):
    # Only marginal correct counts per matched owner are published. Do not invent per-cue outcomes.
    possibilities=[]
    for b,s,n in rows:
        possibilities.append(tuple((b-i,s-i) for i in range(max(0,b+s-n),min(b,s)+1)))
    pooled={(sum(a[0] for a in v),sum(a[1] for a in v)) for v in product(*possibilities)}
    ps=[p_exact(b,s) for b,s in pooled]
    return dict(possible_discordant_pairs=sorted(map(list,pooled)),p_exact_range=[min(ps),max(ps)])


def seed_flip(diffs):
    obs=abs(sum(diffs));v=[abs(sum(s*d for s,d in zip(signs,diffs,strict=True))) for signs in product((-1,1),repeat=len(diffs))]
    return sum(x>=obs for x in v)/len(v)


def section(seeds,bound,sham,layer=None):
    rows=[];delta=[]
    for seed,entry in seeds.items():
        a=entry['rows'][bound];b=entry['rows'][sham]
        if layer:a=a[layer];b=b[layer]
        n=sum(a[k] for k in ('held_correct','held_wrong','held_refused'));assert n==sum(b[k] for k in ('held_correct','held_wrong','held_refused'))
        row=dict(seed=int(seed),n=n,bound=[a[k] for k in ('held_correct','held_wrong','held_refused')],sham=[b[k] for k in ('held_correct','held_wrong','held_refused')]);rows.append(row)
        if layer:delta.append(dict(seed=int(seed),bound_l2=statistics.mean(a['l2_delta']),sham_l2=statistics.mean(b['l2_delta']),bound_differing=a['differing_pairs'],sham_differing=b['differing_pairs']))
    diffs=[r['bound'][0]-r['sham'][0] for r in rows]
    return dict(rows=rows,totals_bound=[sum(r['bound'][i] for r in rows) for i in range(3)],totals_sham=[sum(r['sham'][i] for r in rows) for i in range(3)],seed_differences=diffs,seed_flip_p_descriptive=seed_flip(diffs),pair_bounds=pair_bounds([(r['bound'][0],r['sham'][0],r['n']) for r in rows]),physical_delta=delta)


def audit():
    docs=[];hashes={}
    for f in FILES:
        raw=(BASE/f).read_bytes();hashes[f]=sha256(raw).hexdigest();docs.append(json.loads(raw))
    assert hashes==PINS, 'published Wave15C source bytes changed'
    init,path,rep=docs
    assert rep['replication'] and set(rep['seeds'])=={'10081','10091','10093'}
    owners=[v for j in docs for v in j['seeds'].values()]
    assert len(owners)==8 and all(v['no_training'] and v['rollback_exact'] and v['clock_after_restore']==[0,0] for v in owners)
    assert all(v['refusal_exact_stock'] and v['width_parity_256_512'] for j in (path,rep) for v in j['seeds'].values())
    assert len({v['matched_initial'] for v in owners})==8
    assert all(len({v['memory_before'],v['memory_after']})==2 for v in owners)
    ticks=[sum(v['physical_ticks'] for v in j['seeds'].values()) for j in docs];assert ticks==[864,656,600]
    # Keep exploratory and prospectively fixed-gain replication separate.
    layers=('router','gate','spikes','mesh','l5');result=dict(source_sha256=hashes,physical_ticks=ticks,total=sum(ticks),owner_count=len(owners),initial=section(init['seeds'],'bound','sham'),exploratory={g:{l:section(path['seeds'],'bound'+g,'sham'+g,l) for l in layers} for g in ('35','75')},replication={l:section(rep['seeds'],'bound75','sham75',l) for l in layers},scope='published marginal receipts only; exact seed aggregation; no native rerun, no per-cue paired labels or training')
    assert result['replication']['mesh']['totals_bound'][0]==9==result['replication']['mesh']['totals_sham'][0]
    return result

if __name__=='__main__':print(json.dumps(audit(),sort_keys=True,indent=2))
