"""Post-audit conditional top-2 projection rank vs actual route. No causal inference."""
import argparse,collections,gzip,json,math,statistics
from pathlib import Path

def rank2(v,tol=2e-6):
    if len(v)<3 or not all(math.isfinite(x)for x in v):raise ValueError('finite static projection')
    order=sorted(range(len(v)),key=lambda i:(-v[i],i));margin=v[order[1]]-v[order[2]]
    return (None if margin<=tol else set(order[:2])),margin

def med(x):return statistics.median(x)if x else None
def compare(d):
    result={}
    for arm,rs in d['rows'].items():
        strata=collections.defaultdict(list)
        for r in rs:
            for i,f in enumerate(r['frames']):
                phase='prep'if f['prep']else 'decode'+str(f['position']);actual=set(f['active']);require=len(actual)==2
                if not require:raise ValueError('actual native route k=2')
                for field in ('conditional_Rx','conditional_R_router_input'):
                    predicted,margin=rank2(f[field]);strata[(phase,field)].append((None if predicted is None else predicted==actual,margin,None if predicted is None else len(actual&predicted)/len(actual|predicted)))
        result[arm]={}
        for (phase,field),xs in strata.items():
            v=[x for x in xs if x[0]is not None];result[arm][phase+'/'+field]=dict(frames=len(xs),unambiguous=len(v),match=sum(x[0]for x in v),median_margin=med([x[1]for x in xs]),median_jaccard=med([x[2]for x in v]))
    pairs={}
    if 'stock'in d['rows']:
        stocks={r['key']:r for r in d['rows']['stock']}
        for arm,rs in d['rows'].items():
            if arm=='stock':continue
            z=collections.defaultdict(list)
            for r in rs:
                c=r['certificate'];base=stocks[r['key']]['certificate'];theta=c['theta'];th0=base['theta'];
                for fld in ('Rq','Rroll'):
                    x=[p-t for p,t in zip(base[fld+'_after'],th0)];y=[p-t for p,t in zip(c[fld+'_after'],theta)];rx,mx=rank2(x);ry,my=rank2(y)
                    z[fld].append(dict(static_same=None if rx is None or ry is None else rx==ry,stock_margin=mx,candidate_margin=my,actual_prefill_same=set(stocks[r['key']]['frames'][0 if fld=='Rq'else 1]['active'])==set(r['frames'][0 if fld=='Rq'else 1]['active'])))
            pairs[arm]={k:dict(n=len(v),unambiguous=sum(x['static_same']is not None for x in v),same_static_rank=sum(x['static_same']is True for x in v),same_actual_prefill=sum(x['actual_prefill_same']for x in v),median_stock_margin=med([x['stock_margin']for x in v]),median_candidate_margin=med([x['candidate_margin']for x in v]))for k,v in z.items()}
    return dict(scope='conditional static R @ x - captured/trained theta only; top2 not actual recurrent logits; ties abstained at margin<=2e-6',source_prefix_sha=d['prefix']['complete_prefix_sha256'],per_arm=result,static_source_pair_vs_actual_prefill=pairs)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.load(gzip.open(a.input,'rt'))if a.input.suffix=='.gz'else json.loads(a.input.read_text());a.out.write_text(json.dumps(compare(d),indent=2,allow_nan=False)+'\n')
