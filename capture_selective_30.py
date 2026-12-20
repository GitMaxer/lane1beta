"""Matched physical branches; environment exposes the first and second cue positions, not their labels."""
from capture_recovery_29 import Trial,ROOT,np,json,ProcessPoolExecutor

FIT=(8401,8501); HELD=(8609,8713); N=12

def indices(gap):
    if type(gap) is not int or gap<0 or gap%12: raise ValueError('invalid gap')
    return (0,1+gap//12)

def primary(t,xs,gap):
    o=t.advance(xs); b=t.evaluate(o); i,j=indices(gap)
    b['features']=b['evidence']+[float(o['sp'][12*k:12*(k+1)].mean()) for k in (i,j)]
    return b

def branch(t,action,xs,gap):
    i,j=indices(gap)
    if action=='first':return t.evaluate(t.advance([xs[i]]))
    if action=='second':return t.evaluate(t.advance([xs[j]]))
    if action=='quiet':return t.evaluate(t.advance([],quiet=12))
    if action=='full':return t.evaluate(t.advance(xs))
    raise ValueError(action)

def capture(seed):
    t=Trial(seed);t.setup();out=[];committed=t.prefix
    for k in range(40,40+N):
        y,gap,noise,gap2,xs=t.rows[k];b=primary(t,xs,gap);committed+=b['ticks'];s=t.snapshot();bs={}
        try:
            for a in ('first','second','quiet','full'):
                t.restore(s);bs[a]=branch(t,a,xs,gap)
        finally:t.restore(s)
        assert all(bs[a]['ticks']==12 for a in ('first','second','quiet'))
        assert all(v['end_tick']==b['end_tick']+v['ticks'] for v in bs.values())
        out.append(dict(id=k,target=y,gap=gap,base=b,branches=bs));print(seed,k,b['awake'],flush=True)
    return dict(seed=seed,prefix_ticks=t.prefix,sleep_ticks=t.sleep,executed_ticks=t.executed,committed_ticks=committed,virtual_ticks=t.executed-committed,exact_restores=t.restores,oracle_endpoints=t.oracle_frames,rows=out)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as p:runs=list(p.map(capture,FIT+HELD))
    (ROOT/'results'/'paired_selective_30.json').write_text(json.dumps(dict(runs=runs,fit_seeds=FIT,test_seeds=HELD),indent=2,allow_nan=False))
