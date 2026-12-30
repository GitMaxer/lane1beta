"""Fresh detached source-window stress for context-local charts."""
from __future__ import annotations
import argparse, json, time, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from typed_geometry import Observation,Span,AField,BField,sha
from context_chart import ContextChartAtlas
SEEDS=(3607,3613,3623)
def source(sid,ctx,label,value,ident):
    fields=[ident,format(float(value),'.10g'),label,ctx]
    raw=' '.join(fields).encode('utf-8')
    spans=[];off=0
    for field in fields:
        n=len(field.encode('utf-8'));spans.append(Span(off,off+n));off+=n+1
    return Observation(sid,0,raw,spans[0],(AField('measure',spans[1],-1.,1.),),
                       (BField('class',label,True,spans[2]),),None,(spans[3],),())
def observations(seed,window,ctx,split,world):
    n={'fit':48,'cal':24,'held':24}[split]
    g=np.random.default_rng(np.random.SeedSequence([seed,window,ctx,{'fit':11,'cal':12,'held':13}[split]]))
    rows=[]
    for i in range(n):
        k=i%4
        nominal=(-.9,-.3,.3,.9)[k]
        reverse=ctx==1 and (window<2 or window>=6)
        value=-nominal if reverse else nominal
        if world=='random' or ctx==1 and window in (4,5):value=float(g.uniform(-.95,.95))
        else:value=float(np.clip(value+.012*g.normal(),-.99,.99))
        sid=f'{seed}:{world}:{window}:{ctx}:{split}:{i}'
        rows.append(source(sid,f'context{ctx}',f'b{k}',value,f'identity:{sid}'))
    return rows
def raw_rows(model,obs,split):
    result=[]
    for x in obs:
        _,v,c,_=model._raw_blocks(x)
        result.append(SimpleNamespace(obs=x,vectors=v,counts=c,split=split))
    return result
def hash_obs(xs):return sha(''.join(x.receipt_sha()for x in xs).encode())
def run(seed,world):
    m=ContextChartAtlas(seed=seed,total_coefficients=2048,max_routes=2,shared_fraction=.25,
                        min_context_gain=.08,max_local_cal_error=.8,min_fit_groups=6,min_cal_groups=4,
                        max_edges_per_dest=1,min_cal_gain=.05)
    seen=set();rows=[];last_fit={};stable=None
    stable_probe=source('independent-dormant-probe','context0','b1',-.3,'same-literal-probe')
    unknown=source('independent-unknown-probe','novel-context','b1',-.3,'unseen-literal')
    base=np.random.default_rng(seed).normal(size=64).astype(np.float32)
    for window in range(8):
        start=time.perf_counter();input_hashes={}
        for ctx in (0,1)if window<2 else (1,):
            for split in ('fit','cal'):
                xs=observations(seed,window,ctx,split,world);ids={x.source_id for x in xs}
                assert len(ids)==len(xs)and not ids.intersection(seen)
                seen.update(ids);input_hashes[f'{ctx}/{split}']=hash_obs(xs)
                if split=='fit':last_fit[ctx]=xs
                for x in xs:m.observe(x,split,window)
        s=m.fit(window);metric={}
        for ctx in (0,1):
            xs=observations(seed,window,ctx,'held',world);ids={x.source_id for x in xs}
            assert len(ids)==len(xs)and not ids.intersection(seen)
            seen.update(ids);input_hashes[f'{ctx}/held']=hash_obs(xs)
            held=raw_rows(m.global_model,xs,'held')
            ref=raw_rows(m.global_model,last_fit[ctx],'fit')
            local={}
            for mode in ('global','contextual','route_sham'):
                chart,selected,status,variant=m.choose(xs[0],mode)
                err,groups=m.cross_error(chart,held,ref)
                # route/identity invariant checked on every held encoding.
                anchor_ok=True
                for x in xs:
                    r=m.encode(x,mode=mode)
                    anchor=m.global_model.encode(x,variant='fixed').typed[:m.layout.identity]
                    anchor_ok &= bool(np.array_equal(anchor,r.typed[:m.layout.identity]))
                local[mode]=dict(held_centered_error=err,held_source_groups=groups,chart_sha=chart.summary()['model_sha'],
                                 route_status=status,actual_chart=selected,identity_exact=bool(anchor_ok))
            metric[str(ctx)]=local
        r=m.encode(stable_probe)
        if window==1 and r.route_status=='qualified_context':
            stable=(r.chart_sha,r.geometry.vector_bytes,r.geometry.digest)
        stable_exact=None if stable is None else stable==(r.chart_sha,r.geometry.vector_bytes,r.geometry.digest)
        u=m.encode(unknown,base_query=base)
        assert s['global_parameters']<=s['total_budget'] and s['contextual_parameters']<=s['total_budget']
        rows.append(dict(window=window,source_hashes=input_hashes,metrics=metric,stable_active_receipt_exact=stable_exact,
                         unknown_stock_exact=bool(u.geometry.vector_bytes==base.tobytes()),unknown_status=u.route_status,
                         global_parameters=s['global_parameters'],contextual_parameters=s['contextual_parameters'],
                         active_routes=s['active_routes'],candidate_receipts=s['eligible_candidates'],route_states=s['route_states'],
                         events=[r for r in s['events']if r['window']==window],storage=s['storage'],
                         wall_s=time.perf_counter()-start))
    return dict(seed=seed,world=world,source_groups_disjoint=True,heldout_not_observed=True,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    result=dict(detached=True,seeds=list(SEEDS),total_coefficient_ceiling=2048,
                windows=8,worlds=['structured_change','random'],rows=[])
    for seed in SEEDS:
        for world in result['worlds']:
            r=run(seed,world);result['rows'].append(r)
            print(seed,world,[(x['window'],x['active_routes'],round(x['metrics']['1']['contextual']['held_centered_error'],3))for x in r['rows']],flush=True)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
if __name__=='__main__':main()
