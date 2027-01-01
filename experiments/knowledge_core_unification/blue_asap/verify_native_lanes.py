"""Check actual NKB port windows, causal lane coverage and same-cost repetition controls."""
import argparse,json,math,lzma,hashlib
from pathlib import Path

def verify(r):
    n=0;pair=0;dose_max=0.;no_new=0;metrics={};physical=0
    for c in r['cases']:
        arms=c['arms'];a=arms['stop']['rows'][0];n+=1;assert c['first_window_exact']
        for k,b in arms.items():
            x=b['rows'][0];assert b['rollback'] and b['ca3']==arms['stop']['ca3'];physical+=b['ticks']
            assert all(x[j]==a[j] for j in ('first_ticks','first_frame_sha','first_input','intended','first_delivered','first_remaining','energy'))
            assert len(b['windows'])==len(b['rows'])
            for w,x in zip(b['windows'],b['rows']):
                ticks=x['first_ticks']+x.get('second_ticks',[])
                assert ticks==list(range(ticks[0],ticks[-1]+1)) and w['ticks']==len(ticks)
                assert [z['tick'] for z in w['frames']]==ticks
                assert all(0<=z['dose']<=.201*z['base_norm'] for z in w['deliveries'])
                k1={tuple(t) for t in x['first_delivered']};k2={tuple(t) for t in x.get('second_delivered',[])};expected=k2-k1
                assert {tuple(t) for t in x.get('new_delivered',[])}==expected
                assert len(expected)==x.get('new_count',0)
            q=metrics.setdefault(k,dict(queries=0,exact=0,eos=0,nonempty=0,ticks=0,actual_new_lanes=0,extra_windows=0));q['queries']+=1;q['exact']+=b['exact'];q['eos']+=b['eos'];q['nonempty']+=bool(b['tokens']);q['ticks']+=b['ticks'];q['actual_new_lanes']+=sum(z.get('new_count',0) for z in b['rows']);q['extra_windows']+=sum(z['take'] for z in b['rows'])
        if 'repeat_lanes'in arms:
            x,y=arms['fixed2'],arms['repeat_lanes'];assert x['ticks']==y['ticks'] and len(x['rows'])==len(y['rows'])
            for u,v in zip(x['rows'],y['rows'],strict=True):
                d=abs(u['second_dose']-v['second_dose']);assert d<=1e-6;dose_max=max(dose_max,d);pair+=1;no_new+=v['new_count']==0
    assert r['physical_ticks']==physical+r['train_ticks']
    return dict(seed=r['seed'],width=r['width'],physical_ticks=r['physical_ticks'],page_count=r['page_count'],first_window_pairs=n,repeat_sham_pairs=pair,repeat_no_new=no_new,repeat_dose_max_error=dose_max,arms=metrics)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);a=p.parse_args();print(json.dumps([verify(json.loads(lzma.decompress(x.read_bytes()) if x.suffix=='.xz' else x.read_bytes())) for x in a.paths],indent=2))
