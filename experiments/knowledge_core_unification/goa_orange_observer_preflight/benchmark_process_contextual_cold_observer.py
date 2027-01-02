"""Actual cold producer/receiver subprocesses and paid local file transport."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json
from .process_contextual_cold_observer import make_bootstrap,run_case,_PATHS

def _verify_current(result,expected):
    p=result['producer'];r=result['receivers'][0];assert r['variant']=='current'
    assert p['pid']!=r['pid'] and r['cold_restore'] and p['cold_restore']
    assert p['emit']['calls']==p['emit']['frame_wire_calls']==154
    assert r['setup']['calls']>0 and p['setup']['calls']>0 # independent local proof reconstruction is PAID setup
    for v in r['observations'].values():
        assert v['matched'] and v['stats']['calls']==v['stats']['frame_wire_calls']==154 and v['physical_ticks_added']==0
        assert not v['actual_native_admission'] and not v['source_authenticated'] and not v['source_association_verified']
    assert r['observations']['fresh_lane1_source_only']['scientific_sha']==r['observations']['acquired_role_component']['scientific_sha']
    sig=dict(full_wire_sha=p['full_wire_sha'],source_bytes=p['emit']['source_bytes'],
        observations={k:(v['scientific_sha'],v['native'],v['stats']['calls'],v['stats']['source_bytes'])for k,v in r['observations'].items()})
    if expected is not None:assert sig==expected
    for n in result['receivers'][1:]:
        assert n['variant']!='current' and n['pid']!=p['pid'] and n['actual_archive_sha']!=n['baseline_archive_sha']
        assert n['actual_source_restore_mode']=='cold_changed_archive'and n['additional_negative_archive_bytes']>0
        for v in n['observations'].values():
            assert not v['matched'] and v['native']is None and v['physical_ticks_added']==0
            assert not v['actual_native_admission'] and not v['source_authenticated'] and not v['source_association_verified']
            if n['variant']=='foreign':assert v['stats']['calls']==0
            else:assert v['stats']['calls']>0
        if n['variant']=='revoked':
            q=n['fresh_current_refusal'];assert q['matched'] and q['status']=='contextual_scope_not_all_complete'
    return sig

def _transport_sim(result):
    # Deterministic one-way serialization arithmetic, not network
    # measurement. Cold bootstrap separately counted if not pre-provisioned.
    paid=result['paid_request_bytes'];cold=result['one_off_cold_bootstrap_bytes']
    gz=result['gzip6_wire_bytes']+result['producer']['header_bytes']
    return [dict(mbps=mbps,one_way_latency_ms=lat,
        request_ms=lat+paid*8/(mbps*1000),cold_with_bootstrap_ms=lat+(paid+cold)*8/(mbps*1000),
        hypothetical_gzip_request_ms=lat+gz*8/(mbps*1000))for mbps,lat in ((1,20),(10,5),(100,1))]

def bench(*,current_only=True):
    rows=[]
    with TemporaryDirectory(prefix='goa-n63-process-',dir='/tmp')as tmp:
        root=Path(tmp)
        for engine,seed,repeats in (('multi',63021,2),('multi_orientation',63022,1)):
            raw,recipe=make_bootstrap(seed=seed,engine=engine,split=True);expected=None
            for repeat in range(repeats):
                for path in (_PATHS if repeat%2==0 else tuple(reversed(_PATHS))):
                    # Every cold source-altered receiver gets its own fresh
                    # process and replica. Current timing separated from negatives.
                    variants=('current','stale','revoked','foreign')if not current_only and engine=='multi'and repeat==0 else('current',)
                    out=run_case(root/f'{engine}-{repeat}-{path}',raw,recipe,path,variants)
                    expected=_verify_current(out,expected)
                    rows.append(dict(engine=engine,repeat=repeat,path=path,transport_simulation=_transport_sim(out),**out))
    return dict(rows=rows,process_boundary='actual independent subprocesses and local file transfer',raw_source_bootstrap_paid_separately=True,
        transport_simulation='deterministic bytes*8/rate + fixed one-way latency, not Internet measurement',zero_native_activation=True)

def negative_bench():
    rows=[];raw,recipe=make_bootstrap(seed=63021,engine='multi',split=True);expected={}
    with TemporaryDirectory(prefix='goa-n63-cold-negative-',dir='/tmp')as tmp:
        root=Path(tmp)
        for path in _PATHS:
            out=run_case(root/path,raw,recipe,path,('stale','revoked','foreign'));p=out['producer']
            assert p['cold_restore'] and p['emit']['calls']==p['emit']['frame_wire_calls']==154
            for n in out['receivers']:
                assert n['actual_source_restore_mode']=='cold_changed_archive' and n['additional_negative_archive_bytes']>0
                assert n['actual_archive_sha']!=n['baseline_archive_sha'] and n['actual_restore']['calls']==0
                for v in n['observations'].values():
                    assert not v['matched'] and v['native']is None and v['physical_ticks_added']==0
                    assert not v['actual_native_admission'] and not v['source_authenticated'] and not v['source_association_verified']
                    if n['variant']=='foreign':assert v['stats']['calls']==0
                    else:assert v['stats']['calls']>0
                if n['variant']=='revoked':
                    q=n['fresh_current_refusal'];assert q['matched'] and q['status']=='contextual_scope_not_all_complete'
            rows.append(dict(engine='multi',path=path,**out))
    return dict(rows=rows,process_boundary='actual independent subprocesses with already-mutated local cold source archives',
        raw_source_bootstrap_paid_separately=True,zero_native_activation=True)

if __name__=='__main__':
    import sys
    negative='--negative-only'in sys.argv;current='--include-cold-negatives'not in sys.argv
    data=negative_bench()if negative else bench(current_only=current)
    p=Path(__file__).with_name('N63_COLD_NEGATIVE_RESULTS.json'if negative else'N63_RESULTS.json')
    p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n');print(p,sha256(p.read_bytes()).hexdigest())
