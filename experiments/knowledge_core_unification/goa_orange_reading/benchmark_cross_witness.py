"""R30 square-v-cross exact proof parity, locked actor-held WISDM."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from .benchmark_missing_ambiguity import run_panel,SEL_SHA,CAL_SHA,MANIFEST_SHA,sha
from .cross_witness_bounds import cross_witness_gaps
from .joint_source_model import combined_bounds,D,FACES
POLICY_SHA='6e5ab29bd0b2e26a9be86a316e8676c8f39228eec9905dfc90c35c322bd271b7'
def micro():
    rs=np.random.default_rng(30019);out=[]
    for n in (2,8,16,32,64,128):
        m=2*n;x=rs.normal(size=D);theta=rs.normal(size=D*D+D);rad=rs.random(D+1)*.01;L=rs.normal(size=m);H=L+rs.random(m);lo=rs.normal(size=(m,D));hi=lo+rs.random((m,D));fw=rs.random((m,FACES))
        args=(x,theta,rad,float(np.max(abs(theta))),L,H,fw,lo,hi)
        def square():return np.asarray(combined_bounds(*args,np.ones(m,bool)).shared_gap_lower)[:n,n:]
        def cross():return cross_witness_gaps(*args)
        funcs={'square':square,'cross':cross};times={k:[]for k in funcs};peaks={k:[]for k in funcs}
        for rep in range(7):
            results={}
            for k in (('square','cross')if rep%2==0 else('cross','square')):
                st=time.process_time_ns();a=funcs[k]();times[k].append((time.process_time_ns()-st)/1e6);results[k]=a
            assert results['square'].tobytes()==results['cross'].tobytes()
        for k,f in funcs.items():
            tracemalloc.start();f();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks[k].append(peak)
        out.append(dict(n=n,pairs_square=m*m,pairs_cross=n*n,median_cpu_ms={k:statistics.median(v)for k,v in times.items()},tracked_peak_bytes={k:max(v)for k,v in peaks.items()},exact_checks=7*n*n))
    return out
def compare(a,b):
    qa=a['records'];qb=b['records'];assert len(qa)==len(qb)
    for x,y in zip(qa,qb,strict=True):
        assert x['exact_result_sha']==y['exact_result_sha']
        assert all(x[k]==y[k]for k in ('certified','irreducible','robust_oracle_winner','witness_checks','witness_partial_max','witness_pairs','witness_hypothetical_packet_bytes','transport_bytes','cell_bits','model_read_bytes'))
        assert x['witness_pair_evaluations']==4*y['witness_pair_evaluations']
        assert x['witness_local_numeric_bytes']-y['witness_local_numeric_bytes']==24*x['candidates']**2*x['witness_checks']
    assert a['whole_unavailable_controls']==b['whole_unavailable_controls']
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    for f,h in ((base/'R30_CROSS_WITNESS_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,micro=micro(),panels=[])
    for i,meta in enumerate(json.loads((p.shards/'manifest.json').read_text())['cases']):
        engines={}
        for engine in (('square','cross')if i%2==0 else('cross','square')):
            engines[engine]=run_panel(p.shards,meta,lock,engine)
        compare(engines['square'],engines['cross']);result['panels'].append(engines)
        p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('R30 cross HELD',meta['seed'],meta['source'],len(engines['cross']['records']),flush=True)
if __name__=='__main__':main()
