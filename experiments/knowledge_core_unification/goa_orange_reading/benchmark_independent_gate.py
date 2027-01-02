"""R31 sufficiency-gated proof vs exact cross, locked actor-held WISDM."""
from __future__ import annotations
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from .benchmark_missing_ambiguity import run_panel,SEL_SHA,CAL_SHA,MANIFEST_SHA,sha
from .cross_witness_bounds import cross_witness_gaps
from .independent_witness_gate import center_gate,independent_witness_pairs
from .joint_source_model import D,FACES
POLICY_SHA='94e9feed4cb6688366903e7c09fb661ce5da699ad2ab5887f46813dd847b2649'
def micro():
    rs=np.random.default_rng(31019);out=[]
    for n in (4,16,64,128):
      for mode in ('negative','positive','fallback'):
        m=2*n;x=rs.normal(size=D);theta=rs.normal(size=D*D+D);rad=rs.random(D+1)*.01;L=rs.normal(size=m);H=L+rs.random(m);lo=rs.normal(size=(m,D));hi=lo+rs.random((m,D));fw=rs.random((m,FACES))
        if mode=='negative':L[:n]=-100.;H[:n]=-90.;L[n:]=10.;H[n:]=20.
        elif mode=='positive':L[:n]=100.;H[:n]=110.;L[n:]=-100.;H[n:]=-90.
        else:L[:n]=.01;H[:n]=.02;L[n:]=-.02;H[n:]=-.01;rad[:]=10.
        maxref=float(np.max(abs(theta)))
        def cross():
            gap=cross_witness_gaps(x,theta,rad,maxref,L,H,fw,lo,hi);return bool(np.all(np.any((gap>0)&~np.eye(n,dtype=bool),axis=1)))
        def gated():
            if not center_gate(L,H):return False,'negative'
            pair=independent_witness_pairs(x,theta,rad,maxref,L,H,lo,hi)
            if len(pair)==n:return True,'positive'
            return cross(),'fallback'
        times={'cross':[],'gated':[]}
        for rep in range(7):
            vals={}
            for e in (('cross','gated')if rep%2==0 else('gated','cross')):
                st=time.process_time_ns();a=cross()if e=='cross'else gated();times[e].append((time.process_time_ns()-st)/1e6);vals[e]=a
            assert vals['cross']==vals['gated'][0] and vals['gated'][1]==mode
        out.append(dict(n=n,mode=mode,median_cpu_ms={k:statistics.median(v)for k,v in times.items()},exact_checks=7))
    return out
def compare(a,b):
    qa=a['records'];qb=b['records'];assert len(qa)==len(qb)
    for x,y in zip(qa,qb,strict=True):
        assert x['ordinary_result_sha']==y['ordinary_result_sha']
        assert all(x[k]==y[k]for k in ('certified','irreducible','robust_oracle_winner','witness_checks','witness_pairs','witness_hypothetical_packet_bytes','transport_bytes','cell_bits','model_read_bytes'))
        assert y['witness_checks']==sum(y[k]for k in ('witness_negative_gates','witness_positive_gates','witness_fallback_gates'))
        assert x['witness_pair_evaluations']==x['witness_checks']*x['candidates']**2
        assert y['witness_pair_evaluations']==y['witness_fallback_gates']*y['candidates']**2
        assert y['witness_pair_evaluations']<=x['witness_pair_evaluations']
    assert a['whole_unavailable_controls']==b['whole_unavailable_controls']
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    for f,h in ((base/'R31_INDEPENDENT_GATE_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,micro=micro(),panels=[])
    for i,meta in enumerate(json.loads((p.shards/'manifest.json').read_text())['cases']):
        engines={}
        for engine in (('cross','gated')if i%2==0 else('gated','cross')):
            engines[engine]=run_panel(p.shards,meta,lock,engine)
        compare(engines['cross'],engines['gated']);result['panels'].append(engines)
        p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('R31 gate HELD',meta['seed'],meta['source'],len(engines['gated']['records']),sum(x['witness_negative_gates']for x in engines['gated']['records']),sum(x['witness_positive_gates']for x in engines['gated']['records']),flush=True)
if __name__=='__main__':main()
