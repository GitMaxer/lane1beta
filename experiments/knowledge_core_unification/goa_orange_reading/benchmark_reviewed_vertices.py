"""R32 exact reviewed synthetic vertex preparation, locked WISDM."""
from __future__ import annotations
import argparse,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from .benchmark_missing_ambiguity import run_panel,SEL_SHA,CAL_SHA,MANIFEST_SHA,sha
from .reviewed_witness_vertices import reviewed_synthetic,reviewed_fast_bounds,reviewed_coordinate_box
from .joint_source_model import D,FACES,center_model,coordinate_box
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import encode_triangle_wire
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
POLICY_SHA='4e1b10f95910b586a2891d22135db18bb32f6852f8c20a8fd5110509af35a4bf'
def micro():
    rs=np.random.default_rng(32019);out=[]
    for n in (2,8,16,32,64,128):
        k=rs.random((n,FACES))>.3;d=np.where(k,rs.integers(0,17,(n,FACES)),0)
        c=np.array([[int(rs.integers(0,1<<(2*int(z))))for z in row]for row in d],np.int64)
        cells=tuple(TriangleEnvelope(tuple(map(int,x)),tuple(map(int,y)),engine='vectorized')for x,y in zip(d,c,strict=True))
        best=tuple(map(int,rs.integers(0,3,FACES)));worst=tuple(map(int,rs.integers(0,3,FACES)))
        prep=PreparedDirectedScore(center_model(np.r_[rs.normal(size=D*D),rs.random(D)],'source','target'),rs.normal(size=D),np.zeros(D),np.ones(D))
        def stock():
            vc=tuple(triangular_envelope(np.eye(3)[i:i+1],np.array([16]),engine='vectorized').codes[0]for i in range(3));aug=[]
            for choice in (worst,best):
                for i,cell in enumerate(cells):
                    dd=list(cell.depths);cc=list(cell.codes)
                    for j in np.flatnonzero(~k[i]):j=int(j);dd[j]=16;cc[j]=vc[choice[j]]
                    aug.append(TriangleEnvelope(tuple(dd),tuple(cc),engine='vectorized'))
            aug=tuple(aug);return np.stack([z.vertices for z in aug]),tuple(map(encode_triangle_wire,aug)),fast_bounds(prep,aug),coordinate_box(prep,aug)
        def reuse():
            b=reviewed_synthetic(cells,k,best,worst,d,c);return b.vertices,b.packets,reviewed_fast_bounds(prep,b),reviewed_coordinate_box(prep,b)
        funcs={'stock':stock,'reuse':reuse};tim={e:[]for e in funcs};peaks={}
        for rep in range(7):
            vals={}
            for e in (('stock','reuse')if rep%2==0 else('reuse','stock')):
                st=time.process_time_ns();vals[e]=funcs[e]();tim[e].append((time.process_time_ns()-st)/1e6)
            a,b=vals.values();assert a[0].tobytes()==b[0].tobytes() and a[1:3]==b[1:3] and all(x.tobytes()==y.tobytes()for x,y in zip(a[3],b[3],strict=True))
        for e,f in funcs.items():
            tracemalloc.start();f();_,peaks[e]=tracemalloc.get_traced_memory();tracemalloc.stop()
        out.append(dict(n=n,median_cpu_ms={e:statistics.median(v)for e,v in tim.items()},tracked_peak_bytes=peaks,vertex_checks=7*2*n*FACES*9,center_score_checks=7*2*n*4))
    return out
def compare(a,b):
    qa=a['records'];qb=b['records'];assert len(qa)==len(qb)
    for x,y in zip(qa,qb,strict=True):
        assert x['exact_result_sha']==y['exact_result_sha']
        assert all(x[k]==y[k]for k in ('certified','irreducible','robust_oracle_winner','witness_checks','witness_pairs','witness_hypothetical_packet_bytes','transport_bytes','cell_bits','model_read_bytes','witness_pair_evaluations','witness_local_numeric_bytes','witness_negative_gates','witness_positive_gates','witness_fallback_gates'))
        assert x['witness_geometry_review_bytes']==0
        if y['witness_checks']:assert y['witness_geometry_review_bytes']>0
        else:assert y['witness_geometry_review_bytes']==0
    assert a['whole_unavailable_controls']==b['whole_unavailable_controls']
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    for f,h in ((base/'R32_REVIEWED_VERTEX_REUSE_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,micro=micro(),panels=[])
    for i,meta in enumerate(json.loads((p.shards/'manifest.json').read_text())['cases']):
        engines={}
        for engine in (('gated','gated_reuse')if i%2==0 else('gated_reuse','gated')):
            engines[engine]=run_panel(p.shards,meta,lock,engine)
        compare(engines['gated'],engines['gated_reuse']);result['panels'].append(engines)
        p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('R32 reviewed HELD',meta['seed'],meta['source'],len(engines['gated_reuse']['records']),flush=True)
if __name__=='__main__':main()
