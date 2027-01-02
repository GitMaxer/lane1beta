"""R35 exact same-check patch reuse vs R34 full fallback on locked held."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_missing_ambiguity import run_panel,SEL_SHA,CAL_SHA,MANIFEST_SHA,sha
from .joint_source_model import run_joint_source_model,TriangleProducer,D,FACES
from .missing_ambiguity_witness import direct_robust_oracle,validate_constructive_pairs
from ..goa_orange_geometry.progressive_model_precision import encode
POLICY_SHA='456bba16f7320bc60ae182104ca2cedfe224378ad1077d92e6a8abf9ae1d8d27'

def compare(a,b):
    qa=a['records'];qb=b['records'];assert len(qa)==len(qb)
    for x,y in zip(qa,qb,strict=True):
        assert x['proof_semantic_sha']==y['proof_semantic_sha']
        assert all(x[k]==y[k]for k in ('certified','irreducible','robust_oracle_winner','witness_checks','witness_pairs','witness_pair_evaluations','transport_bytes','cell_bits','model_read_bytes','witness_interior_checks','witness_interior_proofs','witness_current_pairs','witness_best_points','witness_interior_locations'))
        assert x['witness_center_evaluations']-y['witness_center_evaluations']==y['witness_reused_center_rows']
        assert y['witness_hypothetical_packet_bytes']<=x['witness_hypothetical_packet_bytes']
        if y['witness_interior_checks']:assert y['witness_reused_center_rows']>0 and y['witness_recomputed_center_rows']>0
        if not y['witness_interior_attempts']:assert y['witness_reuse_retained_bytes']==0
    assert a['whole_unavailable_controls']==b['whole_unavailable_controls']

def synthetic():
    out=[]
    for n in (2,8,16,32):
      for scenario in ('interior_equal_corners','edge','corner','robust','single_missing'):
        p=np.full((n,FACES,3),1/3);p[:,0]=np.nan;x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D)
        if scenario=='interior_equal_corners':theta[-D:-D+2]=1.
        elif scenario=='edge':theta[-D:-D+2]=1.;theta[0]=1.5
        elif scenario=='corner':theta[0]=1.
        elif scenario=='single_missing':p[1:,0]=[1.,0.,0.];theta[-D:-D+2]=1.
        else:theta[-D:-D+2]=.01;theta[2]=8.;p[0,1]=[1.,0.,0.];p[1:,1]=[0.,1.,0.]
        planes=encode(theta,'column');av=np.ones(n,bool);oracle=direct_robust_oracle(x,theta,p,mean,scale,av,'source','target');known=np.isfinite(p).all(-1)
        for cap in (4,8):
          rows={};results={}
          for engine in ('gated_interior','gated_interior_reuse'):
            st=time.process_time_ns();r=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p,av),source_view='source',target_view='target',budget_bits=n*FACES*2*cap,policy='joint',coarse_depth=3,witness_policy='periodic4',witness_engine=engine)
            wall=(time.process_time_ns()-st)/1e6;results[engine]=r
            if r.irreducible_missing_witness:
                assert oracle.winner is None and len(r.witness_pairs)==n
                g=validate_constructive_pairs(p,known,x,theta,mean,scale,r.witness_best_vertices,r.witness_worst_vertices,r.witness_pairs,'source','target',best_points=r.witness_best_points)
                assert all(a>=l>0. for a,(_,_,l)in zip(g,r.witness_pairs,strict=True))
            rows[engine]=dict(winner=r.winner,proof=r.irreducible_missing_witness,transport=r.transport_bytes,checks=r.witness_checks,actions=len(r.actions),center_evaluations=r.witness_center_evaluations,pairs=r.witness_pair_evaluations,interior_attempts=r.witness_interior_attempts,interior_checks=r.witness_interior_checks,interior_proofs=r.witness_interior_proofs,
                reused_rows=r.witness_reused_center_rows,recomputed_rows=r.witness_recomputed_center_rows,retained_bytes=r.witness_reuse_retained_bytes,integrity_bytes=r.witness_reuse_integrity_bytes,retention_cpu_ms=r.witness_reuse_retention_cpu_ms,
                interior_cpu_ms=r.witness_interior_cpu_ms,witness_cpu_ms=r.witness_cpu_ms,online_cpu_ms=r.online_cpu_ms,wall_ms=wall,local_bytes=r.witness_local_numeric_bytes,hypothetical_packet_bytes=r.witness_hypothetical_packet_bytes)
          a,b=results.values()
          for k in ('winner','status','actions','transport_bytes','shared_gap_lower','witness_pairs','witness_best_points','witness_interior_locations','witness_pair_evaluations','witness_interior_attempts','witness_interior_checks','witness_interior_proofs'):assert getattr(a,k)==getattr(b,k),k
          assert a.witness_center_evaluations-b.witness_center_evaluations==b.witness_reused_center_rows
          out.append(dict(n=n,scenario=scenario,cap=cap,robust_oracle_winner=oracle.winner,rows=rows))
    return out

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    for f,h in ((base/'R35_CALL_LOCAL_FALLBACK_REUSE_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,synthetic=synthetic(),panels=[])
    for i,meta in enumerate(json.loads((p.shards/'manifest.json').read_text())['cases']):
        engines={}
        for engine in (('gated_interior','gated_interior_reuse')if i%2==0 else('gated_interior_reuse','gated_interior')):
            engines[engine]=run_panel(p.shards,meta,lock,engine)
        compare(engines['gated_interior'],engines['gated_interior_reuse']);result['panels'].append(engines)
        p.out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n');print('R35 reuse HELD',meta['seed'],meta['source'],len(engines['gated_interior_reuse']['records']),sum(x['witness_reused_center_rows']for x in engines['gated_interior_reuse']['records']),flush=True)
if __name__=='__main__':main()
