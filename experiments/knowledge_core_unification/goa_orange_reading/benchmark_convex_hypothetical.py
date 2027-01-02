"""R34 legal convex noncorner fallback vs exact current corner witness."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_missing_ambiguity import run_panel,SEL_SHA,CAL_SHA,MANIFEST_SHA,sha
from .joint_source_model import run_joint_source_model,TriangleProducer,D,FACES
from .missing_ambiguity_witness import direct_robust_oracle,validate_constructive_pairs
from ..goa_orange_geometry.progressive_model_precision import encode
POLICY_SHA='4e4100f0883381cbec1abd7096bb4ef0d5b348c66f9adebb8a5430aa99ec3218'

def compare(a,b):
    qa=a['records'];qb=b['records'];assert len(qa)==len(qb)
    for x,y in zip(qa,qb,strict=True):
        assert all(x[k]==y[k]for k in ('certified','robust_oracle_winner','initial_packet_bytes'))
        assert not x['irreducible'] or y['irreducible']
        if not y['irreducible'] or len(x['actions'])==len(y['actions']):
            assert x['ordinary_only_sha']==y['ordinary_only_sha']
        else:
            assert len(y['actions'])<len(x['actions'])and x['actions'][:len(y['actions'])]==y['actions']
            assert x['model_wire_hex'].startswith(y['model_wire_hex'])and x['cell_round_hex'].startswith(y['cell_round_hex'])
            assert x['initial_packets_hex']==y['initial_packets_hex']and y['transport_bytes']<=x['transport_bytes']
        assert y['witness_interior_checks']<=y['witness_interior_attempts']<=y['witness_checks']
        if y['irreducible']:
            assert y['robust_oracle_winner'] is None and y['witness_pairs']==y['candidates']
            if y['witness_interior_proofs']:assert y['witness_best_points']
        else:assert y['witness_interior_proofs']==0
    assert a['whole_unavailable_controls']==b['whole_unavailable_controls']

def synthetic():
    out=[]
    for n in (2,8,16,32):
      for scenario in ('interior_equal_corners','edge','corner','robust'):
        p=np.full((n,FACES,3),1/3);p[:,0]=np.nan;x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D)
        if scenario=='interior_equal_corners':theta[-D:-D+2]=1.
        elif scenario=='edge':theta[-D:-D+2]=1.;theta[0]=1.5
        elif scenario=='corner':theta[0]=1.
        else:theta[-D:-D+2]=.01;theta[2]=8.;p[0,1]=[1.,0.,0.];p[1:,1]=[0.,1.,0.]
        planes=encode(theta,'column');av=np.ones(n,bool);oracle=direct_robust_oracle(x,theta,p,mean,scale,av,'source','target');known=np.isfinite(p).all(-1)
        for cap in (4,8):
          rows={}
          for engine in ('gated_exclusion','gated_interior'):
            st=time.process_time_ns();r=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p,av),source_view='source',target_view='target',budget_bits=n*FACES*2*cap,policy='joint',coarse_depth=3,witness_policy='periodic4',witness_engine=engine)
            wall=(time.process_time_ns()-st)/1e6
            if r.irreducible_missing_witness:
                assert oracle.winner is None and len(r.witness_pairs)==n
                g=validate_constructive_pairs(p,known,x,theta,mean,scale,r.witness_best_vertices,r.witness_worst_vertices,r.witness_pairs,'source','target',best_points=r.witness_best_points)
                assert all(a>=l>0. for a,(_,_,l)in zip(g,r.witness_pairs,strict=True))
            rows[engine]=dict(winner=r.winner,proof=r.irreducible_missing_witness,transport=r.transport_bytes,checks=r.witness_checks,actions=len(r.actions),center_evaluations=r.witness_center_evaluations,pairs=r.witness_pair_evaluations,interior_attempts=r.witness_interior_attempts,interior_checks=r.witness_interior_checks,interior_proofs=r.witness_interior_proofs,improved_facets=r.witness_interior_improved_facets,interior_locations=r.witness_interior_locations,best_points=r.witness_best_points,interior_cpu_ms=r.witness_interior_cpu_ms,witness_cpu_ms=r.witness_cpu_ms,online_cpu_ms=r.online_cpu_ms,wall_ms=wall,local_bytes=r.witness_local_numeric_bytes,interior_logical_bytes=r.witness_interior_logical_bytes)
          a,b=rows.values();assert a['winner']==b['winner']and (not a['proof']or b['proof'])and b['transport']<=a['transport']
          if scenario=='interior_equal_corners':assert not a['proof']and b['proof']and b['interior_proofs']==1
          if scenario=='corner':assert a['proof'] and b['proof']and b['interior_attempts']==0
          if scenario=='robust':assert a['winner']==0 and b['winner']==0 and not b['proof']
          out.append(dict(n=n,scenario=scenario,cap=cap,robust_oracle_winner=oracle.winner,rows=rows))
    return out

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    for f,h in ((base/'R34_CONVEX_HYPOTHETICAL_MINIMUM_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,synthetic=synthetic(),panels=[])
    for i,meta in enumerate(json.loads((p.shards/'manifest.json').read_text())['cases']):
        engines={}
        for engine in (('gated_exclusion','gated_interior')if i%2==0 else('gated_interior','gated_exclusion')):
            engines[engine]=run_panel(p.shards,meta,lock,engine)
        compare(engines['gated_exclusion'],engines['gated_interior']);result['panels'].append(engines)
        p.out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n');print('R34 convex HELD',meta['seed'],meta['source'],len(engines['gated_interior']['records']),sum(x['witness_interior_checks']for x in engines['gated_interior']['records']),sum(x['witness_interior_proofs']for x in engines['gated_interior']['records']),flush=True)
if __name__=='__main__':main()
