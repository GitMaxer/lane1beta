"""R33 current exclusions + rectangular constructive witness, locked WISDM."""
from __future__ import annotations
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from .benchmark_missing_ambiguity import run_panel,SEL_SHA,CAL_SHA,MANIFEST_SHA,sha
from .joint_source_model import run_joint_source_model,TriangleProducer,D,FACES
from .missing_ambiguity_witness import direct_robust_oracle,validate_constructive_pairs
from ..goa_orange_geometry.progressive_model_precision import encode
POLICY_SHA='fe25d619768c368dc5439b9ecdc3482ecb85fd69659ce39cc198866acf82d508'
def compare(a,b):
    qa=a['records'];qb=b['records'];assert len(qa)==len(qb)
    for x,y in zip(qa,qb,strict=True):
        assert all(x[k]==y[k]for k in ('certified','robust_oracle_winner','initial_packet_bytes'))
        assert not x['irreducible'] or y['irreducible']
        if not y['irreducible'] or len(x['actions'])==len(y['actions']):
            assert x['ordinary_only_sha']==y['ordinary_only_sha'] or (y['irreducible']and not x['irreducible']and x['actions']==y['actions']and x['transport_bytes']==y['transport_bytes'])
        else:
            assert len(y['actions'])<len(x['actions'])and x['actions'][:len(y['actions'])]==y['actions']
            assert x['model_wire_hex'].startswith(y['model_wire_hex'])and x['cell_round_hex'].startswith(y['cell_round_hex'])
            assert x['initial_packets_hex']==y['initial_packets_hex']and y['transport_bytes']<=x['transport_bytes']
        assert y['witness_pair_evaluations']<=x['witness_pair_evaluations']
        if y['irreducible']:assert y['robust_oracle_winner'] is None and y['witness_pairs']==y['candidates']
    assert a['whole_unavailable_controls']==b['whole_unavailable_controls']

def synthetic():
    out=[];rng=np.random.default_rng(33019);x=np.zeros(D);x[0]=1.;mean=np.zeros(D);scale=np.ones(D);theta=np.zeros(D*D+D);theta[0]=1.;theta[2]=8.;planes=encode(theta,'column')
    for n in (16,64,128):
      for scenario in ('excluded_many','all_possible','robust'):
        p=np.full((n,FACES,3),1/3);p[:,0]=np.nan
        if scenario=='excluded_many':p[:2,1]=[1.,0.,0.];p[2:,1]=[0.,1.,0.]
        elif scenario=='robust':p[0,1]=[1.,0.,0.];p[1:,1]=[0.,1.,0.]
        else:p[:,1]=[1.,0.,0.]
        av=np.ones(n,bool);oracle=direct_robust_oracle(x,theta,p,mean,scale,av,'source','target');known=np.isfinite(p).all(-1)
        for cap in (4,8):
          rows={}
          for engine in ('gated_reuse','gated_exclusion'):
            st=time.process_time_ns();r=run_joint_source_model(x,mean,scale,planes,TriangleProducer(p,av),source_view='source',target_view='target',budget_bits=n*FACES*2*cap,policy='joint',coarse_depth=3,witness_policy='periodic4',witness_engine=engine)
            wall=(time.process_time_ns()-st)/1e6
            if r.irreducible_missing_witness:
                assert oracle.winner is None and len(r.witness_pairs)==n
                g=validate_constructive_pairs(p,known,x,theta,mean,scale,r.witness_best_vertices,r.witness_worst_vertices,r.witness_pairs,'source','target')
                assert all(a>=l>0. for a,(_,_,l)in zip(g,r.witness_pairs,strict=True))
                assert all(i not in r.possible and r.shared_gap_lower[i][j]==l>0. for i,j,l in r.witness_current_pairs)
            rows[engine]=dict(winner=r.winner,proof=r.irreducible_missing_witness,possible=len(r.possible),transport=r.transport_bytes,checks=r.witness_checks,center_evaluations=r.witness_center_evaluations,pairs=r.witness_pair_evaluations,excluded_rows=r.witness_excluded_rows,current_pairs=len(r.witness_current_pairs),geometry_setup_ms=r.witness_geometry_setup_cpu_ms,context_ms=r.witness_context_cpu_ms,witness_cpu_ms=r.witness_cpu_ms,online_cpu_ms=r.online_cpu_ms,wall_ms=wall,local_bytes=r.witness_local_numeric_bytes,context_bytes=r.witness_context_bytes)
          a,b=rows.values();assert a['winner']==b['winner']and (not a['proof']or b['proof'])and b['transport']<=a['transport']and b['pairs']<=a['pairs']
          out.append(dict(n=n,scenario=scenario,cap=cap,robust_oracle_winner=oracle.winner,rows=rows))
    return out

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();base=Path(__file__).parent
    for f,h in ((base/'R33_CURRENT_EXCLUSION_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,synthetic=synthetic(),panels=[])
    for i,meta in enumerate(json.loads((p.shards/'manifest.json').read_text())['cases']):
        engines={}
        for engine in (('gated_reuse','gated_exclusion')if i%2==0 else('gated_exclusion','gated_reuse')):
            engines[engine]=run_panel(p.shards,meta,lock,engine)
        compare(engines['gated_reuse'],engines['gated_exclusion']);result['panels'].append(engines)
        p.out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n');print('R33 current HELD',meta['seed'],meta['source'],len(engines['gated_exclusion']['records']),sum(x['witness_excluded_rows']for x in engines['gated_exclusion']['records']),flush=True)
if __name__=='__main__':main()
