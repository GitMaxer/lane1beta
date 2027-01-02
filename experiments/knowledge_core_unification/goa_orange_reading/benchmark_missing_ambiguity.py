"""R29 locked HELD missing completion witness vs exact baseline."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .benchmark_hybrid_source_prefix import fit_phase,policy_args,audit,MANIFEST_SHA,D,FACES
from .joint_source_model import run_joint_source_model,TriangleProducer
from .missing_ambiguity_witness import direct_robust_oracle,validate_constructive_pairs
POLICY_SHA='e75ce980b65e218d2d67e3a07dcf33635b58c2e32089666feb32556b4fcc8fdc'
SEL_SHA='e33b07d15a8d2ce4691269419e3ac6fe66b2ef06e39e55ef20b1fe2e0550367e'
CAL_SHA='1f53a1eab283053e53f1ffe2ba0401e4f2fc968e2e84da95d69b7c6f35a470fd'
ARMS=('none','initial','periodic4')
VARIANTS=('full','single_missing','all_one_missing','all_two_missing')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(a,b):
    for k in ('actions','transport_bytes','unique_model_read_bytes','cell_bits','tiers','depths','codes','winner','possible','shared_gap_lower','lower','upper'):
        assert getattr(a,k)==getattr(b,k),k
def run_panel(root,meta,lock,engine=None):
    extra={} if engine is None else dict(witness_engine=engine)
    S,X,Y,Yp,ym,ys,m,planes,t,fit,sel,digest=fit_phase(root,meta,'held',lock['model_digests'][f"{meta['seed']}:{meta['source']}"]);records=[];unavailable=[]
    actors=S['held_g'];k=np.isin(S['held_a'],meta['known'])
    for actor in sorted(set(actors[k]))[:2]:
        ids=np.flatnonzero((actors==actor)&k);n=len(ids)
        if n<2:continue
        for qi in ids[:3]:
            q=X['held'][qi];raw=Yp['held'][ids];pair=int(np.flatnonzero(ids==qi)[0]);avail=np.ones(n,bool)
            ts=[]
            for _ in range(5):
                st=time.process_time_ns();target=((raw@_SIMPLEX).reshape(n,D)-ym)/ys;truth=m.score(q[None,:],target,source_view=meta['source'],target_view=meta['target'])[0];ts.append((time.process_time_ns()-st)/1e6)
            direct_ms=statistics.median(ts)
            for variant in VARIANTS:
                points=raw.copy();facets=(np.arange(n)+int(qi)+int(meta['seed']))%FACES
                if variant=='single_missing':
                    idx=(int(qi)+int(meta['seed']))%n;points[idx,(int(qi)+int(meta['seed']))%FACES]=np.nan
                if variant in ('all_one_missing','all_two_missing'):points[np.arange(n),facets]=np.nan
                if variant=='all_two_missing':points[np.arange(n),(facets+3)%FACES]=np.nan
                known=np.isfinite(points).all(axis=2)
                st=time.process_time_ns();oracle=direct_robust_oracle(q,t,points,ym,ys,avail,meta['source'],meta['target']);oracle_ms=(time.process_time_ns()-st)/1e6
                assert np.all(np.asarray(oracle.lower)<=truth)and np.all(truth<=np.asarray(oracle.upper))
                if oracle.winner is not None:assert oracle.winner==int(np.argmin(truth))
                for cap in (4,8):
                    args=policy_args(lock['selected'][str(cap)]);baseline=None
                    for arm in ARMS:
                        r=run_joint_source_model(q,ym,ys,planes,TriangleProducer(points,avail),source_view=meta['source'],target_view=meta['target'],budget_bits=n*FACES*2*cap,**args,witness_policy=arm,**extra)
                        a=audit(r,truth,planes,t,avail,args['policy'],n)
                        gaps=()
                        if arm=='none':baseline=r
                        elif r.irreducible_missing_witness:
                            assert oracle.winner is None and baseline.winner is None and r.winner is None
                            assert len(r.witness_pairs)==n and r.status=='irreducible_missing_cell_ambiguity'
                            gaps=validate_constructive_pairs(points,known,q,t,ym,ys,r.witness_best_vertices,r.witness_worst_vertices,r.witness_pairs,meta['source'],meta['target'],best_points=r.witness_best_points)
                            assert all(g>=l for g,(_,_,l)in zip(gaps,r.witness_pairs,strict=True))
                        else:compare(r,baseline)
                        if variant=='full':assert r.witness_checks==0
                        checks={}
                        if engine is not None:
                            exact=('status','winner','independent_winner','possible','lower','upper','shared_gap_lower','center_lower','center_upper','tiers','depths','codes','model_wire','cell_round_wire','actions','cell_bits','cell_final_wire_bytes','cell_rounds','model_rounds','unique_model_read_bytes','initial_cell_packets','transport_bytes','irreducible_missing_witness','witness_pairs','witness_best_vertices','witness_worst_vertices','witness_checks','witness_partial_max','witness_center_evaluations','witness_hypothetical_packet_bytes')
                            checks['exact_result_sha']=hashlib.sha256(repr(tuple(getattr(r,k)for k in exact)).encode()).hexdigest()
                            ordinary=tuple(k for k in exact if k not in ('witness_pairs','witness_partial_max'))
                            checks['ordinary_result_sha']=hashlib.sha256(repr(tuple(getattr(r,k)for k in ordinary)).encode()).hexdigest()
                            checks.update(witness_negative_gates=r.witness_negative_gates,witness_positive_gates=r.witness_positive_gates,witness_fallback_gates=r.witness_fallback_gates)
                            checks.update(witness_geometry_setup_cpu_ms=r.witness_geometry_setup_cpu_ms,witness_geometry_review_bytes=r.witness_geometry_review_bytes,witness_geometry_array_bytes=r.witness_geometry_array_bytes)
                            checks.update(witness_current_pairs=r.witness_current_pairs,witness_excluded_rows=r.witness_excluded_rows,witness_context_bytes=r.witness_context_bytes,witness_context_cpu_ms=r.witness_context_cpu_ms)
                            checks.update(witness_best_points=r.witness_best_points,witness_interior_locations=r.witness_interior_locations,witness_interior_attempts=r.witness_interior_attempts,witness_interior_checks=r.witness_interior_checks,witness_interior_proofs=r.witness_interior_proofs,witness_interior_improved_facets=r.witness_interior_improved_facets,witness_interior_logical_bytes=r.witness_interior_logical_bytes,witness_interior_cpu_ms=r.witness_interior_cpu_ms)
                            checks.update(witness_reused_center_rows=r.witness_reused_center_rows,witness_recomputed_center_rows=r.witness_recomputed_center_rows,witness_reuse_retained_bytes=r.witness_reuse_retained_bytes,witness_reuse_integrity_bytes=r.witness_reuse_integrity_bytes,witness_reuse_retention_cpu_ms=r.witness_reuse_retention_cpu_ms)
                            meaning=tuple(k for k in exact if k not in ('witness_center_evaluations','witness_hypothetical_packet_bytes'))+('witness_current_pairs','witness_best_points','witness_interior_locations','witness_negative_gates','witness_positive_gates','witness_fallback_gates','witness_interior_attempts','witness_interior_checks','witness_interior_proofs','witness_interior_improved_facets','witness_pair_evaluations')
                            checks['proof_semantic_sha']=hashlib.sha256(repr(tuple(getattr(r,k)for k in meaning)).encode()).hexdigest()
                            if r.witness_current_pairs:
                                assert all(i not in r.possible and i!=j and r.shared_gap_lower[i][j]==g>0. for i,j,g in r.witness_current_pairs)
                            if engine in ('gated_reuse','gated_exclusion','gated_interior','gated_interior_reuse'):
                                ordinary_only=tuple(k for k in exact if not k.startswith('witness_') and k not in ('irreducible_missing_witness','status'))
                                checks['ordinary_only_sha']=hashlib.sha256(repr(tuple(getattr(r,k)for k in ordinary_only)).encode()).hexdigest()
                                checks.update(actions=r.actions,model_wire_hex=r.model_wire.hex(),cell_round_hex=r.cell_round_wire.hex(),initial_packets_hex=tuple(v.hex()for v in r.initial_cell_packets))
                        records.append(dict(actor=int(actor),query_index=int(qi),candidates=n,observed_pair=pair,variant=variant,cap=cap,arm=arm,
                            certified=r.winner is not None,reference_correct_pair=a['exact_numeric_winner']==pair,robust_oracle_winner=oracle.winner,
                            possible=len(r.possible),irreducible=r.irreducible_missing_witness,witness_checks=r.witness_checks,witness_partial_max=r.witness_partial_max,
                            witness_pairs=len(r.witness_pairs),witness_minimum_certified_gap=min((x[2]for x in r.witness_pairs),default=None),
                            witness_minimum_constructive_gap=min(gaps,default=None),witness_center_evaluations=r.witness_center_evaluations,witness_pair_evaluations=r.witness_pair_evaluations,
                            witness_hypothetical_packet_bytes=r.witness_hypothetical_packet_bytes,witness_local_numeric_bytes=r.witness_local_numeric_bytes,witness_cpu_ms=r.witness_cpu_ms,
                            cell_bits=r.cell_bits,initial_packet_bytes=r.initial_cell_wire_bytes,source_round_bytes=len(r.cell_round_wire),model_read_bytes=r.unique_model_read_bytes,
                            model_command_bytes=len(r.model_wire),transport_bytes=r.transport_bytes,online_cpu_ms=r.online_cpu_ms,total_cpu_ms=r.total_cpu_ms,direct_numeric_cpu_ms=direct_ms,
                            direct_robust_oracle_cpu_ms=oracle_ms,cell_rounds=r.cell_rounds,model_rounds=r.model_rounds,**a,**checks))
            if not unavailable:
                avail[-1]=False;args=policy_args(lock['selected']['4'])
                for arm in ARMS:
                    r=run_joint_source_model(q,ym,ys,planes,TriangleProducer(raw,avail),source_view=meta['source'],target_view=meta['target'],budget_bits=n*FACES*2*4,**args,witness_policy=arm,**extra)
                    a=audit(r,truth,planes,t,avail,args['policy'],n)
                    assert r.status=='unavailable_candidate'and r.winner is None and r.witness_checks==0
                    unavailable.append(dict(arm=arm,candidates=n,unavailable_index=n-1,**a))
    return dict(seed=meta['seed'],source=meta['source'],target=meta['target'],model_digest=digest,records=records,whole_unavailable_controls=unavailable)
def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args()
    base=Path(__file__).parent
    for f,h in ((base/'R29_IRREDUCIBLE_MISSING_WITNESS_PROTOCOL.json',POLICY_SHA),(base/'R28_HYBRID_CAL_SELECTION.json',SEL_SHA),(base/'R28_HYBRID_CAL_RESULTS.json',CAL_SHA),(p.shards/'manifest.json',MANIFEST_SHA)):
        if sha(f)!=h:raise ValueError(f'locked source changed: {f.name}')
    lock=json.loads((base/'R28_HYBRID_CAL_SELECTION.json').read_text());result=dict(policy_sha=POLICY_SHA,selection_sha=SEL_SHA,manifest_sha=MANIFEST_SHA,panels=[])
    for meta in json.loads((p.shards/'manifest.json').read_text())['cases']:
        r=run_panel(p.shards,meta,lock);result['panels'].append(r);p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('R29 held',meta['seed'],meta['source'],len(r['records']),sum(x['irreducible']for x in r['records']),flush=True)
if __name__=='__main__':main()
