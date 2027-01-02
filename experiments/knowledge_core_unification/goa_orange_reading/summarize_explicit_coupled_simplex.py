"""Aggregate R36 controlled explicit law results; no actual source claims."""
import json,statistics
from pathlib import Path
def main():
 d=Path(__file__).parent;r=json.loads((d/'R36_EXPLICIT_COUPLED_SIMPLEX_RESULTS.json').read_text());q=r['records']
 def sm(a):
    keys=('law_initial_audit_bytes','law_initial_audit_cpu_ms','owner_build_cpu_ms','law_issue_full_audit_bytes','law_issue_known_prefix_bytes','law_issue_cpu_ms','law_requal_full_audit_bytes','law_requal_known_prefix_bytes','law_requal_cpu_ms','oracle_known_audit_bytes','oracle_known_audit_cpu_ms','source_packet_bytes','model_read_bytes','coupled_witness_cpu_ms','product_witness_cpu_ms','coupled_direct_cpu_ms','product_direct_cpu_ms','coupled_hypothetical_packet_bytes','product_hypothetical_packet_bytes','coupled_local_numeric_bytes','product_local_numeric_bytes')
    return dict(n=len(a),coupled_proofs=sum(x['coupled_proof']for x in a),product_proofs=sum(x['product_proof']for x in a),coupled_direct_winners=sum(x['coupled_direct_winner'] is not None for x in a),product_direct_winners=sum(x['product_direct_winner'] is not None for x in a),
      product_outside_scope_false_refusal=sum(x['product_out_of_scope_false_refusal']for x in a),product_world_jointly_legal=sum(x['product_world_jointly_legal'] is True for x in a),coupled_pair_checks=sum(x['coupled_pair_checks']for x in a),product_pair_checks=sum(x['product_pair_checks']for x in a),
      interval_checks=sum(x['direct_interval_checks']for x in a),mean={k:statistics.mean(x[k]for x in a)for k in keys})
 out=dict(scope='explicit controlled synthetic law only',all=sm(q),by_scenario={s:sm([x for x in q if x['scenario']==s])for s in sorted(set(x['scenario']for x in q))},by_n={str(n):sm([x for x in q if x['n']==n])for n in sorted(set(x['n']for x in q))},controls=r['controls'])
 (d/'R36_EXPLICIT_COUPLED_SIMPLEX_SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
