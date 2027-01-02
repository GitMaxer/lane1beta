"""Summarize complete locked R27 actual WISDM numerical certificate outcomes."""
import argparse,json,statistics
from pathlib import Path
import numpy as np

def summary(result):
    panels=result['panels']
    if len(panels)!=12:raise ValueError('require all twelve completed WISDM panels')
    rows=[v for p in panels for v in p['records']];out={}
    for phase in ('cal','held'):
        out[phase]={}
        for variant in ('full','facet_missing'):
            out[phase][variant]={}
            for cap in (4,8):
                out[phase][variant][str(cap)]={}
                for policy in ('bulk16','fixed16','fixed8','joint'):
                    q=[r for r in rows if (r['phase'],r['variant'],r['cap'],r['policy'])==(phase,variant,cap,policy)]
                    def mean(k):return statistics.mean(r[k]for r in q)
                    def median(k):return statistics.median(r[k]for r in q)
                    transport=statistics.mean(r['unique_model_read_bytes']+r['model_command_bytes']+(r['cell_final_wire_bytes']if policy=='bulk16'else r['cell_command_bytes'])for r in q)
                    epochs=np.asarray([r['tiers']for r in q])
                    out[phase][variant][str(cap)][policy]=dict(n=len(q),cert=sum(r['certified']for r in q),independent_cert=sum(r['independent_certified']for r in q),
                      paired_cert_match=sum(r['numeric_correct_pair']for r in q),reference_pair_match=sum(r['reference_correct_pair']for r in q),mean_possible=mean('possible'),
                      mean_cell_bits=mean('logical_cell_bits'),mean_cell_commands=mean('cell_command_bytes'),mean_final_cell=mean('cell_final_wire_bytes'),
                      mean_model_commands=mean('model_command_bytes'),mean_model_read=mean('unique_model_read_bytes'),mean_repeated_model_decode=mean('repeated_model_decode_bytes'),
                      mean_resident_model=mean('resident_model_bytes'),mean_total_wire_proxy=mean('total_wire_proxy'),mean_transport_without_final_duplicate=transport,
                      mean_direct_target_FP64=mean('direct_normalized_target_bytes'),mean_direct_raw_probabilities=mean('direct_raw_probability_bytes'),
                      median_cpu_ms=median('total_cpu_ms'),median_direct_ms=median('direct_numeric_score_ms'),mean_model_rounds=mean('model_rounds'),mean_cell_rounds=mean('cell_rounds'),
                      mean_center_evaluations=mean('center_evaluations'),mean_pair_evaluations=mean('pair_evaluations'),
                      all8=int(np.all(epochs==8,axis=1).sum()),all16=int(np.all(epochs==16,axis=1).sum()),
                      certificate_bound_checks=sum(r['bound_checks']for r in q),model_radius_checks=sum(r['actual_model_radius_checks']for r in q),
                      min_gap_margin=min(r['minimum_gap_margin']for r in q if r['minimum_gap_margin']is not None))
    whole=[r for p in panels for r in p['whole_unavailable_controls']]
    return dict(policy_sha=result['policy_sha'],numeric_partitions=out,records=len(rows),whole_unavailable_controls=len(whole),whole_unavailable_refused=sum(r['winner']is None for r in whole),
                total_pair_and_score_bound_checks=sum(r['bound_checks']for r in rows+whole),total_model_radius_checks=sum(r['actual_model_radius_checks']for r in rows+whole),
                all_models_converged=sum(p['converged']for p in panels),source_manifest_sha=result['manifest_sha'])
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(json.dumps(summary(json.loads(a.input.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
