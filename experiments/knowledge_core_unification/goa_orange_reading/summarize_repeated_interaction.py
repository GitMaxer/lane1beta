"""R20 compact derived comparisons from fixed raw benchmark."""
import argparse,json,statistics
from pathlib import Path

def ratio(a,b):return a/b if b else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 r=json.loads(a.input.read_text());out=[]
 for panel in r['panels']:
  arms=panel['arms'];anchor=arms['anchor_R20'];rows={}
  for regime,z in anchor['regimes'].items():
   d=arms['direct']['regimes'][regime];prep=[(k,v,v['regimes'][regime])for k,v in arms.items()if k not in ('direct','anchor_R20')]
   best_cold=min(prep,key=lambda t:t[2]['cold_sequence_cpu_ms']);best_prepared=min(prep,key=lambda t:t[2]['mean_batch_cpu_ms'])
   # Logical cold sequence proxy explicitly charges anchor metadata write,
   # and one cold setup source+retained numeric write for prepared readers.
   proxies={}
   for k,v in arms.items():
    x=v['regimes'][regime];written=x['anchor_bytes_max']if k=='anchor_R20'else v['retained_prepared']
    proxies[k]=x['logical_score_byte_proxy']/x['sequences']+v['setup_source_bytes']+written
   rows[regime]=dict(sequences=z['sequences'],items=z['items'],anchor_retained=z['anchor_bytes_max'],energy16_retained=arms['energy16']['retained_prepared'],
                    anchor_cold_cpu_ms=z['cold_sequence_cpu_ms'],direct_cold_cpu_ms=d['cold_sequence_cpu_ms'],
                    best_prepared_cold=best_cold[0],best_prepared_cold_cpu_ms=best_cold[2]['cold_sequence_cpu_ms'],
                    best_already_prepared=best_prepared[0],best_already_prepared_cpu_ms=best_prepared[2]['mean_batch_cpu_ms'],
                    anchor_later_score_cpu_ms=z['median_later_score_cpu_ms'],direct_later_score_cpu_ms=d['median_later_score_cpu_ms'],
                    source_first_anchor=z['source_first'],source_later_anchor=z['source_later'],source_first_direct=d['source_first'],source_later_direct=d['source_later'],
                    source_later_ratio_vs_direct=ratio(z['source_later'],d['source_later']),
                    total_source_ratio_vs_direct=ratio(z['source_first']+z['source_later'],d['source_first']+d['source_later']),
                    max_relative_delta=z['max_relative_delta'],anchor_local_bytes=z['local_anchor_or_matrix'],anchor_query_delta_bytes=z['delta_bytes'],
                    observed_working_peak_anchor=z['working_peak_example'],observed_working_peak_energy16=arms['energy16']['regimes'][regime]['working_peak_example'],
                    cold_logical_byte_proxy=proxies)
  out.append(dict(label=panel['label'],pages=panel['pages'],width=panel['width'],bases=panel['bases'],length=panel['length'],working_cap=panel['working_cap'],regimes=rows))
 counts={m:sum(z['exact']for p in r['panels']for z in p['arms'][m]['regimes'].values())for m in r['panels'][0]['arms']}
 summary=dict(policy_sha=r['policy_sha'],panels=out,exact_counts=counts,total_exact=sum(counts.values()),uncovered_refusals=sum(p['uncovered_role_zone_refusals']for p in r['panels']),
              all_sample_working_caps_passed=all(z['working_cap_passed_sample']for p in r['panels']for v in p['arms'].values()for z in v['regimes'].values()))
 a.output.write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
