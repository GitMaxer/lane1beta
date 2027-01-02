"""Summarize locked R28 CAL selection and independent HELD outcomes."""
import argparse,json,statistics,hashlib
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def summarize(cal,selection,held):
    if len(cal['panels'])!=12 or len(held['panels'])!=12:raise ValueError('require complete CAL and HELD panels')
    if held['selected']!=selection['selected']:raise ValueError('HELD policy differs from lock')
    rows=[r for p in held['panels']for r in p['records']];out={}
    for variant in ('full','facet_missing'):
        out[variant]={}
        for cap in (4,8):
            out[variant][str(cap)]={}
            chosen=selection['selected'][str(cap)]
            for arm in ('bulk16','fixed16','fixed8','joint',chosen):
                q=[r for r in rows if (r['variant'],r['cap'],r['arm'])==(variant,cap,arm)]
                def mean(k):return statistics.mean(r[k]for r in q)
                def median(k):return statistics.median(r[k]for r in q)
                out[variant][str(cap)]['selected_hybrid'if arm==chosen else arm]=dict(arm=arm,n=len(q),cert=sum(r['certified']for r in q),
                    independent_cert=sum(r['independent_certified']for r in q),paired_cert_match=sum(r['numeric_correct_pair']for r in q),reference_pair_match=sum(r['reference_correct_pair']for r in q),
                    mean_possible=mean('possible'),mean_cell_bits=mean('logical_cell_bits'),mean_initial_bits=mean('initial_cell_bits'),mean_initial_packet=mean('initial_packet_bytes'),
                    mean_cell_round_bytes=mean('source_round_bytes'),mean_final_archive=mean('final_cell_archive_bytes'),mean_model_command=mean('model_command_bytes'),
                    mean_model_read=mean('unique_model_read_bytes'),mean_repeated_model_decode=mean('repeated_model_decode_bytes'),mean_resident_model=mean('resident_model_bytes'),
                    mean_transport=mean('transport_bytes'),mean_transport_plus_archive=mean('transport_plus_final_archive_bytes'),
                    median_online_cpu_ms=median('online_cpu_ms'),median_total_cpu_ms=median('total_cpu_ms'),median_direct_ms=median('direct_numeric_score_ms'),
                    median_initial_encode_ms=median('initial_encode_cpu_ms'),median_initial_decode_ms=median('initial_decode_cpu_ms'),median_round_encode_ms=median('round_encode_cpu_ms'),
                    median_round_decode_ms=median('round_decode_cpu_ms'),median_model_decode_ms=median('model_decode_cpu_ms'),median_bounds_ms=median('bounds_cpu_ms'),
                    mean_model_rounds=mean('model_rounds'),mean_cell_rounds=mean('cell_rounds'),mean_center_evaluations=mean('center_evaluations'),
                    bound_checks=sum(r['bound_checks']for r in q),model_radius_checks=sum(r['actual_model_radius_checks']for r in q))
    whole=[r for p in held['panels']for r in p['whole_unavailable_controls']];cr=[r for p in cal['panels']for r in p['records']]
    for p in held['panels']:assert p['model_digest']==selection['model_digests'][f"{p['seed']}:{p['source']}"]
    return dict(policy_sha=held['policy_sha'],selected=selection['selected'],cal_scores=selection['scores'],held=out,
      cal_records=len(cr),held_records=len(rows),whole_unavailable_controls=len(whole),whole_unavailable_refused=sum(r['winner']is None for r in whole),
      total_bound_checks=sum(r['bound_checks']for r in rows+whole+cr),total_model_radius_checks=sum(r['actual_model_radius_checks']for r in rows+whole+cr))
def main():
    p=argparse.ArgumentParser();p.add_argument('cal',type=Path);p.add_argument('selection',type=Path);p.add_argument('held',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    lock=json.loads(a.selection.read_text())
    if lock['cal_raw_sha']!=sha(a.cal):raise ValueError('changed CAL results after freeze')
    a.out.write_text(json.dumps(summarize(json.loads(a.cal.read_text()),lock,json.loads(a.held.read_text())),indent=2)+'\n')
if __name__=='__main__':main()
