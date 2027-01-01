"""Canonical serialized receipt comparison across runtime source changes."""
import argparse,json
from pathlib import Path
from collections import Counter
def summarize(current,prior):
 key=lambda r:(r['phase'],r['group'],r['source'],r['arm']);old={key(r):r for r in prior['results']};assert len(old)==len(current['results'])==210
 comp=Counter();phase=Counter();cue=Counter()
 for r in current['results']:
  p=old[key(r)];comp['whole_rows']+=p==r
  for k in ('source_receipt','window_trace','score_trace','physical_ticks','applications','cue_applied'):comp[k]+=p[k]==r[k]
  comp['free_output_eos']+=(r['actual'],r['eos'],r['finish'])==(p['actual'],p['eos'],p['finish'])
  if r['window_trace']!=p['window_trace']:phase[(r['phase'],r['group'])]+=1
  if r['applications']!=p['applications']:cue[(r['phase'],r['group'],r['arm'])]+=1
  assert [s['count']for s in p['score_trace']]==[s['count']for s in r['score_trace']]
  comp['score_winner_event_exact']+=all((s['winner'],s['event'])==(t['winner'],t['event'])for s,t in zip(p['score_trace'],r['score_trace']))
 return dict(scope='canonical serialized HKB replay comparison; same-owner runtime diagnostic, no new qualification',rows=210,exact=dict(comp),memory_states_exact=current['memory_states']==prior['memory_states'],source_changes_exact=current['changes']==prior['changes'],theta_exact=current['theta_sha']==prior['theta_sha'],source_prototypes_exact=current['source_prototypes']==prior['source_prototypes'],global_matrix_exact=current['global_matrix_sha']==prior['global_matrix_sha']and current['global_matrix_exact'],input_window_difference_by_phase_group={':'.join(k):v for k,v in phase.items()},cue_application_difference_by_phase_group_arm={':'.join(k):v for k,v in cue.items()},physical_ticks=current['physical_ticks'],raw_in_process_compare_note='raw original receipt retained; in-process comparison of tuple-valued fields with JSON-list values undercounts source and whole-row parity, corrected here using serialized receipts')
def main():
 p=argparse.ArgumentParser();p.add_argument('current',type=Path);p.add_argument('prior',type=Path);a=p.parse_args();print(json.dumps(summarize(json.loads(a.current.read_text()),json.loads(a.prior.read_text())),sort_keys=True,indent=2))
if __name__=='__main__':main()
