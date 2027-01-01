"""Compact publication aggregate only; detailed native archive remains local."""
import argparse,json
from pathlib import Path
from hashlib import sha256
MODES=('carrier_lexical','measured','mask_only','amplitude_swap','neutral','sham')
PROJECTORS=('D','C','S')
COUNTS=('native_committed_ticks','carrier_committed_ticks','speculative_ticks','speech_attempts','full_vocab_score_rows','unverified_score_rows','actual_held')
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sums(rows):return dict(attempts=len(rows),intended_complete=sum(v['complete'] for v in rows),opposite_complete=sum(v['opposite_complete'] for v in rows),shared_first_correct=sum(v['shared_first_correct'] for v in rows),intended_suffix_correct=sum(v['intended_suffix_correct'] for v in rows),natural_eos=sum(v['eos'] for v in rows))
def physical(rows):return dict(attempts=len(rows),qualified=sum(z['physical']['field'] for z in rows),complete_support=sum(z['physical']['observed']==16 for z in rows),committed=sum(z['physical']['committed'] for z in rows),speculative=sum(z['physical']['preview'] for z in rows),extra_tonic_units=sum(z['physical']['tonic_units'] for z in rows),selected_parity=sum(z['physical']['selected_parity'] for z in rows),max_field_error=max((z['physical']['field_error'] for z in rows),default=None),exact_match=sum(z['physical_replay_exact'] and z['complement_exact'] for z in rows))
def compact(input_path):
 raw=input_path.read_bytes();docs=json.loads(raw);out=[];allcorrect=[];allreverse=[];allheld={k:{m:[] for m in MODES} for k in PROJECTORS};allorig={k:[] for k in PROJECTORS}
 for r in docs:
  a=dict(seed=r['seed'],status=r['status'],raw_sha=r['raw_sha'],initial_A_complete=r['initial_A_complete'],initial_A_attempts=r['initial_A_attempts'],shared_first=r['shared_first'],target_length=r['target_length'],old_chart_exact=r['old_chart_exact'],history=r['history'],protected_history_admitted=r['protected_history_admitted'],historical_numeric_drift=r['historical_numeric_drift'],stale_historical_read_refused=r['stale_historical_read_refused'],B_restored_exact=r['B_restored_exact'],fit_gate=r['fit_gate'],potential_full_held=r['potential_full_held'],actual_held=r['actual_held'],score_receipts_sha=digest(r['scores']),**{k:r[k] for k in COUNTS if k!='actual_held'})
  a['repaired_A']=None if r.get('repaired_A_seal') is None else dict(rounds=len(r['repaired_A_rounds']),C_sha=r['repaired_A_seal']['C_sha'],norm=r['repaired_A_seal']['norm'],stock_cap=r['original_W0_to_A_cap'],min_margin=r['repaired_A_seal']['min_margin'],prior_C_exact=r['repaired_A_seal']['prior_C_exact']);a['new_corrected_A_to_B_stock_cap']=r.get('corrected_A_to_B_stock_cap');a['initial_unrepaired_A_complete']=r.get('initial_unrepaired_A_complete');a['initial_unrepaired_A_attempts']=r.get('initial_unrepaired_A_attempts');a['B_source_counts']=r.get('B_source_counts');a['base_refused']=r.get('base_refused')
  a['lexical_base']=None if r['lexical_base_seal'] is None else dict(rounds=r['lexical_base_seal']['round']+1,norm=r['lexical_base_seal']['norm'],min_margin=r['lexical_base_seal']['min_margin'],D_sha=r['lexical_base_seal']['D_sha'],evidence_count=r['lexical_base_evidence_count'],corrective_content=r['lexical_base_corrective_content']);a['robust']=None
  if r.get('candidate_FIT_seal'):
   t=r['candidate_FIT_seal'];sp=r['sealed_projectors'];a['robust']=dict(rounds=t['round']+1,increment=t['increment'],sham_increment=sp['sham_delta'],total_from_A=sp['C_total'],stock_cap=r['protocol']['stock_cap'],min_margin=t['old_and_current_min_margin'],baseline_complete=t['baseline_complete'],column_count=len(t['columns']),candidate_sha=t['candidate_sha'],sham_sha=sp['S'],evidence_count=r['evidence_count'],evidence_sha=r['evidence_raw_sha'],corrective_suffix_count=r['corrective_suffix_count'],corrective_eos_count=r['corrective_eos_count'],earned_eos_count=r['earned_eos_count'])
  correct=[];reverse=[];a['sources']=[]
  for z in r['source_fit']:
   s=z['attempts'][z['selected']];correct.append(s);a['sources'].append(dict(support_per_zone=z['support_per_zone'],nominal_batches=z['nominal_batches'],selected=z['selected'],committed=s['physical']['committed'],speculative=s['physical']['preview']))
  for rr in r['rounds']:correct.extend(rr.get('replays',{}).values())
  correct.extend(r.get('sham_fit',{}).get('replays',{}).values())
  for z in r['held']:correct.extend(z['replays'].values());reverse.extend(z['reverse'].values())
  a['correct_physical']=physical(correct);a['reverse_physical']=physical(reverse);a['strict_reverse']=sum(v['strict'] for z in r['held'] for v in z['strict_reverse'].values());allcorrect.extend(correct);allreverse.extend(reverse);a['held']={};a['original_held']={}
  for k in PROJECTORS:
   if 'original_held' not in r:continue
   rr=r['original_held'][k];a['original_held'][k]=sums(rr);allorig[k].extend(rr);a['held'][k]={}
   for m in MODES:
    rows=[z['modes'][m] for h in r['held'] for z in h['reverse' if m=='sham' else 'replays'][k]['panel']];a['held'][k][m]=sums(rows);allheld[k][m].extend(rows)
  out.append(a)
 aggregate={k:sum(r[k] for r in docs) for k in COUNTS};aggregate.update(owners=len(docs),admitted=sum(r['fit_gate'] for r in docs),potential_full_held=sum(r['potential_full_held'] for r in docs),correct_physical=physical(allcorrect),reverse_physical=physical(allreverse),strict_reverse=sum(a['strict_reverse'] for a in out),held={k:{m:sums(rows) for m,rows in mm.items()} for k,mm in allheld.items()},original_held={k:sums(rr) for k,rr in allorig.items()})
 return dict(scope='compact repeated-owner repaired-A genuine B counts/SHA only; no individual output or score rows',detailed_local_sha=sha256(raw).hexdigest(),owners=out,aggregate=aggregate)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--detailed-local',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(compact(a.detailed_local),indent=2,allow_nan=False))
