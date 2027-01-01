import json
from pathlib import Path
ROOT=Path(__file__).parent
def read():return json.loads((ROOT/'actual.json').read_text())
def test_candidate_budget():
 x=read()['sealed_projectors'];f=json.loads((ROOT/'fit_receipt.json').read_text())
 assert f['evidence_count']==19 and f['corrective_eos_count']==0 and f['candidate_sha']==x['C']
 assert f['min_native_FP32_margin']>=.02 and x['C_total']<x['stock_cap'] and abs(x['delta']-x['sham_delta'])<1e-6
def test_fit():
 x=read();assert x['fit_gate'] and x['B_restored_exact'] and x['status']=='complete'
 for k,n in [('D',3),('C',4),('S',3)]:
  assert x['original_fit'][k]['complete']==4
  for m in ('carrier_lexical','measured'):assert x['route_fit'][k][m]['complete']==n
def test_physical():
 x=read();assert len(x['physical_groups'])==6
 assert all(all(r[k] for k in ('matched_complement','matched_route','matched_mass','matched_rng','matched_clock')) for r in x['physical_groups'])
 assert sum(sum(r['committed']) for r in x['physical_groups'])==102 and sum(sum(r['preview']) for r in x['physical_groups'])==270
def test_held():
 x=read()
 for k,n in [('D',2),('C',4),('S',2)]:
  assert x['original_held'][k]['complete']==4
  for m in ('carrier_lexical','measured'):assert x['held'][k][m]['complete']==n
  for m in ('mask_only','neutral'):assert x['held'][k][m]['complete']==2
 assert x['held']['C']['measured']['old_complete']==x['held']['C']['measured']['new_complete']==2
 assert x['held']['C']['amplitude_swap']['opposite_complete']==4 and x['strict_reverse']=={'qualified':0,'attempts':6}
def test_ticks():
 x=read()
 for k,n in [('native_committed_ticks',1466),('carrier_committed_ticks',102),('speculative_ticks',270),('speech_attempts',134),('full_vocab_score_rows',264),('score_count',264)]:assert x[k]==n
 assert len(x['score_manifest_sha'])==64
