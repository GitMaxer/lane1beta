"""Publish aggregate native score/check counts and hashes only.
The full independent local summary (including individual source/answer
records) remains local; no sparse model, raw score/vector or owner bytes.
"""
import json,sys,hashlib
from pathlib import Path
def pack(x):
 out={k:x[k] for k in ('seed','status','raw_sha','prior_sha','B_restored_exact','sealed_projectors','fit_gate','native_committed_ticks','carrier_committed_ticks','speculative_ticks','speech_attempts','full_vocab_score_rows')}
 out['score_manifest_sha']=hashlib.sha256(json.dumps([r['sha'] for r in x['scores']],separators=(',',':')).encode()).hexdigest();out['score_count']=len(x['scores'])
 def counts(rows):return dict(attempts=len(rows),complete=sum(r['complete'] for r in rows),natural_eos=sum(r['eos'] for r in rows),first_eventful=sum(r['first_eventful'] for r in rows))
 out['original_fit']={k:counts(v) for k,v in x['original_fit'].items()};out['original_held']={k:counts(v) for k,v in x['original_held'].items()}
 expected={}
 for a in x['held']:
  for r in a['replays']['C']['panel']['rows']:
   z=r['modes']['measured'];assert z['complete'] and z['eos']
   if r['phase'] in expected:assert expected[r['phase']]==z['output']
   expected[r['phase']]=z['output']
 assert len(expected)==2 and len(set(expected.values()))==2
 out['physical_groups']=[]
 for scope in ('route_fit','held'):
  groups=x[scope];phase_out={}
  for k in ('D','C','S'):
   rows=[v for a in groups for v in a['replays'][k]['panel']['rows']];mode_out={}
   for m in rows[0]['modes']:
    zz=[v['modes'][m] for v in rows];r=counts(zz)
    r['old_complete']=sum(v['phase']=='A' and v['modes'][m]['complete'] for v in rows)
    r['new_complete']=sum(v['phase']=='B' and v['modes'][m]['complete'] for v in rows)
    if m=='amplitude_swap' and scope=='held':
     r['opposite_complete']=sum(v['modes'][m]['output']==expected['B' if v['phase']=='A' else 'A'] and v['modes'][m]['eos'] and v['modes'][m]['first_eventful'] for v in rows)
    mode_out[m]=r
   phase_out[k]=mode_out
  out[scope]=phase_out
  for a in groups:
   for arm,group in [('carrier',a['replays'])]+([('reverse',a['reverse'])] if 'reverse' in a else []):
    vals=list(group.values());out['physical_groups'].append(dict(scope=scope,arm=arm,matched_complement=len({v['post_complement_sha'] for v in vals})==1,matched_route=len({v['physical']['physical_digest'] for v in vals})==1,matched_mass=len({tuple(v['physical']['branch_mass']) for v in vals})==1,matched_rng=len({v['panel']['rng'] for v in vals})==1,matched_clock=len({tuple(v['panel']['clock']) for v in vals})==1,committed=[v['physical']['committed'] for v in vals],preview=[v['physical']['preview'] for v in vals],physical_digest=vals[0]['physical']['physical_digest'],complement_sha=vals[0]['post_complement_sha']))
 out['reverse_held']={k:counts([v['modes']['sham'] for a in x['held'] for v in a['reverse'][k]['panel']['rows']]) for k in ('D','C','S')}
 out['strict_reverse']={'qualified':sum(a['strict_reverse'][k]['strict'] for a in x['held'] for k in ('D','C','S')),'attempts':6}
 return out
if __name__=='__main__':print(json.dumps(pack(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
