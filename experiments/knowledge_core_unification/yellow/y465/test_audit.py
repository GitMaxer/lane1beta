import json,os
from pathlib import Path
import pytest
from .audit import audit

def test_frozen_summary():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());assert (d['ticks'],d['attempts'])==(2700,282)
 for p in d['panels']:
  assert all(len(s['reads']) for s in p['stages'])
  if p['arm']=='protected':
   a,b,c=p['stages'];assert (a['phase'],b['phase'],c['phase'])==('A','B','C'); assert b['status']=='FIT_admitted' and c['status']=='old_fit_refused' and p['status']=='blocked_prior'
   assert sum(x['correct'] and x['eos'] and bool(x['response']) for x in b['reads']['committed']['rows'] if x['phase'] in ('A','B'))==4
   assert b['solves'][0]['actual_norm']<=b['solves'][0]['exact_cap']+1e-7
   rows=c['reads']['fit_prior']['rows'];assert not all(x['correct'] for x in rows if x['phase'] in ('A','B'))
   if p['seed']==27591:assert not any(x['first_event'] for x in rows)
  else:assert [s['phase'] for s in p['stages']]==list('ABCD')

def test_replay_raw_if_supplied():
 raw=os.getenv('Y465_RAW_DIRECTORY')
 if not raw:pytest.skip('complete native raw receipts available in experiment workspace; compact manifest committed')
 assert audit(raw)==json.loads(Path(__file__).with_name('actual.json').read_text())
