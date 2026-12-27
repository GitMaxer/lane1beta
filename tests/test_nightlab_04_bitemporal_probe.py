"""Synthetic external knowledge/provenance reference; no model training."""
import pytest
from tools.probes.nightlab_round04_bitemporal import FactLedger,assert_fact,close_fact,retract_fact,source_id,fixture
S=source_id('synthetic')

def a(value='a',*,start=0,end=None,tick=5,vintage=1,source=S):
 return assert_fact('entity','property',value,valid_from=start,valid_until=end,source_vintage=vintage,acquired_tick=tick,source_sha256=source)

def query(l,valid,tick):return l.query('entity','property',valid_at=valid,as_of_tick=tick)
def values(q):return [r['value'] for r in q['alternatives']]


def test_independent_world_and_acquisition_axes_and_real_change():
 f=fixture()['controls'];assert f['before_acquisition']['status']=='absent'
 assert values(f['before_change_known'])==['alpha']
 assert values(f['old_truth_after_change'])==['alpha']
 assert values(f['new_truth_after_change'])==['beta']
 assert f['old_knowledge_view']==f['before_change_known']
 assert f['unresolved_conflict']['status']=='ambiguous' and values(f['unresolved_conflict'])==['beta','gamma']


def test_erroneous_assertion_retracted_not_rewritten_as_historical_truth():
 f=fixture()['controls'];assert values(f['corrected_history'])==['delta'] and values(f['old_belief_receipt'])==['alpha']
 assert f['old_belief_receipt']==f['old_truth_after_change']


def test_half_open_validity_and_late_import():
 l=FactLedger();l.append(a(start=3,end=10,tick=20,vintage=2))
 for at,tick in [(2,20),(10,20),(9,19)]:assert query(l,at,tick)['status']=='absent'
 assert values(query(l,3,20))==['a'] and values(query(l,9,20))==['a']


def test_overlapping_support_does_not_invent_unique_fact_or_duplicate_values():
 l=FactLedger();l.append_batch([a(),a(source=source_id('another')),a('b',source=source_id('conflict'))])
 r=query(l,0,5);assert r['status']=='ambiguous' and values(r)==['a','b']
 assert len(r['alternatives'][0]['evidence'])==2


@pytest.mark.parametrize('bad',[lambda l,t: a(tick=True),lambda l,t: a(start=0,end=0),lambda l,t: a(tick=4),
    lambda l,t: close_fact('0'*64,valid_until=9,source_vintage=1,acquired_tick=6,source_sha256=S),
    lambda l,t: close_fact(t,valid_until=0,source_vintage=1,acquired_tick=6,source_sha256=S),
    lambda l,t: a()])
def test_bad_batch_is_atomic_including_prior_valid_entry(bad):
 l=FactLedger();t=l.append(a());before=l.content_sha256();records=l.export();v=bad(l,t)
 # Test duplicate as first entry because otherwise it also violates tick ordering.
 with pytest.raises(ValueError):l.append_batch([a('other',tick=5,source=source_id('other')),v])
 assert l.export()==records and l.content_sha256()==before


def test_explicit_correction_after_close_remains_as_of_visible():
 l=FactLedger();t=l.append(a());l.append(close_fact(t,valid_until=10,source_vintage=10,acquired_tick=20,source_sha256=S));l.append(retract_fact(t,source_vintage=11,acquired_tick=21,source_sha256=S))
 assert values(query(l,11,19))==['a'] and query(l,11,20)['status']=='absent'
 assert values(query(l,9,20))==['a'] and query(l,9,21)['status']=='absent'


def test_identical_ledger_hash_and_copy_ownership():
 f,g=fixture(),fixture();assert f==g
 l=FactLedger();l.append(a());before=l.content_sha256();r=l.export();r[0]['value']='poison';q=query(l,0,5);q['alternatives'][0]['evidence'].clear()
 assert l.content_sha256()==before and len(query(l,0,5)['alternatives'][0]['evidence'])==1
