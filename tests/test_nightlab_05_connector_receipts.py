"""Native connector-map coverage; no change to default ring wiring."""
import copy
import math
import pytest
import torch

from tools.probes.nightlab_round05_connectors import (
    fixture, same_owner_pair, audit_pairs, capture_map, _new_core, _run,
)


def test_controlled_non_ring_physical_event_missing_from_configured_map():
    witness,control=fixture(custom=True),fixture()
    assert witness['outputs']==control['outputs']
    assert witness['outputs'][0]['spikes']==[32.,0.,0.,0.]
    assert witness['grouped_reference_block_l2']==8.
    r=witness['report']
    assert r['nonzero_missing']==1
    first,second=r['physical_pairs']
    assert first['tick']==2 and first['previous_tick']==1
    assert (0,3) not in first['observed']
    assert (0,3) in first['expected']
    m=first['missing'][0]
    assert m['previous_spikes']==32 and m['source_active']
    assert m['missing_reference_l2']==pytest.approx(math.sqrt(32)*8.)
    assert m['min']==m['max']==8.
    assert second['missing'][0]['previous_spikes']==0
    assert second['missing'][0]['missing_reference_l2']==0.
    assert not second['missing'][0]['source_active']
    assert all(not row['missing'] for row in control['report']['physical_pairs'])


def test_same_owner_warmed_anchor_is_exactly_restored():
    result=same_owner_pair()
    assert result['same_owner']
    assert result['anchor_sha']==result['restored_anchor_sha']
    assert result['exact_physical_outputs_equal']
    assert result['witness']['report']['nonzero_missing']>=1


def test_native_supported_ring_path_receives_real_prior_event_not_stale_event():
    control=fixture(include_receipts=True)
    c=_new_core(314,4,32,False)
    c.moe_cortex.inter_column_32x32[0,2].block_weights.fill_(.25)
    delivered=_run(c,True,False,include_receipts=True)
    a,b=control['receipts'][1],delivered['receipts'][1]
    assert (0,2) in b['used']
    assert torch.allclose(b['feedback'][2]-a['feedback'][2],torch.full((1,32),8.),rtol=0.,atol=1e-6)
    assert torch.equal(b['feedback'][3],a['feedback'][3])
    assert delivered['report']['nonzero_missing']==0


@pytest.fixture(scope='module')
def native_receipts():
    f=fixture(custom=True,include_receipts=True)
    return f['receipts'],f['mapping']


@pytest.mark.parametrize('bad',['stale','duplicate','unknown','inactive','nonbinary','dormant','wrong_map','missing_anchor'])
def test_forged_or_incomplete_delivery_receipts_rejected(native_receipts,bad):
    original,mapping=native_receipts
    rows=copy.deepcopy(original)
    if bad=='stale':rows[1]['tick']+=1
    if bad=='duplicate':rows[1]['used'].append(rows[1]['used'][0])
    if bad=='unknown':rows[1]['used'].append((0,0))
    if bad=='inactive':rows[1]['used'].append((1,0))
    if bad=='nonbinary':rows[0]['spikes'][0,0,0]=.5
    if bad=='dormant':rows[0]['spikes'][2,0,0]=1.
    if bad=='wrong_map':rows[0]['frozen_map_sha']='bad'
    if bad=='missing_anchor':rows=rows[:1]
    with pytest.raises(ValueError):audit_pairs(rows,mapping,4,32)


@pytest.mark.parametrize('bad',['invalid_destination','invalid_target','nan'])
def test_invalid_map_rejected_before_receipt(bad):
    c=_new_core(314,4,32,False).moe_cortex
    if bad=='invalid_destination':c.inter_column_32x32[(0,4)]=c.inter_column_32x32[0,1]
    if bad=='invalid_target':c.inter_column_32x32[0,1].col_indices[0,0]=2
    if bad=='nan':c.inter_column_32x32[0,1].block_weights[0,0,0,0]=float('nan')
    with pytest.raises(ValueError):capture_map(c)


def test_observation_native_state_and_outputs_exact_for_ordinary_ring():
    kwargs=dict(seed=11,zones=3,width=64,ordinary=True)
    observed=fixture(**kwargs)
    plain=fixture(**kwargs,capture=False)
    assert observed['states']==plain['states']
    assert observed['outputs']==plain['outputs']
    assert all(not row['missing'] for row in observed['report']['physical_pairs'])
