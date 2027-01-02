import gzip,hashlib,json
from pathlib import Path

def test_lossless_archive_and_current_external_scope():
    p=Path(__file__).parent
    for row in json.loads((p/'GY23_BENCHMARK_ARCHIVES.json').read_text()):
        z=(p/row['archive_name']).read_bytes()
        assert len(z)==row['compressed_bytes'] and hashlib.sha256(z).hexdigest()==row['compressed_sha256']
        raw=gzip.decompress(z)
        assert len(raw)==row['raw_bytes'] and hashlib.sha256(raw).hexdigest()==row['raw_sha256']
    inv=json.loads(gzip.decompress((p/'PROFILE_GY22_INVENTORY.json.gz').read_bytes()))
    assert inv['commit']=='83d1ddd58b744e7b04a0b23083f306ae58b69345'
    assert len(inv['profiles'])==11 and inv['union_module_count']==114
    assert all(not x['testlike'] for x in inv['profiles'].values())
    smoke=json.loads((p/'PROFILE_GY22_SMOKE_RESULTS.json').read_text())
    assert len(smoke)==11 and all(x['ok'] for x in smoke)

def test_actual_fixture_report_denominators_are_distinct():
    p=Path(__file__).parent
    a=json.loads((p/'STOCK_SOURCE_CORRELATION_RESULTS.json').read_text())
    assert len(a['rows'])==4 and a['strict_correlations']==a['typed_preflights']==4
    assert a['physical_tick_calls']==a['committed_ticks']==136
    assert a['production_association_permitted'] is False
    b=json.loads((p/'STOCK_MULTI_SOURCE_CORRELATION_RESULTS.json').read_text())
    assert len(b['rows'])==2 and b['source_correlations']==2 and b['actual_tick_calls']==b['committed_ticks']==68
    q=b['joint_preflight']
    assert q['typed_preflight'] and q['old_correlation_not_repinned'] and q['additional_physical_ticks']==0
    assert not q['execution_permitted'] and q['stock_state_unchanged']

def test_seeded_corrected_fixture_separates_raw_failure_denominator():
    p=Path(__file__).parent
    a=json.loads((p/'STOCK_SEEDED_MULTI_SOURCE_CORRELATION_RESULTS.json').read_text())
    bad=a['raw_cue_negative_previous_run']
    assert len(bad['failures'])==3 and bad['actual_ticks_exported'] is None and bad['actual_receipt_counts_exported'] is None
    good=a['canonical_run_totals']
    assert good['owners']==good['distinct_cortex_pins']==good['distinct_native_weight_pins']==3
    assert good['actual_tick_calls']==good['ticks']==60 and good['correlation']==good['hkb_commit']==6
    assert good['joint_preflights']==3 and good['role_lanes']==18 and good['additional_physical_ticks']==0
    assert good['actual_old_lane']==0 and good['negative_controls']==42 and good['actual_frame_captures']==96
    assert not a['execution_permitted'] and not a['production_association_permitted']
