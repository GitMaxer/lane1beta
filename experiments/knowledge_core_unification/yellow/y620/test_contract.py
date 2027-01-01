from experiments.knowledge_core_unification.yellow.y620.evaluate import strict_reverse
from experiments.knowledge_core_unification.yellow.y617.receipt import ArchiveCanonical
def test_reverse_requires_complete_current_physical_match():
 r={'receipt':{'decision':{'batches':[0,None]},'frame':{'active':[0,1]},'deliveries':[{'base':{'sha':'a'},'mass':[1,2]},None]}}
 a={'segment':{'records':[r],'spent':[1,2]}}
 assert strict_reverse(a,a)['strict']
 b={'segment':{'records':[{**r,'receipt':{**r['receipt'],'deliveries':[{'base':{'sha':'b'},'mass':[1,2]},None]}}],'spent':[1,2]}}
 assert not strict_reverse(a,b)['strict'] and not strict_reverse(a,b)['same_base']
def test_archive_is_not_live_receipt_type():
 from experiments.knowledge_core_unification.yellow.y488.carrier import OnlineSupportObservation
 assert ArchiveCanonical is not OnlineSupportObservation

def test_first_pilot_compact_summary():
    import json
    from pathlib import Path
    x=json.loads(Path(__file__).with_name('28691_summary.json').read_text())
    assert x['fixed_cohort']==[28691,28693,28697] and x['seed']==28691
    assert x['same_support'] and x['old_chart_exact'] and x['B_restored_exact']
    assert x['increment']==0 and x['fit_correct_natural_eos']==8
    assert x['held']['measured']==dict(attempt=4,complete=4,eos=4)
    assert x['held']['mask_only']['complete']==2 and x['held']['sham']['complete']==2
    assert x['amplitude_swap_opposite_first_eventful_natural_eos']==4
    assert x['strict_reverse_source_pairs']==2 and x['unverified_score_rows']==0
    assert x['independent']['live_map_guard_recorded']==0
    assert x['independent']['stale_rng_negative_recorded']==0

def test_second_fixed_refusal_summary():
    import json
    from pathlib import Path
    x=json.loads(Path(__file__).with_name('28693_summary.json').read_text())
    assert x['fixed_cohort']==[28691,28693,28697] and x['seed']==28693
    assert x['old_chart_exact'] and x['B_restored_exact'] and not x['fit_gate']
    assert x['source_current_observed']==[12,12] and x['source_required']==[16,16]
    assert x['source_current_qualified']==0 and not x['held_opened']
    assert x['all_safe_ticks']==[64,64] and x['actual_missing_zone0_events']==[1,1]
    assert x['native_committed_ticks']==296 and x['speculative_ticks']==161
    assert x['unverified_score_rows']==0 and x['actual_held']==0

def test_final_fixed_cohort_summary():
    import json
    from pathlib import Path
    p=Path(__file__).parent
    x=json.loads((p/'cohort_summary.json').read_text())
    y=json.loads((p/'28697_summary.json').read_text())
    assert x['fixed_cohort']==[28691,28693,28697] and x['admitted']==2 and x['explicit_refusal']==1
    assert x['admitted_positive_current_source_fields']==4 and x['potential_current_source_fields']==6
    assert x['measured_full_natural_eos']==8 and x['measured_attempted']==8 and x['potential_original_held_wordings']==12
    assert x['mask_full']==4 and x['neutral_full']==4 and x['reverse_intended']==4
    assert x['amplitude_swap_opposite_full_natural_eos']==8 and x['strict_reverse_pairs']==4
    assert x['native_committed_ticks']==1778 and x['speculative_ticks']==803
    assert x['full_vocab_score_rows']==216 and x['unverified_score_rows']==0 and x['no_extra_candidate_on_admitted']
    assert y['independent']['live_map_guard_recorded']==6 and y['independent']['stale_rng_negative_recorded']==4

    a=json.loads((p/'independent_summary.json').read_text())
    assert a['all_carrier_committed']==566 and a['all_carrier_preview']==803
    assert a['current_carriers']==14 and a['historical_carriers']==3
    assert a['current_modes']==64 and a['current_stock_context_comparisons']==40
    assert a['current_map_guard_recorded']==8 and a['historical_live_map_guard_recorded']==2
    assert a['current_stale_rng_negatives']==4 and a['historical_stale_rng_negatives']==2
    assert a['FIT_evidence_actual_rows']==40 and a['FIT_evidence_held_rows_used']==0
