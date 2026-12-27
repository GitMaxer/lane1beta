"""Recompute the explicit cross-revision comparison on retained native bytes."""
import json
from pathlib import Path
from tools.probes.nightlab_round17_main_ordinary import compare_receipts

def test_full_main_to_night_ordinary_receipts_only_corrected_count_differs():
    folder=Path(__file__).resolve().parents[1]/'docs/research/night-lab-20261227'
    load=lambda f:json.loads((folder/f).read_text())
    actual=compare_receipts(load('round-17-main-ordinary-baseline.json'),load('round-17-main-ordinary-candidate.json'))
    stored=load('round-17-main-ordinary-summary.json')
    assert actual['comparison']==stored['comparison']=={
        'actual_winners':5789,'candidate_count_sum':5789,'candidate_wrong':0,
        'eventful':40,'main_count_sum':0,'main_wrong':40,
        'ordinary_or_replayed_physical_ticks':96,'positions':48}
    assert actual['allowed_changes']==stored['allowed_changes']
