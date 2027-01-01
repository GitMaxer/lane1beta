import json
from pathlib import Path
P=Path(__file__).parent
def test_retrospective_current_route_negative():
 c=json.loads((P/'cal_seal.json').read_text());h=json.loads((P/'summary.json').read_text())
 assert len(c['owners'])==8 and c['grid'][c['selected']]['mode']=='gap_spike'
 assert h['cal_seal_sha']==c['sha'] and h['status']=='potential_refusal' and not h['physical_authority'] and h['additional_ticks']==0
 assert h['held_candidate']['observed']==1024 and h['held_candidate']['accuracy_correct']==684
 assert h['global_nll_improvement']<0 and h['owners_lower_nll_than_global']==3
