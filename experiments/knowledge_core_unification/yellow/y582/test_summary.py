import json
from pathlib import Path
P=Path(__file__).parent
def test_retrospective_phase_refusal():
 c=json.loads((P/'cal_seal.json').read_text());h=json.loads((P/'summary.json').read_text())
 assert len(c['owners'])==8 and c['grid'][c['selected']]['mode']=='phase'
 assert h['cal_seal_sha']==c['sha'] and h['status']=='potential_refusal' and h['additional_ticks']==0 and not h['physical_authority']
 assert h['held_candidate']['frames']==512 and h['held_candidate']['top_exact']==185
 assert h['iid_nll_improvement']<.05 and h['owners_lower_nll_than_iid']==6
