import json
from pathlib import Path

def test_verified_causal_online_summary():
 p=Path(__file__).parent;a=[json.loads((p/f'audit_{s}.json').read_text()) for s in (27941,27943,27947)];b=json.loads((p/'branch_actual.json').read_text());n=json.loads((p/'negative.json').read_text());assert len(n)==7 and all(x['refused'] for x in n)
 assert sum(r['physical_ticks'] for r in a)==700 and sum(r['recreated_teaching_ticks'] for r in b)==20 and sum(r['actual_branch_reads'] for r in b)==56 and max(r['max_readback_delta'] for r in b)==0
 r=[v for x in a for v in x['attempts']];assert len(r)==12 and sum(v['arms']['correct']['field']['qualified'] for v in r)==10 and not any(v['arms']['sham']['field']['qualified'] for v in r)
 assert sum(v['strict']['strict'] for v in r)==11 and sum(v['strict']['strict'] and v['arms']['correct']['field']['qualified'] for v in r)==9
 assert sum(v['arms']['correct']['status']=='horizon_refusal' for v in r)==2
