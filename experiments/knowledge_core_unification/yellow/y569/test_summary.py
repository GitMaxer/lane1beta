import json
from pathlib import Path
def test_actual_directed_edge_negative_event():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in a]==[28381,28383,28387]
 assert sum(r['committed'] for r in a)==132 and sum(r['speculative'] for r in a)==48
 g=[v for r in a for v in r['groups']];t=[v for r in a for v in r['trajectory']]
 assert len(g)==len(t)==24 and len({tuple(v['edge']) for v in g})==8
 assert all(v['target_feedback_difference']>0 and not v['own_spike_difference'] and not v['mesh_winner_difference'] and not v['mesh_activity_difference'] for v in g)
 assert all(not v['own_spike_difference'] and not v['mesh_winner_difference'] for v in t)
 assert sum(v['mesh_activity_difference']>0 for v in t)==18
 assert all(r['trajectory'][0]['mesh_activity_difference']==r['trajectory'][1]['mesh_activity_difference']==0 for r in a)
