from experiments.knowledge_core_unification.yellow.y486.run import MODES,MESH,EXTRA

def test_scope_and_order():
 assert MESH==('moe_cortex','synaptic_mesh','population_state')
 assert MODES==('stock','mesh','mesh_plus_all','current_mesh_placebo','full_rewind_upper')
 assert MESH not in EXTRA
 assert all('weight' not in '.'.join(MESH) for _ in MODES)

def test_frozen_verified_mesh_negative():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('actual.json').read_text());assert a['physical_ticks']==704 and a['rewound_physical_ticks']==96 and a['score_rows']==44 and a['selected'] is None
 assert a['rewind_scores_equal_baseline'] and a['placebo_scores_equal_stock']
 for r in a['results']:
  old=sum(x['correct'] for x in r['reads'] if x['phase']=='A');new=sum(x['correct'] for x in r['reads'] if x['phase']=='B');assert old==2 and new==(2 if r["mode"]=="full_rewind_upper" else 0)
