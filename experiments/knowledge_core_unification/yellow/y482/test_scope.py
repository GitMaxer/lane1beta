from experiments.knowledge_core_unification.yellow.y482.run import selected,ARMS

def test_scope_and_order():
 p=('moe_cortex','columns',0,'pyr','v_s');d=('moe_cortex','columns',0,'dendrite','branch_v');c=('chemistry','zone_atp')
 assert all(selected(v,'all') for v in (p,d,c))
 assert [selected(v,'pyramidal') for v in (p,d,c)]==[1,0,0]
 assert [selected(v,'dendrite') for v in (p,d,c)]==[0,1,0]
 assert [selected(v,'chemistry') for v in (p,d,c)]==[0,0,1]
 assert not any(selected(v,'stock') for v in (p,d,c))
 assert ARMS[:6]==tuple((24,m) for m in ('stock','pyramidal','dendrite','chemistry','all','current_placebo'))
 assert ARMS[6:]==tuple((8,m) for _,m in ARMS[:6])

def test_frozen_actual_no_qualified_restoration():
 import json
 from pathlib import Path
 x=json.loads(Path(__file__).with_name('actual.json').read_text());assert x['physical_ticks']==1264 and x['score_rows']==98 and x['selected'] is None
 assert len(x['baselines'])==4 and all(r['correct'] and r['eos'] for r in x['baselines'])
 assert len(x['results'])==12
 for a in x['results']:
  assert all(r['eos'] for r in a['reads']);assert sum(r['correct'] for r in a['reads'] if r['phase']=='A')==2;assert not any(r['correct'] for r in a['reads'] if r['phase']=='B')
