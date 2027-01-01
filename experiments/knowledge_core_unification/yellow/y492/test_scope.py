from experiments.knowledge_core_unification.yellow.y492.run import MODES,THETA,FEEDBACK,target_paths

def test_scope():
 assert MODES==('stock','theta','feedback','theta_feedback','all_narrow','current_placebo')
 assert len(THETA)==2 and all(p[-1]=='theta' for p in THETA)
 assert tuple(p[-1] for p in FEEDBACK)==('_last_col_spikes','_last_gate_weights')
 assert target_paths('stock')==() and target_paths('theta')==THETA and target_paths('feedback')==FEEDBACK
 assert all(target_paths(m)==THETA+FEEDBACK for m in MODES[3:])

def test_feedback_rebind_does_not_mutate_historical_alias():
 from types import SimpleNamespace
 import torch
 from experiments.knowledge_core_unification.yellow.y492.run import put,clone
 historical=torch.tensor([[1.,0.]])
 core=SimpleNamespace(moe_cortex=SimpleNamespace(_last_col_spikes={0:historical},_last_gate_weights=torch.tensor([.4,.6])))
 prior={0:torch.tensor([[0.,1.]])}
 put(core,FEEDBACK[0],prior)
 assert torch.equal(historical,torch.tensor([[1.,0.]]))
 assert torch.equal(core.moe_cortex._last_col_spikes[0],prior[0])
 assert core.moe_cortex._last_col_spikes[0].data_ptr()!=historical.data_ptr()

def test_frozen_verified_narrow_feedback_negative():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('actual.json').read_text());assert a['physical_ticks']==832 and a['score_rows']==50 and a['selected'] is None and a['placebo_scores_equal_stock']
 assert len(a['results'])==6
 for r in a['results']:
  assert all(q['eos'] for q in r['reads']);assert sum(q['correct'] for q in r['reads'] if q['phase']=='A')==2 and not any(q['correct'] for q in r['reads'] if q['phase']=='B')
