"""Recompute actual high-zone local actuator factorial and native neuron receipts."""
import collections,gzip,json,statistics,math
from pathlib import Path
p=Path(__file__).parent
rows=[json.loads(l)for l in gzip.open(p/'seed137-ado-actuator.jsonl.gz','rt')]
assert rows[-1]['status']=='completed' and rows[-1]['exact_baseline_restore']
start=rows[0];out={'config':start,'arms':{}}
for c in [r for r in rows if r['stage']=='condition']:
 arm=c['arm'];assert c['fixed_components_exact']
 rs=[r for r in rows if r['stage']=='actual_case'and r['arm']==arm]
 assert len(rs)==6 and all(r['exact_owner_restore'] for r in rs)
 neuron=[x for r in rs for x in r['native_neuron_receipts']]
 for n in neuron:
  cid=n['column'];low=start['baseline_zone_ado'][cid];gain=1/(1+(low/.35)**2)
  assert abs(n['used_A1_gain']-(gain if arm[0]=='1' else n['original_A1_gain']))<1e-8
  assert abs(n['used_local_ado']-(low if arm[1]=='1' else n['original_local_ado']))<1e-6
  assert n['actual_phys_zone_ado']>.65 and n['phase']=='awake'
 eventful=[r['result']['full_rank'][0]for r in rs if r['result']['full_rank'][0]['eventful']]
 out['arms'][arm]={'actual_cases':len(rs),'exact_A':sum(r['result']['exact_eos']for r in rs),
    'first_eventful':len(eventful),'no_token':sum(not r['result']['decision_ids']for r in rs),'first_target_margin_mean':statistics.mean(r['margin']for r in eventful)if eventful else None,
    'actual_physical_ticks':sum(r['result']['physical_ticks']for r in rs),'native_pyr_neuron_step_receipts':len(neuron),
    'actual_pyr_spikes':sum(x['spikes']for x in neuron),'actual_raw_threshold_supra':sum(x['raw_threshold_supra']for x in neuron),
    'native_input_g_ampa_mean_across_receipts':statistics.mean(x['native_input_g_ampa_mean']for x in neuron),
    'native_effective_theta_mean_across_receipts':statistics.mean(x['effective_theta_mean']for x in neuron),
    'actual_used_A1_gain_mean':statistics.mean(x['used_A1_gain']for x in neuron),'actual_used_local_ado_mean':statistics.mean(x['used_local_ado']for x in neuron),
    'actual_high_zone_ado_mean':statistics.mean(x['actual_phys_zone_ado']for x in neuron),
    'actual_first_eventful_windows':sum(w['final_zonal_event']for r in rs for w in r['result']['full_rank'][0]['observed_windows']),
    'actual_first_windows':sum(len(r['result']['full_rank'][0]['observed_windows'])for r in rs),
    'case_decisions':[{'case':r['case'],'ids':r['result']['decision_ids'],'exact':r['result']['exact_eos']}for r in rs]}
print(json.dumps(out,indent=2))
