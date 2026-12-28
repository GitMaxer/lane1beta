"""Cross-process actual verified checkpoint parity: canonical bytes, physical behavior, and original-state difference."""
import argparse,gzip,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('create',type=Path);p.add_argument('ordinary',type=Path);p.add_argument('framed',type=Path);p.add_argument('--diff',type=Path);p.add_argument('--creator',type=Path);a=p.parse_args()
def read(p):
 with (gzip.open(p,'rt')if str(p).endswith('.gz')else open(p))as f:rs=[json.loads(l)for l in f]
 return rs,{r['stage']:r for r in rs}
create,c=read(a.create);ordinary,o=read(a.ordinary);framed,f=read(a.framed)
assert c['process_done']['mode']=='create' and o['process_done']['mode']=='ordinary' and f['process_done']['mode']=='framed'
assert len({c['process_start']['seed'],o['process_start']['seed'],f['process_start']['seed']})==3
assert c['process_start']['runtime_source_sha']==o['process_start']['runtime_source_sha']==f['process_start']['runtime_source_sha']
assert o['loaded']['initial_receiver']['runtime_sha']!=f['loaded']['initial_receiver']['runtime_sha']
assert o['loaded']['original']==f['loaded']['original']==c['trained']['actual_owner']
assert o['loaded']['restored']==f['loaded']['restored']
assert o['actual_free']['owner_exact_rollback'] and f['actual_free']['owner_exact_rollback']
assert o['actual_free']['native_free']==f['actual_free']['native_free']
assert o['actual_graph_physical_swr']['native']==f['actual_graph_physical_swr']['native']
assert o['actual_graph_physical_swr']['final']==f['actual_graph_physical_swr']['final']
x=c['exact_file_logical'];size=x['files']['ordinary']['bytes'];packed=x['files']['framed']['bytes']
d={'source_sha':c['process_start']['runtime_source_sha'],'training_owner':c['trained']['actual_owner'],'training_ticks':c['trained']['physical_ticks'],'native_training_updates':c['trained']['native_updates'],
 'creator_seed':c['process_start']['seed'],'fresh_receiver_seeds':[o['process_start']['seed'],f['process_start']['seed']],
 'logical_checkpoint_sha':x['logical_sha'],'episode_frame_bytes':x['frame_bytes'],'actual_file_bytes':{'ordinary':size,'framed':packed},'bytes_saved':size-packed,'fraction_saved':1-packed/size,
 'fresh_receiver_original_component_equality':{k:o['loaded']['restored'][k]==o['loaded']['original'][k] for k in o['loaded']['restored']},
 'fresh_receiver_initial_owners_different':True,'fresh_receiver_full_loaded_equal':True,'native_free_report_equal':True,'native_graph_physical_swr_equal':True,'final_owner_equal':True,
 'actual_free_cases_per_receiver':o['actual_free']['native_free']['case_count'],'actual_free_ticks_per_receiver':o['actual_free']['native_free']['physical_ticks'],'actual_completed_per_receiver':o['actual_free']['native_free']['completed_correct'],
 'native_physical_reads_per_receiver':len(o['actual_graph_physical_swr']['native']['physical']),'native_graph_pairs_per_receiver':len(o['actual_graph_physical_swr']['native']['graph']),'actual_isolated_swr_per_receiver':1,
 'actual_apical_updates_per_receiver':o['actual_graph_physical_swr']['native']['apical_stats']['apical_replay_updates'],'actual_transition_writes_per_receiver':o['actual_graph_physical_swr']['native']['transitions']['accepted'],
 'sample_save_seconds':{k:v['save_seconds']for k,v in x['files'].items()},'sample_load_seconds':{'ordinary':o['loaded']['load_seconds'],'framed':f['loaded']['load_seconds']}}
if a.diff:
 _,r=read(a.diff);r=r['difference'];assert r['loaded_runtime_sha']==o['loaded']['restored']['runtime_sha'] and r['creator_owner_sha']==c['trained']['actual_owner']['runtime_sha']
 d['original_checkpoint_runtime_difference']=r
if a.creator:
 _,r=read(a.creator);owner=r['creator_reconstructed'];assert all(owner['owner'][k]==c['trained']['actual_owner'][k] for k in owner['owner'] if k!='runtime_sha')
 diff=r['creator_reconstruction_diff']['actual'];assert sum(diff['counts'].values())==15;assert all('observed_at'in x['path']or 'memory_stamp'in x['path']for x in diff['differences'])
 d['actual_creator_reconstructed_continuation']={'exact_original_owner':owner['exact_original'],'structural_diff':diff,'actual_training_ticks':owner['actual_training_ticks'],'free_equal_to_loaded':r['actual_free']['native_free']==o['actual_free']['native_free'],'graph_physical_swr_equal_to_loaded':r['actual_graph_physical_swr']['native']==o['actual_graph_physical_swr']['native'],'final_component_equal':{k:r['actual_graph_physical_swr']['final'][k]==o['actual_graph_physical_swr']['final'][k] for k in o['actual_graph_physical_swr']['final']}}
print(json.dumps(d,indent=2))
