"""Summarize final runs, not pilot direct-scan variants."""
from pathlib import Path
import json, statistics
R=Path('results')
seeds=[2503,2609]; modes=['capture','qualified','rest_only']
rows=[json.loads((R/f'interference15_{s}_{m}.json').read_text()) for s in seeds for m in modes]
for s in seeds:
    group=[r for r in rows if r['seed']==s]
    assert len({r['learned_hash'] for r in group})==1
    assert all(r['after']['phase']=='awake' for r in group)
    assert all(r['interference']['completed']==36 for r in group)
for r in rows:
    if r['mode']=='qualified':assert 'cue_checks' in r['report']['cortical_replay_qualification'], 'need final profile run'
summary={}
for m in modes:
    group=[r for r in rows if r['mode']==m]
    def rep(r,section,key):return r['report'].get(section,{}).get(key,0)
    summary[m]=dict(pre_correct=sum(r['pretest']['correct'] for r in group),post_correct=sum(r['posttest']['correct'] for r in group),postablate_correct=sum(r['postablate']['correct'] for r in group),n=sum(r['posttest']['n'] for r in group),after_conflict_old=sum(r['interference']['old_task']['correct'] for r in group),after_conflict_new=sum(r['interference']['new_task']['correct'] for r in group),after_conflict_old_projector=sum(r['interference']['old_projector']['correct'] for r in group),old_nll_after_conflict=statistics.mean(r['interference']['old_task']['nll'] for r in group),mean_load=statistics.mean(r['mean_load'] for r in group),mean_wake_release=statistics.mean(r['after']['release'] for r in group),replays=sum(len(r['events']) for r in group),productive_replays=sum(sum(e['stats']['applied_transfer_l1']>(r['events'][i-1]['stats']['applied_transfer_l1'] if i else 0) for i,e in enumerate(r['events'])) for r in group),transferred_l1=sum(rep(r,'cortical_tagged_replay','applied_transfer_l1') for r in group),transferred_synapses=sum(rep(r,'cortical_tagged_replay_audit','transferred_synapses') for r in group),wasted_tags=sum(rep(r,'cortical_tagged_replay_audit','consumed_without_transfer') for r in group),queue_remaining=sum(r['queue_remaining'] for r in group),scan_dense_cells=sum(rep(r,'cortical_replay_qualification','dense_cells') for r in group),records_checked=sum(rep(r,'cortical_replay_qualification','records_checked') for r in group),cue_checks=sum(rep(r,'cortical_replay_qualification','cue_checks') for r in group),mean_sleep_seconds=statistics.mean(r['sleep_wall_seconds'] for r in group),slow_shift_after_conflict=statistics.mean(r['interference']['weight_shift']['slow_l1'] for r in group))
pilot_path=R/'profile_direct_15_2503.json';pilot=json.loads(pilot_path.read_text());final=next(r for r in rows if r['seed']==2503 and r['mode']=='qualified')
checks={k:pilot[k]==final[k] for k in ('learned_hash','post_hash','before','after','mean_load','rest_ticks','pretest','posttest','postablate','interference','events')}
old_scan=pilot['report']['cortical_replay_qualification'];new_scan=final['report']['cortical_replay_qualification'];profile=dict(equal=checks,direct_dense_cells=old_scan['dense_cells'],profile_dense_cells=new_scan['dense_cells'],reduction=1-new_scan['dense_cells']/old_scan['dense_cells'],direct_cue_checks=old_scan['synapse_checks'],profile_cue_checks=new_scan['cue_checks'])
assert all(checks.values()),checks
out=dict(seeds=seeds,summary=summary,profile=profile,retention=json.loads((R/'retention_15.json').read_text())['summary'],committed_ticks=sum((r['train_n']+r['interference']['completed'])*12+r['rest_ticks'] for r in rows),diagnostic_ticks=sum(5*r['posttest']['n']*12 for r in rows),tests=114,note='Old-task after conflict uses updated decoder; old_projector restores only output matrix, not encoders/mesh. New task labels rotate old labels; not acquired independently. Profile scan work excludes preview/capture audits and actual host forward.')
(R/'summary_15.json').write_text(json.dumps(out,indent=2,allow_nan=False))
(R/'interference_15.json').write_text(json.dumps(dict(runs=rows,note='Final profile implementation for qualified modes; direct-scan pilot preserved separately.'),indent=2,allow_nan=False))
print(json.dumps(out,indent=2))
