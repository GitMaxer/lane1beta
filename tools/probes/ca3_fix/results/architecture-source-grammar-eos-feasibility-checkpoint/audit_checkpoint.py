import gzip,json,collections
from pathlib import Path
p=Path(__file__).parent;n=list(map(json.loads,gzip.open(p/'2333-typed-main.jsonl.gz','rt')));assert n[-1]['status']=='complete' and sum(z['stage']=='state_restore'and z['exact']for z in n)==5 and sum(z['stage']=='W_restore'and z['exact']for z in n)==3
rr=[z for z in n if z['stage']=='free'];assert len(rr)==80
base={z['case']:z for z in rr if z['label']=='after_training'};out={}
for l in ('eos_bounded50','eos_feasible75','eos_norm_sham'):
 q=[z for z in rr if z['label']==l];assert len(q)==16
 groups=collections.defaultdict(list)
 for z in q:
  r=z['row']['full_rank'][0];b=base[z['case']]['row']['full_rank'][0]
  groups[z['row']['contrast']].append({'case':z['case'],'actual_read_equal_baseline':r['feature_sha256']==b['feature_sha256'],'baseline_margin':b['margin'],'actual_margin':r['margin'],'native_exact':z['row']['exact_eos'],'rank':r['rank'],'first_eos':r['winner_is_eos']})
 out[l]={'actual_read_equal_baseline':sum(x['actual_read_equal_baseline']for v in groups.values()for x in v),'native_exact':sum(x['native_exact']for v in groups.values()for x in v),'heldout_exact':sum(x['native_exact']for k,v in groups.items()if k!='train'for x in v),'contrast':groups}
teacher=[z for z in n if z['stage']=='teacher'];assert len(teacher)==4 and all(z['exact_owner']and len(z['rows'])==2 for z in teacher)
gate=next(z for z in n if z['stage']=='fit_gate');assert gate['qualified'] and gate['max_continue_constraint_error']<1e-6 and gate['max_stop_constraint_error']<1e-6
print(json.dumps({'first_terminal_seed':2333,'count_excluded':True,'fit_gate':gate,'actual_fit':[z for z in n if z['stage']=='fit'],'actual_read_and_margins':out,'teacher_free_distinct':[{'case':z['case'],'teacher_hash_matches_free':z['rows'][0]['feature_sha']==base[z['case']]['row']['full_rank'][0]['feature_sha256']}for z in teacher]},indent=2))
