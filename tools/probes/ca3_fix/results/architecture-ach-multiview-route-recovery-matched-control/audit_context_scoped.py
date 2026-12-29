"""Guard-bounded analysis; only after full historical stock qualification."""
import collections,gzip,json,sys
from pathlib import Path
w=Path(sys.argv[1]);tag='2381-dual';n=list(map(json.loads,(w/f'{tag}-main.jsonl').open()));guard=(w/f'{tag}-guard.log').read_text();assert 'exit -15'in guard or 'exit -9'in guard or ('exit 0'in guard and n[-1]['status']=='complete')
tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
h=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-ach-type-multiview-fresh'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')));ht=[z for z in h if z['stage']=='train'];assert len(ht)==8 and all(x['after']['W']==y['after']['W']and x['after']['bank']==y['after']['bank']and x['credits']==y['credits']for x,y in zip(tr,ht))
rr=[z for z in n if z['stage']=='free'];restored={(z['window_mode'] if 'window_mode'in z else z['label'].removeprefix('window_'),z['ctx']) for z in n if z['stage']=='state_restore' and z['exact']};assert all(z['exact']for z in n if z['stage']=='state_restore')
assert ('stock',0)in restored and ('stock',1)in restored
base={z['case']:z for z in rr if z['window_mode']=='stock'};prior={z['case']:z['row']for z in h if z['stage']=='free'and z['label']=='after_training'};assert len(base)==len(prior)==32 and all(z['row']==prior[k]for k,z in base.items());hg=next(z for z in n if z['stage']=='historical_gate');assert hg['raw_exact']==32 and hg['train_W_bank_credit']==8 and hg['W_bank_exact']
qualified=[z for z in rr if (z['window_mode'],z['ctx']) in restored];excluded=[z for z in rr if (z['window_mode'],z['ctx']) not in restored];panels={};drops=collections.defaultdict(list)
def peak(z):
 c=collections.defaultdict(int)
 for t in z['neural']:c[t['clock']]+=t['spikes']
 return max(c.values(),default=0)
def stats(p):
 rows=list(p.values());return {'n':len(rows),'available':sum(z['row']['full_rank'][0]['eventful']for z in rows),'exact':sum(z['row']['exact_eos']for z in rows),'train_available':sum(z['row']['full_rank'][0]['eventful']and z['row']['split']=='train'for z in rows),'train_exact':sum(z['row']['exact_eos']and z['row']['split']=='train'for z in rows),'alt_train_available':sum(z['row']['full_rank'][0]['eventful']and z['case'].startswith('alt-train-view-')for z in rows),'alt_train_exact':sum(z['row']['exact_eos']and z['case'].startswith('alt-train-view-')for z in rows),'heldout_available':sum(z['row']['full_rank'][0]['eventful']and z['row']['split']=='heldout'for z in rows),'heldout_exact':sum(z['row']['exact_eos']and z['row']['split']=='heldout'for z in rows),'old_exact_lost':sum(base[k]['row']['exact_eos']and not z['row']['exact_eos']for k,z in p.items()),'old_available_lost':sum(base[k]['row']['full_rank'][0]['eventful']and not z['row']['full_rank'][0]['eventful']for k,z in p.items())}
for mode,ctx in sorted(restored):
 p={z['case']:z for z in qualified if z['window_mode']==mode and z['ctx']==ctx};q={k:z for k,z in base.items()if z['ctx']==ctx};assert len(p)==len(q)==16 and set(p)==set(q);acts=[]
 for key,z in p.items():
  r=z['row'];assert r['full_rank'][0]['full_vocabulary_count']==50257 and len(z['actions'])<=1 and bool(z['actions'])==bool(base[key]['actions'])
  if not z['actions']:
   assert z['row']==base[key]['row'];continue
  a,b=z['actions'][0],base[key]['actions'][0];assert all(a[f]==b[f]for f in ('clock','actual_active','gate_weights','previous_best','ado_before'))and abs(sum(a['dose'])-a['drop'])<1e-6
  if mode=='routed_single':assert set(i for i,v in enumerate(a['dose'])if v>0)<=set(a['actual_active'])
  first=[t for t in z['neural']if t['clock']==a['clock']];assert set(t['zone']for t in first)==set(a['actual_active']) and all(abs(t['ado']-a['ado_after'][t['zone']])<1e-9 for t in first)
  if mode!='stock':drops[key].append(a['drop'])
  acts.append({'case':key,'dose':a['drop'],'active_dose':sum(a['dose'][i]for i in a['actual_active']),'first_event':r['full_rank'][0]['eventful'],'exact':r['exact_eos'],'pyr_peak':peak(z),'action':a})
 panels[f'{mode}:{ctx}']=stats(p)|{'stock_same_scope':stats(q),'actions':acts}
assert all(max(v)-min(v)<1e-6 for v in drops.values())
print(json.dumps({tag:{'scope':'only full restored context panels after whole historical stock32 qualification; no unmatched uniform conclusion','historical_stock_raw_equal':32,'free':len(qualified),'eval_ticks':sum(z['row']['physical_ticks']for z in qualified),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'excluded_partial_free':len(excluded),'restored_panels':sorted(restored),'panels_by_context':panels,'guard':guard}},indent=2))
