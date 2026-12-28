"""Audit actual same-owner endpoint/credit/cross receipts; partial run explicitly rejected."""
import json,sys,statistics,collections
from pathlib import Path
root=Path(sys.argv[1]);seeds=[int(x)for x in sys.argv[2:]]
def load(p):return [json.loads(l)for l in p.read_text().splitlines()]
def mean(xs):return statistics.mean(xs) if xs else None
out={}
for seed in seeds:
 stem=root/f'seed{seed}';r=load(Path(str(stem)+'-native.jsonl'));c=load(Path(str(stem)+'-credit.jsonl'))
 final=r[-1];assert final['stage']=='summary' and final['status']=='complete' and 'exit 0' in Path(str(stem)+'.guard').read_text()
 assert r[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 allfree=[x for x in r if x['stage']=='free'];alltrain=[x for x in r if x['stage']=='train'];restores=[x for x in r if x['stage']=='restore'];assert all(x['exact']for x in restores)
 s={'summary':final,'total_free':len(allfree),'total_eval_ticks':sum(x['row']['physical_ticks']for x in allfree),'total_train_ticks':sum(x['ticks']for x in alltrain),'actual_updated':sum(y['updated']for x in alltrain for y in x['credits']),'restores':len(restores),'arms':{}}
 gate=next(x for x in r if x['stage']=='A_gate');pre={x['case']:x['row']for x in allfree if x['label']=='after_A360'}
 assert len(pre)==16
 s['A_rows']=[{'case':k,'decision_ids':v['decision_ids'],'exact':v['exact_eos'],'first_eventful':v['full_rank'][0]['eventful'],'first_rank':v['full_rank'][0]['rank']} for k,v in pre.items()]
 if not gate['passed']:
  assert len(c)==0 and not final['B_fixed_endpoints'];out[str(seed)]=s;continue
 assert gate['owner']==final['owner']
 for arm in ('stock','norm-sham','factorized'):
  assert {x['case']:x['row']for x in allfree if x['label']=='preB_repeat' and x['arm']==arm}==pre
  g=next(x for x in r if x['stage']=='same_owner_gate' and x['arm']==arm);rr=next(x for x in r if x['stage']=='arm_restore' and x['arm']==arm)
  assert g['owner_exact'] and g['exact_raw']==16 and g['owner']==rr['owner']==gate['owner'] and rr['exact']
  a={};s['arms'][arm]=a
  for dose in (120,)if seed==1877 else(120,240,360):
   label=f'after_B{dose}';rows=[x['row']for x in allfree if x['label']==label and x['arm']==arm];assert len(rows)==16
   ch=[v for v in c if v['arm']==arm and v['wave']==3+dose//120];assert len(ch)==24
   assert all(v['bound'] and (v['role']=='CONTINUE' and len(v['prefix'])==0 or v['role']=='STOP' and len(v['prefix'])==1)for v in ch)
   valid=[v for v in ch if v['updated']];assert all(v['eventful'] and v['change']for v in valid)
   for v in valid:
    change=v['change']
    if arm!='stock':assert abs(change['actual_error_norm']-change['factor_error_norm']) <1e-5
    else:assert change['actual_error_norm']==change['stock_error_norm']
   cross=[x for x in r if x['stage']=='cross' and x['label']==label and x['arm']==arm];assert len(cross)==16
   z={'immediate_EOS':sum(x['immediate_eos']for x in rows),'available':sum(bool(x['full_rank'][0]['eventful'])for x in rows),'scored':len(valid),'role':{},'total_W_delta':sum(v['change']['applied']for v in valid),'families':{},'cross_qualified':sum(x['status']=='qualified'for x in cross),'cross_rows':cross}
   for role in ('CONTINUE','STOP'):
    g=[x for x in valid if x['role']==role];z['role'][role]={'scored':len(g),'margin_mean':mean([x['pre']['margin']for x in g]),'pre_rank1':sum(x['pre']['rank']==1 for x in g),'post_same_read_rank1':sum(x['post_same_read']['rank']==1 for x in g),'W_delta':sum(x['change']['applied']for x in g),'mean_factor_error_norm':mean([x['change']['factor_error_norm']for x in g]),'mean_CE_norm':mean([x['change']['stock_error_norm']for x in g])}
   for family in ('A','B'):
    f=[x for x in rows if x['family']==family];q=[v for v in cross if v['case'].startswith(family) and v['status']=='qualified']
    z['families'][family]={'exact':sum(x['exact_eos']for x in f),'heldout_exact':sum(x['split']=='heldout' and x['exact_eos']for x in f),'available':sum(x['full_rank'][0]['eventful']for x in f),'first_token_histogram':dict(collections.Counter(str(x['decision_ids'][0])for x in f if x['decision_ids'])),'cross_qualified':len(q),'cross_rank1':{k:sum(v['scores'][k]['rank']==1 for v in q)for k in ('Wpre_Rpre','Wpre_Rpost','Wpost_Rpre','Wpost_Rpost')},'rows':[{'case':x['case_id'],'decisions':x['decision_ids'],'exact':x['exact_eos'],'ranks':[y['rank']for y in x['full_rank']],'margins':[y['margin']for y in x['full_rank']]}for x in f]}
   a[str(dose)]=z
 out[str(seed)]=s
print(json.dumps(out,indent=2,allow_nan=False))
